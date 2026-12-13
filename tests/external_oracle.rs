//! External PyTorch + HuggingFace `transformers` oracle verification via `SidecarProvider`.
//!
//! Exports deterministic mini checkpoints of canonical HF architectures (`llama`, `qwen2`,
//! `gemma2`, `mixtral`), serves them from `tools/pytorch_hf_oracle_sidecar.py` over
//! `tachibana-sidecar/v1`, loads the exact same SafeTensors checkpoints in Tachibana's
//! `StandardTransformerArch`, and diffs both full-vocab logits AND per-site activations
//! (`Embed`, `ResidPost(0)`, `ResidPost(1)`, `FinalNorm`) against official PyTorch / HF!

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use tachibana::arch::ArchSession;
use tachibana::backend::default_backend;
use tachibana::capabilities::ExecutionPolicy;
use tachibana::model::{Probe, Site};
use tachibana::providers::sidecar::{SidecarProvider, SidecarTransport};
use tachibana::providers::InferenceProvider;
use tachibana::transformer::{StandardTransformerArch, TransformerSession};

fn temp_dir(tag: &str) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!("tachibana_oracle_{tag}_{}_{}", std::process::id(), n));
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).unwrap();
    p
}

fn has_pytorch_transformers() -> bool {
    Command::new("python3")
        .args(["-c", "import torch, transformers, safetensors"])
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "vector length mismatch: {} vs {}", a.len(), b.len());
    a.iter().zip(b).map(|(u, v)| (u - v).abs()).fold(0f32, f32::max)
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

#[test]
fn non_lain_architectures_match_pytorch_hf_oracle_logits_and_activations() {
    if !has_pytorch_transformers() {
        eprintln!("skipping PyTorch/HF external oracle test (torch/transformers not installed)");
        return;
    }

    let script = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tools/pytorch_hf_oracle_sidecar.py");
    assert!(script.is_file(), "missing oracle script {}", script.display());

    let dir = temp_dir("hf_models");
    let status = Command::new("python3")
        .arg(&script)
        .arg("--export-dir")
        .arg(&dir)
        .status()
        .expect("running oracle export");
    assert!(status.success(), "oracle export failed");

    let provider = SidecarProvider::connect(
        "pytorch-hf-oracle",
        SidecarTransport::Stdio {
            command: "python3".into(),
            args: vec![script.to_string_lossy().into_owned(), "--models-dir".into(), dir.to_string_lossy().into_owned()],
            env: BTreeMap::new(),
        },
    )
    .expect("connecting PyTorch HF oracle sidecar");
    assert!(provider.health().healthy);

    // 7-token sequence (> Gemma2 sliding_window=4 so alternating window is genuinely exercised!).
    let tokens: Vec<u32> = vec![3, 17, 29, 5, 41, 12, 55];
    let probe = Probe::capture([Site::Embed, Site::ResidPost(0), Site::ResidPost(1), Site::FinalNorm]);

    for family in ["llama", "qwen2", "gemma2", "mixtral"] {
        let model_dir = dir.join(family);
        let native_arch = StandardTransformerArch::load_hf(&model_dir).unwrap_or_else(|e| panic!("load_hf({family}) failed: {e:#}"));
        let mut sess = TransformerSession::new(native_arch, 64, default_backend(), ExecutionPolicy::ParityStrict);
        sess.set_probe(Some(probe.clone()));

        let mut native_traces = Vec::new();
        let mut native_logits = Vec::new();
        for &tok in &tokens {
            native_logits = sess.step(tok).to_vec();
            native_traces.push(sess.take_trace());
        }

        let oracle_model = provider.load(family).expect("loading model on PyTorch oracle sidecar");
        let (oracle_logits, oracle_traces) = oracle_model
            .probe_step(&tokens, &probe)
            .unwrap_or_else(|e| panic!("oracle probe_step({family}) failed: {e:#}"));

        let logit_diff = max_abs_diff(&native_logits, &oracle_logits);
        assert_eq!(oracle_traces.len(), native_traces.len(), "{family}: trace length mismatch");

        let mut worst_site = ("none".to_string(), 0f32);
        for (pos, (nt, ot)) in native_traces.iter().zip(&oracle_traces).enumerate() {
            for &site in &[Site::Embed, Site::ResidPost(0), Site::ResidPost(1), Site::FinalNorm] {
                let nv = nt.get(site).unwrap_or_else(|| panic!("{family} pos {pos} native missing {site:?}"));
                let ov = ot.get(site).unwrap_or_else(|| panic!("{family} pos {pos} oracle missing {site:?}"));
                let d = max_abs_diff(nv, ov);
                if d > worst_site.1 {
                    worst_site = (format!("pos={pos} {site:?}"), d);
                }
                assert!(
                    d < 1e-4,
                    "{family} pos {pos} site {site:?} diverged from PyTorch HF oracle: max_diff={d:.3e}\n  native[..6]={:?}\n  oracle[..6]={:?}",
                    &nv[..nv.len().min(6)],
                    &ov[..ov.len().min(6)]
                );
            }
        }
        assert!(
            logit_diff < 1e-4,
            "{family} final logits diverged from PyTorch HF oracle: max_diff={logit_diff:.3e}"
        );
        assert_eq!(
            argmax(&native_logits),
            argmax(&oracle_logits),
            "{family} argmax mismatch vs PyTorch HF oracle"
        );
        println!(
            "  [ORACLE PASS] {family:8} | logits Δ={logit_diff:.2e} | worst site ({}) Δ={:.2e} | argmax={}",
            worst_site.0,
            worst_site.1,
            argmax(&native_logits)
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn hf_json_tokenizer_differential_fuzz_against_official_hf_tokenizers() {
    let has_tok = Command::new("python3")
        .args(["-c", "import tokenizers"])
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if !has_tok {
        eprintln!("skipping HF tokenizers diff-fuzz (python `tokenizers` not installed)");
        return;
    }

    let script = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tools/hf_tokenizer_diff_fuzz.py");
    let dir = temp_dir("tok_fuzz");
    let status = Command::new("python3")
        .arg(&script)
        .arg("--export-dir")
        .arg(&dir)
        .status()
        .expect("running hf_tokenizer_diff_fuzz");
    assert!(status.success(), "hf_tokenizer_diff_fuzz export failed");

    let manifest_raw = std::fs::read_to_string(dir.join("manifest.json")).unwrap();
    let manifest: serde_json::Value = serde_json::from_str(&manifest_raw).unwrap();

    for (name, entry) in manifest.as_object().unwrap() {
        let tok_file = dir.join(entry["tokenizer_json"].as_str().unwrap());
        let tok = tachibana::tokenizer::HfJsonTokenizer::load(&tok_file)
            .unwrap_or_else(|e| panic!("loading {name} tokenizer.json failed: {e:#}"));
        let cases = entry["cases"].as_array().unwrap();
        let mut mismatches = Vec::new();
        for (idx, c) in cases.iter().enumerate() {
            let text = c["text"].as_str().unwrap();
            let expected_ids: Vec<u32> = c["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
            let got_ids = tachibana::tokenizer::TextTokenizer::encode(&tok, text, false, false);
            if got_ids != expected_ids {
                mismatches.push(format!(
                    "  [{name} case {idx}] text={text:?}\n    got:      {got_ids:?}\n    expected: {expected_ids:?}"
                ));
            }
        }
        if !mismatches.is_empty() {
            panic!(
                "{name}: {}/{} differential-fuzz mismatches vs official HF tokenizers:\n{}",
                mismatches.len(),
                cases.len(),
                mismatches.iter().take(8).cloned().collect::<Vec<_>>().join("\n")
            );
        }
        println!("  [DIFF-FUZZ PASS] {name:18} | {}/{} ugly corpus cases bit-exact vs HF tokenizers", cases.len(), cases.len());
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn typed_capabilities_and_streaming_trace_sink_zero_buffer_contract() {
    use std::sync::{Arc, Mutex};
    use tachibana::capabilities::{EngineCapabilities, LogitSupport, SiteDescriptor, SiteId, SiteRole, SiteSupport};
    use tachibana::model::{AnySite, Model, QuantMode, Session, TraceSink};
    use tachibana::providers::{require_capability, Capability, ModelDescriptor};

    // 1. Typed capability enums distinguish None / TopK / Full logits and per-site probe coverage.
    let http_topk = EngineCapabilities::remote_http(true, 20);
    assert_eq!(http_topk.effective_logit_support(), LogitSupport::TopK { max_k: 20 });
    assert_eq!(http_topk.effective_probe_support(), SiteSupport::None);
    assert!(require_capability("vllm", "qwen", &http_topk, Capability::TopKLogprobs).is_ok());
    let full_err = require_capability("vllm", "qwen", &http_topk, Capability::Logits).unwrap_err();
    assert!(full_err.hint.contains("max_k=20"), "hint should explain TopK limit: {}", full_err.hint);

    let sidecar_subset = EngineCapabilities {
        text_generation: true,
        logits: true,
        logit_support: LogitSupport::Full,
        whitebox_probes: true,
        probe_support: SiteSupport::Subset,
        activation_edits: false,
        edit_support: SiteSupport::None,
        ..EngineCapabilities::default()
    };
    let desc = ModelDescriptor {
        id: "oracle-llama".into(),
        provider_id: "pytorch".into(),
        display_name: "Oracle Llama".into(),
        family: "llama".into(),
        format: "sidecar".into(),
        capabilities: sidecar_subset,
        sites: vec![SiteDescriptor {
            id: SiteId::Base(Site::ResidPost(0)),
            shape_hint: vec![32],
            editable: false,
            semantic_role: SiteRole::Residual,
        }],
        context_length: Some(64),
        params: None,
        location: None,
        metadata: serde_json::Value::Null,
    };
    assert!(desc.supports_probe_site(&SiteId::Base(Site::ResidPost(0))));
    assert!(!desc.supports_probe_site(&SiteId::Base(Site::ResidPost(1))));
    assert!(!desc.supports_edit_site(&SiteId::Base(Site::ResidPost(0))));

    // 2. Streaming TraceSink receives exact activations via `&[f32]` while keeping Trace buffer empty (0 bytes!).
    let tiny_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny/tiny-smoke");
    let model = Arc::new(Model::load(&tiny_dir).expect("load tiny-smoke"));
    let probe = Probe::capture([Site::Embed, Site::ResidPost(0), Site::FinalNorm, Site::Logits]);

    let mut s_buf = Session::with_capacity(model.clone(), QuantMode::FP32, model.capacity());
    s_buf.set_probe(Some(probe.clone()));

    struct RecordingSink {
        log: Arc<Mutex<Vec<(usize, AnySite, Vec<f32>)>>>,
        begins: Arc<Mutex<Vec<(usize, u32)>>>,
        ends: Arc<Mutex<Vec<usize>>>,
    }
    impl TraceSink for RecordingSink {
        fn on_step_begin(&mut self, pos: usize, token: u32) {
            self.begins.lock().unwrap().push((pos, token));
        }
        fn on_site(&mut self, pos: usize, site: AnySite, values: &[f32]) {
            self.log.lock().unwrap().push((pos, site, values.to_vec()));
        }
        fn on_step_end(&mut self, pos: usize) {
            self.ends.lock().unwrap().push(pos);
        }
    }

    let log = Arc::new(Mutex::new(Vec::new()));
    let begins = Arc::new(Mutex::new(Vec::new()));
    let ends = Arc::new(Mutex::new(Vec::new()));
    let mut s_stream = Session::with_capacity(model.clone(), QuantMode::FP32, model.capacity());
    s_stream.set_probe_with_sink(
        probe,
        Box::new(RecordingSink { log: log.clone(), begins: begins.clone(), ends: ends.clone() }),
    );

    let toks = [3u32, 7, 11, 5];
    for (pos, &tok) in toks.iter().enumerate() {
        s_buf.step(tok);
        s_stream.step(tok);
        // Streaming session must NOT retain site vectors in RAM!
        let tr = s_stream.take_trace();
        assert!(tr.is_empty(), "streaming TraceSink should leave Trace empty at pos {pos}");
        assert_eq!(tr.bytes(), 0);
    }

    assert_eq!(*begins.lock().unwrap(), vec![(0, 3), (1, 7), (2, 11), (3, 5)]);
    assert_eq!(*ends.lock().unwrap(), vec![0, 1, 2, 3]);
    let streamed = log.lock().unwrap();
    assert_eq!(streamed.len(), toks.len() * 4);
    // Final step's streamed activations match buffered trace bit-for-bit!
    let buf_last = s_buf.take_trace();
    for &site in &[Site::Embed, Site::ResidPost(0), Site::FinalNorm, Site::Logits] {
        let bv = buf_last.get(site).unwrap();
        let sv = streamed
            .iter()
            .find(|(p, s, _)| *p == 3 && *s == AnySite::Base(site))
            .map(|(_, _, v)| v.as_slice())
            .unwrap();
        assert_eq!(bv, sv, "streamed site {site:?} differed from buffered Trace");
    }
}
