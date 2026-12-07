//! Parity against the PyTorch reference (`reference/lain_model.py`).
//!
//! Spec'd acceptance tests (tolerances are the task's and are not adjusted):
//!  * tokenizer vs `tokenizers/tokenizer_golden.json`
//!  * every model in `<root>/models` vs its `golden_check.json`: `fp32`, `qat_sim`, and
//!    `fp32_k2` / `fp32_k4` for MoE. top-8 logit MAE < 1e-4, max error < 1e-3, identical
//!    argmax and top-5. (`golden_check.json` stores the top-8 logits and the full-vocab
//!    mean/std, not the whole logit vector, so that is what is compared.)
//!
//! Supplementary tests from `tools/gen_fixtures.py`:
//!  * every `fake_quant_*` function bit-identical to torch on random tensors
//!  * SHA-256 of every QAT weight tensor of every real model identical to torch's
//!  * a 281-token prompt on the real models: full-vocab logits at 15 positions (sliding
//!    window engaged), sequence CE, ReLU^2 active fraction, MoE expert counts
//!  * tiny random-init models covering the branches no shipped model uses
//!
//! QAT and rounding. INT8 KV and BF8 activation fake-quant round to a grid, so a 1-ulp
//! difference in a pre-rounding value can flip a level, and that flip persists in the KV
//! cache. The reference computes the whole sequence in batched BLAS calls; this engine
//! steps one token at a time, so their float summation orders differ at the ulp level by
//! construction. The supplementary QAT comparisons are therefore *prefix-exact*: the first
//! compared position must meet the strict tolerances (a wrong quantizer or a misplaced
//! quant site shows up at position 0), the number of leading strict positions is reported,
//! and after the first flip only loose sanity bounds apply. FP32 comparisons are strict at
//! every position.
//!
//! The models root is `$LAIN_MODELS_ROOT`, else the crate's `library/`.

use tachibana::model::{Model, QuantMode, Session};
use tachibana::registry::resolve_root;
use tachibana::sample::Sampler;
use tachibana::tok::Tokenizer;
use safetensors::{Dtype, SafeTensors};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const MAE_TOL: f64 = 1e-4;
const MAX_TOL: f64 = 1e-3;

fn root() -> PathBuf {
    resolve_root(None).expect("models root")
}

fn read_json(p: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))).unwrap()
}

fn ids(v: &Value) -> Vec<u32> {
    v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect()
}

#[test]
fn tokenizer_matches_golden() {
    let root = root();
    let g = read_json(&root.join("tokenizers/tokenizer_golden.json"));
    let tok = Tokenizer::load(&root.join(g["tokenizer_file"].as_str().unwrap())).unwrap();
    assert_eq!(tok.vocab_size() as u64, g["vocab_size"].as_u64().unwrap());
    let cases = g["test_cases"].as_array().unwrap();
    assert!(!cases.is_empty());
    for c in cases {
        let text = c["text"].as_str().unwrap();
        let want = ids(&c["ids_bos"]);
        assert_eq!(tok.encode(text, true, false), want, "encode {text:?}");
        assert_eq!(tok.decode(&want), c["decoded"].as_str().unwrap(), "decode {text:?}");
    }
    println!("tokenizer: {} golden vectors identical (encode + decode)", cases.len());
}

#[test]
fn tokenizer_special_ids() {
    let tok = Tokenizer::load(&root().join("tokenizers/lain16k.tok")).unwrap();
    for (text, id) in [("<|bos|>", 0u32), ("<|eos|>", 1), ("<|sys|>", 2), ("<|user|>", 3), ("<|lain|>", 4), ("<|end|>", 5)] {
        assert_eq!(tok.encode(text, false, false), vec![id], "{text}");
    }
    // action tokens 10..=24
    for id in 10u32..=24 {
        let text = String::from_utf8(tok.pieces[id as usize].text.clone()).unwrap();
        assert_eq!(tok.encode(&text, false, false), vec![id], "{text}");
        assert!(tok.is_special(id));
    }
    // round trip through bytes that are not valid UTF-8 on their own
    let s = "ネットワーク — the Wired ☎ <mood:blush>hi!";
    assert_eq!(tok.decode(&tok.encode(s, false, false)), s);
}

fn model_dirs() -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(root().join("models"))
        .expect("models dir")
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.join("config.json").is_file() && p.join("model.safetensors").is_file())
        .collect();
    v.sort();
    assert!(!v.is_empty(), "no models found under {}", root().join("models").display());
    v
}

struct Cmp {
    mae: f64,
    max: f64,
}

/// Runs one golden_check.json variant through the incremental step path.
fn check_golden(model: &Arc<Model>, g: &Value, quant: QuantMode, k: Option<usize>, label: &str) -> Result<Cmp, String> {
    let prompt = ids(&g["prompt_ids"]);
    let mut s = Session::new(model.clone(), quant);
    if let Some(k) = k {
        s.set_top_k(k);
    }
    let logits = s.feed(&prompt).to_vec();
    let top_ids = ids(&g["top8_ids"]);
    let top_logits: Vec<f64> = g["top8_logits"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();

    let mut order: Vec<u32> = (0..logits.len() as u32).collect();
    order.sort_by(|&a, &b| logits[b as usize].total_cmp(&logits[a as usize]));
    let errs: Vec<f64> = top_ids.iter().zip(&top_logits).map(|(&i, &l)| (logits[i as usize] as f64 - l).abs()).collect();
    let mae = errs.iter().sum::<f64>() / errs.len() as f64;
    let max = errs.iter().cloned().fold(0.0, f64::max);
    let n = logits.len() as f64;
    let mean = logits.iter().map(|&v| v as f64).sum::<f64>() / n;
    let std = (logits.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
    let d_mean = (mean - g["logit_mean"].as_f64().unwrap()).abs();
    let d_std = (std - g["logit_std"].as_f64().unwrap()).abs();
    println!(
        "  {:<26} {:<8} top8 MAE {:.2e}  max {:.2e}  |Δmean| {:.2e}  |Δstd| {:.2e}  argmax {}  top5 {}",
        model.id,
        label,
        mae,
        max,
        d_mean,
        d_std,
        if order[0] == top_ids[0] { "ok" } else { "MISMATCH" },
        if order[..5] == top_ids[..5] { "ok" } else { "MISMATCH" },
    );
    let mut fail = Vec::new();
    if mae >= MAE_TOL {
        fail.push(format!("top-8 logit MAE {mae:.3e} >= {MAE_TOL:.0e}"));
    }
    if max >= MAX_TOL {
        fail.push(format!("max logit error {max:.3e} >= {MAX_TOL:.0e}"));
    }
    if d_mean >= MAE_TOL || d_std >= MAE_TOL {
        fail.push(format!("full-vocab mean/std off by {d_mean:.3e}/{d_std:.3e}"));
    }
    if order[0] != top_ids[0] {
        fail.push(format!("argmax {} != {}", order[0], top_ids[0]));
    }
    if order[..5] != top_ids[..5] {
        fail.push(format!("top-5 {:?} != {:?}", &order[..5], &top_ids[..5]));
    }
    if fail.is_empty() {
        Ok(Cmp { mae, max })
    } else {
        Err(format!("{} [{label}]: {}", model.id, fail.join("; ")))
    }
}

fn golden_run(want_quant: bool) {
    let mut failures = Vec::new();
    let mut n = 0;
    let (mut worst_mae, mut worst_max) = (0f64, 0f64);
    println!("golden_check.json parity (13-token prompt, top-8 logits + full-vocab mean/std):");
    for dir in model_dirs() {
        let model = Arc::new(Model::load(&dir).unwrap_or_else(|e| panic!("{}: {e:#}", dir.display())));
        let g = read_json(&dir.join("golden_check.json"));
        let mut variants: Vec<(&str, QuantMode, Option<usize>)> = Vec::new();
        if want_quant {
            variants.push(("qat_sim", QuantMode::N64, None));
        } else {
            variants.push(("fp32", QuantMode::FP32, None));
            if model.cfg.is_moe() && model.cfg.n_experts >= 4 {
                assert!(g.get("fp32_k2").is_some() && g.get("fp32_k4").is_some(), "{}: MoE golden lacks fp32_k2 / fp32_k4", model.id);
            }
            if g.get("fp32_k2").is_some() {
                variants.push(("fp32_k2", QuantMode::FP32, Some(2)));
            }
            if g.get("fp32_k4").is_some() {
                variants.push(("fp32_k4", QuantMode::FP32, Some(4)));
            }
        }
        for (key, quant, k) in variants {
            assert!(g.get(key).is_some(), "{}: golden_check.json has no {key:?}", model.id);
            n += 1;
            match check_golden(&model, &g[key], quant, k, key) {
                Ok(c) => {
                    worst_mae = worst_mae.max(c.mae);
                    worst_max = worst_max.max(c.max);
                }
                Err(e) => failures.push(e),
            }
        }
    }
    println!("  {n} variants, {} passed; worst passing top-8 MAE {worst_mae:.2e}, max error {worst_max:.2e}", n - failures.len());
    assert!(failures.is_empty(), "golden parity failures ({} of {n}):\n  {}", failures.len(), failures.join("\n  "));
}

/// Spec: fp32 (and fp32_k2 / fp32_k4 for MoE) on every model.
#[test]
fn golden_fp32_every_model() {
    golden_run(false);
}

/// Spec: qat_sim on every model, at the spec tolerances. See the module doc on rounding:
/// a model with BF8 activation fake-quant has ~24k rounding sites per token, and the
/// reference's own qat_sim logits move by ~1e-2 when its layer-0 input is perturbed by
/// 1e-7 relative, so this can fail for such a model without any modelling difference.
#[test]
fn golden_qat_sim_every_model() {
    golden_run(true);
}

// ---- supplementary fixtures ---------------------------------------------------------------

struct Fixture {
    bytes: Vec<u8>,
}

impl Fixture {
    fn load(p: &Path) -> Self {
        Self { bytes: std::fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display())) }
    }
    fn st(&self) -> SafeTensors<'_> {
        SafeTensors::deserialize(&self.bytes).unwrap()
    }
    fn has(&self, name: &str) -> bool {
        self.st().tensor(name).is_ok()
    }
    fn names(&self) -> Vec<String> {
        self.st().names().into_iter().cloned().collect()
    }
    fn i64s(&self, name: &str) -> Vec<i64> {
        let st = self.st();
        let t = st.tensor(name).unwrap();
        assert_eq!(t.dtype(), Dtype::I64);
        t.data().chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap())).collect()
    }
    fn f64s(&self, name: &str) -> Vec<f64> {
        let st = self.st();
        let t = st.tensor(name).unwrap();
        assert_eq!(t.dtype(), Dtype::F64);
        t.data().chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect()
    }
    fn f32s(&self, name: &str) -> (Vec<f32>, Vec<usize>) {
        let st = self.st();
        let t = st.tensor(name).unwrap();
        assert_eq!(t.dtype(), Dtype::F32);
        (t.data().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect(), t.shape().to_vec())
    }
}

fn variant_of(name: &str) -> (QuantMode, Option<usize>) {
    let quant = if name.starts_with("qat") { QuantMode::N64 } else { QuantMode::FP32 };
    let k = name.split("_k").nth(1).map(|k| k.parse().unwrap());
    (quant, k)
}

struct RowStats {
    mae: f64,
    max: f64,
    argmax_ok: bool,
    top5_ok: bool,
}

fn compare_row(got: &[f32], want: &[f32]) -> RowStats {
    let mut mae = 0f64;
    let mut max = 0f64;
    for (g, w) in got.iter().zip(want) {
        let e = (*g as f64 - *w as f64).abs();
        mae += e;
        max = max.max(e);
    }
    let top = |v: &[f32]| {
        let mut o: Vec<u32> = (0..v.len() as u32).collect();
        o.sort_by(|&a, &b| v[b as usize].total_cmp(&v[a as usize]).then(a.cmp(&b)));
        o.truncate(5);
        o
    };
    let (tg, tw) = (top(got), top(want));
    RowStats { mae: mae / got.len() as f64, max, argmax_ok: tg[0] == tw[0], top5_ok: tg == tw }
}

struct Run {
    /// Compared positions.
    n: usize,
    /// Leading compared positions that meet the strict tolerances.
    clean_prefix: usize,
    /// Compared positions that meet the strict tolerances, anywhere.
    clean: usize,
    worst_mae: f64,
    worst_max: f64,
    bad_argmax: usize,
    bad_top5: usize,
    ce: f64,
    session: Session,
}

/// Steps `tokens` through a session and compares the logits at `positions` (or all).
fn run_fixture(model: &Arc<Model>, fx: &Fixture, name: &str, positions: Option<&[i64]>) -> Run {
    let tokens: Vec<u32> = fx.i64s("tokens").into_iter().map(|t| t as u32).collect();
    let (want, shape) = fx.f32s(&format!("logits_{name}"));
    let v = shape[1];
    let (quant, k) = variant_of(name);
    // a fixture longer than the trained context runs with a raised session capacity
    let mut s = Session::with_capacity(model.clone(), quant, tokens.len().max(model.capacity()));
    if let Some(k) = k {
        s.set_top_k(k);
    }
    let mut sampler = Sampler::default();
    let mut r = Run { n: 0, clean_prefix: 0, clean: 0, worst_mae: 0.0, worst_max: 0.0, bad_argmax: 0, bad_top5: 0, ce: 0.0, session: Session::new(model.clone(), quant) };
    let mut nll = 0f64;
    let mut prefix_open = true;
    for (t, &tok) in tokens.iter().enumerate() {
        let logits = s.step(tok);
        if t + 1 < tokens.len() {
            nll += sampler.nll(logits, tokens[t + 1]);
        }
        let want_row = match positions {
            Some(p) => p.iter().position(|&x| x as usize == t),
            None => Some(t),
        };
        if let Some(row) = want_row {
            let c = compare_row(logits, &want[row * v..(row + 1) * v]);
            let strict = c.mae < MAE_TOL && c.max < MAX_TOL && c.argmax_ok && c.top5_ok;
            r.worst_mae = r.worst_mae.max(c.mae);
            r.worst_max = r.worst_max.max(c.max);
            r.bad_argmax += !c.argmax_ok as usize;
            r.bad_top5 += !c.top5_ok as usize;
            r.clean += strict as usize;
            prefix_open &= strict;
            r.clean_prefix += prefix_open as usize;
            r.n += 1;
        }
    }
    assert_eq!(r.n, shape[0], "fixture rows compared");
    r.ce = nll / (tokens.len() - 1) as f64;
    r.session = s;
    r
}

/// Judges one fixture variant. FP32 is strict at every position; QAT is prefix-exact (see
/// the module doc) with loose post-flip sanity bounds.
fn judge(name: &str, r: &Run, ce_ref: f64, stats: Vec<String>) -> Vec<String> {
    let mut fail = Vec::new();
    if name.starts_with("fp32") {
        fail = stats;
        if r.clean != r.n {
            fail.push(format!("{} of {} positions outside the strict tolerances (worst MAE {:.3e}, max {:.3e}, {} argmax / {} top-5 mismatches)", r.n - r.clean, r.n, r.worst_mae, r.worst_max, r.bad_argmax, r.bad_top5));
        }
        if (r.ce - ce_ref).abs() >= 1e-4 {
            fail.push(format!("CE {:.6} vs {ce_ref:.6}", r.ce));
        }
    } else {
        if r.clean_prefix == 0 {
            fail.push(format!("first compared position already outside the strict tolerances (worst MAE {:.3e}, max {:.3e})", r.worst_mae, r.worst_max));
        }
        if r.worst_mae >= 0.1 {
            fail.push(format!("post-flip MAE {:.3e} >= 0.1", r.worst_mae));
        }
        if (r.ce - ce_ref).abs() >= 5e-3 {
            fail.push(format!("CE {:.6} vs {ce_ref:.6}", r.ce));
        }
    }
    fail
}

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn logit_variants(fx: &Fixture) -> Vec<String> {
    let mut v: Vec<String> = fx.names().into_iter().filter_map(|n| n.strip_prefix("logits_").map(str::to_string)).collect();
    v.sort();
    v
}

/// Compares the session's sparsity / expert-load statistics with the reference's.
fn check_stats(fx: &Fixture, name: &str, s: &Session, model: &Model) -> Vec<String> {
    let mut fail = Vec::new();
    if !name.starts_with("fp32") {
        return fail; // statistics drift after a rounding flip; they are checked in FP32
    }
    if fx.has(&format!("expert_counts_{name}")) {
        let want = fx.i64s(&format!("expert_counts_{name}"));
        let got: Vec<i64> = s.stats.expert_counts.iter().flatten().map(|&c| c as i64).collect();
        if got != want {
            let diff: i64 = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).sum();
            fail.push(format!("expert counts differ (L1 distance {diff} of {} selections)", want.iter().sum::<i64>()));
        }
    }
    if fx.has(&format!("active_frac_{name}")) {
        let want = fx.f64s(&format!("active_frac_{name}"));
        for (i, w) in want.iter().enumerate() {
            // the reference reports active *blocks* for block-sparse FFNs, active neurons otherwise
            let got = if model.cfg.sparse_block_size > 0 {
                s.stats.block_active[i] as f64 / s.stats.block_total[i] as f64
            } else {
                s.stats.relu_active_frac_layer(i).unwrap()
            };
            if (got - w).abs() > 2e-4 {
                fail.push(format!("layer {i} active fraction {got:.5} vs reference {w:.5}"));
            }
        }
    }
    fail
}

#[test]
fn long_prompt_fixtures_real_models() {
    let dir = fixtures_dir().join("real");
    if !dir.is_dir() {
        println!("SKIP: no tests/fixtures/real (run tools/gen_fixtures.py)");
        return;
    }
    let mut failures = Vec::new();
    let mut n = 0;
    println!("281-token prompt, full-vocab logits at 15 positions (sliding window engaged past 128):");
    for mdir in model_dirs() {
        let id = mdir.file_name().unwrap().to_string_lossy().into_owned();
        let fpath = dir.join(format!("{id}.safetensors"));
        if !fpath.is_file() {
            println!("  {id}: no fixture (run tools/gen_fixtures.py)");
            continue;
        }
        let model = Arc::new(Model::load(&mdir).unwrap());
        let fx = Fixture::load(&fpath);
        let positions = fx.i64s("positions");
        for name in logit_variants(&fx) {
            n += 1;
            let r = run_fixture(&model, &fx, &name, Some(&positions));
            let ce_ref = fx.f64s(&format!("ce_{name}"))[0];
            let stats = check_stats(&fx, &name, &r.session, &model);
            println!(
                "  {:<26} {:<8} strict {:>2}/{} (prefix {:>2})  worst MAE {:.2e}  max {:.2e}  argmax {}/{}  top5 {}/{}  CE {:.5} (ref {:.5})",
                id, name, r.clean, r.n, r.clean_prefix, r.worst_mae, r.worst_max, r.n - r.bad_argmax, r.n, r.n - r.bad_top5, r.n, r.ce, ce_ref
            );
            let fail = judge(&name, &r, ce_ref, stats);
            if !fail.is_empty() {
                failures.push(format!("{id} [{name}]: {}", fail.join("; ")));
            }
        }
    }
    assert!(n > 0, "no real-model fixtures matched the models directory");
    assert!(failures.is_empty(), "long-prompt parity failures:\n  {}", failures.join("\n  "));
}

/// FP32 far past the trained `seq_len` (4096 tokens on 512-token models): the reference
/// extends RoPE and the sliding mask to any length; a session with a raised capacity must
/// agree with it. This is the path a chat context cap above `seq_len` uses.
#[test]
fn beyond_seq_len_fixtures_real_models() {
    let dir = fixtures_dir().join("real_long");
    if !dir.is_dir() {
        println!("SKIP: no tests/fixtures/real_long (run tools/gen_fixtures.py --only long)");
        return;
    }
    let mut failures = Vec::new();
    let mut n = 0;
    println!("beyond seq_len, FP32, full-vocab logits at positions up to the fixture length:");
    for mdir in model_dirs() {
        let id = mdir.file_name().unwrap().to_string_lossy().into_owned();
        let fpath = dir.join(format!("{id}.safetensors"));
        if !fpath.is_file() {
            println!("  {id}: no fixture (run tools/gen_fixtures.py --only long)");
            continue;
        }
        let model = Arc::new(Model::load(&mdir).unwrap());
        let fx = Fixture::load(&fpath);
        let positions = fx.i64s("positions");
        n += 1;
        let r = run_fixture(&model, &fx, "fp32", Some(&positions));
        let ce_ref = fx.f64s("ce_fp32")[0];
        println!(
            "  {:<26} T={} (seq_len {})  strict {}/{}  worst MAE {:.2e}  max {:.2e}  argmax {}/{}  top5 {}/{}  CE {:.5} (ref {:.5})",
            id, fx.i64s("tokens").len(), model.capacity(), r.clean, r.n, r.worst_mae, r.worst_max, r.n - r.bad_argmax, r.n, r.n - r.bad_top5, r.n, r.ce, ce_ref
        );
        let fail = judge("fp32", &r, ce_ref, Vec::new());
        if !fail.is_empty() {
            failures.push(format!("{id}: {}", fail.join("; ")));
        }
    }
    assert!(n > 0, "no beyond-seq_len fixtures matched the models directory");
    assert!(failures.is_empty(), "beyond-seq_len parity failures:\n  {}", failures.join("\n  "));
}

#[test]
fn tiny_branch_coverage_fixtures() {
    let dir = fixtures_dir().join("tiny");
    if !dir.is_dir() {
        println!("SKIP: no tests/fixtures/tiny (run tools/gen_fixtures.py)");
        return;
    }
    let mut names: Vec<PathBuf> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
    names.sort();
    assert!(!names.is_empty());
    let mut failures = Vec::new();
    println!("tiny random-init models (48 tokens, every position, O(1) logits):");
    for mdir in names {
        let id = mdir.file_name().unwrap().to_string_lossy().into_owned();
        let model = Arc::new(Model::load(&mdir).unwrap_or_else(|e| panic!("{id}: {e:#}")));
        let fx = Fixture::load(&mdir.join("expect.safetensors"));
        for name in logit_variants(&fx) {
            let r = run_fixture(&model, &fx, &name, None);
            let ce_ref = fx.f64s(&format!("ce_{name}"))[0];
            let stats = check_stats(&fx, &name, &r.session, &model);
            println!(
                "  {:<28} {:<8} strict {:>2}/{} (prefix {:>2})  worst MAE {:.2e}  max {:.2e}  |ΔCE| {:.1e}",
                id, name, r.clean, r.n, r.clean_prefix, r.worst_mae, r.worst_max, (r.ce - ce_ref).abs()
            );
            let fail = judge(&name, &r, ce_ref, stats);
            if !fail.is_empty() {
                failures.push(format!("{id} [{name}]: {}", fail.join("; ")));
            }
        }
    }
    assert!(failures.is_empty(), "tiny-fixture parity failures:\n  {}", failures.join("\n  "));
}

// ---- chaos-free QAT checks ----------------------------------------------------------------

/// Every fake-quant function, bit-for-bit against torch on random tensors.
#[test]
fn quantizers_bit_identical_to_torch() {
    use tachibana::quant::{act_quant_g32, kv_quant_int8, quantize_weight, WeightQuant as W};
    let p = fixtures_dir().join("quant_ops.safetensors");
    if !p.is_file() {
        println!("SKIP: no tests/fixtures/quant_ops.safetensors (run tools/gen_fixtures.py)");
        return;
    }
    let fx = Fixture::load(&p);
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    let mut n = 0;
    let mut check = |input: &str, op: &str, q: W| {
        let (w, shape) = fx.f32s(input);
        let (want, _) = fx.f32s(&format!("{input}.{op}"));
        let got = quantize_weight(&w, shape[0], shape[1], q).unwrap();
        let diff = bits(&got).iter().zip(bits(&want)).filter(|(a, b)| *a != b).count();
        assert_eq!(diff, 0, "{input}.{op}: {diff} of {} values differ from torch", got.len());
        n += 1;
    };
    for g in [32usize, 64] {
        check("w_a", &format!("q4_g{g}"), W::Q4(g));
        check("w_a", &format!("p4_g{g}"), W::Pareto4(g));
        check("w_a", &format!("t3_g{g}"), W::TernaryGroup(g));
    }
    for input in ["w_a", "w_up", "w_down", "w_odd", "w_small"] {
        check(input, "t3_row", W::TernaryRow);
        check(input, "t3_col", W::TernaryCol);
    }
    check("w_head", "t3_head64", W::TernaryHead(64));
    for name in ["act_a", "act_b", "act_c"] {
        let (x, shape) = fx.f32s(name);
        let (want, _) = fx.f32s(&format!("{name}.bf8"));
        let mut got = Vec::new();
        let mut row = Vec::new();
        for r in x.chunks_exact(shape[1]) {
            act_quant_g32(r, &mut row);
            got.extend_from_slice(&row);
        }
        assert_eq!(bits(&got), bits(&want), "{name}.bf8");
        n += 1;
    }
    let (mut kv, shape) = fx.f32s("kv");
    let (want, _) = fx.f32s("kv.int8");
    for r in kv.chunks_exact_mut(shape[1]) {
        kv_quant_int8(r);
    }
    assert_eq!(bits(&kv), bits(&want), "kv.int8");
    n += 1;
    println!("quantizers: {n} fake-quant cases bit-identical to torch");
}

/// The dequantized weight set of every real model, tensor by tensor, against torch's.
#[test]
fn qat_weights_bit_identical_to_torch() {
    use tachibana::model::QAT;
    use sha2::{Digest, Sha256};
    let dir = fixtures_dir().join("real");
    if !dir.is_dir() {
        println!("SKIP: no tests/fixtures/real (run tools/gen_fixtures.py)");
        return;
    }
    let mut checked = 0;
    for mdir in model_dirs() {
        let id = mdir.file_name().unwrap().to_string_lossy().into_owned();
        let hpath = dir.join(format!("{id}.qat_weights.json"));
        if !hpath.is_file() {
            println!("  {id}: no weight hashes (run tools/gen_fixtures.py)");
            continue;
        }
        let want = read_json(&hpath);
        let model = Model::load(&mdir).unwrap();
        let weights = model.named_weights(QAT);
        let mut values = 0usize;
        let mut bad = Vec::new();
        for (name, w) in &weights {
            let mut h = Sha256::new();
            for v in w.iter() {
                h.update(v.to_le_bytes());
            }
            let hex: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
            match want.get(name).and_then(|x| x.as_str()) {
                Some(x) if x == hex => values += w.len(),
                Some(_) => bad.push(name.clone()),
                None => bad.push(format!("{name} (not in reference)")),
            }
        }
        assert_eq!(weights.len(), want.as_object().unwrap().len(), "{id}: tensor count");
        assert!(bad.is_empty(), "{id}: QAT weights differ from torch in {} tensors: {:?}", bad.len(), &bad[..bad.len().min(6)]);
        println!("  {id}: {} QAT weight tensors ({values} values) SHA-256 identical to torch", weights.len());
        checked += 1;
    }
    assert!(checked > 0, "no weight-hash fixtures matched the models directory");
}
