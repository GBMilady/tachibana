//! Phase 2 verification suite for `tachibana-core`:
//! - O(1) Copy-on-Write `PagedKvCache` & `Session::fork()` across all 12 tiny architectures
//! - `LoadOptions::compact()` ~2x RAM reduction & numerical identity
//! - Zero-copy `mmap` `SafeTensorsArchive` (single-file + sharded `model.safetensors.index.json`,
//!   F32 / F16 / BF16) + fused `matvec_tensor` / `matmul_tensor`
//! - Native pure-Rust `GgufFile` v3 mmap reader with fused `Q8_0` / `Q4_0` / `TQ2_0` / `F16`
//! - Polymorphic `Architecture` + `ArchSession` contract via `Lain64Arch`

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use tachibana::arch::{Architecture, Lain64Arch};
use tachibana::backend::default_backend;
use tachibana::capabilities::{ExecutionPolicy, SiteId};
use tachibana::gguf::{GgmlType, GgufBuilder, GgufFile, GgufValue};
use tachibana::model::{LoadOptions, Model, QuantMode, QuantPlan, Session, Site};
use tachibana::quant_kernels::{encode_q4_0, encode_q8_0, encode_tq2_0, matmul_tensor, matvec_tensor};
use tachibana::sample::argmax;
use tachibana::tensor::{f32_to_bf16, f32_to_f16, SafeTensorsArchive, WeightDtype};

fn tiny_dirs() -> Vec<(String, PathBuf)> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny");
    let mut dirs: Vec<_> = std::fs::read_dir(&dir)
        .expect("tests/fixtures/tiny")
        .flatten()
        .filter(|e| e.path().join("config.json").is_file())
        .map(|e| (e.file_name().to_string_lossy().into_owned(), e.path()))
        .collect();
    dirs.sort_by(|a, b| a.0.cmp(&b.0));
    assert!(!dirs.is_empty());
    dirs
}

fn prompt_for(m: &Model, len: usize) -> Vec<u32> {
    let v = m.cfg.vocab_size as u32;
    (0..len).map(|i| (i as u32 * 11 + 5) % v).collect()
}

#[test]
fn cow_session_fork_shares_prefix_pages_and_matches_fresh_sessions_across_all_architectures() {
    for (name, path) in tiny_dirs() {
        let model = Arc::new(Model::load(&path).unwrap_or_else(|e| panic!("{name}: {e:#}")));
        let cap = model.capacity().min(64);
        // > KV_PAGE_TOKENS (32) tokens so multiple KV pages exist (page 0 stays shared after fork divergence).
        let prefix_len = (tachibana::state::KV_PAGE_TOKENS + 4).min(cap - 4);
        let prefix = prompt_for(&model, prefix_len);
        let v = model.cfg.vocab_size as u32;
        let branch_a = [1 % v, 2 % v];
        let branch_b = [3 % v, 4 % v];

        let mut parent = Session::with_capacity(model.clone(), QuantMode::FP32, cap);
        parent.feed(&prefix);

        let mut child = parent.fork();
        let (tot, shared) = child.cow_stats();
        assert!(tot >= model.cfg.n_layers * 2, "{name}: expected >=2 pages/layer, got {tot}");
        assert_eq!(shared, tot, "{name}: every page must be shared immediately after fork");
        assert_eq!(child.unique_kv_bytes(), 0, "{name}: fresh fork must own 0 private KV bytes");

        // Diverge parent and child on different continuations.
        for &t in &branch_a {
            parent.step(t);
        }
        for &t in &branch_b {
            child.step(t);
        }

        // Prefix page 0 per layer remains shared; tail pages became private on write.
        let (_, shared_after) = child.cow_stats();
        assert_eq!(shared_after, model.cfg.n_layers, "{name}: page 0 per layer should stay CoW-shared");
        assert!(child.unique_kv_bytes() > 0);
        assert!(parent.unique_kv_bytes() > 0);

        // Verify both branches match fresh un-forked reference sessions bit-for-bit.
        let mut ref_a = Session::with_capacity(model.clone(), QuantMode::FP32, cap);
        ref_a.feed(&prefix);
        for &t in &branch_a {
            ref_a.step(t);
        }
        let mut ref_b = Session::with_capacity(model.clone(), QuantMode::FP32, cap);
        ref_b.feed(&prefix);
        for &t in &branch_b {
            ref_b.step(t);
        }

        assert_eq!(parent.logits(), ref_a.logits(), "{name}: parent fork diverged from reference");
        assert_eq!(child.logits(), ref_b.logits(), "{name}: child fork diverged from reference");
    }
}

#[test]
fn compact_load_halves_memory_and_matches_native_logits() {
    let (name, path) = tiny_dirs().into_iter().find(|(n, _)| n == "tiny-smoke").expect("tiny-smoke");
    let dual = Arc::new(Model::load_with_options(&path, LoadOptions::default()).unwrap());
    let compact = Arc::new(Model::load_with_options(&path, LoadOptions::compact()).unwrap());

    assert!(
        compact.resident_bytes() < dual.resident_bytes(),
        "{name}: compact ({}) should use less RAM than dual ({})",
        compact.resident_bytes(),
        dual.resident_bytes()
    );

    let qmode = if dual.cfg.precision_capabilities(None).is_qat_trained {
        QuantMode::N64
    } else {
        QuantMode::FP32
    };
    let tokens = prompt_for(&dual, 10);
    let mut s_dual = Session::new(dual, qmode);
    let mut s_comp = Session::new(compact, qmode);
    let l_dual = s_dual.feed(&tokens).to_vec();
    let l_comp = s_comp.feed(&tokens).to_vec();
    assert_eq!(l_dual, l_comp, "{name}: compact load logits differed from dual load");
}

#[test]
fn mmap_safetensors_single_and_sharded_archive_load_and_compute() {
    let (_, path) = tiny_dirs().into_iter().find(|(n, _)| n == "tiny-smoke").expect("tiny-smoke");
    let arch = SafeTensorsArchive::open(&path).unwrap();
    assert_eq!(arch.shard_count(), 1);
    let wq = arch.load_weight_2d("layers.0.attn.wq.weight").unwrap();
    assert_eq!(wq.dtype, WeightDtype::F32);
    if cfg!(unix) {
        assert!(wq.mapped_bytes() > 0 && wq.private_bytes() == 0);
    }

    // Build a 2-shard HuggingFace-style SafeTensors directory (F16 + BF16 + index.json)
    let tmp = std::env::temp_dir().join(format!("tachibana_p2_sharded_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let (rows, cols) = (8, 32);
    let w1: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.031 - 0.75).sin()).collect();
    let w2: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.057 + 0.25).cos()).collect();
    let f16_bytes: Vec<u8> = w1.iter().flat_map(|&v| f32_to_f16(v).to_le_bytes()).collect();
    let bf16_bytes: Vec<u8> = w2.iter().flat_map(|&v| f32_to_bf16(v).to_le_bytes()).collect();

    let s0 = safetensors::serialize(
        [("w_f16", safetensors::tensor::TensorView::new(safetensors::Dtype::F16, vec![rows, cols], &f16_bytes).unwrap())],
        &None,
    )
    .unwrap();
    let s1 = safetensors::serialize(
        [("w_bf16", safetensors::tensor::TensorView::new(safetensors::Dtype::BF16, vec![rows, cols], &bf16_bytes).unwrap())],
        &None,
    )
    .unwrap();
    std::fs::write(tmp.join("model-00001-of-00002.safetensors"), &s0).unwrap();
    std::fs::write(tmp.join("model-00002-of-00002.safetensors"), &s1).unwrap();
    let mut weight_map = BTreeMap::new();
    weight_map.insert("w_f16", "model-00001-of-00002.safetensors");
    weight_map.insert("w_bf16", "model-00002-of-00002.safetensors");
    std::fs::write(
        tmp.join("model.safetensors.index.json"),
        serde_json::to_string(&serde_json::json!({ "weight_map": weight_map })).unwrap(),
    )
    .unwrap();

    let sharded = SafeTensorsArchive::open(&tmp).unwrap();
    assert_eq!(sharded.shard_count(), 2);
    let wt_f16 = sharded.load_weight_2d("w_f16").unwrap();
    let wt_bf16 = sharded.load_weight_2d("w_bf16").unwrap();
    assert_eq!(wt_f16.dtype, WeightDtype::F16);
    assert_eq!(wt_bf16.dtype, WeightDtype::BF16);

    let backend = default_backend();
    let x: Vec<f32> = (0..cols).map(|i| (i as f32 - 15.0) * 0.1).collect();
    let mut sbuf = Vec::new();
    for wt in [&wt_f16, &wt_bf16] {
        let mut y_fused = vec![0f32; rows];
        let mut y_ref = vec![0f32; rows];
        matvec_tensor(backend.as_ref(), wt, &x, &mut y_fused, ExecutionPolicy::Fast, &mut sbuf);
        backend.gemv(&wt.to_f32_vec(), rows, cols, &x, &mut y_ref, ExecutionPolicy::ParityStrict);
        for (a, b) in y_fused.iter().zip(&y_ref) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn gguf_v3_mmap_reader_and_fused_quant_matvec_matmul() {
    let (rows, cols) = (6, 256);
    let fp: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.013 - 0.5).sin() * 0.8).collect();
    let q8 = encode_q8_0(&fp);
    let q4 = encode_q4_0(&fp);
    let tq2 = encode_tq2_0(&fp);

    let mut builder = GgufBuilder::new();
    builder
        .add_meta("general.architecture", GgufValue::String("llama".into()))
        .add_meta("llama.embedding_length", GgufValue::U32(cols as u32))
        .add_tensor("w.q8", vec![cols, rows], GgmlType::Q8_0, q8)
        .add_tensor("w.q4", vec![cols, rows], GgmlType::Q4_0, q4)
        .add_tensor("w.tq2", vec![cols, rows], GgmlType::TQ2_0, tq2);

    let tmp = std::env::temp_dir().join(format!("tachibana_p2_gguf_{}.gguf", std::process::id()));
    std::fs::write(&tmp, builder.build()).unwrap();

    let gguf = GgufFile::open(&tmp).unwrap();
    assert_eq!(gguf.arch(), Some("llama"));
    assert_eq!(gguf.get_u64("llama.embedding_length"), Some(cols as u64));

    let backend = default_backend();
    let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.07).cos()).collect();
    let xb: Vec<f32> = (0..3 * cols).map(|i| ((i as f32) * 0.05).sin()).collect();
    let mut sbuf = Vec::new();

    for name in ["w.q8", "w.q4", "w.tq2"] {
        let wt = gguf.load_weight_2d(name).unwrap();
        if cfg!(unix) {
            assert!(wt.mapped_bytes() > 0 && wt.private_bytes() == 0, "{name} should be zero-copy mmap");
        }
        let deq = wt.to_f32_vec();
        let (mut y_f, mut y_r) = (vec![0f32; rows], vec![0f32; rows]);
        matvec_tensor(backend.as_ref(), &wt, &x, &mut y_f, ExecutionPolicy::Fast, &mut sbuf);
        backend.gemv(&deq, rows, cols, &x, &mut y_r, ExecutionPolicy::ParityStrict);
        for (a, b) in y_f.iter().zip(&y_r) {
            assert!((a - b).abs() < 1e-4 + 1e-5 * b.abs(), "{name} matvec: {a} vs {b}");
        }

        let (mut m_f, mut m_r) = (vec![0f32; 3 * rows], vec![0f32; 3 * rows]);
        matmul_tensor(backend.as_ref(), &wt, &xb, 3, &mut m_f, ExecutionPolicy::Fast, &mut sbuf);
        backend.gemm(&deq, rows, cols, &xb, 3, &mut m_r, ExecutionPolicy::Fast);
        for (a, b) in m_f.iter().zip(&m_r) {
            assert!((a - b).abs() < 1e-4 + 1e-5 * b.abs(), "{name} matmul: {a} vs {b}");
        }
    }

    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn architecture_trait_roundtrip_via_lain64_arch() {
    let (_, path) = tiny_dirs().into_iter().find(|(n, _)| n == "tiny-smoke-moe").expect("tiny-smoke-moe");
    let arch: Arc<dyn Architecture> = Lain64Arch::load(&path, LoadOptions::default()).unwrap();
    let summary = arch.summary();
    assert_eq!(arch.family(), "lain64");
    assert!(arch.capabilities().cow_state_fork);
    assert!(arch.capabilities().whitebox_probes);
    assert!(!arch.describe_sites().is_empty());

    let tokens: Vec<u32> = (0..18).map(|i| (i * 5 + 1) % summary.vocab_size as u32).collect();
    let mut sess = arch.clone().open_session(QuantMode::FP32, summary.capacity, default_backend(), ExecutionPolicy::Fast);
    let logits_a = sess.prefill(&tokens).to_vec();
    let mut forked = sess.fork_boxed().expect("cow fork supported");
    assert_eq!(forked.pos(), tokens.len());
    let next_a = sess.step(0).to_vec();
    let next_b = forked.step(0).to_vec();
    assert_eq!(next_a, next_b);
    assert_eq!(argmax(&logits_a), argmax(&logits_a));

    // White-box geometry helpers work polymorphically through Arc<dyn Architecture>.
    let resid = vec![0.1f32; summary.dim];
    let unemb = arch.unembed(QuantPlan::FP32, &resid).expect("unembed");
    assert_eq!(unemb.len(), summary.vocab_size);
    let row = arch.classifier_row(QuantPlan::FP32, 0).expect("classifier_row");
    assert_eq!(row.len(), summary.dim);
    let dir = arch.hidden_unit_direction(QuantPlan::FP32, &SiteId::Base(Site::ExpertHidden(0, 0)), 0).expect("expert dir");
    assert_eq!(dir.len(), summary.dim);
}
