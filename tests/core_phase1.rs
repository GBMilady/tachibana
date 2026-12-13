//! Phase 1 verification suite for `tachibana-core`:
//! - Standalone `ComputeBackend` cross-check (`CpuBackend::portable_simd()` vs native Accelerate)
//! - Chunked GEMM `Session::prefill` under `ExecutionPolicy::Fast` vs stepped `ParityStrict`
//!   across all 12 tiny architectural fixture models (Dense, SwiGLU, MoE, Block-Sparse ReLU2,
//!   Scale-Free Ternary, Factorized Embeddings, Parallel Attn+FFN, U-Net skips, x0/value residuals)
//! - Reusable `Workspace` stability and `Model::capabilities()` / `describe_sites()` invariants

use std::path::PathBuf;
use std::sync::Arc;
use tachibana::backend::CpuBackend;
use tachibana::capabilities::{ExecutionPolicy, SiteId};
use tachibana::model::{Model, QuantMode, Session, Site};
use tachibana::sample::argmax;

fn tiny_models() -> Vec<(String, Arc<Model>)> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny");
    let mut dirs: Vec<_> = std::fs::read_dir(&dir)
        .expect("tests/fixtures/tiny")
        .flatten()
        .filter(|e| e.path().join("config.json").is_file())
        .collect();
    dirs.sort_by_key(|e| e.file_name());
    assert!(!dirs.is_empty(), "no tiny fixtures found");
    dirs.into_iter()
        .map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            let model = Arc::new(Model::load(&e.path()).unwrap_or_else(|err| panic!("{name}: {err:#}")));
            (name, model)
        })
        .collect()
}

fn prompt_for(m: &Model, len: usize) -> Vec<u32> {
    let v = m.cfg.vocab_size as u32;
    (0..len).map(|i| (i as u32 * 7 + 3) % v).collect()
}

#[test]
fn fast_chunked_gemm_prefill_matches_strict_stepped_across_all_architectures() {
    for (name, model) in tiny_models() {
        let cap = model.capacity().min(80);
        // Exercise both multi-token chunks and a trailing single-token decode after prefill.
        let prefill_len = cap.saturating_sub(3).min(70);
        let tokens = prompt_for(&model, prefill_len + 2);
        let (prompt, tail) = tokens.split_at(prefill_len);

        let mut strict = Session::with_policy(model.clone(), QuantMode::FP32, cap, ExecutionPolicy::ParityStrict);
        let mut fast = Session::with_policy(model.clone(), QuantMode::FP32, cap, ExecutionPolicy::Fast);

        strict.feed(prompt);
        fast.prefill(prompt);

        assert_eq!(fast.pos(), strict.pos(), "{name}: pos mismatch after prefill");
        assert_eq!(fast.stats.tokens, strict.stats.tokens, "{name}: token stats mismatch");
        assert_eq!(fast.stats.relu_active, strict.stats.relu_active, "{name}: relu_active mismatch");
        assert_eq!(fast.stats.block_active, strict.stats.block_active, "{name}: block_active mismatch");
        assert_eq!(fast.stats.expert_counts, strict.stats.expert_counts, "{name}: expert_counts mismatch");

        let max_diff = strict
            .logits()
            .iter()
            .zip(fast.logits())
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(max_diff < 1e-4, "{name}: prefill logits max_diff={max_diff}");
        assert_eq!(argmax(strict.logits()), argmax(fast.logits()), "{name}: prefill argmax mismatch");

        // Verify KV cache continuity by stepping two additional tokens after prefill.
        for &tok in tail {
            let s_logits = strict.step(tok).to_vec();
            let f_logits = fast.step(tok).to_vec();
            let step_diff = s_logits.iter().zip(&f_logits).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(step_diff < 1e-4, "{name}: post-prefill step diff={step_diff}");
            assert_eq!(argmax(&s_logits), argmax(&f_logits), "{name}: post-prefill argmax mismatch");
        }
    }
}

#[test]
fn portable_simd_backend_matches_native_across_all_architectures() {
    let native = Arc::new(CpuBackend::native());
    let portable = Arc::new(CpuBackend::portable_simd());

    for (name, model) in tiny_models() {
        let cap = model.capacity().min(32);
        let tokens = prompt_for(&model, 12.min(cap));

        for policy in [ExecutionPolicy::ParityStrict, ExecutionPolicy::Fast] {
            let mut s_nat = Session::with_backend(model.clone(), QuantMode::FP32, cap, native.clone(), policy);
            let mut s_sim = Session::with_backend(model.clone(), QuantMode::FP32, cap, portable.clone(), policy);

            let l_nat = s_nat.prefill(&tokens).to_vec();
            let l_sim = s_sim.prefill(&tokens).to_vec();

            let max_diff = l_nat.iter().zip(&l_sim).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(max_diff < 1e-4, "{name} ({policy:?}): portable SIMD vs native max_diff={max_diff}");
            assert_eq!(argmax(&l_nat), argmax(&l_sim), "{name} ({policy:?}): argmax mismatch");
        }
    }
}

#[test]
fn capabilities_sites_and_workspace_reuse_invariants() {
    for (name, model) in tiny_models() {
        let caps = model.capabilities();
        assert!(caps.text_generation && caps.logits && caps.whitebox_probes && caps.activation_edits);
        assert!(caps.weight_introspection && caps.quant_grid && caps.adapter_hotswap && caps.batched_prefill);

        let sites = model.describe_sites();
        assert!(sites.iter().any(|s| s.id == SiteId::Base(Site::Embed)), "{name}: missing Embed site");
        assert!(sites.iter().any(|s| s.id == SiteId::Base(Site::Logits)), "{name}: missing Logits site");
        assert!(sites.iter().any(|s| s.id == SiteId::Base(Site::ResidPost(model.cfg.n_layers - 1))), "{name}: missing last ResidPost");

        let cap = model.capacity().min(24);
        let tokens = prompt_for(&model, 10.min(cap));
        let mut s = Session::with_capacity(model.clone(), QuantMode::FP32, cap);
        assert_eq!(s.policy(), ExecutionPolicy::ParityStrict);
        assert!(s.workspace_bytes() > 0, "{name}: workspace must be pre-allocated");

        s.step(tokens[0]);
        let after_first = s.workspace_bytes();
        for &tok in &tokens[1..] {
            s.step(tok);
        }
        // Single-token decode workspace capacity stays bounded after initial warm-up.
        assert_eq!(s.workspace_bytes(), after_first, "{name}: workspace grew unexpectedly during single-token stepping");
    }
}
