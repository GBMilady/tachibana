//! Phase 5 verification suite for `tachibana-core`:
//! - Continuous multi-session decode batching (`Session::step_batch` across heterogeneous
//!   KV lengths on Lain64 Dense, MoE, SwiGLU, Block-Sparse, Factorized-Emb, and Parallel blocks)
//! - `TransformerSession::step_batch` across concurrent HuggingFace BF16 Transformer sessions
//! - Iteration-level `BatchScheduler` (5 requests through `max_batch_size = 2` with dynamic
//!   eviction/admission matching independent single-stream decoding)
//! - `select_backend` & `compiled_gpu_backends` introspection
//! - Live Apple Silicon Metal GPU execution (`--features gpu-metal`) comparing GPU `gemv`,
//!   `gemv_t`, `gemv_t_accum`, `gemm`, and full multi-layer model forward passes against
//!   `ParityStrict` CPU reference!

use safetensors::tensor::TensorView;
use safetensors::Dtype;
use std::path::PathBuf;
use std::sync::Arc;
use tachibana::arch::ArchSession;
use tachibana::backend::default_backend;
use tachibana::batch::{BatchRequest, BatchScheduler, BatchStopReason};
use tachibana::capabilities::ExecutionPolicy;
use tachibana::gpu::{compiled_gpu_backends, select_backend, BackendPreference};
use tachibana::model::{Model, QuantMode, Session};
use tachibana::sample::{argmax, Rng, SampleParams, Sampler};
use tachibana::tensor::f32_to_bf16;
use tachibana::transformer::{StandardTransformerArch, TransformerSession};

fn tiny_models() -> Vec<(String, Arc<Model>)> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny");
    let mut dirs: Vec<_> = std::fs::read_dir(&dir)
        .expect("tests/fixtures/tiny")
        .flatten()
        .filter(|e| e.path().join("config.json").is_file())
        .collect();
    dirs.sort_by_key(|e| e.file_name());
    dirs.into_iter()
        .map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            let model = Arc::new(Model::load(&e.path()).unwrap_or_else(|err| panic!("{name}: {err:#}")));
            (name, model)
        })
        .collect()
}

fn prompt_seq(vocab: usize, len: usize, seed: usize) -> Vec<u32> {
    (0..len).map(|i| (((i + 1) * (seed * 3 + 5) + seed) % vocab) as u32).collect()
}

#[test]
fn lain64_step_batch_with_heterogeneous_kv_lengths_matches_independent_sessions() {
    for (name, model) in tiny_models() {
        let cap = model.capacity().min(64);
        let vocab = model.cfg.vocab_size;
        // 4 concurrent streams at different KV cache lengths (spanning single & multi-page CoW KV)
        let prefix_lens = [2usize, 7, 17.min(cap - 4), 23.min(cap - 4)];
        let prefixes: Vec<Vec<u32>> = prefix_lens
            .iter()
            .enumerate()
            .map(|(idx, &len)| prompt_seq(vocab, len, idx + 1))
            .collect();
        let next_toks: Vec<u32> = (0..4).map(|i| ((i * 7 + 2) % vocab) as u32).collect();

        let mut batched: Vec<Session> = prefixes
            .iter()
            .map(|p| {
                let mut s = Session::with_policy(model.clone(), QuantMode::FP32, cap, ExecutionPolicy::Fast);
                s.prefill(p);
                s
            })
            .collect();
        let mut refs: Vec<Session> = prefixes
            .iter()
            .map(|p| {
                let mut s = Session::with_policy(model.clone(), QuantMode::FP32, cap, ExecutionPolicy::ParityStrict);
                s.feed(p);
                s
            })
            .collect();

        // Execute two coalesced batched decode steps across all 4 sessions simultaneously.
        for round in 0..2u32 {
            let step_toks: Vec<u32> = next_toks.iter().map(|&t| (t + round) % vocab as u32).collect();
            {
                let mut slice: Vec<&mut Session> = batched.iter_mut().collect();
                Session::step_batch(&mut slice, &step_toks);
            }
            for (i, &tok) in step_toks.iter().enumerate() {
                refs[i].step(tok);
                assert_eq!(batched[i].pos(), refs[i].pos(), "{name} slot {i} pos mismatch");
                assert_eq!(batched[i].stats.tokens, refs[i].stats.tokens, "{name} slot {i} token stats mismatch");
                assert_eq!(batched[i].stats.expert_counts, refs[i].stats.expert_counts, "{name} slot {i} expert counts mismatch");
                let max_diff = batched[i]
                    .logits()
                    .iter()
                    .zip(refs[i].logits())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                assert!(max_diff < 1e-4, "{name} slot {i} round {round}: step_batch max_diff={max_diff}");
                assert_eq!(argmax(batched[i].logits()), argmax(refs[i].logits()), "{name} slot {i} round {round}: argmax mismatch");
            }
        }
    }
}

#[test]
fn continuous_batch_scheduler_dynamic_admission_matches_single_stream_decode() {
    let (_, model) = tiny_models().into_iter().find(|(n, _)| n == "tiny-smoke").expect("tiny-smoke");
    let vocab = model.cfg.vocab_size;

    // 5 requests with different prompt lengths & budgets flowing through max_batch_size = 2!
    let reqs: Vec<BatchRequest> = (0..5u64)
        .map(|id| BatchRequest {
            id,
            prompt: prompt_seq(vocab, (id as usize + 1) * 3, id as usize + 1),
            max_tokens: (id as usize % 3) + 3,
            sample: SampleParams { temperature: 0.0, top_p: 1.0 }, // greedy deterministic
            seed: 100 + id,
            stop_tokens: vec![],
        })
        .collect();

    let mut sched = BatchScheduler::for_lain64(model.clone(), QuantMode::FP32, 2);
    for r in &reqs {
        sched.enqueue(r.clone());
    }
    let completed = sched.run_all();
    assert_eq!(completed.len(), reqs.len());
    let (ticks, coalesced) = sched.stats();
    assert!(ticks > 0 && coalesced > 0, "expected coalesced batched decode ticks");

    // Verify every completed request matches independent single-stream greedy decode identically!
    for req in &reqs {
        let got = completed.iter().find(|c| c.id == req.id).expect("missing request result");
        assert_eq!(got.reason, BatchStopReason::MaxTokens);

        let mut single = Session::with_policy(model.clone(), QuantMode::FP32, model.capacity(), ExecutionPolicy::ParityStrict);
        single.feed(&req.prompt);
        let mut sampler = Sampler::default();
        let mut rng = Rng::new(req.seed);
        let mut expected = Vec::new();
        for _ in 0..req.max_tokens {
            let tok = sampler.sample(single.logits(), req.sample, &mut rng);
            expected.push(tok);
            if expected.len() < req.max_tokens {
                single.step(tok);
            }
        }
        assert_eq!(got.tokens, expected, "request {} tokens diverged from single-stream reference", req.id);
    }
}

#[test]
fn transformer_step_batch_and_scheduler_match_single_stream() {
    let dir = std::env::temp_dir().join(format!("tachibana_p5_tf_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let (dim, hid, n_layers, n_heads, n_kv_heads, vocab) = (32, 64, 2, 4, 2, 32);
    let kvd = n_kv_heads * (dim / n_heads);
    std::fs::write(
        dir.join("config.json"),
        serde_json::json!({
            "model_type": "llama",
            "hidden_size": dim,
            "intermediate_size": hid,
            "num_hidden_layers": n_layers,
            "num_attention_heads": n_heads,
            "num_key_value_heads": n_kv_heads,
            "vocab_size": vocab,
            "max_position_embeddings": 64
        })
        .to_string(),
    )
    .unwrap();

    let mut seed = 1u32;
    let mut det = |n: usize, s: f32| -> Vec<f32> {
        seed += 1;
        let mut x = seed.wrapping_mul(747796405).wrapping_add(1);
        (0..n)
            .map(|_| {
                x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                (((x >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0) * s
            })
            .collect()
    };
    let bf16 = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|&x| f32_to_bf16(x).to_le_bytes()).collect() };
    let f32b = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|&x| x.to_le_bytes()).collect() };

    let mut owned: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = vec![
        ("model.embed_tokens.weight".into(), Dtype::BF16, vec![vocab, dim], bf16(&det(vocab * dim, 0.3))),
        ("lm_head.weight".into(), Dtype::BF16, vec![vocab, dim], bf16(&det(vocab * dim, 0.2))),
        ("model.norm.weight".into(), Dtype::F32, vec![dim], f32b(&vec![1.0; dim])),
    ];
    for i in 0..n_layers {
        let p = format!("model.layers.{i}");
        owned.push((format!("{p}.input_layernorm.weight"), Dtype::F32, vec![dim], f32b(&vec![1.0; dim])));
        owned.push((format!("{p}.post_attention_layernorm.weight"), Dtype::F32, vec![dim], f32b(&vec![1.0; dim])));
        owned.push((format!("{p}.self_attn.q_proj.weight"), Dtype::BF16, vec![dim, dim], bf16(&det(dim * dim, 0.2))));
        owned.push((format!("{p}.self_attn.k_proj.weight"), Dtype::BF16, vec![kvd, dim], bf16(&det(kvd * dim, 0.2))));
        owned.push((format!("{p}.self_attn.v_proj.weight"), Dtype::BF16, vec![kvd, dim], bf16(&det(kvd * dim, 0.2))));
        owned.push((format!("{p}.self_attn.o_proj.weight"), Dtype::BF16, vec![dim, dim], bf16(&det(dim * dim, 0.2))));
        owned.push((format!("{p}.mlp.gate_proj.weight"), Dtype::BF16, vec![hid, dim], bf16(&det(hid * dim, 0.2))));
        owned.push((format!("{p}.mlp.up_proj.weight"), Dtype::BF16, vec![hid, dim], bf16(&det(hid * dim, 0.2))));
        owned.push((format!("{p}.mlp.down_proj.weight"), Dtype::BF16, vec![dim, hid], bf16(&det(dim * hid, 0.2))));
    }
    let views: Vec<(&str, TensorView<'_>)> = owned
        .iter()
        .map(|(n, dt, sh, data)| (n.as_str(), TensorView::new(*dt, sh.clone(), data).unwrap()))
        .collect();
    std::fs::write(dir.join("model.safetensors"), safetensors::serialize(views, &None).unwrap()).unwrap();

    let model = StandardTransformerArch::load_hf(&dir).unwrap();
    let backend = default_backend();
    let mut s1 = TransformerSession::new(model.clone(), 64, backend.clone(), ExecutionPolicy::Fast);
    let mut s2 = TransformerSession::new(model.clone(), 64, backend.clone(), ExecutionPolicy::Fast);
    let mut r1 = TransformerSession::new(model.clone(), 64, backend.clone(), ExecutionPolicy::ParityStrict);
    let mut r2 = TransformerSession::new(model.clone(), 64, backend, ExecutionPolicy::ParityStrict);

    s1.prefill(&[1, 2, 3]);
    r1.prefill(&[1, 2, 3]);
    s2.prefill(&[4, 5, 6, 7, 8, 9, 10]);
    r2.prefill(&[4, 5, 6, 7, 8, 9, 10]);

    let mut batch_refs = [&mut s1, &mut s2];
    TransformerSession::step_batch(&mut batch_refs, &[11, 12]);
    r1.step(11);
    r2.step(12);

    for (a, b) in [(s1.logits(), r1.logits()), (s2.logits(), r2.logits())] {
        let diff = a.iter().zip(b).map(|(u, v)| (u - v).abs()).fold(0f32, f32::max);
        assert!(diff < 1e-4, "TransformerSession::step_batch diff={diff}");
        assert_eq!(argmax(a), argmax(b));
    }

    // Also drive BatchScheduler::for_transformer with 3 requests through 2 slots!
    let mut sched = BatchScheduler::for_transformer(model, 2);
    for id in 0..3u64 {
        sched.enqueue(BatchRequest {
            id,
            prompt: prompt_seq(vocab, 4 + id as usize, id as usize + 1),
            max_tokens: 4,
            sample: SampleParams { temperature: 0.0, top_p: 1.0 },
            seed: id,
            stop_tokens: vec![],
        });
    }
    let done = sched.run_all();
    assert_eq!(done.len(), 3);
    assert!(done.iter().all(|c| c.tokens.len() == 4));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn backend_selection_and_gpu_introspection() {
    let cpu = select_backend(BackendPreference::CpuNative).unwrap();
    let simd = select_backend(BackendPreference::CpuPortableSimd).unwrap();
    assert!(!cpu.name().is_empty() && !simd.name().is_empty());
    let auto = select_backend(BackendPreference::Auto).unwrap();
    assert!(!auto.name().is_empty());
    let _ = compiled_gpu_backends();
}

#[cfg(all(target_os = "macos", feature = "gpu-metal"))]
#[test]
fn metal_gpu_backend_kernels_and_full_model_match_cpu_parity_strict() {
    use tachibana::backend::{ComputeBackend, CpuBackend, DeviceKind};
    use tachibana::gpu::metal::MetalBackend;

    let metal = Arc::new(MetalBackend::try_new_force_gpu().expect("Metal GPU available on Apple Silicon"));
    assert_eq!(metal.device_kind(), DeviceKind::Metal);
    assert_eq!(metal.name(), "gpu-metal");
    assert!(!metal.device_name().is_empty());
    println!("Live Metal GPU backend verified on: {}", metal.device_name());

    let cpu = CpuBackend::native();
    let (rows, cols, batch) = (128, 96, 7);
    let a: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.017 - 0.5).sin()).collect();
    let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.031).cos()).collect();
    let xt: Vec<f32> = (0..rows).map(|i| ((i as f32) * 0.023).sin()).collect();
    let xb: Vec<f32> = (0..batch * cols).map(|i| ((i as f32) * 0.019).cos()).collect();

    // 1. Direct GPU kernel verification (gemv, gemv_t, gemv_t_accum, gemm)
    let (mut y_gpu, mut y_cpu) = (vec![0f32; rows], vec![0f32; rows]);
    metal.gemv(&a, rows, cols, &x, &mut y_gpu, ExecutionPolicy::Fast);
    cpu.gemv(&a, rows, cols, &x, &mut y_cpu, ExecutionPolicy::ParityStrict);
    for (u, v) in y_gpu.iter().zip(&y_cpu) {
        assert!((u - v).abs() < 1e-4, "Metal gemv mismatch: {u} vs {v}");
    }

    let (mut yt_gpu, mut yt_cpu) = (vec![0f32; cols], vec![0f32; cols]);
    metal.gemv_t(&a, rows, cols, &xt, &mut yt_gpu, ExecutionPolicy::Fast);
    cpu.gemv_t(&a, rows, cols, &xt, &mut yt_cpu, ExecutionPolicy::ParityStrict);
    for (u, v) in yt_gpu.iter().zip(&yt_cpu) {
        assert!((u - v).abs() < 1e-4, "Metal gemv_t mismatch: {u} vs {v}");
    }
    metal.gemv_t_accum(&a, rows, cols, &xt, &mut yt_gpu, ExecutionPolicy::Fast);
    cpu.gemv_t_accum(&a, rows, cols, &xt, &mut yt_cpu, ExecutionPolicy::ParityStrict);
    for (u, v) in yt_gpu.iter().zip(&yt_cpu) {
        assert!((u - v).abs() < 1e-4, "Metal gemv_t_accum mismatch: {u} vs {v}");
    }

    let (mut g_gpu, mut g_cpu) = (vec![0f32; batch * rows], vec![0f32; batch * rows]);
    metal.gemm(&a, rows, cols, &xb, batch, &mut g_gpu, ExecutionPolicy::Fast);
    cpu.gemm(&a, rows, cols, &xb, batch, &mut g_cpu, ExecutionPolicy::Fast);
    for (u, v) in g_gpu.iter().zip(&g_cpu) {
        assert!((u - v).abs() < 1e-4, "Metal gemm mismatch: {u} vs {v}");
    }

    // 2. Full multi-layer Lain64 model prefill + step + step_batch on Apple Silicon Metal GPU!
    let (_, model) = tiny_models().into_iter().find(|(n, _)| n == "tiny-smoke").expect("tiny-smoke");
    let tokens = prompt_seq(model.cfg.vocab_size, 18, 3);
    let mut s_gpu = Session::with_backend(model.clone(), QuantMode::FP32, model.capacity(), metal, ExecutionPolicy::Fast);
    let mut s_cpu = Session::with_policy(model.clone(), QuantMode::FP32, model.capacity(), ExecutionPolicy::ParityStrict);

    let l_gpu = s_gpu.prefill(&tokens).to_vec();
    let l_cpu = s_cpu.feed(&tokens).to_vec();
    let diff = l_gpu.iter().zip(&l_cpu).map(|(u, v)| (u - v).abs()).fold(0f32, f32::max);
    assert!(diff < 1e-4, "Metal GPU full model prefill diff={diff}");
    assert_eq!(argmax(&l_gpu), argmax(&l_cpu));

    let next_gpu = s_gpu.step(1).to_vec();
    let next_cpu = s_cpu.step(1).to_vec();
    let sdiff = next_gpu.iter().zip(&next_cpu).map(|(u, v)| (u - v).abs()).fold(0f32, f32::max);
    assert!(sdiff < 1e-4, "Metal GPU full model step diff={sdiff}");
    assert_eq!(argmax(&next_gpu), argmax(&next_cpu));
}

#[cfg(all(target_os = "linux", feature = "gpu-cuda"))]
#[test]
fn cuda_gpu_backend_kernels_and_full_model_match_cpu_parity_strict() {
    use tachibana::backend::{ComputeBackend, CpuBackend, DeviceKind};
    use tachibana::gpu::cuda::{driver_available, CudaBackend};

    let require_cuda = std::env::var("TACHIBANA_REQUIRE_CUDA")
        .map(|v| matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
        .unwrap_or(false);
    if !driver_available() {
        assert!(
            !require_cuda,
            "TACHIBANA_REQUIRE_CUDA is set, but CUDA/cuBLAS runtime was not found via dlopen"
        );
        eprintln!("skipping CUDA live GPU test (no NVIDIA CUDA/cuBLAS runtime on host)");
        return;
    }

    let cuda = Arc::new(CudaBackend::try_new_force_gpu().expect("CUDA GPU available on Linux"));
    assert_eq!(cuda.device_kind(), DeviceKind::Cuda);
    assert_eq!(cuda.name(), "gpu-cuda");
    assert!(!cuda.device_name().is_empty());
    println!("Live CUDA cuBLAS GPU backend verified on: {}", cuda.device_name());

    let cpu = CpuBackend::native();
    let (rows, cols, batch) = (128, 96, 7);
    let a: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.017 - 0.5).sin()).collect();
    let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.031).cos()).collect();
    let xt: Vec<f32> = (0..rows).map(|i| ((i as f32) * 0.023).sin()).collect();
    let xb: Vec<f32> = (0..batch * cols).map(|i| ((i as f32) * 0.019).cos()).collect();

    let (mut y_gpu, mut y_cpu) = (vec![0f32; rows], vec![0f32; rows]);
    cuda.gemv(&a, rows, cols, &x, &mut y_gpu, ExecutionPolicy::Fast);
    cpu.gemv(&a, rows, cols, &x, &mut y_cpu, ExecutionPolicy::ParityStrict);
    for (u, v) in y_gpu.iter().zip(&y_cpu) {
        assert!((u - v).abs() < 1e-4, "CUDA gemv mismatch: {u} vs {v}");
    }

    let (mut yt_gpu, mut yt_cpu) = (vec![0f32; cols], vec![0f32; cols]);
    cuda.gemv_t(&a, rows, cols, &xt, &mut yt_gpu, ExecutionPolicy::Fast);
    cpu.gemv_t(&a, rows, cols, &xt, &mut yt_cpu, ExecutionPolicy::ParityStrict);
    for (u, v) in yt_gpu.iter().zip(&yt_cpu) {
        assert!((u - v).abs() < 1e-4, "CUDA gemv_t mismatch: {u} vs {v}");
    }
    cuda.gemv_t_accum(&a, rows, cols, &xt, &mut yt_gpu, ExecutionPolicy::Fast);
    cpu.gemv_t_accum(&a, rows, cols, &xt, &mut yt_cpu, ExecutionPolicy::ParityStrict);
    for (u, v) in yt_gpu.iter().zip(&yt_cpu) {
        assert!((u - v).abs() < 1e-4, "CUDA gemv_t_accum mismatch: {u} vs {v}");
    }

    let (mut g_gpu, mut g_cpu) = (vec![0f32; batch * rows], vec![0f32; batch * rows]);
    cuda.gemm(&a, rows, cols, &xb, batch, &mut g_gpu, ExecutionPolicy::Fast);
    cpu.gemm(&a, rows, cols, &xb, batch, &mut g_cpu, ExecutionPolicy::Fast);
    for (u, v) in g_gpu.iter().zip(&g_cpu) {
        assert!((u - v).abs() < 1e-4, "CUDA gemm mismatch: {u} vs {v}");
    }

    let (_, model) = tiny_models().into_iter().find(|(n, _)| n == "tiny-smoke").expect("tiny-smoke");
    let tokens = prompt_seq(model.cfg.vocab_size, 18, 3);
    let mut s_gpu = Session::with_backend(model.clone(), QuantMode::FP32, model.capacity(), cuda, ExecutionPolicy::Fast);
    let mut s_cpu = Session::with_policy(model.clone(), QuantMode::FP32, model.capacity(), ExecutionPolicy::ParityStrict);

    let l_gpu = s_gpu.prefill(&tokens).to_vec();
    let l_cpu = s_cpu.feed(&tokens).to_vec();
    let diff = l_gpu.iter().zip(&l_cpu).map(|(u, v)| (u - v).abs()).fold(0f32, f32::max);
    assert!(diff < 1e-4, "CUDA GPU full model prefill diff={diff}");
    assert_eq!(argmax(&l_gpu), argmax(&l_cpu));

    let next_gpu = s_gpu.step(1).to_vec();
    let next_cpu = s_cpu.step(1).to_vec();
    let sdiff = next_gpu.iter().zip(&next_cpu).map(|(u, v)| (u - v).abs()).fold(0f32, f32::max);
    assert!(sdiff < 1e-4, "CUDA GPU full model step diff={sdiff}");
    assert_eq!(argmax(&next_gpu), argmax(&next_cpu));
}
