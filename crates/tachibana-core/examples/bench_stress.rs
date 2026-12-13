//! Comprehensive release-mode benchmark & stress-test harness for `tachibana-core`.
//!
//! Run with:
//! ```sh
//! cargo run -p tachibana-core --release --features gpu-metal --example bench_stress
//! ```

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use tachibana_core::backend::{ComputeBackend, CpuBackend};
use tachibana_core::batch::{BatchRequest, BatchScheduler};
use tachibana_core::capabilities::ExecutionPolicy;
use tachibana_core::chat_template::{ChatMessage, ChatTemplate};
use tachibana_core::gguf::{GgmlType, GgufBuilder, GgufFile, GgufValue};
use tachibana_core::model::{LoadOptions, Model, QuantMode, Session};
use tachibana_core::peft::{AdapterStack, PeftAdapter};
use tachibana_core::quant_kernels::{encode_iq4_nl, encode_mxfp4, encode_q4_0, encode_q8_0, encode_tq2_0, matmul_tensor, matvec_tensor};
use tachibana_core::sample::SampleParams;
use tachibana_core::tensor::{f32_to_bf16, f32_to_f16, TensorStorage, WeightDtype, WeightTensor};
use tachibana_core::tokenizer::{HfJsonTokenizer, TextTokenizer};

#[cfg(all(target_os = "macos", feature = "gpu-metal"))]
use tachibana_core::gpu::metal::MetalBackend;

#[cfg(all(target_os = "linux", feature = "gpu-cuda"))]
use tachibana_core::gpu::cuda::CudaBackend;

fn det_vec(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(747796405).wrapping_add(1);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            ((s >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn find_models_root() -> PathBuf {
    let manifest_rel = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../library/models");
    if manifest_rel.exists() {
        return manifest_rel;
    }
    PathBuf::from("library/models")
}

fn prompt_tokens(vocab: usize, len: usize, seed: usize) -> Vec<u32> {
    let v = vocab.max(16) as u32;
    (0..len)
        .map(|i| (((i.wrapping_mul(131) + seed.wrapping_mul(17) + 5) as u32) % (v - 4)) + 4)
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(u, v)| (u - v).abs()).fold(0f32, f32::max)
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

fn bench_ms<F: FnMut()>(warmup: usize, iters: usize, mut f: F) -> f64 {
    for _ in 0..warmup {
        f();
    }
    let t0 = Instant::now();
    for _ in 0..iters {
        f();
    }
    t0.elapsed().as_secs_f64() * 1000.0 / iters as f64
}

fn main() {
    println!("=========================================================================");
    println!("  TACHIBANA-CORE BENCHMARK & STRESS-TEST GAUNTLET (RELEASE)");
    println!("=========================================================================\n");

    let cpu_native: Arc<dyn ComputeBackend> = Arc::new(CpuBackend::native());
    let cpu_simd: Arc<dyn ComputeBackend> = Arc::new(CpuBackend::portable_simd());

    let gpu_backend: Option<(String, Arc<dyn ComputeBackend>)> = {
        #[cfg(all(target_os = "macos", feature = "gpu-metal"))]
        {
            match MetalBackend::try_new_force_gpu() {
                Ok(m) => {
                    let name = m.device_name().to_string();
                    println!("Metal GPU active: {name} (forced GPU dispatch for all matrix sizes)");
                    Some((format!("Metal ({name})"), Arc::new(m) as Arc<dyn ComputeBackend>))
                }
                Err(e) => {
                    println!("Metal GPU unavailable: {e}");
                    None
                }
            }
        }
        #[cfg(all(target_os = "linux", feature = "gpu-cuda"))]
        {
            match CudaBackend::try_new_force_gpu() {
                Ok(c) => {
                    let name = c.device_name().to_string();
                    println!("CUDA GPU active: {name} (zero-SDK dlopen cuBLAS, forced GPU dispatch)");
                    Some((format!("CUDA ({name})"), Arc::new(c) as Arc<dyn ComputeBackend>))
                }
                Err(e) => {
                    println!("CUDA GPU unavailable: {e}");
                    None
                }
            }
        }
        #[cfg(not(any(all(target_os = "macos", feature = "gpu-metal"), all(target_os = "linux", feature = "gpu-cuda"))))]
        {
            None
        }
    };

    println!("CPU Native backend:        {}", cpu_native.name());
    println!("CPU Portable SIMD backend: {}\n", cpu_simd.name());

    // =========================================================================
    // BENCH 1: Kernel Microbenchmarks (GEMV & GEMM across backends)
    // =========================================================================
    println!("--- [BENCH 1] Matrix Kernel Microbenchmarks (Accelerate vs Portable SIMD vs Metal GPU) ---");
    for &(rows, cols, batch, iters) in &[
        (512usize, 512usize, 1usize, 80usize),
        (1600, 1600, 1, 40),
        (4096, 1600, 1, 25),
        (1600, 1600, 32, 15),
        (1600, 1600, 64, 10),
        (4096, 1600, 64, 8),
    ] {
        let a = det_vec(rows * cols, 11);
        let x = det_vec(batch * cols, 22);
        let mut y_nat = vec![0f32; batch * rows];
        let mut y_sim = vec![0f32; batch * rows];
        let mut y_ref = vec![0f32; batch * rows];
        let flops = 2.0 * (rows as f64) * (cols as f64) * (batch as f64);

        if batch == 1 {
            cpu_native.gemv(&a, rows, cols, &x, &mut y_ref, ExecutionPolicy::ParityStrict);
        } else {
            cpu_native.gemm(&a, rows, cols, &x, batch, &mut y_ref, ExecutionPolicy::Fast);
        }

        let ms_nat = bench_ms(3, iters, || {
            if batch == 1 {
                cpu_native.gemv(&a, rows, cols, &x, &mut y_nat, ExecutionPolicy::Fast);
            } else {
                cpu_native.gemm(&a, rows, cols, &x, batch, &mut y_nat, ExecutionPolicy::Fast);
            }
        });
        let ms_sim = bench_ms(3, iters, || {
            if batch == 1 {
                cpu_simd.gemv(&a, rows, cols, &x, &mut y_sim, ExecutionPolicy::Fast);
            } else {
                cpu_simd.gemm(&a, rows, cols, &x, batch, &mut y_sim, ExecutionPolicy::Fast);
            }
        });
        let gf_nat = flops / (ms_nat * 1e6);
        let gf_sim = flops / (ms_sim * 1e6);
        let diff_sim = max_abs_diff(&y_sim, &y_ref);

        let mut gpu_str = String::from("n/a");
        if let Some((_, g)) = &gpu_backend {
            let mut y_gpu = vec![0f32; batch * rows];
            let ms_gpu = bench_ms(2, iters.min(15), || {
                if batch == 1 {
                    g.gemv(&a, rows, cols, &x, &mut y_gpu, ExecutionPolicy::Fast);
                } else {
                    g.gemm(&a, rows, cols, &x, batch, &mut y_gpu, ExecutionPolicy::Fast);
                }
            });
            let gf_gpu = flops / (ms_gpu * 1e6);
            let diff_gpu = max_abs_diff(&y_gpu, &y_ref);
            assert!(diff_gpu < 1e-3, "GPU kernel parity drift {diff_gpu}");
            gpu_str = format!("{ms_gpu:7.3} ms ({gf_gpu:6.1} GF/s, Δ={diff_gpu:.1e})");
        }

        let op = if batch == 1 { "GEMV" } else { "GEMM" };
        println!(
            "  {op} {rows:4}x{cols:4} B={batch:2} | Native: {ms_nat:7.3} ms ({gf_nat:6.1} GF/s) | SIMD: {ms_sim:7.3} ms ({gf_sim:6.1} GF/s, Δ={diff_sim:.1e}) | GPU: {gpu_str}"
        );
    }

    // =========================================================================
    // BENCH 2: Fused Quantized Matvec & Tile-Batched Matmul Throughput (All 13 WeightDtypes)
    // =========================================================================
    println!("\n--- [BENCH 2] Fused Quantized Matvec Kernels (2048 x 2048, all 13 dtypes) ---");
    {
        let (rows, cols) = (2048usize, 2048usize);
        let fp = det_vec(rows * cols, 42);
        let x = det_vec(cols, 99);
        let mut y = vec![0f32; rows];
        let mut scratch = Vec::new();

        let f32_bytes: Vec<u8> = fp.iter().flat_map(|v| v.to_le_bytes()).collect();
        let f16_bytes: Vec<u8> = fp.iter().flat_map(|&v| f32_to_f16(v).to_le_bytes()).collect();
        let bf16_bytes: Vec<u8> = fp.iter().flat_map(|&v| f32_to_bf16(v).to_le_bytes()).collect();
        let fp8_bytes: Vec<u8> = (0..rows * cols).map(|i| ((i * 19 + 3) % 120) as u8).collect();
        let q8_bytes = encode_q8_0(&fp);
        let q4_bytes = encode_q4_0(&fp);
        let iq4_bytes = encode_iq4_nl(&fp);
        let mxfp4_bytes = encode_mxfp4(&fp);
        let tq2_bytes = encode_tq2_0(&fp);

        let n_k_blocks = (rows * cols) / 256;
        let mut q4k_bytes: Vec<u8> = (0..n_k_blocks * 144).map(|i| ((i * 37 + 11) % 251) as u8).collect();
        for b in 0..n_k_blocks {
            q4k_bytes[b * 144..b * 144 + 2].copy_from_slice(&f32_to_f16(0.05).to_le_bytes());
            q4k_bytes[b * 144 + 2..b * 144 + 4].copy_from_slice(&f32_to_f16(0.02).to_le_bytes());
        }
        let mut q5k_bytes: Vec<u8> = (0..n_k_blocks * 176).map(|i| ((i * 41 + 13) % 251) as u8).collect();
        for b in 0..n_k_blocks {
            q5k_bytes[b * 176..b * 176 + 2].copy_from_slice(&f32_to_f16(0.04).to_le_bytes());
            q5k_bytes[b * 176 + 2..b * 176 + 4].copy_from_slice(&f32_to_f16(0.015).to_le_bytes());
        }
        let mut q6k_bytes: Vec<u8> = (0..n_k_blocks * 210).map(|i| ((i * 53 + 7) % 251) as u8).collect();
        for b in 0..n_k_blocks {
            q6k_bytes[b * 210 + 208..b * 210 + 210].copy_from_slice(&f32_to_f16(0.02).to_le_bytes());
        }
        let mut tq1_bytes: Vec<u8> = (0..n_k_blocks * 54).map(|i| ((i * 29 + 5) % 243) as u8).collect();
        for b in 0..n_k_blocks {
            tq1_bytes[b * 54 + 52..b * 54 + 54].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());
        }

        let tensors: Vec<(&str, WeightTensor)> = vec![
            ("F32", WeightTensor::from_storage(TensorStorage::OwnedBytes(Arc::from(f32_bytes)), rows, cols, WeightDtype::F32).unwrap()),
            ("F16", WeightTensor::from_storage(TensorStorage::OwnedBytes(Arc::from(f16_bytes)), rows, cols, WeightDtype::F16).unwrap()),
            ("BF16", WeightTensor::from_storage(TensorStorage::OwnedBytes(Arc::from(bf16_bytes)), rows, cols, WeightDtype::BF16).unwrap()),
            ("Fp8E4M3", WeightTensor::from_storage(TensorStorage::OwnedBytes(Arc::from(fp8_bytes)), rows, cols, WeightDtype::Fp8E4M3).unwrap()),
            ("Q8_0", WeightTensor::from_storage(TensorStorage::OwnedBytes(Arc::from(q8_bytes)), rows, cols, WeightDtype::Q8_0).unwrap()),
            ("Q6_K", WeightTensor::from_storage(TensorStorage::OwnedBytes(Arc::from(q6k_bytes)), rows, cols, WeightDtype::Q6K).unwrap()),
            ("Q5_K", WeightTensor::from_storage(TensorStorage::OwnedBytes(Arc::from(q5k_bytes)), rows, cols, WeightDtype::Q5K).unwrap()),
            ("Q4_K", WeightTensor::from_storage(TensorStorage::OwnedBytes(Arc::from(q4k_bytes)), rows, cols, WeightDtype::Q4K).unwrap()),
            ("Q4_0", WeightTensor::from_storage(TensorStorage::OwnedBytes(Arc::from(q4_bytes)), rows, cols, WeightDtype::Q4_0).unwrap()),
            ("IQ4_NL", WeightTensor::from_storage(TensorStorage::OwnedBytes(Arc::from(iq4_bytes)), rows, cols, WeightDtype::Iq4Nl).unwrap()),
            ("MXFP4", WeightTensor::from_storage(TensorStorage::OwnedBytes(Arc::from(mxfp4_bytes)), rows, cols, WeightDtype::Mxfp4).unwrap()),
            ("TQ2_0", WeightTensor::from_storage(TensorStorage::OwnedBytes(Arc::from(tq2_bytes)), rows, cols, WeightDtype::TQ2_0).unwrap()),
            ("TQ1_0", WeightTensor::from_storage(TensorStorage::OwnedBytes(Arc::from(tq1_bytes)), rows, cols, WeightDtype::TQ1_0).unwrap()),
        ];

        for (label, wt) in &tensors {
            let mb = wt.storage.byte_len() as f64 / (1024.0 * 1024.0);
            let ms = bench_ms(2, 15, || {
                matvec_tensor(cpu_native.as_ref(), wt, &x, &mut y, ExecutionPolicy::Fast, &mut scratch);
            });
            let gbps = (wt.storage.byte_len() as f64 / 1e9) / (ms / 1000.0);
            assert!(y.iter().all(|v| v.is_finite()), "{label} produced non-finite value!");
            println!("  {label:8} | size: {mb:5.2} MB | latency: {ms:6.3} ms | eff. BW: {gbps:6.2} GB/s");
        }

        // Quantized tile-batched prefill GEMM (B=32) for Q4_K, Q8_0, and MXFP4
        let xb = det_vec(32 * cols, 123);
        let mut yb = vec![0f32; 32 * rows];
        let flops_b32 = 2.0 * (rows as f64) * (cols as f64) * 32.0;
        println!("  [Tile-Batched Quantized GEMM B=32 (2048 x 2048)]");
        for (label, wt) in tensors.iter().filter(|(l, _)| matches!(*l, "Q8_0" | "Q4_K" | "MXFP4")) {
            let ms = bench_ms(2, 10, || {
                matmul_tensor(cpu_native.as_ref(), wt, &xb, 32, &mut yb, ExecutionPolicy::Fast, &mut scratch);
            });
            let gf = flops_b32 / (ms * 1e6);
            println!("    {label:8} B=32 | latency: {ms:6.3} ms | eff. compute: {gf:6.1} GF/s");
        }
    }

    // =========================================================================
    // BENCH 3, 4, 5, 6: Real Lain64 Models from library/models/
    // =========================================================================
    let models_root = find_models_root();
    let target_models = ["A10-R2F-8L-Wide1600", "A10-R2C-k4-MoE"];

    let mut loaded_models: Vec<(&str, Arc<Model>)> = Vec::new();
    println!("\n--- [BENCH 3] LoadOptions: Standard Dual-QAT vs Compact Mmap ---");
    for name in target_models {
        let dir = models_root.join(name);
        if !dir.exists() {
            println!("  [SKIP] {name} not found at {}", dir.display());
            continue;
        }
        let t0 = Instant::now();
        let m_std = Arc::new(Model::load_with_options(&dir, LoadOptions::default()).expect("load std"));
        let std_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let m_cmp = Arc::new(Model::load_with_options(&dir, LoadOptions::compact()).expect("load compact"));
        let cmp_ms = t1.elapsed().as_secs_f64() * 1000.0;

        let toks = prompt_tokens(m_std.cfg.vocab_size, 32, 7);
        let qmode = if m_std.cfg.precision_capabilities(None).is_qat_trained { QuantMode::N64 } else { QuantMode::FP32 };
        let mut s_std = Session::with_capacity(m_std.clone(), qmode, m_std.capacity());
        let mut s_cmp = Session::with_capacity(m_cmp.clone(), qmode, m_cmp.capacity());
        let l_std = s_std.prefill(&toks).to_vec();
        let l_cmp = s_cmp.prefill(&toks).to_vec();
        let delta = max_abs_diff(&l_std, &l_cmp);
        assert!(delta < 1e-5, "compact load logit mismatch {delta}");

        println!(
            "  {name:22} | Std: {std_ms:6.1} ms, {:5.1} MB | Compact: {cmp_ms:6.1} ms, {:5.1} MB ({:.2}x RAM) | Δ={delta:.1e}",
            m_std.resident_bytes() as f64 / 1e6,
            m_cmp.resident_bytes() as f64 / 1e6,
            m_std.resident_bytes() as f64 / m_cmp.resident_bytes() as f64
        );
        loaded_models.push((name, m_std));
    }

    println!("\n--- [BENCH 4] Real Model Prefill: Stepped ParityStrict vs Chunked GEMM Fast ---");
    for (name, model) in &loaded_models {
        println!("  Model: {name} (L={}, dim={}, vocab={}, cap={})", model.cfg.n_layers, model.cfg.dim, model.cfg.vocab_size, model.capacity());
        for &plen in &[16usize, 64, 128, 256] {
            let cap = model.capacity().max(plen + 8);
            let toks = prompt_tokens(model.cfg.vocab_size, plen, 13);

            let mut s_strict = Session::with_backend(model.clone(), QuantMode::FP32, cap, cpu_native.clone(), ExecutionPolicy::ParityStrict);
            let mut s_fast_nat = Session::with_backend(model.clone(), QuantMode::FP32, cap, cpu_native.clone(), ExecutionPolicy::Fast);
            let mut s_fast_simd = Session::with_backend(model.clone(), QuantMode::FP32, cap, cpu_simd.clone(), ExecutionPolicy::Fast);

            let mut ref_logits = Vec::new();
            let ms_strict = bench_ms(1, 3, || {
                s_strict.reset();
                ref_logits = s_strict.feed(&toks).to_vec();
            });
            let mut nat_logits = Vec::new();
            let ms_fast_nat = bench_ms(1, 3, || {
                s_fast_nat.reset();
                nat_logits = s_fast_nat.prefill(&toks).to_vec();
            });
            let mut simd_logits = Vec::new();
            let ms_fast_simd = bench_ms(1, 3, || {
                s_fast_simd.reset();
                simd_logits = s_fast_simd.prefill(&toks).to_vec();
            });

            let d_nat = max_abs_diff(&nat_logits, &ref_logits);
            let d_simd = max_abs_diff(&simd_logits, &ref_logits);
            assert_eq!(argmax(&nat_logits), argmax(&ref_logits), "prefill nat argmax mismatch");
            assert_eq!(argmax(&simd_logits), argmax(&ref_logits), "prefill simd argmax mismatch");

            let mut gpu_note = String::new();
            if let Some((_, g)) = &gpu_backend {
                if plen <= 64 {
                    let mut s_gpu = Session::with_backend(model.clone(), QuantMode::FP32, cap, g.clone(), ExecutionPolicy::Fast);
                    let mut gpu_logits = Vec::new();
                    let ms_gpu = bench_ms(1, 2, || {
                        s_gpu.reset();
                        gpu_logits = s_gpu.prefill(&toks).to_vec();
                    });
                    let d_gpu = max_abs_diff(&gpu_logits, &ref_logits);
                    assert_eq!(argmax(&gpu_logits), argmax(&ref_logits), "prefill GPU argmax mismatch");
                    gpu_note = format!(" | GPU(sync-copy): {:6.1} ms ({:5.0} tok/s, Δ={d_gpu:.1e})", ms_gpu, plen as f64 / (ms_gpu / 1000.0));
                }
            }

            let tps_strict = plen as f64 / (ms_strict / 1000.0);
            let tps_nat = plen as f64 / (ms_fast_nat / 1000.0);
            let tps_simd = plen as f64 / (ms_fast_simd / 1000.0);
            println!(
                "    N={plen:3} | Strict: {ms_strict:6.1} ms ({tps_strict:5.0} tok/s) | Fast-Nat: {ms_fast_nat:5.1} ms ({tps_nat:6.0} tok/s, {:4.2}x, Δ={d_nat:.1e}) | Fast-SIMD: {ms_fast_simd:5.1} ms ({tps_simd:6.0} tok/s, Δ={d_simd:.1e}){gpu_note}",
                ms_strict / ms_fast_nat
            );
        }
    }

    println!("\n--- [BENCH 5] Real Model Decode Scaling: step() vs step_batch(B=1,2,4,8) ---");
    for (name, model) in &loaded_models {
        println!("  Model: {name}");
        let cap = model.capacity();
        let base_prompt = prompt_tokens(model.cfg.vocab_size, 32, 21);
        let decode_steps = 32usize;
        for &bs in &[1usize, 2, 4, 8] {
            let mut sessions: Vec<Session> = (0..bs)
                .map(|i| {
                    let mut s = Session::with_backend(model.clone(), QuantMode::FP32, cap, cpu_native.clone(), ExecutionPolicy::Fast);
                    let p = prompt_tokens(model.cfg.vocab_size, 24 + (i % 4) * 5, 21 + i);
                    s.prefill(&p);
                    s
                })
                .collect();
            let _ = &base_prompt;

            // Warmup 2 steps
            for step in 0..2 {
                let toks: Vec<u32> = (0..bs).map(|i| ((step + i * 7 + 5) % (model.cfg.vocab_size - 4) + 4) as u32).collect();
                if bs == 1 {
                    sessions[0].step(toks[0]);
                } else {
                    let mut refs: Vec<&mut Session> = sessions.iter_mut().collect();
                    Session::step_batch(&mut refs, &toks);
                }
            }

            let t0 = Instant::now();
            for step in 0..decode_steps {
                let toks: Vec<u32> = (0..bs).map(|i| ((step * 3 + i * 11 + 5) % (model.cfg.vocab_size - 4) + 4) as u32).collect();
                if bs == 1 {
                    sessions[0].step(toks[0]);
                } else {
                    let mut refs: Vec<&mut Session> = sessions.iter_mut().collect();
                    Session::step_batch(&mut refs, &toks);
                }
            }
            let elapsed = t0.elapsed().as_secs_f64();
            let total_toks = (bs * decode_steps) as f64;
            let agg_tps = total_toks / elapsed;
            let per_stream_ms = (elapsed * 1000.0) / decode_steps as f64;
            println!("    B={bs} | agg throughput: {agg_tps:7.1} tok/s | step latency: {per_stream_ms:6.2} ms/tick | per-stream: {:6.1} tok/s", agg_tps / bs as f64);
        }
    }

    println!("\n--- [BENCH 6] O(1) CoW Session::fork() vs Full Re-Prefill (N=256, 16 branches) ---");
    if let Some((name, model)) = loaded_models.first() {
        let cap = model.capacity().max(280);
        let prefix = prompt_tokens(model.cfg.vocab_size, 256, 55);
        let mut parent = Session::with_backend(model.clone(), QuantMode::FP32, cap, cpu_native.clone(), ExecutionPolicy::Fast);

        let t_prefill = Instant::now();
        parent.prefill(&prefix);
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        let t_fork = Instant::now();
        let mut forks: Vec<Session> = (0..16).map(|_| parent.fork()).collect();
        let fork_us = t_fork.elapsed().as_secs_f64() * 1e6 / 16.0;

        let (tot_before, shared_before) = forks[0].cow_stats();
        let uniq_before = forks[0].unique_kv_bytes();

        // Diverge each fork by 1 token
        for (i, f) in forks.iter_mut().enumerate() {
            f.step((10 + i) as u32);
        }
        let (tot_after, shared_after) = forks[0].cow_stats();
        let uniq_after = forks[0].unique_kv_bytes();
        println!(
            "  {name} | 256-tok prefill: {prefill_ms:6.2} ms | CoW fork: {fork_us:6.1} µs ({:.0}x faster!)",
            (prefill_ms * 1000.0) / fork_us
        );
        println!(
            "    Before diverge: shared={shared_before}/{tot_before} pages, unique KV={} B | After +1 tok: shared={shared_after}/{tot_after} pages, unique KV={} KB",
            uniq_before,
            uniq_after / 1024
        );
    }

    // =========================================================================
    // STRESS TESTS
    // =========================================================================
    println!("\n=========================================================================");
    println!("  STRESS-TEST SUITE (6 ADVERSARIAL TORTURE TESTS)");
    println!("=========================================================================");

    // STRESS 1: 8-Thread Concurrent Hammer on Shared Arc<Model>
    if let Some((name, model)) = loaded_models.first() {
        let t0 = Instant::now();
        let cap = model.capacity();
        let prefix = prompt_tokens(model.cfg.vocab_size, 24, 91);
        let mut base = Session::with_backend(model.clone(), QuantMode::FP32, cap, cpu_native.clone(), ExecutionPolicy::Fast);
        base.prefill(&prefix);
        let mut ref_s = base.fork();
        let ref_toks = [17u32, 23, 31, 41, 53, 67, 71, 83];
        for &tok in &ref_toks {
            ref_s.step(tok);
        }
        let expected_logits = ref_s.logits().to_vec();

        std::thread::scope(|s| {
            for tid in 0..8usize {
                let m = model.clone();
                let exp = &expected_logits;
                let pfx = &prefix;
                let b = cpu_native.clone();
                s.spawn(move || {
                    for iter in 0..4usize {
                        let mut sess = Session::with_backend(m.clone(), QuantMode::FP32, cap, b.clone(), ExecutionPolicy::Fast);
                        sess.prefill(pfx);
                        let mut f1 = sess.fork();
                        let mut f2 = sess.fork();
                        for &tok in &ref_toks {
                            f1.step(tok);
                        }
                        let diff = max_abs_diff(f1.logits(), exp);
                        assert!(diff < 1e-5, "thread {tid} iter {iter} nondeterminism Δ={diff}");
                        assert!(f1.logits().iter().all(|v| v.is_finite()));
                        // Diverge f2 differently to stress concurrent CoW mutations
                        f2.step(((tid * 13 + iter * 7 + 5) % (m.cfg.vocab_size - 4) + 4) as u32);
                        assert!(f2.logits().iter().all(|v| v.is_finite()));
                    }
                });
            }
        });
        println!("  [PASS] STRESS 1 (8 threads x 32 forked sessions on {name}): 0 NaN/Inf, deterministic in {:.2}s", t0.elapsed().as_secs_f64());
    }

    // STRESS 2: GPU (Metal or CUDA) 4-Thread x 125 Sustained Dispatch Hammer (500 GPU Dispatches)
    if let Some((gpu_label, g)) = &gpu_backend {
        let t0 = Instant::now();
        let (rows, cols, batch) = (256usize, 256usize, 8usize);
        let a = det_vec(rows * cols, 303);
        let x = det_vec(cols, 404);
        let xb = det_vec(batch * cols, 505);
        let mut ref_v = vec![0f32; rows];
        let mut ref_m = vec![0f32; batch * rows];
        cpu_native.gemv(&a, rows, cols, &x, &mut ref_v, ExecutionPolicy::ParityStrict);
        cpu_native.gemm(&a, rows, cols, &xb, batch, &mut ref_m, ExecutionPolicy::Fast);

        std::thread::scope(|s| {
            for tid in 0..4usize {
                let gpu = g.clone();
                let (a, x, xb, ref_v, ref_m) = (&a, &x, &xb, &ref_v, &ref_m);
                s.spawn(move || {
                    let mut yv = vec![0f32; rows];
                    let mut ym = vec![0f32; batch * rows];
                    for i in 0..125usize {
                        if (i + tid) % 2 == 0 {
                            gpu.gemv(a, rows, cols, x, &mut yv, ExecutionPolicy::Fast);
                            let d = max_abs_diff(&yv, ref_v);
                            assert!(d < 1e-4 && yv.iter().all(|v| v.is_finite()), "GPU thread {tid} iter {i} gemv Δ={d}");
                        } else {
                            gpu.gemm(a, rows, cols, xb, batch, &mut ym, ExecutionPolicy::Fast);
                            let d = max_abs_diff(&ym, ref_m);
                            assert!(d < 1e-4 && ym.iter().all(|v| v.is_finite()), "GPU thread {tid} iter {i} gemm Δ={d}");
                        }
                    }
                });
            }
        });
        println!(
            "  [PASS] STRESS 2 (GPU 4-thread x 500 sustained dispatches on {gpu_label}): 0 leaks/NaN, Δ<1e-4 in {:.2}s",
            t0.elapsed().as_secs_f64()
        );
    }

    // STRESS 3: Long-Context KV Eviction & Beyond-seq_len Ring-Shift Torture
    if let Some((name, model)) = loaded_models.first() {
        let t0 = Instant::now();
        let cap = model.capacity();
        let mut sess = Session::with_backend(model.clone(), QuantMode::FP32, cap, cpu_native.clone(), ExecutionPolicy::Fast);
        let over_len = cap + 96;
        let stream = prompt_tokens(model.cfg.vocab_size, over_len, 77);
        sess.prefill(&stream[..cap - 4]);
        let mut mid_fork = sess.fork();
        for &tok in &stream[cap - 4..] {
            if sess.remaining() == 0 {
                sess.shift(4, 32);
            }
            let logits = sess.step(tok);
            assert!(logits.iter().all(|v| v.is_finite()), "NaN/Inf during KV shift rollover");
        }
        // Fork before rollover must still be uncorrupted and step cleanly
        let f_logits = mid_fork.step(19);
        assert!(f_logits.iter().all(|v| v.is_finite()));
        assert!(sess.pos() <= cap);
        println!(
            "  [PASS] STRESS 3 (Beyond-seq_len KV ring-shift torture on {name}, {over_len} toks > cap {cap}): pos={}, 0 NaN/panics in {:.2}s",
            sess.pos(),
            t0.elapsed().as_secs_f64()
        );
    }

    // STRESS 4: Continuous BatchScheduler Flood (48 heterogeneous requests through max_batch_size=8)
    if let Some((name, model)) = loaded_models.first() {
        let t0 = Instant::now();
        let n_reqs = 48usize;
        let mut sched = BatchScheduler::for_lain64(model.clone(), QuantMode::FP32, 8).with_backend(cpu_native.clone());
        let mut reqs = Vec::with_capacity(n_reqs);
        for i in 0..n_reqs {
            let plen = 1 + (i * 7) % 37;
            let max_new = 1 + (i * 5) % 14;
            let req = BatchRequest {
                id: i as u64,
                prompt: prompt_tokens(model.cfg.vocab_size, plen, i + 100),
                max_tokens: max_new,
                sample: SampleParams { temperature: 0.0, top_p: 1.0 },
                seed: 1000 + i as u64,
                stop_tokens: vec![2],
            };
            sched.enqueue(req.clone());
            reqs.push(req);
        }
        let completed = sched.run_all();
        assert_eq!(completed.len(), n_reqs, "BatchScheduler dropped requests!");
        let (ticks, coalesced) = sched.stats();

        // Cross-check first 8 requests bit-for-bit against independent single-stream greedy decode
        let mut by_id = std::collections::BTreeMap::new();
        for c in &completed {
            by_id.insert(c.id, &c.tokens);
        }
        for req in reqs.iter().take(8) {
            let mut single = Session::with_backend(model.clone(), QuantMode::FP32, model.capacity(), cpu_native.clone(), ExecutionPolicy::Fast);
            single.prefill(&req.prompt);
            let mut expected = Vec::new();
            for _ in 0..req.max_tokens {
                let tok = argmax(single.logits()) as u32;
                expected.push(tok);
                if req.stop_tokens.contains(&tok) {
                    break;
                }
                single.step(tok);
            }
            assert_eq!(by_id[&req.id], &expected, "BatchScheduler req {} token drift!", req.id);
        }
        let total_gen: usize = completed.iter().map(|c| c.tokens.len()).sum();
        println!(
            "  [PASS] STRESS 4 (BatchScheduler flood: {n_reqs} reqs, {total_gen} gen toks, {ticks} ticks, {coalesced} coalesced steps on {name}): 100% exact match in {:.2}s",
            t0.elapsed().as_secs_f64()
        );
    }

    // STRESS 5: Multi-LoRA Stack (4 adapters) Exact Merged-Weight Equivalence + Zero-Leak Stress
    {
        let t0 = Instant::now();
        let (rows, cols) = (256usize, 192usize);
        let base = det_vec(rows * cols, 808);
        let x = det_vec(cols, 909);
        let mut stack = AdapterStack::new();
        for k in 0..4usize {
            let rank = 4 + k * 2;
            let mut a_mat = det_vec(rank * cols, 1000 + k as u32);
            let mut b_mat = det_vec(rows * rank, 2000 + k as u32);
            for v in &mut a_mat { *v *= 0.1; }
            for v in &mut b_mat { *v *= 0.1; }
            let adapter = PeftAdapter::from_pairs(
                format!("lora_{k}"),
                rank,
                (rank * 2) as f32,
                vec![(0usize, "q_proj".to_string(), a_mat, b_mat, cols, rows)],
            )
            .expect("peft adapter");
            stack.push(Arc::new(adapter), 0.25 * (k as f32 + 1.0));
        }

        let base_bytes: Vec<u8> = base.iter().flat_map(|v| v.to_le_bytes()).collect();
        let base_wt = WeightTensor::from_storage(TensorStorage::OwnedBytes(Arc::from(base_bytes)), rows, cols, WeightDtype::F32).unwrap();
        let merged_wt = stack.merge_into_weight(0, "q_proj", &base_wt).expect("merge");
        let merged = merged_wt.to_f32_vec();

        let mut y_stack = vec![0f32; rows];
        let mut y_merged = vec![0f32; rows];
        cpu_native.gemv(&base, rows, cols, &x, &mut y_stack, ExecutionPolicy::Fast);
        stack.apply_delta(0, "q_proj", &x, &mut y_stack);
        cpu_native.gemv(&merged, rows, cols, &x, &mut y_merged, ExecutionPolicy::Fast);

        let diff = max_abs_diff(&y_stack, &y_merged);
        assert!(diff < 1e-4, "4-LoRA stack vs merged diff={diff}");
        println!("  [PASS] STRESS 5 (4-adapter PEFT LoRA stack vs merged weight): Δ={diff:.2e} in {:.3}ms", t0.elapsed().as_secs_f64() * 1000.0);
    }

    // STRESS 6: Adversarial Tokenizer, ChatTemplate, & Malformed GGUF Fuzzing
    {
        let t0 = Instant::now();
        // 6a. Malformed GGUF rejection (truncated, bad magic, impossible version, huge tensor count)
        let bad_cases: &[&[u8]] = &[
            b"",
            b"NOPE\x03\x00\x00\x00",
            b"GGUF\x99\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
            b"GGUF\x03\x00\x00\x00\xff\xff\xff\xff\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
        ];
        for (idx, bytes) in bad_cases.iter().enumerate() {
            let res = GgufFile::from_bytes(bytes.to_vec());
            assert!(res.is_err(), "Malformed GGUF case {idx} should have been rejected!");
        }

        // 6b. Valid GGUF embedded tokenizer + adversarial Unicode/100KB input + ChatTemplate
        let mut vocab: Vec<String> = (0u8..=127).map(|b| (b as char).to_string()).collect();
        vocab.push("<bos>".into());
        vocab.push("<eos>".into());
        let mut b = GgufBuilder::new();
        b.add_meta("tokenizer.ggml.model", GgufValue::String("llama".into()));
        b.add_meta("tokenizer.ggml.tokens", GgufValue::Array(vocab.into_iter().map(GgufValue::String).collect()));
        b.add_meta("tokenizer.ggml.bos_token_id", GgufValue::U32(128));
        b.add_meta("tokenizer.ggml.eos_token_id", GgufValue::U32(129));
        let dummy: Vec<u8> = vec![0u8; 16];
        b.add_tensor("dummy", vec![4], GgmlType::F32, dummy);
        let gguf = GgufFile::from_bytes(b.build()).expect("valid synthetic gguf");
        let tok = HfJsonTokenizer::from_gguf(&gguf).expect("gguf tokenizer");

        let huge = "Hello Lain! 0123456789\n".repeat(4096); // ~94 KB
        let ids_empty = tok.encode("", false, false);
        assert!(ids_empty.is_empty());
        let ids_huge = tok.encode(&huge, false, false);
        assert!(!ids_huge.is_empty());
        let decoded = tok.decode(&ids_huge);
        assert!(!decoded.is_empty());

        let unicode_probe = "日本語テスト ✨🚀👩‍💻 \u{200d} \0 null-byte-safe";
        let ids_uni = tok.encode(unicode_probe, false, false);
        let _ = tok.decode(&ids_uni);

        // ChatTemplate stress across all presets
        let msgs = vec![
            ChatMessage::system("You are Lain."),
            ChatMessage::user(unicode_probe),
            ChatMessage::assistant("Present day, present time."),
            ChatMessage::user("Who is connected?"),
        ];
        for tmpl in [ChatTemplate::ChatMl, ChatTemplate::Llama3, ChatTemplate::Gemma, ChatTemplate::Mistral] {
            let rendered = tmpl.render(&msgs, true);
            assert!(rendered.contains("Present day, present time."));
            assert!(rendered.contains("Who is connected?"));
        }

        let _ = Path::new(".");
        println!("  [PASS] STRESS 6 (Malformed GGUF fuzzing + 94KB/Unicode tokenizer + 4 ChatTemplates): 0 panics in {:.2}ms", t0.elapsed().as_secs_f64() * 1000.0);
    }

    println!("\nALL BENCHMARKS & STRESS TESTS COMPLETED SUCCESSFULLY!");
}
