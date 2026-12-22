//! Deterministic numeric compute canary (`compute_canary`) verifying that the active
//! compute backend (`cpu`, `metal`, `cuda`, `rocm`, `wgpu`) produces bit-sound, finite
//! results on `gemv`, `gemm`, and quantized `Q4_0` matvec against exact `f64` CPU references
//! with analytical per-element rounding bounds.
//!
//! Shapes default to > 524,288 MACs under `ExecutionPolicy::Fast` so GPU backends (e.g.
//! Metal) execute on-device instead of silently falling back to CPU.

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::Instant;
use tachibana_core::backend::{default_backend, ComputeBackend, DeviceKind};
use tachibana_core::capabilities::ExecutionPolicy;
use tachibana_core::quant_kernels::matvec_tensor;
use tachibana_core::tensor::{f32_to_f16, TensorStorage, WeightDtype, WeightTensor};

pub const SCHEMA_COMPUTE_CANARY: &str = "tachibana/compute-canary/v1";

/// Default deterministic canary seed.
pub const DEFAULT_CANARY_SEED: u64 = 0x7AC4_CA4A_0001;

/// Minimum MACs needed to exceed Metal's CPU-fallback threshold (`524,288` MACs).
pub const MIN_GPU_DISPATCH_MACS: usize = 524_288;

/// Optional shape overrides for the three canary kernels.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CanaryShapes {
    /// `[rows, cols]` for FP32 `gemv` (default `[1024, 640]` = 655,360 MACs).
    #[serde(default = "default_gemv_shape")]
    pub gemv: [usize; 2],
    /// `[rows, cols, batch]` for FP32 `gemm` (default `[512, 512, 4]` = 1,048,576 MACs).
    #[serde(default = "default_gemm_shape")]
    pub gemm: [usize; 3],
    /// `[rows, cols]` for fused `Q4_0` matvec (`cols` must be divisible by 32; default `[512, 1024]`).
    #[serde(default = "default_q4_shape")]
    pub quant_matvec: [usize; 2],
}

fn default_gemv_shape() -> [usize; 2] {
    [1024, 640]
}
fn default_gemm_shape() -> [usize; 3] {
    [512, 512, 4]
}
fn default_q4_shape() -> [usize; 2] {
    [512, 1024]
}

impl Default for CanaryShapes {
    fn default() -> Self {
        Self {
            gemv: default_gemv_shape(),
            gemm: default_gemm_shape(),
            quant_matvec: default_q4_shape(),
        }
    }
}

/// Result of a single canary kernel check.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanaryCase {
    pub op: String,
    pub shape: Vec<usize>,
    pub macs: usize,
    pub max_abs_err: f64,
    /// `max_i (|y_i - y_ref_i| / bound_i)` where `bound_i = (4 * k * f32::EPSILON) * sum_j |a_ij x_j| + 1e-6`.
    /// Passing requires `finite == true` and `max_err_over_bound <= 1.0`.
    pub max_err_over_bound: f64,
    pub finite: bool,
    pub ms: f64,
    pub passed: bool,
}

/// Complete canary verification report (`tachibana/compute-canary/v1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComputeCanaryReport {
    pub schema: String,
    pub backend: String,
    pub executed_on: DeviceKind,
    pub policy: String,
    pub seed: u64,
    pub cases: Vec<CanaryCase>,
    pub verdict: String,
    pub passed: bool,
    pub total_ms: f64,
}

struct SplitMix64(u64);
impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Deterministic value in `[-1.0, 1.0]`.
    fn next_f32(&mut self) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
    }
}

fn fill_seeded(rng: &mut SplitMix64, len: usize, scale: f32) -> Vec<f32> {
    (0..len).map(|_| rng.next_f32() * scale).collect()
}

/// Builds a valid GGML `Q4_0` `WeightTensor` (`[rows, cols]`, `cols % 32 == 0`).
fn build_seeded_q4_0(rng: &mut SplitMix64, rows: usize, cols: usize) -> Result<WeightTensor> {
    if cols == 0 || cols % 32 != 0 || rows == 0 {
        bail!("quant_matvec shape [{rows}, {cols}] requires non-zero dims and cols divisible by 32");
    }
    let blocks_per_row = cols / 32;
    let mut raw = Vec::with_capacity(rows * blocks_per_row * 18);
    for _ in 0..(rows * blocks_per_row) {
        let scale = 0.05f32 + 0.15f32 * rng.next_f32().abs();
        raw.extend_from_slice(&f32_to_f16(scale).to_le_bytes());
        for _ in 0..16 {
            let b = (rng.next_u64() & 0xFF) as u8;
            raw.push(b);
        }
    }
    WeightTensor::from_storage(TensorStorage::OwnedBytes(Arc::from(raw)), rows, cols, WeightDtype::Q4_0)
}

#[inline]
fn dot_error_bound(k: usize, abs_dot: f64) -> f64 {
    (4.0 * (k as f64) * (f32::EPSILON as f64)) * abs_dot + 1e-6
}

fn eval_vector_against_f64(
    y: &[f32],
    ref_y: &[f64],
    abs_dots: &[f64],
    k: usize,
) -> (f64, f64, bool) {
    let mut finite = true;
    let mut max_abs_err = 0.0f64;
    let mut max_ratio = 0.0f64;
    for ((&got, &want), &ad) in y.iter().zip(ref_y).zip(abs_dots) {
        if !got.is_finite() {
            finite = false;
            max_abs_err = f64::INFINITY;
            max_ratio = f64::INFINITY;
            continue;
        }
        let err = ((got as f64) - want).abs();
        let bound = dot_error_bound(k, ad);
        let ratio = err / bound;
        if err > max_abs_err {
            max_abs_err = err;
        }
        if ratio > max_ratio {
            max_ratio = ratio;
        }
    }
    (max_abs_err, max_ratio, finite)
}

/// Executes the three-kernel numeric compute canary on `backend`.
pub fn run_compute_canary_on(
    backend: &dyn ComputeBackend,
    shapes: &CanaryShapes,
    seed: u64,
) -> Result<ComputeCanaryReport> {
    let [gr, gc] = shapes.gemv;
    let [mr, mc, mb] = shapes.gemm;
    let [qr, qc] = shapes.quant_matvec;
    if gr == 0 || gc == 0 || mr == 0 || mc == 0 || mb == 0 || qr == 0 || qc == 0 {
        bail!("compute_canary shapes must all be non-zero");
    }
    if qc % 32 != 0 {
        bail!("compute_canary quant_matvec cols ({qc}) must be divisible by 32");
    }
    if gr.saturating_mul(gc) > 16_777_216
        || mr.saturating_mul(mc).saturating_mul(mb) > 33_554_432
        || qr.saturating_mul(qc) > 16_777_216
    {
        bail!("compute_canary shape exceeds safety cap");
    }

    let policy = ExecutionPolicy::Fast;
    let mut rng = SplitMix64(seed);
    let t_total = Instant::now();
    let mut cases = Vec::with_capacity(3);

    // 1. FP32 GEMV (`y = A x`)
    {
        let a = fill_seeded(&mut rng, gr * gc, 0.5);
        let x = fill_seeded(&mut rng, gc, 0.5);
        let mut y = vec![0.0f32; gr];
        let t0 = Instant::now();
        backend.gemv(&a, gr, gc, &x, &mut y, policy);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;

        let mut ref_y = vec![0.0f64; gr];
        let mut abs_dots = vec![0.0f64; gr];
        for r in 0..gr {
            let row = &a[r * gc..(r + 1) * gc];
            let (mut acc, mut ad) = (0.0f64, 0.0f64);
            for c in 0..gc {
                let p = (row[c] as f64) * (x[c] as f64);
                acc += p;
                ad += p.abs();
            }
            ref_y[r] = acc;
            abs_dots[r] = ad;
        }
        let (max_abs_err, max_err_over_bound, finite) = eval_vector_against_f64(&y, &ref_y, &abs_dots, gc);
        let passed = finite && max_err_over_bound <= 1.0;
        cases.push(CanaryCase {
            op: "gemv".to_string(),
            shape: vec![gr, gc],
            macs: gr * gc,
            max_abs_err,
            max_err_over_bound,
            finite,
            ms,
            passed,
        });
    }

    // 2. FP32 GEMM (`Y = X A^T`)
    {
        let a = fill_seeded(&mut rng, mr * mc, 0.5);
        let x = fill_seeded(&mut rng, mb * mc, 0.5);
        let mut y = vec![0.0f32; mb * mr];
        let t0 = Instant::now();
        backend.gemm(&a, mr, mc, &x, mb, &mut y, policy);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;

        let mut ref_y = vec![0.0f64; mb * mr];
        let mut abs_dots = vec![0.0f64; mb * mr];
        for b_idx in 0..mb {
            let x_row = &x[b_idx * mc..(b_idx + 1) * mc];
            for r in 0..mr {
                let a_row = &a[r * mc..(r + 1) * mc];
                let (mut acc, mut ad) = (0.0f64, 0.0f64);
                for c in 0..mc {
                    let p = (x_row[c] as f64) * (a_row[c] as f64);
                    acc += p;
                    ad += p.abs();
                }
                ref_y[b_idx * mr + r] = acc;
                abs_dots[b_idx * mr + r] = ad;
            }
        }
        let (max_abs_err, max_err_over_bound, finite) = eval_vector_against_f64(&y, &ref_y, &abs_dots, mc);
        let passed = finite && max_err_over_bound <= 1.0;
        cases.push(CanaryCase {
            op: "gemm".to_string(),
            shape: vec![mr, mc, mb],
            macs: mr * mc * mb,
            max_abs_err,
            max_err_over_bound,
            finite,
            ms,
            passed,
        });
    }

    // 3. Fused Q4_0 Quantized Matvec (`y = W_q4 x`)
    {
        let wt = build_seeded_q4_0(&mut rng, qr, qc)?;
        let x = fill_seeded(&mut rng, qc, 0.5);
        let mut y = vec![0.0f32; qr];
        let mut scale_buf = Vec::new();
        let t0 = Instant::now();
        matvec_tensor(backend, &wt, &x, &mut y, policy, &mut scale_buf);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;

        let mut row_f32 = vec![0.0f32; qc];
        let mut ref_y = vec![0.0f64; qr];
        let mut abs_dots = vec![0.0f64; qr];
        for r in 0..qr {
            wt.dequantize_row(r, &mut row_f32);
            let (mut acc, mut ad) = (0.0f64, 0.0f64);
            for c in 0..qc {
                let p = (row_f32[c] as f64) * (x[c] as f64);
                acc += p;
                ad += p.abs();
            }
            ref_y[r] = acc;
            abs_dots[r] = ad;
        }
        let (max_abs_err, max_err_over_bound, finite) = eval_vector_against_f64(&y, &ref_y, &abs_dots, qc);
        let passed = finite && max_err_over_bound <= 1.0;
        cases.push(CanaryCase {
            op: "quant_matvec_q4_0".to_string(),
            shape: vec![qr, qc],
            macs: qr * qc,
            max_abs_err,
            max_err_over_bound,
            finite,
            ms,
            passed,
        });
    }

    let passed = cases.iter().all(|c| c.passed);
    let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
    Ok(ComputeCanaryReport {
        schema: SCHEMA_COMPUTE_CANARY.to_string(),
        backend: backend.name().to_string(),
        executed_on: backend.device_kind(),
        policy: "fast".to_string(),
        seed,
        cases,
        verdict: if passed { "pass".into() } else { "fail".into() },
        passed,
        total_ms,
    })
}

/// Runs the numeric canary on the active default compute backend.
pub fn run_compute_canary(shapes: &CanaryShapes, seed: u64) -> Result<ComputeCanaryReport> {
    let backend = default_backend();
    run_compute_canary_on(backend.as_ref(), shapes, seed)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FaultyBackend {
        inner: Arc<dyn ComputeBackend>,
        inject_nan: bool,
    }

    impl ComputeBackend for FaultyBackend {
        fn name(&self) -> &'static str {
            "faulty-test-backend"
        }
        fn device_kind(&self) -> DeviceKind {
            DeviceKind::Cpu
        }
        fn dot(&self, x: &[f32], y: &[f32], policy: ExecutionPolicy) -> f32 {
            self.inner.dot(x, y, policy)
        }
        fn gemv(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32], policy: ExecutionPolicy) {
            self.inner.gemv(a, rows, cols, x, y, policy);
            if !y.is_empty() {
                y[0] = if self.inject_nan { f32::NAN } else { y[0] + 0.25 };
            }
        }
        fn gemv_t(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32], policy: ExecutionPolicy) {
            self.inner.gemv_t(a, rows, cols, x, y, policy)
        }
        fn gemv_t_accum(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32], policy: ExecutionPolicy) {
            self.inner.gemv_t_accum(a, rows, cols, x, y, policy)
        }
        fn gemm(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], batch: usize, y: &mut [f32], policy: ExecutionPolicy) {
            self.inner.gemm(a, rows, cols, x, batch, y, policy)
        }
        fn exp_inplace(&self, x: &mut [f32]) {
            self.inner.exp_inplace(x)
        }
    }

    #[test]
    fn default_backend_passes_compute_canary() {
        let shapes = CanaryShapes {
            gemv: [128, 128],
            gemm: [64, 64, 4],
            quant_matvec: [64, 128],
        };
        let rep = run_compute_canary(&shapes, DEFAULT_CANARY_SEED).unwrap();
        assert!(rep.passed, "default backend failed canary: {rep:?}");
        assert_eq!(rep.verdict, "pass");
        assert_eq!(rep.cases.len(), 3);
        for c in &rep.cases {
            assert!(c.finite && c.passed && c.max_err_over_bound <= 1.0);
        }
    }

    #[test]
    fn faulty_backend_fails_on_drift_and_nan() {
        let shapes = CanaryShapes {
            gemv: [32, 64],
            gemm: [32, 32, 2],
            quant_matvec: [32, 64],
        };
        let drift = FaultyBackend {
            inner: default_backend(),
            inject_nan: false,
        };
        let rep = run_compute_canary_on(&drift, &shapes, 7).unwrap();
        assert!(!rep.passed);
        assert_eq!(rep.verdict, "fail");
        assert!(!rep.cases[0].passed);
        assert!(rep.cases[0].max_err_over_bound > 1.0);

        let nan = FaultyBackend {
            inner: default_backend(),
            inject_nan: true,
        };
        let rep_nan = run_compute_canary_on(&nan, &shapes, 7).unwrap();
        assert!(!rep_nan.passed);
        assert!(!rep_nan.cases[0].finite);
    }
}
