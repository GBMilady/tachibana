//! Pluggable compute backend trait and Tier 1 portable CPU implementation.
//!
//! Tier 1 ships with zero native toolchain requirements:
//! - On macOS with the `accelerate` feature (default): Apple Accelerate (`cblas_sgemv`,
//!   `cblas_sgemm`, `cblas_sdot`, `vvexpf`).
//! - On Linux, Windows, non-Accelerate macOS, and `wasm32`: portable SIMD kernels
//!   (ARM64 NEON, x86_64 runtime-detected AVX2+FMA, WASM SIMD128, or 8-wide unrolled scalar)
//!   plus optional `std::thread::scope` parallelism under `ExecutionPolicy::Fast`.

use crate::capabilities::ExecutionPolicy;
use crate::quant::mean_sq;
use crate::tensor::WeightTensor;
use serde::{Deserialize, Serialize};
use std::sync::{Arc, OnceLock};

/// Execution device family reported by a [`ComputeBackend`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviceKind {
    Cpu,
    Metal,
    Cuda,
    Wgpu,
    Wasm,
}

/// Rotary position embedding pairing layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RopeStyle {
    /// Adjacent pairs `(2j, 2j + 1)` — used by Lain64 and GPT-J.
    Interleaved,
    /// Split-half pairs `(j, j + rope_dim / 2)` — used by Llama, Qwen, Mistral, Gemma, Phi.
    HalfSplit,
}

/// Dense math and elementwise kernel contract for `tachibana-core`.
///
/// Every native architecture dispatches through this trait so CPU SIMD, Apple Accelerate,
/// and future GPU (`Metal` / `CUDA` / `wgpu`) backends share one execution surface.
pub trait ComputeBackend: Send + Sync {
    fn name(&self) -> &'static str;
    fn device_kind(&self) -> DeviceKind;

    /// Dot product `sum_i x[i] * y[i]` over `x.len().min(y.len())`.
    fn dot(&self, x: &[f32], y: &[f32], policy: ExecutionPolicy) -> f32;

    /// Matrix-vector product `y = A x` (`A` is `[rows, cols]` row-major).
    fn gemv(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32], policy: ExecutionPolicy);

    /// Transposed matrix-vector product `y = A^T x` (`A` is `[rows, cols]` row-major).
    fn gemv_t(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32], policy: ExecutionPolicy);

    /// Accumulating transposed matrix-vector product `y += A^T x` (used by paged KV attention).
    fn gemv_t_accum(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32], policy: ExecutionPolicy);

    /// Fused matrix-vector product `y = W x` over any [`WeightTensor`] dtype (`F32`, `F16`,
    /// `BF16`, `FP8`, `Q8_0`, `Q4_0`, `Q4_K`, `Q6_K`, `TQ1_0`, `TQ2_0`).
    fn matvec_tensor(&self, w: &WeightTensor, x: &[f32], y: &mut [f32], policy: ExecutionPolicy, scale_buf: &mut Vec<f32>)
    where
        Self: Sized,
    {
        crate::quant_kernels::matvec_tensor(self, w, x, y, policy, scale_buf);
    }

    /// Fused batched matrix-matrix product `Y = X W^T` over any [`WeightTensor`] dtype.
    fn matmul_tensor(&self, w: &WeightTensor, x: &[f32], batch: usize, y: &mut [f32], policy: ExecutionPolicy, scale_buf: &mut Vec<f32>)
    where
        Self: Sized,
    {
        crate::quant_kernels::matmul_tensor(self, w, x, batch, y, policy, scale_buf);
    }

    /// Batched matrix-matrix product `Y = X A^T`:
    /// - `a`: `[rows, cols]` row-major weight matrix
    /// - `x`: `[batch, cols]` row-major input activations
    /// - `y`: `[batch, rows]` row-major output activations
    fn gemm(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], batch: usize, y: &mut [f32], policy: ExecutionPolicy);

    /// In-place `x[i] = exp(x[i])`.
    fn exp_inplace(&self, x: &mut [f32]);

    /// RMSNorm: `out[i] = x[i] * rsqrt(mean(x^2) + eps) * weight[i]`.
    fn rmsnorm(&self, x: &[f32], weight: &[f32], eps: f32, out: &mut [f32], policy: ExecutionPolicy) {
        let msq = match policy {
            ExecutionPolicy::ParityStrict => mean_sq(x),
            ExecutionPolicy::Fast => self.dot(x, x, policy) / x.len().max(1) as f32,
        };
        let inv = 1.0 / (msq + eps).sqrt();
        for ((o, &v), &g) in out.iter_mut().zip(x).zip(weight) {
            *o = v * inv * g;
        }
    }

    /// Numerically stable in-place softmax.
    fn softmax_inplace(&self, x: &mut [f32]) {
        if x.is_empty() {
            return;
        }
        let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        for v in x.iter_mut() {
            *v -= m;
        }
        self.exp_inplace(x);
        let s: f32 = x.iter().sum();
        let inv = 1.0 / s;
        for v in x.iter_mut() {
            *v *= inv;
        }
    }

    /// In-place SwiGLU gate: `gate[i] = silu(gate[i]) * up[i]`.
    fn silu_mul_inplace(&self, gate: &mut [f32], up: &[f32]) {
        for (g, &u) in gate.iter_mut().zip(up) {
            let z = *g;
            *g = z / (1.0 + (-z).exp()) * u;
        }
    }

    /// In-place squared ReLU: `x[i] = max(x[i], 0)^2`.
    fn relu2_inplace(&self, x: &mut [f32]) {
        for v in x.iter_mut() {
            let p = v.max(0.0);
            *v = p * p;
        }
    }

    /// In-place rotary position embedding across all heads packed in `x` (`[n_heads * head_dim]`).
    fn rope_inplace(&self, x: &mut [f32], head_dim: usize, cos: &[f32], sin: &[f32], style: RopeStyle) {
        let half = cos.len().min(sin.len());
        match style {
            RopeStyle::Interleaved => {
                for head in x.chunks_exact_mut(head_dim) {
                    for j in 0..half {
                        let (a, b) = (head[2 * j], head[2 * j + 1]);
                        head[2 * j] = a * cos[j] - b * sin[j];
                        head[2 * j + 1] = a * sin[j] + b * cos[j];
                    }
                }
            }
            RopeStyle::HalfSplit => {
                for head in x.chunks_exact_mut(head_dim) {
                    for j in 0..half {
                        let (a, b) = (head[j], head[j + half]);
                        head[j] = a * cos[j] - b * sin[j];
                        head[j + half] = a * sin[j] + b * cos[j];
                    }
                }
            }
        }
    }
}

// ---- Apple Accelerate FFI (macOS + `accelerate` feature) ---------------------------------

#[cfg(all(target_os = "macos", feature = "accelerate"))]
mod accel {
    use std::os::raw::c_int;

    const ROW_MAJOR: c_int = 101;
    const NO_TRANS: c_int = 111;
    const TRANS: c_int = 112;

    #[link(name = "Accelerate", kind = "framework")]
    extern "C" {
        fn cblas_sgemv(
            order: c_int,
            trans: c_int,
            m: c_int,
            n: c_int,
            alpha: f32,
            a: *const f32,
            lda: c_int,
            x: *const f32,
            incx: c_int,
            beta: f32,
            y: *mut f32,
            incy: c_int,
        );
        fn cblas_sgemm(
            order: c_int,
            transa: c_int,
            transb: c_int,
            m: c_int,
            n: c_int,
            k: c_int,
            alpha: f32,
            a: *const f32,
            lda: c_int,
            b: *const f32,
            ldb: c_int,
            beta: f32,
            c: *mut f32,
            ldc: c_int,
        );
        fn cblas_sdot(n: c_int, x: *const f32, incx: c_int, y: *const f32, incy: c_int) -> f32;
        fn vvexpf(y: *mut f32, x: *const f32, n: *const c_int);
    }

    pub fn gemv(a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32]) {
        assert!(a.len() >= rows * cols && x.len() >= cols && y.len() >= rows);
        if rows == 0 || cols == 0 {
            y[..rows].fill(0.0);
            return;
        }
        unsafe {
            cblas_sgemv(ROW_MAJOR, NO_TRANS, rows as c_int, cols as c_int, 1.0, a.as_ptr(), cols as c_int, x.as_ptr(), 1, 0.0, y.as_mut_ptr(), 1);
        }
    }

    pub fn gemv_t(a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32]) {
        assert!(a.len() >= rows * cols && x.len() >= rows && y.len() >= cols);
        if rows == 0 || cols == 0 {
            y[..cols].fill(0.0);
            return;
        }
        unsafe {
            cblas_sgemv(ROW_MAJOR, TRANS, rows as c_int, cols as c_int, 1.0, a.as_ptr(), cols as c_int, x.as_ptr(), 1, 0.0, y.as_mut_ptr(), 1);
        }
    }

    pub fn gemv_t_accum(a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32]) {
        assert!(a.len() >= rows * cols && x.len() >= rows && y.len() >= cols);
        if rows == 0 || cols == 0 {
            return;
        }
        unsafe {
            cblas_sgemv(ROW_MAJOR, TRANS, rows as c_int, cols as c_int, 1.0, a.as_ptr(), cols as c_int, x.as_ptr(), 1, 1.0, y.as_mut_ptr(), 1);
        }
    }

    pub fn gemm(a: &[f32], rows: usize, cols: usize, x: &[f32], batch: usize, y: &mut [f32]) {
        assert!(a.len() >= rows * cols && x.len() >= batch * cols && y.len() >= batch * rows);
        if batch == 0 || rows == 0 || cols == 0 {
            y[..batch * rows].fill(0.0);
            return;
        }
        // Apple Accelerate's cblas_sgemm hits a skinny-M dispatch/packing cliff for batch <= 3
        // when N (rows) is large; calling cblas_sgemv directly avoids packing and runs ~3x faster.
        if batch <= 3 {
            for b in 0..batch {
                gemv(a, rows, cols, &x[b * cols..(b + 1) * cols], &mut y[b * rows..(b + 1) * rows]);
            }
            return;
        }
        // Y [batch, rows] = X [batch, cols] * A^T [cols, rows]
        unsafe {
            cblas_sgemm(
                ROW_MAJOR,
                NO_TRANS,
                TRANS,
                batch as c_int,
                rows as c_int,
                cols as c_int,
                1.0,
                x.as_ptr(),
                cols as c_int,
                a.as_ptr(),
                cols as c_int,
                0.0,
                y.as_mut_ptr(),
                rows as c_int,
            );
        }
    }

    pub fn dot(x: &[f32], y: &[f32]) -> f32 {
        let n = x.len().min(y.len());
        if n == 0 {
            return 0.0;
        }
        unsafe { cblas_sdot(n as c_int, x.as_ptr(), 1, y.as_ptr(), 1) }
    }

    pub fn exp_inplace(x: &mut [f32]) {
        if x.is_empty() {
            return;
        }
        let n = x.len() as c_int;
        unsafe { vvexpf(x.as_mut_ptr(), x.as_ptr(), &n) }
    }
}

// ---- Portable SIMD CPU Kernels (ARM64 NEON / x86_64 AVX2+FMA / WASM SIMD128 / Scalar) ---

pub mod simd {
    #[inline]
    pub fn dot_f64(x: &[f32], y: &[f32]) -> f32 {
        let n = x.len().min(y.len());
        let mut a0 = 0f64;
        let mut a1 = 0f64;
        let mut a2 = 0f64;
        let mut a3 = 0f64;
        let chunks = n / 4;
        for c in 0..chunks {
            let b = c * 4;
            a0 += (x[b] as f64) * (y[b] as f64);
            a1 += (x[b + 1] as f64) * (y[b + 1] as f64);
            a2 += (x[b + 2] as f64) * (y[b + 2] as f64);
            a3 += (x[b + 3] as f64) * (y[b + 3] as f64);
        }
        let mut s = (a0 + a1) + (a2 + a3);
        for i in chunks * 4..n {
            s += (x[i] as f64) * (y[i] as f64);
        }
        s as f32
    }

    pub fn gemv_t_f64(a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32]) {
        let mut acc = vec![0f64; cols];
        for r in 0..rows {
            let xr = x[r] as f64;
            if xr != 0.0 {
                let row = &a[r * cols..(r + 1) * cols];
                for c in 0..cols {
                    acc[c] += xr * (row[c] as f64);
                }
            }
        }
        for c in 0..cols {
            y[c] = acc[c] as f32;
        }
    }

    #[inline]
    pub fn dot_scalar(x: &[f32], y: &[f32]) -> f32 {
        let n = x.len().min(y.len());
        let mut acc = [0f32; 8];
        let chunks = n / 8;
        for c in 0..chunks {
            let base = c * 8;
            for j in 0..8 {
                acc[j] += x[base + j] * y[base + j];
            }
        }
        let mut s = (acc[0] + acc[1]) + (acc[2] + acc[3]) + (acc[4] + acc[5]) + (acc[6] + acc[7]);
        for i in chunks * 8..n {
            s += x[i] * y[i];
        }
        s
    }

    #[cfg(target_arch = "aarch64")]
    #[inline]
    unsafe fn dot_neon(x: &[f32], y: &[f32]) -> f32 {
        use std::arch::aarch64::*;
        let n = x.len().min(y.len());
        let xp = x.as_ptr();
        let yp = y.as_ptr();
        let mut a0 = vdupq_n_f32(0.0);
        let mut a1 = vdupq_n_f32(0.0);
        let mut a2 = vdupq_n_f32(0.0);
        let mut a3 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        while i + 16 <= n {
            a0 = vfmaq_f32(a0, vld1q_f32(xp.add(i)), vld1q_f32(yp.add(i)));
            a1 = vfmaq_f32(a1, vld1q_f32(xp.add(i + 4)), vld1q_f32(yp.add(i + 4)));
            a2 = vfmaq_f32(a2, vld1q_f32(xp.add(i + 8)), vld1q_f32(yp.add(i + 8)));
            a3 = vfmaq_f32(a3, vld1q_f32(xp.add(i + 12)), vld1q_f32(yp.add(i + 12)));
            i += 16;
        }
        while i + 4 <= n {
            a0 = vfmaq_f32(a0, vld1q_f32(xp.add(i)), vld1q_f32(yp.add(i)));
            i += 4;
        }
        let sum_vec = vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3));
        let mut s = vaddvq_f32(sum_vec);
        while i < n {
            s += *xp.add(i) * *yp.add(i);
            i += 1;
        }
        s
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_avx2_fma(x: &[f32], y: &[f32]) -> f32 {
        use std::arch::x86_64::*;
        let n = x.len().min(y.len());
        let xp = x.as_ptr();
        let yp = y.as_ptr();
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 32 <= n {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(xp.add(i)), _mm256_loadu_ps(yp.add(i)), a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(xp.add(i + 8)), _mm256_loadu_ps(yp.add(i + 8)), a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(xp.add(i + 16)), _mm256_loadu_ps(yp.add(i + 16)), a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(xp.add(i + 24)), _mm256_loadu_ps(yp.add(i + 24)), a3);
            i += 32;
        }
        while i + 8 <= n {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(xp.add(i)), _mm256_loadu_ps(yp.add(i)), a0);
            i += 8;
        }
        let sum256 = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
        let lo = _mm256_castps256_ps128(sum256);
        let hi = _mm256_extractf128_ps(sum256, 1);
        let sum128 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(sum128);
        let sums = _mm_add_ps(sum128, shuf);
        let shuf2 = _mm_movehl_ps(shuf, sums);
        let mut s = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
        while i < n {
            s += *xp.add(i) * *yp.add(i);
            i += 1;
        }
        s
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    #[inline]
    unsafe fn dot_wasm_simd(x: &[f32], y: &[f32]) -> f32 {
        use std::arch::wasm32::*;
        let n = x.len().min(y.len());
        let xp = x.as_ptr();
        let yp = y.as_ptr();
        let mut a0 = f32x4_splat(0.0);
        let mut a1 = f32x4_splat(0.0);
        let mut i = 0usize;
        while i + 8 <= n {
            let vx0 = v128_load(xp.add(i) as *const v128);
            let vy0 = v128_load(yp.add(i) as *const v128);
            let vx1 = v128_load(xp.add(i + 4) as *const v128);
            let vy1 = v128_load(yp.add(i + 4) as *const v128);
            a0 = f32x4_add(a0, f32x4_mul(vx0, vy0));
            a1 = f32x4_add(a1, f32x4_mul(vx1, vy1));
            i += 8;
        }
        let sum = f32x4_add(a0, a1);
        let mut s = f32x4_extract_lane::<0>(sum) + f32x4_extract_lane::<1>(sum) + f32x4_extract_lane::<2>(sum) + f32x4_extract_lane::<3>(sum);
        while i < n {
            s += *xp.add(i) * *yp.add(i);
            i += 1;
        }
        s
    }

    /// Best SIMD dot product available on the active CPU architecture.
    #[inline]
    pub fn dot(x: &[f32], y: &[f32]) -> f32 {
        #[cfg(target_arch = "aarch64")]
        {
            return unsafe { dot_neon(x, y) };
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                return unsafe { dot_avx2_fma(x, y) };
            }
            return dot_scalar(x, y);
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            return unsafe { dot_wasm_simd(x, y) };
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128"))))]
        {
            dot_scalar(x, y)
        }
    }

    #[inline]
    pub fn axpy(y: &mut [f32], alpha: f32, x: &[f32]) {
        if alpha == 0.0 {
            return;
        }
        for (yc, &xc) in y.iter_mut().zip(x) {
            *yc += alpha * xc;
        }
    }

    pub fn gemv_slice(a: &[f32], cols: usize, x: &[f32], y: &mut [f32]) {
        let x = &x[..cols];
        for (r, out) in y.iter_mut().enumerate() {
            let row = &a[r * cols..(r + 1) * cols];
            *out = dot(row, x);
        }
    }

    pub fn gemv_t_serial(a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32]) {
        y[..cols].fill(0.0);
        gemv_t_accum_serial(a, rows, cols, x, y);
    }

    pub fn gemv_t_accum_serial(a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32]) {
        for r in 0..rows {
            let xr = x[r];
            if xr != 0.0 {
                axpy(&mut y[..cols], xr, &a[r * cols..(r + 1) * cols]);
            }
        }
    }

    /// Tiled 4-batch micro-kernel reusing each weight row across 4 tokens in L1 cache.
    pub fn gemm_rows(a: &[f32], rows: usize, cols: usize, x: &[f32], batch: usize, y: &mut [f32]) {
        let mut b = 0usize;
        while b + 4 <= batch {
            let x0 = &x[b * cols..(b + 1) * cols];
            let x1 = &x[(b + 1) * cols..(b + 2) * cols];
            let x2 = &x[(b + 2) * cols..(b + 3) * cols];
            let x3 = &x[(b + 3) * cols..(b + 4) * cols];
            for r in 0..rows {
                let w = &a[r * cols..(r + 1) * cols];
                y[b * rows + r] = dot(w, x0);
                y[(b + 1) * rows + r] = dot(w, x1);
                y[(b + 2) * rows + r] = dot(w, x2);
                y[(b + 3) * rows + r] = dot(w, x3);
            }
            b += 4;
        }
        while b < batch {
            let xb = &x[b * cols..(b + 1) * cols];
            let yb = &mut y[b * rows..(b + 1) * rows];
            gemv_slice(a, cols, xb, yb);
            b += 1;
        }
    }

    pub fn exp_inplace(x: &mut [f32]) {
        for v in x {
            *v = v.exp();
        }
    }
}

// ---- CpuBackend --------------------------------------------------------------------------

/// Minimum MACs before spawning `std::thread::scope` workers in portable CPU mode.
#[cfg(all(not(target_arch = "wasm32"), feature = "threads"))]
const PARALLEL_MAC_THRESHOLD: usize = 262_144;

/// Tier 1 pure-Rust CPU backend (Accelerate on macOS when enabled, else portable SIMD + optional threads).
#[derive(Debug, Clone, Copy)]
pub struct CpuBackend {
    #[allow(dead_code)]
    use_accelerate: bool,
    #[allow(dead_code)]
    max_threads: usize,
}

impl CpuBackend {
    /// Best native CPU configuration for this host.
    ///
    /// Set `TACHIBANA_PORTABLE_CPU=1` (or `true`/`yes`) to bypass Apple Accelerate on macOS
    /// and exercise the portable CPU path used on Linux/Windows.
    pub fn native() -> Self {
        let max_threads = Self::host_threads();
        let force_portable = std::env::var("TACHIBANA_PORTABLE_CPU")
            .ok()
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
            .unwrap_or(false);
        Self { use_accelerate: cfg!(all(target_os = "macos", feature = "accelerate")) && !force_portable, max_threads }
    }

    /// Forces the pure-Rust portable SIMD implementation (bypassing Apple Accelerate even on macOS).
    /// Useful for cross-backend numerical parity verification and portable benchmarking.
    pub fn portable_simd() -> Self {
        Self { use_accelerate: false, max_threads: Self::host_threads() }
    }

    /// Configures the worker cap for multi-threaded portable CPU kernels (`1` forces serial).
    pub fn with_threads(mut self, threads: usize) -> Self {
        self.max_threads = threads.max(1);
        self
    }

    fn host_threads() -> usize {
        #[cfg(all(not(target_arch = "wasm32"), feature = "threads"))]
        {
            std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(8)
        }
        #[cfg(not(all(not(target_arch = "wasm32"), feature = "threads")))]
        {
            1
        }
    }
}

impl Default for CpuBackend {
    fn default() -> Self {
        Self::native()
    }
}

impl ComputeBackend for CpuBackend {
    fn name(&self) -> &'static str {
        #[cfg(all(target_os = "macos", feature = "accelerate"))]
        if self.use_accelerate {
            return "cpu-accelerate";
        }
        #[cfg(target_arch = "aarch64")]
        {
            "cpu-neon"
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                "cpu-avx2-fma"
            } else {
                "cpu-scalar"
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            "wasm-simd128"
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128"))))]
        {
            "cpu-scalar"
        }
    }

    fn device_kind(&self) -> DeviceKind {
        #[cfg(target_arch = "wasm32")]
        {
            DeviceKind::Wasm
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            DeviceKind::Cpu
        }
    }

    fn dot(&self, x: &[f32], y: &[f32], policy: ExecutionPolicy) -> f32 {
        #[cfg(all(target_os = "macos", feature = "accelerate"))]
        if self.use_accelerate {
            return accel::dot(x, y);
        }
        if policy == ExecutionPolicy::ParityStrict {
            simd::dot_f64(x, y)
        } else {
            simd::dot(x, y)
        }
    }

    fn gemv(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32], policy: ExecutionPolicy) {
        assert!(a.len() >= rows * cols && x.len() >= cols && y.len() >= rows);
        if rows == 0 || cols == 0 {
            y[..rows].fill(0.0);
            return;
        }
        #[cfg(all(target_os = "macos", feature = "accelerate"))]
        if self.use_accelerate {
            accel::gemv(a, rows, cols, x, y);
            return;
        }

        if policy == ExecutionPolicy::ParityStrict {
            for r in 0..rows {
                y[r] = simd::dot_f64(&a[r * cols..(r + 1) * cols], &x[..cols]);
            }
            return;
        }

        #[cfg(all(not(target_arch = "wasm32"), feature = "threads"))]
        if self.max_threads > 1 && rows >= 64 && rows.saturating_mul(cols) >= PARALLEL_MAC_THRESHOLD {
            let n_threads = self.max_threads.min(rows / 16).max(1);
            let chunk_rows = rows.div_ceil(n_threads);
            std::thread::scope(|s| {
                for (t_idx, y_chunk) in y[..rows].chunks_mut(chunk_rows).enumerate() {
                    let r0 = t_idx * chunk_rows;
                    let r_len = y_chunk.len();
                    let a_chunk = &a[r0 * cols..(r0 + r_len) * cols];
                    s.spawn(move || {
                        simd::gemv_slice(a_chunk, cols, x, y_chunk);
                    });
                }
            });
            return;
        }

        simd::gemv_slice(a, cols, x, &mut y[..rows]);
    }

    fn gemv_t(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32], policy: ExecutionPolicy) {
        assert!(a.len() >= rows * cols && x.len() >= rows && y.len() >= cols);
        if rows == 0 || cols == 0 {
            y[..cols].fill(0.0);
            return;
        }
        #[cfg(all(target_os = "macos", feature = "accelerate"))]
        if self.use_accelerate {
            accel::gemv_t(a, rows, cols, x, y);
            return;
        }
        if policy == ExecutionPolicy::ParityStrict {
            simd::gemv_t_f64(a, rows, cols, x, y);
            return;
        }
        simd::gemv_t_serial(a, rows, cols, x, y);
    }

    fn gemv_t_accum(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32], _policy: ExecutionPolicy) {
        assert!(a.len() >= rows * cols && x.len() >= rows && y.len() >= cols);
        if rows == 0 || cols == 0 {
            return;
        }
        #[cfg(all(target_os = "macos", feature = "accelerate"))]
        if self.use_accelerate {
            accel::gemv_t_accum(a, rows, cols, x, y);
            return;
        }
        simd::gemv_t_accum_serial(a, rows, cols, x, y);
    }

    fn gemm(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], batch: usize, y: &mut [f32], policy: ExecutionPolicy) {
        assert!(a.len() >= rows * cols && x.len() >= batch * cols && y.len() >= batch * rows);
        if batch == 0 || rows == 0 || cols == 0 {
            y[..batch * rows].fill(0.0);
            return;
        }
        if batch == 1 {
            self.gemv(a, rows, cols, &x[..cols], &mut y[..rows], policy);
            return;
        }
        #[cfg(all(target_os = "macos", feature = "accelerate"))]
        if self.use_accelerate {
            accel::gemm(a, rows, cols, x, batch, y);
            return;
        }

        #[cfg(all(not(target_arch = "wasm32"), feature = "threads"))]
        if policy == ExecutionPolicy::Fast && self.max_threads > 1 && batch >= 4 && batch.saturating_mul(rows).saturating_mul(cols) >= PARALLEL_MAC_THRESHOLD {
            let n_threads = self.max_threads.min(batch / 2).max(1);
            let chunk_b = batch.div_ceil(n_threads);
            std::thread::scope(|s| {
                for (t_idx, y_chunk) in y[..batch * rows].chunks_mut(chunk_b * rows).enumerate() {
                    let b0 = t_idx * chunk_b;
                    let b_len = y_chunk.len() / rows;
                    let x_chunk = &x[b0 * cols..(b0 + b_len) * cols];
                    s.spawn(move || {
                        simd::gemm_rows(a, rows, cols, x_chunk, b_len, y_chunk);
                    });
                }
            });
            return;
        }

        simd::gemm_rows(a, rows, cols, x, batch, y);
    }

    fn exp_inplace(&self, x: &mut [f32]) {
        #[cfg(all(target_os = "macos", feature = "accelerate"))]
        if self.use_accelerate {
            accel::exp_inplace(x);
            return;
        }
        simd::exp_inplace(x);
    }
}

/// Process-wide default Tier 1 compute backend singleton.
pub fn default_backend() -> Arc<dyn ComputeBackend> {
    static DEFAULT: OnceLock<Arc<dyn ComputeBackend>> = OnceLock::new();
    DEFAULT.get_or_init(|| Arc::new(CpuBackend::native())).clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det_vec(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(747796405).wrapping_add(2891336453);
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((s >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn portable_simd_matches_native_for_dot_gemv_gemv_t_and_gemm() {
        let native = CpuBackend::native();
        let portable = CpuBackend::portable_simd();
        let (rows, cols, batch) = (131, 97, 11);
        let a = det_vec(rows * cols, 1);
        let x = det_vec(cols, 2);
        let xt = det_vec(rows, 3);
        let xb = det_vec(batch * cols, 4);

        // dot
        let d_nat = native.dot(&x, &a[..cols], ExecutionPolicy::Fast);
        let d_sim = portable.dot(&x, &a[..cols], ExecutionPolicy::Fast);
        assert!((d_nat - d_sim).abs() < 1e-4, "dot mismatch: {d_nat} vs {d_sim}");

        // gemv
        let (mut y_nat, mut y_sim) = (vec![0f32; rows], vec![0f32; rows]);
        native.gemv(&a, rows, cols, &x, &mut y_nat, ExecutionPolicy::Fast);
        portable.gemv(&a, rows, cols, &x, &mut y_sim, ExecutionPolicy::Fast);
        for (i, (u, v)) in y_nat.iter().zip(&y_sim).enumerate() {
            assert!((u - v).abs() < 1e-4, "gemv[{i}]: {u} vs {v}");
        }

        // gemv_t
        let (mut yt_nat, mut yt_sim) = (vec![0f32; cols], vec![0f32; cols]);
        native.gemv_t(&a, rows, cols, &xt, &mut yt_nat, ExecutionPolicy::Fast);
        portable.gemv_t(&a, rows, cols, &xt, &mut yt_sim, ExecutionPolicy::Fast);
        for (i, (u, v)) in yt_nat.iter().zip(&yt_sim).enumerate() {
            assert!((u - v).abs() < 1e-4, "gemv_t[{i}]: {u} vs {v}");
        }

        // gemm vs looped gemv
        let (mut g_nat, mut g_sim) = (vec![0f32; batch * rows], vec![0f32; batch * rows]);
        native.gemm(&a, rows, cols, &xb, batch, &mut g_nat, ExecutionPolicy::Fast);
        portable.gemm(&a, rows, cols, &xb, batch, &mut g_sim, ExecutionPolicy::Fast);
        for b in 0..batch {
            let mut ref_row = vec![0f32; rows];
            portable.gemv(&a, rows, cols, &xb[b * cols..(b + 1) * cols], &mut ref_row, ExecutionPolicy::ParityStrict);
            for r in 0..rows {
                let idx = b * rows + r;
                assert!((g_nat[idx] - ref_row[r]).abs() < 1e-4, "gemm native[{b},{r}]");
                assert!((g_sim[idx] - ref_row[r]).abs() < 1e-4, "gemm simd[{b},{r}]");
            }
        }
    }

    #[test]
    fn rope_interleaved_and_half_split_preserve_norm() {
        let b = CpuBackend::portable_simd();
        let cos = vec![0.6f32, 0.8];
        let sin = vec![0.8f32, -0.6];
        for style in [RopeStyle::Interleaved, RopeStyle::HalfSplit] {
            let mut v = vec![1.0f32, -2.0, 0.5, 3.0, 0.25, -0.75, 1.5, -0.5];
            let norm_before: f32 = v.iter().map(|x| x * x).sum();
            b.rope_inplace(&mut v, 4, &cos, &sin, style);
            let norm_after: f32 = v.iter().map(|x| x * x).sum();
            assert!((norm_before - norm_after).abs() < 1e-4, "{style:?}: {norm_before} vs {norm_after}");
        }
    }
}
