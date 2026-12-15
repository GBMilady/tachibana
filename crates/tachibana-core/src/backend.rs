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
    Rocm,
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

    /// Batched matrix-matrix product `Y = X A^T` for ephemeral/scratch `a` buffers (e.g.
    /// tile-dequantized quantized slabs) that must not be inserted into GPU weight caches.
    fn gemm_ephemeral(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], batch: usize, y: &mut [f32], policy: ExecutionPolicy) {
        self.gemm(a, rows, cols, x, batch, y, policy);
    }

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
        if x.iter().any(|v| v.is_nan()) {
            x.fill(f32::NAN);
            return;
        }
        let max_v = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if max_v == f32::NEG_INFINITY {
            x.fill(1.0 / x.len() as f32);
            return;
        }
        for v in x.iter_mut() {
            *v -= max_v;
        }
        self.exp_inplace(x);
        let sum: f32 = x.iter().sum();
        if sum == 0.0 {
            x.fill(1.0 / x.len() as f32);
            return;
        }
        let inv = 1.0 / sum;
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
        // Apple Accelerate's cblas_sgemm hits a skinny-M dispatch/packing cliff for batch <= 6
        // when N (rows) is large; calling cblas_sgemv directly avoids packing and runs faster.
        if batch <= 6 {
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

    pub fn gemv_t_accum_f64(a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32]) {
        let mut acc: Vec<f64> = y[..cols].iter().map(|&v| v as f64).collect();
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

    #[cfg(target_arch = "aarch64")]
    #[inline]
    unsafe fn dot4_rows_neon(w0: &[f32], w1: &[f32], w2: &[f32], w3: &[f32], x: &[f32]) -> [f32; 4] {
        use std::arch::aarch64::*;
        let n = x.len();
        let xp = x.as_ptr();
        let p0 = w0.as_ptr();
        let p1 = w1.as_ptr();
        let p2 = w2.as_ptr();
        let p3 = w3.as_ptr();
        let (mut a0, mut a1, mut a2, mut a3) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        let (mut b0, mut b1, mut b2, mut b3) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        let mut i = 0usize;
        while i + 8 <= n {
            let xv0 = vld1q_f32(xp.add(i));
            let xv1 = vld1q_f32(xp.add(i + 4));
            a0 = vfmaq_f32(a0, vld1q_f32(p0.add(i)), xv0);
            b0 = vfmaq_f32(b0, vld1q_f32(p0.add(i + 4)), xv1);
            a1 = vfmaq_f32(a1, vld1q_f32(p1.add(i)), xv0);
            b1 = vfmaq_f32(b1, vld1q_f32(p1.add(i + 4)), xv1);
            a2 = vfmaq_f32(a2, vld1q_f32(p2.add(i)), xv0);
            b2 = vfmaq_f32(b2, vld1q_f32(p2.add(i + 4)), xv1);
            a3 = vfmaq_f32(a3, vld1q_f32(p3.add(i)), xv0);
            b3 = vfmaq_f32(b3, vld1q_f32(p3.add(i + 4)), xv1);
            i += 8;
        }
        while i + 4 <= n {
            let xv = vld1q_f32(xp.add(i));
            a0 = vfmaq_f32(a0, vld1q_f32(p0.add(i)), xv);
            a1 = vfmaq_f32(a1, vld1q_f32(p1.add(i)), xv);
            a2 = vfmaq_f32(a2, vld1q_f32(p2.add(i)), xv);
            a3 = vfmaq_f32(a3, vld1q_f32(p3.add(i)), xv);
            i += 4;
        }
        let mut out = [
            vaddvq_f32(vaddq_f32(a0, b0)),
            vaddvq_f32(vaddq_f32(a1, b1)),
            vaddvq_f32(vaddq_f32(a2, b2)),
            vaddvq_f32(vaddq_f32(a3, b3)),
        ];
        while i < n {
            let xv = *xp.add(i);
            out[0] += *p0.add(i) * xv;
            out[1] += *p1.add(i) * xv;
            out[2] += *p2.add(i) * xv;
            out[3] += *p3.add(i) * xv;
            i += 1;
        }
        out
    }

    /// 4-row × 4-batch register-blocked NEON FMA microkernel (16 NEON accumulators,
    /// 4× weight reuse and 4× activation reuse in registers!).
    #[cfg(target_arch = "aarch64")]
    #[inline]
    unsafe fn gemm_4x4_neon(
        w0: &[f32],
        w1: &[f32],
        w2: &[f32],
        w3: &[f32],
        x0: &[f32],
        x1: &[f32],
        x2: &[f32],
        x3: &[f32],
    ) -> [[f32; 4]; 4] {
        use std::arch::aarch64::*;
        let n = x0.len();
        let (pw0, pw1, pw2, pw3) = (w0.as_ptr(), w1.as_ptr(), w2.as_ptr(), w3.as_ptr());
        let (px0, px1, px2, px3) = (x0.as_ptr(), x1.as_ptr(), x2.as_ptr(), x3.as_ptr());
        let z = vdupq_n_f32(0.0);
        let (mut c00, mut c01, mut c02, mut c03) = (z, z, z, z);
        let (mut c10, mut c11, mut c12, mut c13) = (z, z, z, z);
        let (mut c20, mut c21, mut c22, mut c23) = (z, z, z, z);
        let (mut c30, mut c31, mut c32, mut c33) = (z, z, z, z);
        let mut i = 0usize;
        while i + 4 <= n {
            let vx0 = vld1q_f32(px0.add(i));
            let vx1 = vld1q_f32(px1.add(i));
            let vx2 = vld1q_f32(px2.add(i));
            let vx3 = vld1q_f32(px3.add(i));

            let vw0 = vld1q_f32(pw0.add(i));
            c00 = vfmaq_f32(c00, vw0, vx0);
            c01 = vfmaq_f32(c01, vw0, vx1);
            c02 = vfmaq_f32(c02, vw0, vx2);
            c03 = vfmaq_f32(c03, vw0, vx3);

            let vw1 = vld1q_f32(pw1.add(i));
            c10 = vfmaq_f32(c10, vw1, vx0);
            c11 = vfmaq_f32(c11, vw1, vx1);
            c12 = vfmaq_f32(c12, vw1, vx2);
            c13 = vfmaq_f32(c13, vw1, vx3);

            let vw2 = vld1q_f32(pw2.add(i));
            c20 = vfmaq_f32(c20, vw2, vx0);
            c21 = vfmaq_f32(c21, vw2, vx1);
            c22 = vfmaq_f32(c22, vw2, vx2);
            c23 = vfmaq_f32(c23, vw2, vx3);

            let vw3 = vld1q_f32(pw3.add(i));
            c30 = vfmaq_f32(c30, vw3, vx0);
            c31 = vfmaq_f32(c31, vw3, vx1);
            c32 = vfmaq_f32(c32, vw3, vx2);
            c33 = vfmaq_f32(c33, vw3, vx3);
            i += 4;
        }
        let mut out = [
            [vaddvq_f32(c00), vaddvq_f32(c01), vaddvq_f32(c02), vaddvq_f32(c03)],
            [vaddvq_f32(c10), vaddvq_f32(c11), vaddvq_f32(c12), vaddvq_f32(c13)],
            [vaddvq_f32(c20), vaddvq_f32(c21), vaddvq_f32(c22), vaddvq_f32(c23)],
            [vaddvq_f32(c30), vaddvq_f32(c31), vaddvq_f32(c32), vaddvq_f32(c33)],
        ];
        while i < n {
            let (xv0, xv1, xv2, xv3) = (*px0.add(i), *px1.add(i), *px2.add(i), *px3.add(i));
            for (r, pw) in [pw0, pw1, pw2, pw3].into_iter().enumerate() {
                let w = *pw.add(i);
                out[r][0] += w * xv0;
                out[r][1] += w * xv1;
                out[r][2] += w * xv2;
                out[r][3] += w * xv3;
            }
            i += 1;
        }
        out
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
        use std::arch::x86_64::*;
        let lo = _mm256_castps256_ps128(v);
        let hi = _mm256_extractf128_ps(v, 1);
        let sum128 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(sum128);
        let sums = _mm_add_ps(sum128, shuf);
        let shuf2 = _mm_movehl_ps(shuf, sums);
        _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot4_rows_avx2(w0: &[f32], w1: &[f32], w2: &[f32], w3: &[f32], x: &[f32]) -> [f32; 4] {
        use std::arch::x86_64::*;
        let n = x.len();
        let xp = x.as_ptr();
        let (p0, p1, p2, p3) = (w0.as_ptr(), w1.as_ptr(), w2.as_ptr(), w3.as_ptr());
        let z = _mm256_setzero_ps();
        let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
        let mut i = 0usize;
        while i + 8 <= n {
            let xv = _mm256_loadu_ps(xp.add(i));
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(p0.add(i)), xv, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(p1.add(i)), xv, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(p2.add(i)), xv, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(p3.add(i)), xv, a3);
            i += 8;
        }
        let mut out = [hsum256_ps(a0), hsum256_ps(a1), hsum256_ps(a2), hsum256_ps(a3)];
        while i < n {
            let xv = *xp.add(i);
            out[0] += *p0.add(i) * xv;
            out[1] += *p1.add(i) * xv;
            out[2] += *p2.add(i) * xv;
            out[3] += *p3.add(i) * xv;
            i += 1;
        }
        out
    }

    /// 3-row × 4-batch register-blocked AVX2+FMA microkernel (12 accumulators + 4 regs = 16 YMM).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn gemm_3x4_avx2(
        w0: &[f32],
        w1: &[f32],
        w2: &[f32],
        x0: &[f32],
        x1: &[f32],
        x2: &[f32],
        x3: &[f32],
    ) -> [[f32; 4]; 3] {
        use std::arch::x86_64::*;
        let n = x0.len();
        let (pw0, pw1, pw2) = (w0.as_ptr(), w1.as_ptr(), w2.as_ptr());
        let (px0, px1, px2, px3) = (x0.as_ptr(), x1.as_ptr(), x2.as_ptr(), x3.as_ptr());
        let z = _mm256_setzero_ps();
        let (mut c00, mut c01, mut c02, mut c03) = (z, z, z, z);
        let (mut c10, mut c11, mut c12, mut c13) = (z, z, z, z);
        let (mut c20, mut c21, mut c22, mut c23) = (z, z, z, z);
        let mut i = 0usize;
        while i + 8 <= n {
            let vx0 = _mm256_loadu_ps(px0.add(i));
            let vx1 = _mm256_loadu_ps(px1.add(i));
            let vx2 = _mm256_loadu_ps(px2.add(i));
            let vx3 = _mm256_loadu_ps(px3.add(i));

            let vw0 = _mm256_loadu_ps(pw0.add(i));
            c00 = _mm256_fmadd_ps(vw0, vx0, c00);
            c01 = _mm256_fmadd_ps(vw0, vx1, c01);
            c02 = _mm256_fmadd_ps(vw0, vx2, c02);
            c03 = _mm256_fmadd_ps(vw0, vx3, c03);

            let vw1 = _mm256_loadu_ps(pw1.add(i));
            c10 = _mm256_fmadd_ps(vw1, vx0, c10);
            c11 = _mm256_fmadd_ps(vw1, vx1, c11);
            c12 = _mm256_fmadd_ps(vw1, vx2, c12);
            c13 = _mm256_fmadd_ps(vw1, vx3, c13);

            let vw2 = _mm256_loadu_ps(pw2.add(i));
            c20 = _mm256_fmadd_ps(vw2, vx0, c20);
            c21 = _mm256_fmadd_ps(vw2, vx1, c21);
            c22 = _mm256_fmadd_ps(vw2, vx2, c22);
            c23 = _mm256_fmadd_ps(vw2, vx3, c23);
            i += 8;
        }
        let mut out = [
            [hsum256_ps(c00), hsum256_ps(c01), hsum256_ps(c02), hsum256_ps(c03)],
            [hsum256_ps(c10), hsum256_ps(c11), hsum256_ps(c12), hsum256_ps(c13)],
            [hsum256_ps(c20), hsum256_ps(c21), hsum256_ps(c22), hsum256_ps(c23)],
        ];
        while i < n {
            let (xv0, xv1, xv2, xv3) = (*px0.add(i), *px1.add(i), *px2.add(i), *px3.add(i));
            for (r, pw) in [pw0, pw1, pw2].into_iter().enumerate() {
                let w = *pw.add(i);
                out[r][0] += w * xv0;
                out[r][1] += w * xv1;
                out[r][2] += w * xv2;
                out[r][3] += w * xv3;
            }
            i += 1;
        }
        out
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn dot_avx512(x: &[f32], y: &[f32]) -> f32 {
        use std::arch::x86_64::*;
        let n = x.len().min(y.len());
        let (xp, yp) = (x.as_ptr(), y.as_ptr());
        let (mut a0, mut a1, mut a2, mut a3) = (_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps());
        let mut i = 0usize;
        while i + 64 <= n {
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(xp.add(i)), _mm512_loadu_ps(yp.add(i)), a0);
            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(xp.add(i + 16)), _mm512_loadu_ps(yp.add(i + 16)), a1);
            a2 = _mm512_fmadd_ps(_mm512_loadu_ps(xp.add(i + 32)), _mm512_loadu_ps(yp.add(i + 32)), a2);
            a3 = _mm512_fmadd_ps(_mm512_loadu_ps(xp.add(i + 48)), _mm512_loadu_ps(yp.add(i + 48)), a3);
            i += 64;
        }
        while i + 16 <= n {
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(xp.add(i)), _mm512_loadu_ps(yp.add(i)), a0);
            i += 16;
        }
        let sum = _mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3));
        let mut s = _mm512_reduce_add_ps(sum);
        while i < n {
            s += *xp.add(i) * *yp.add(i);
            i += 1;
        }
        s
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn gemm_4x4_avx512(
        w0: &[f32],
        w1: &[f32],
        w2: &[f32],
        w3: &[f32],
        x0: &[f32],
        x1: &[f32],
        x2: &[f32],
        x3: &[f32],
    ) -> [[f32; 4]; 4] {
        use std::arch::x86_64::*;
        let n = x0.len();
        let (pw0, pw1, pw2, pw3) = (w0.as_ptr(), w1.as_ptr(), w2.as_ptr(), w3.as_ptr());
        let (px0, px1, px2, px3) = (x0.as_ptr(), x1.as_ptr(), x2.as_ptr(), x3.as_ptr());
        let z = _mm512_setzero_ps();
        let (mut c00, mut c01, mut c02, mut c03) = (z, z, z, z);
        let (mut c10, mut c11, mut c12, mut c13) = (z, z, z, z);
        let (mut c20, mut c21, mut c22, mut c23) = (z, z, z, z);
        let (mut c30, mut c31, mut c32, mut c33) = (z, z, z, z);
        let mut i = 0usize;
        while i + 16 <= n {
            let vx0 = _mm512_loadu_ps(px0.add(i));
            let vx1 = _mm512_loadu_ps(px1.add(i));
            let vx2 = _mm512_loadu_ps(px2.add(i));
            let vx3 = _mm512_loadu_ps(px3.add(i));

            let vw0 = _mm512_loadu_ps(pw0.add(i));
            c00 = _mm512_fmadd_ps(vw0, vx0, c00);
            c01 = _mm512_fmadd_ps(vw0, vx1, c01);
            c02 = _mm512_fmadd_ps(vw0, vx2, c02);
            c03 = _mm512_fmadd_ps(vw0, vx3, c03);

            let vw1 = _mm512_loadu_ps(pw1.add(i));
            c10 = _mm512_fmadd_ps(vw1, vx0, c10);
            c11 = _mm512_fmadd_ps(vw1, vx1, c11);
            c12 = _mm512_fmadd_ps(vw1, vx2, c12);
            c13 = _mm512_fmadd_ps(vw1, vx3, c13);

            let vw2 = _mm512_loadu_ps(pw2.add(i));
            c20 = _mm512_fmadd_ps(vw2, vx0, c20);
            c21 = _mm512_fmadd_ps(vw2, vx1, c21);
            c22 = _mm512_fmadd_ps(vw2, vx2, c22);
            c23 = _mm512_fmadd_ps(vw2, vx3, c23);

            let vw3 = _mm512_loadu_ps(pw3.add(i));
            c30 = _mm512_fmadd_ps(vw3, vx0, c30);
            c31 = _mm512_fmadd_ps(vw3, vx1, c31);
            c32 = _mm512_fmadd_ps(vw3, vx2, c32);
            c33 = _mm512_fmadd_ps(vw3, vx3, c33);
            i += 16;
        }
        let mut out = [
            [_mm512_reduce_add_ps(c00), _mm512_reduce_add_ps(c01), _mm512_reduce_add_ps(c02), _mm512_reduce_add_ps(c03)],
            [_mm512_reduce_add_ps(c10), _mm512_reduce_add_ps(c11), _mm512_reduce_add_ps(c12), _mm512_reduce_add_ps(c13)],
            [_mm512_reduce_add_ps(c20), _mm512_reduce_add_ps(c21), _mm512_reduce_add_ps(c22), _mm512_reduce_add_ps(c23)],
            [_mm512_reduce_add_ps(c30), _mm512_reduce_add_ps(c31), _mm512_reduce_add_ps(c32), _mm512_reduce_add_ps(c33)],
        ];
        while i < n {
            let (xv0, xv1, xv2, xv3) = (*px0.add(i), *px1.add(i), *px2.add(i), *px3.add(i));
            for (r, pw) in [pw0, pw1, pw2, pw3].into_iter().enumerate() {
                let w = *pw.add(i);
                out[r][0] += w * xv0;
                out[r][1] += w * xv1;
                out[r][2] += w * xv2;
                out[r][3] += w * xv3;
            }
            i += 1;
        }
        out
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
            if std::is_x86_feature_detected!("avx512f") {
                return unsafe { dot_avx512(x, y) };
            }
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
        let n = y.len().min(x.len());
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let va = vdupq_n_f32(alpha);
            let yp = y.as_mut_ptr();
            let xp = x.as_ptr();
            let mut i = 0usize;
            while i + 16 <= n {
                vst1q_f32(yp.add(i), vfmaq_f32(vld1q_f32(yp.add(i)), vld1q_f32(xp.add(i)), va));
                vst1q_f32(yp.add(i + 4), vfmaq_f32(vld1q_f32(yp.add(i + 4)), vld1q_f32(xp.add(i + 4)), va));
                vst1q_f32(yp.add(i + 8), vfmaq_f32(vld1q_f32(yp.add(i + 8)), vld1q_f32(xp.add(i + 8)), va));
                vst1q_f32(yp.add(i + 12), vfmaq_f32(vld1q_f32(yp.add(i + 12)), vld1q_f32(xp.add(i + 12)), va));
                i += 16;
            }
            while i + 4 <= n {
                vst1q_f32(yp.add(i), vfmaq_f32(vld1q_f32(yp.add(i)), vld1q_f32(xp.add(i)), va));
                i += 4;
            }
            while i < n {
                *yp.add(i) += alpha * *xp.add(i);
                i += 1;
            }
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            #[target_feature(enable = "avx2,fma")]
            unsafe fn axpy_avx2(y: &mut [f32], alpha: f32, x: &[f32], n: usize) {
                use std::arch::x86_64::*;
                let va = _mm256_set1_ps(alpha);
                let yp = y.as_mut_ptr();
                let xp = x.as_ptr();
                let mut i = 0usize;
                while i + 16 <= n {
                    _mm256_storeu_ps(yp.add(i), _mm256_fmadd_ps(_mm256_loadu_ps(xp.add(i)), va, _mm256_loadu_ps(yp.add(i))));
                    _mm256_storeu_ps(yp.add(i + 8), _mm256_fmadd_ps(_mm256_loadu_ps(xp.add(i + 8)), va, _mm256_loadu_ps(yp.add(i + 8))));
                    i += 16;
                }
                while i + 8 <= n {
                    _mm256_storeu_ps(yp.add(i), _mm256_fmadd_ps(_mm256_loadu_ps(xp.add(i)), va, _mm256_loadu_ps(yp.add(i))));
                    i += 8;
                }
                while i < n {
                    *yp.add(i) += alpha * *xp.add(i);
                    i += 1;
                }
            }
            unsafe { axpy_avx2(y, alpha, x, n) };
            return;
        }
        #[allow(unreachable_code)]
        for (yc, &xc) in y[..n].iter_mut().zip(&x[..n]) {
            *yc += alpha * xc;
        }
    }

    pub fn gemv_slice(a: &[f32], cols: usize, x: &[f32], y: &mut [f32]) {
        let x = &x[..cols];
        let rows = y.len();
        let mut r = 0usize;
        #[cfg(target_arch = "aarch64")]
        while r + 4 <= rows {
            let res = unsafe {
                dot4_rows_neon(
                    &a[r * cols..(r + 1) * cols],
                    &a[(r + 1) * cols..(r + 2) * cols],
                    &a[(r + 2) * cols..(r + 3) * cols],
                    &a[(r + 3) * cols..(r + 4) * cols],
                    x,
                )
            };
            y[r..r + 4].copy_from_slice(&res);
            r += 4;
        }
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            while r + 4 <= rows {
                let res = unsafe {
                    dot4_rows_avx2(
                        &a[r * cols..(r + 1) * cols],
                        &a[(r + 1) * cols..(r + 2) * cols],
                        &a[(r + 2) * cols..(r + 3) * cols],
                        &a[(r + 3) * cols..(r + 4) * cols],
                        x,
                    )
                };
                y[r..r + 4].copy_from_slice(&res);
                r += 4;
            }
        }
        while r < rows {
            let row = &a[r * cols..(r + 1) * cols];
            y[r] = dot(row, x);
            r += 1;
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

    /// Register-blocked FMA GEMM micro-kernel (`4×4` NEON / AVX-512, `3×4` AVX2+FMA) reusing
    /// each weight row and activation vector simultaneously in SIMD registers.
    pub fn gemm_rows(a: &[f32], rows: usize, cols: usize, x: &[f32], batch: usize, y: &mut [f32]) {
        let mut b = 0usize;
        while b + 4 <= batch {
            let x0 = &x[b * cols..(b + 1) * cols];
            let x1 = &x[(b + 1) * cols..(b + 2) * cols];
            let x2 = &x[(b + 2) * cols..(b + 3) * cols];
            let x3 = &x[(b + 3) * cols..(b + 4) * cols];
            let mut r = 0usize;

            #[cfg(target_arch = "aarch64")]
            while r + 4 <= rows {
                let block = unsafe {
                    gemm_4x4_neon(
                        &a[r * cols..(r + 1) * cols],
                        &a[(r + 1) * cols..(r + 2) * cols],
                        &a[(r + 2) * cols..(r + 3) * cols],
                        &a[(r + 3) * cols..(r + 4) * cols],
                        x0,
                        x1,
                        x2,
                        x3,
                    )
                };
                for dr in 0..4 {
                    y[b * rows + r + dr] = block[dr][0];
                    y[(b + 1) * rows + r + dr] = block[dr][1];
                    y[(b + 2) * rows + r + dr] = block[dr][2];
                    y[(b + 3) * rows + r + dr] = block[dr][3];
                }
                r += 4;
            }

            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx512f") {
                while r + 4 <= rows {
                    let block = unsafe {
                        gemm_4x4_avx512(
                            &a[r * cols..(r + 1) * cols],
                            &a[(r + 1) * cols..(r + 2) * cols],
                            &a[(r + 2) * cols..(r + 3) * cols],
                            &a[(r + 3) * cols..(r + 4) * cols],
                            x0,
                            x1,
                            x2,
                            x3,
                        )
                    };
                    for dr in 0..4 {
                        y[b * rows + r + dr] = block[dr][0];
                        y[(b + 1) * rows + r + dr] = block[dr][1];
                        y[(b + 2) * rows + r + dr] = block[dr][2];
                        y[(b + 3) * rows + r + dr] = block[dr][3];
                    }
                    r += 4;
                }
            } else if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                while r + 3 <= rows {
                    let block = unsafe {
                        gemm_3x4_avx2(
                            &a[r * cols..(r + 1) * cols],
                            &a[(r + 1) * cols..(r + 2) * cols],
                            &a[(r + 2) * cols..(r + 3) * cols],
                            x0,
                            x1,
                            x2,
                            x3,
                        )
                    };
                    for dr in 0..3 {
                        y[b * rows + r + dr] = block[dr][0];
                        y[(b + 1) * rows + r + dr] = block[dr][1];
                        y[(b + 2) * rows + r + dr] = block[dr][2];
                        y[(b + 3) * rows + r + dr] = block[dr][3];
                    }
                    r += 3;
                }
            }

            while r < rows {
                let w = &a[r * cols..(r + 1) * cols];
                y[b * rows + r] = dot(w, x0);
                y[(b + 1) * rows + r] = dot(w, x1);
                y[(b + 2) * rows + r] = dot(w, x2);
                y[(b + 3) * rows + r] = dot(w, x3);
                r += 1;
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

/// Minimum MACs before dispatching to the persistent `WorkPool` in portable CPU mode.
#[cfg(all(not(target_arch = "wasm32"), feature = "threads"))]
const PARALLEL_GEMV_MAC_THRESHOLD: usize = 393_216;
#[cfg(all(not(target_arch = "wasm32"), feature = "threads"))]
const PARALLEL_GEMM_MAC_THRESHOLD: usize = 65_536;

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
            if std::is_x86_feature_detected!("avx512f") {
                "cpu-avx512"
            } else if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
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
        if self.use_accelerate && policy != ExecutionPolicy::ParityStrict {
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
        if self.use_accelerate && policy != ExecutionPolicy::ParityStrict {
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
        if self.max_threads > 1 && rows >= 32 && rows.saturating_mul(cols) >= PARALLEL_GEMV_MAC_THRESHOLD {
            let n_threads = self.max_threads.min(rows / 16).max(1);
            let chunk_rows = rows.div_ceil(n_threads);
            let n_chunks = rows.div_ceil(chunk_rows);
            let y_ptr = y.as_mut_ptr() as usize;
            crate::pool::WorkPool::global().parallel_for(n_chunks, n_threads, |c| {
                let r0 = c * chunk_rows;
                let r_end = (r0 + chunk_rows).min(rows);
                let r_len = r_end - r0;
                let a_chunk = &a[r0 * cols..r_end * cols];
                let y_chunk = unsafe { std::slice::from_raw_parts_mut((y_ptr as *mut f32).add(r0), r_len) };
                simd::gemv_slice(a_chunk, cols, x, y_chunk);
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
        if self.use_accelerate && policy != ExecutionPolicy::ParityStrict {
            accel::gemv_t(a, rows, cols, x, y);
            return;
        }
        if policy == ExecutionPolicy::ParityStrict {
            simd::gemv_t_f64(a, rows, cols, x, y);
            return;
        }
        simd::gemv_t_serial(a, rows, cols, x, y);
    }

    fn gemv_t_accum(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32], policy: ExecutionPolicy) {
        assert!(a.len() >= rows * cols && x.len() >= rows && y.len() >= cols);
        if rows == 0 || cols == 0 {
            return;
        }
        #[cfg(all(target_os = "macos", feature = "accelerate"))]
        if self.use_accelerate && policy != ExecutionPolicy::ParityStrict {
            accel::gemv_t_accum(a, rows, cols, x, y);
            return;
        }
        if policy == ExecutionPolicy::ParityStrict {
            simd::gemv_t_accum_f64(a, rows, cols, x, y);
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
        if self.use_accelerate && policy != ExecutionPolicy::ParityStrict {
            accel::gemm(a, rows, cols, x, batch, y);
            return;
        }
        if policy == ExecutionPolicy::ParityStrict {
            for b in 0..batch {
                let xb = &x[b * cols..(b + 1) * cols];
                let yb = &mut y[b * rows..(b + 1) * rows];
                for r in 0..rows {
                    yb[r] = simd::dot_f64(&a[r * cols..(r + 1) * cols], xb);
                }
            }
            return;
        }

        #[cfg(all(not(target_arch = "wasm32"), feature = "threads"))]
        if policy == ExecutionPolicy::Fast && self.max_threads > 1 && batch >= 2 && batch.saturating_mul(rows).saturating_mul(cols) >= PARALLEL_GEMM_MAC_THRESHOLD {
            let n_threads = self.max_threads.min(batch.div_ceil(2)).max(1);
            let chunk_b = batch.div_ceil(n_threads);
            let n_chunks = batch.div_ceil(chunk_b);
            let y_ptr = y.as_mut_ptr() as usize;
            crate::pool::WorkPool::global().parallel_for(n_chunks, n_threads, |c| {
                let b0 = c * chunk_b;
                let b_end = (b0 + chunk_b).min(batch);
                let b_len = b_end - b0;
                let x_chunk = &x[b0 * cols..b_end * cols];
                let y_chunk = unsafe { std::slice::from_raw_parts_mut((y_ptr as *mut f32).add(b0 * rows), b_len * rows) };
                simd::gemm_rows(a, rows, cols, x_chunk, b_len, y_chunk);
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

    #[test]
    fn softmax_inplace_handles_all_neg_inf_and_preserves_nan() {
        let b = CpuBackend::portable_simd();

        let mut all_neg_inf = [f32::NEG_INFINITY; 4];
        b.softmax_inplace(&mut all_neg_inf);
        assert_eq!(all_neg_inf, [0.25; 4]);

        let mut with_nan = [f32::NAN, f32::NEG_INFINITY, 1.0];
        b.softmax_inplace(&mut with_nan);
        assert!(with_nan.iter().all(|v| v.is_nan()));

        let mut only_nan = [f32::NAN];
        b.softmax_inplace(&mut only_nan);
        assert!(only_nan[0].is_nan());
    }

    #[test]
    fn parity_strict_bypasses_accelerate_and_matches_portable_bitwise() {
        let native = CpuBackend::native();
        let portable = CpuBackend::portable_simd();
        let (rows, cols, batch) = (19, 17, 4);
        let a = det_vec(rows * cols, 11);
        let x = det_vec(cols, 12);
        let xt = det_vec(rows, 13);
        let xb = det_vec(batch * cols, 14);

        assert_eq!(
            native.dot(&x, &a[..cols], ExecutionPolicy::ParityStrict).to_bits(),
            portable.dot(&x, &a[..cols], ExecutionPolicy::ParityStrict).to_bits()
        );

        let (mut y_nat, mut y_sim) = (vec![0f32; rows], vec![0f32; rows]);
        native.gemv(&a, rows, cols, &x, &mut y_nat, ExecutionPolicy::ParityStrict);
        portable.gemv(&a, rows, cols, &x, &mut y_sim, ExecutionPolicy::ParityStrict);
        assert_eq!(y_nat.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), y_sim.iter().map(|v| v.to_bits()).collect::<Vec<_>>());

        let (mut yt_nat, mut yt_sim) = (vec![0f32; cols], vec![0f32; cols]);
        native.gemv_t(&a, rows, cols, &xt, &mut yt_nat, ExecutionPolicy::ParityStrict);
        portable.gemv_t(&a, rows, cols, &xt, &mut yt_sim, ExecutionPolicy::ParityStrict);
        assert_eq!(yt_nat.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), yt_sim.iter().map(|v| v.to_bits()).collect::<Vec<_>>());

        let mut acc_nat = det_vec(cols, 15);
        let mut acc_sim = acc_nat.clone();
        native.gemv_t_accum(&a, rows, cols, &xt, &mut acc_nat, ExecutionPolicy::ParityStrict);
        portable.gemv_t_accum(&a, rows, cols, &xt, &mut acc_sim, ExecutionPolicy::ParityStrict);
        assert_eq!(acc_nat.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), acc_sim.iter().map(|v| v.to_bits()).collect::<Vec<_>>());

        let (mut g_nat, mut g_sim) = (vec![0f32; batch * rows], vec![0f32; batch * rows]);
        native.gemm(&a, rows, cols, &xb, batch, &mut g_nat, ExecutionPolicy::ParityStrict);
        portable.gemm(&a, rows, cols, &xb, batch, &mut g_sim, ExecutionPolicy::ParityStrict);
        assert_eq!(g_nat.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), g_sim.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    }
}
