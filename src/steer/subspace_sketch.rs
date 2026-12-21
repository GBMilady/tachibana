//! Zero-dependency bounds-checked FWHT/SRHT subspace sketching, subspace energy routing,
//! additive Gram algebra, SPD Cholesky multi-RHS solving, and energy-balanced union SVD.
//!
//! # Guarantees
//! - **Zero release-mode UB**: Every SIMD kernel performs real runtime bounds and shape
//!   validation (`assert_eq!` or `Result`) before entering any `unsafe` block — never
//!   `debug_assert_eq!`.
//! - **Runtime-dispatched SIMD with exact scalar parity**: Uses `aarch64` NEON
//!   (`vfmaq_f32`, `vaddq_f32`, `vsubq_f32`), `x86_64` AVX2+FMA (gated by
//!   `is_x86_feature_detected!`), and an exact portable scalar fallback.
//! - **Exact orthonormal FWHT**: `fwht_inplace` computes the `O(N log N)` Walsh-Hadamard
//!   butterfly scaled by `1 / sqrt(N)`, satisfying exact involution `H(H(x)) == x` and
//!   Euclidean norm preservation `||H(x)||_2 == ||x||_2`.
//! - **Exact additive Gram algebra**: `GramSummary` accumulates `X^T X` and `X^T Y` in
//!   `f64`, pooling across domains losslessly and solving `(G_U + lambda I) W^T = R_U` via
//!   `f64` SPD Cholesky factorization.

use anyhow::{anyhow, bail, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

/// Default deterministic PRNG seed for SRHT Rademacher signs and row subsampling.
pub const DEFAULT_SKETCH_SEED: u64 = 0x5A17_574C_4B00_0001;
/// Upper bound on FWHT vector length (16M floats = 64 MiB) to guard against runaway padding.
pub const MAX_FWHT_LEN: usize = 1 << 24;
/// Upper bound on dense symmetric matrix dimension for cyclic Jacobi eigendecomposition.
pub const MAX_JACOBI_DIM: usize = 1024;
/// Tolerance for verifying symmetry of Gram matrices.
const GRAM_SYMMETRY_TOL: f64 = 1e-6;

// ============================================================================
// 1. Deterministic SplitMix64 PRNG
// ============================================================================

/// Self-contained SplitMix64 generator for reproducible Rademacher signs and row sampling.
#[derive(Debug, Clone)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_rademacher(&mut self) -> f32 {
        if (self.next_u64() & 1) == 0 {
            1.0
        } else {
            -1.0
        }
    }

    /// Samples `k` unique indices from `0..n` without replacement and returns them sorted ascending.
    fn sample_unique_sorted(&mut self, n: usize, k: usize) -> Vec<usize> {
        assert!(k <= n, "cannot sample {k} unique rows from {n}");
        if k == n {
            return (0..n).collect();
        }
        if k <= n / 4 {
            // Floyd's algorithm: O(k) time and memory, uniform without replacement.
            let mut chosen = HashSet::with_capacity(k);
            for j in (n - k)..n {
                let t = (self.next_u64() as usize) % (j + 1);
                if !chosen.insert(t) {
                    chosen.insert(j);
                }
            }
            let mut out: Vec<usize> = chosen.into_iter().collect();
            out.sort_unstable();
            out
        } else {
            // Partial Fisher-Yates shuffle on 0..n.
            let mut pool: Vec<usize> = (0..n).collect();
            for i in 0..k {
                let j = i + ((self.next_u64() as usize) % (n - i));
                pool.swap(i, j);
            }
            pool.truncate(k);
            pool.sort_unstable();
            pool
        }
    }
}

// ============================================================================
// 2. Runtime-Dispatched Bounds-Checked SIMD Kernels (Zero Release-Mode UB)
// ============================================================================

/// Returns the name of the active SIMD dispatch path on this CPU.
pub fn active_simd_backend() -> &'static str {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return "aarch64-neon";
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return "x86_64-avx2-fma";
        }
    }
    "scalar"
}

/// Exact portable scalar dot product with runtime bounds check.
pub fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "dot_f32_scalar length mismatch: {} vs {}", a.len(), b.len());
    let mut acc = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += x * y;
    }
    acc
}

/// Runtime-dispatched SIMD dot product (`aarch64` NEON / `x86_64` AVX2+FMA / scalar).
///
/// Always checks `a.len() == b.len()` at runtime before entering any SIMD code.
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "dot_f32 length mismatch: {} vs {}", a.len(), b.len());
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: Length equality verified above; NEON feature verified at runtime.
            return unsafe { dot_f32_neon(a, b) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: Length equality verified above; AVX2+FMA verified at runtime.
            return unsafe { dot_f32_avx2_fma(a, b) };
        }
    }
    dot_f32_scalar(a, b)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::{vaddq_f32, vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32};
    assert_eq!(a.len(), b.len(), "dot_f32_neon length mismatch");
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 8 <= n {
        let va0 = vld1q_f32(ap.add(i));
        let vb0 = vld1q_f32(bp.add(i));
        let va1 = vld1q_f32(ap.add(i + 4));
        let vb1 = vld1q_f32(bp.add(i + 4));
        acc0 = vfmaq_f32(acc0, va0, vb0);
        acc1 = vfmaq_f32(acc1, va1, vb1);
        i += 8;
    }
    while i + 4 <= n {
        let va = vld1q_f32(ap.add(i));
        let vb = vld1q_f32(bp.add(i));
        acc0 = vfmaq_f32(acc0, va, vb);
        i += 4;
    }
    let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    while i < n {
        sum += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_f32_avx2_fma(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_castps256_ps128, _mm256_extractf128_ps, _mm256_fmadd_ps,
        _mm256_loadu_ps, _mm256_setzero_ps, _mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_movehl_ps,
        _mm_shuffle_ps,
    };
    assert_eq!(a.len(), b.len(), "dot_f32_avx2_fma length mismatch");
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let va0 = _mm256_loadu_ps(ap.add(i));
        let vb0 = _mm256_loadu_ps(bp.add(i));
        let va1 = _mm256_loadu_ps(ap.add(i + 8));
        let vb1 = _mm256_loadu_ps(bp.add(i + 8));
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
        acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
        i += 16;
    }
    while i + 8 <= n {
        let va = _mm256_loadu_ps(ap.add(i));
        let vb = _mm256_loadu_ps(bp.add(i));
        acc0 = _mm256_fmadd_ps(va, vb, acc0);
        i += 8;
    }
    let acc = _mm256_add_ps(acc0, acc1);
    let hi = _mm256_extractf128_ps(acc, 1);
    let lo = _mm256_castps256_ps128(acc);
    let sum4 = _mm_add_ps(lo, hi);
    let sum2 = _mm_add_ps(sum4, _mm_movehl_ps(sum4, sum4));
    let sum1 = _mm_add_ss(sum2, _mm_shuffle_ps(sum2, sum2, 1));
    let mut sum = _mm_cvtss_f32(sum1);
    while i < n {
        sum += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    sum
}

/// Exact portable scalar `y += alpha * x` with runtime bounds check.
pub fn axpy_f32_scalar(alpha: f32, x: &[f32], y: &mut [f32]) {
    assert_eq!(x.len(), y.len(), "axpy_f32_scalar length mismatch: {} vs {}", x.len(), y.len());
    for (yi, &xi) in y.iter_mut().zip(x.iter()) {
        *yi += alpha * xi;
    }
}

/// Runtime-dispatched SIMD `y += alpha * x` (`aarch64` NEON / `x86_64` AVX2+FMA / scalar).
///
/// Always checks `x.len() == y.len()` at runtime before entering any SIMD code.
pub fn axpy_f32(alpha: f32, x: &[f32], y: &mut [f32]) {
    assert_eq!(x.len(), y.len(), "axpy_f32 length mismatch: {} vs {}", x.len(), y.len());
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: Length equality verified above; NEON feature verified at runtime.
            unsafe { axpy_f32_neon(alpha, x, y) };
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: Length equality verified above; AVX2+FMA verified at runtime.
            unsafe { axpy_f32_avx2_fma(alpha, x, y) };
            return;
        }
    }
    axpy_f32_scalar(alpha, x, y);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn axpy_f32_neon(alpha: f32, x: &[f32], y: &mut [f32]) {
    use std::arch::aarch64::{vdupq_n_f32, vfmaq_f32, vld1q_f32, vst1q_f32};
    assert_eq!(x.len(), y.len(), "axpy_f32_neon length mismatch");
    let n = x.len();
    let xp = x.as_ptr();
    let yp = y.as_mut_ptr();
    let va = vdupq_n_f32(alpha);
    let mut i = 0usize;
    while i + 4 <= n {
        let vx = vld1q_f32(xp.add(i));
        let vy = vld1q_f32(yp.add(i));
        let vr = vfmaq_f32(vy, vx, va);
        vst1q_f32(yp.add(i), vr);
        i += 4;
    }
    while i < n {
        *yp.add(i) += alpha * *xp.add(i);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn axpy_f32_avx2_fma(alpha: f32, x: &[f32], y: &mut [f32]) {
    use std::arch::x86_64::{_mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_storeu_ps};
    assert_eq!(x.len(), y.len(), "axpy_f32_avx2_fma length mismatch");
    let n = x.len();
    let xp = x.as_ptr();
    let yp = y.as_mut_ptr();
    let va = _mm256_set1_ps(alpha);
    let mut i = 0usize;
    while i + 8 <= n {
        let vx = _mm256_loadu_ps(xp.add(i));
        let vy = _mm256_loadu_ps(yp.add(i));
        let vr = _mm256_fmadd_ps(va, vx, vy);
        _mm256_storeu_ps(yp.add(i), vr);
        i += 8;
    }
    while i < n {
        *yp.add(i) += alpha * *xp.add(i);
        i += 1;
    }
}

/// Exact portable scalar row-major matrix-vector multiply `out = matrix * x`.
pub fn matvec_f32_scalar(
    matrix: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    let expected = rows.checked_mul(cols).ok_or_else(|| anyhow!("matvec dimensions overflow: {rows} x {cols}"))?;
    if matrix.len() != expected {
        bail!("matvec_f32_scalar matrix len {} != {rows} * {cols}", matrix.len());
    }
    if x.len() != cols {
        bail!("matvec_f32_scalar x len {} != cols {cols}", x.len());
    }
    if out.len() != rows {
        bail!("matvec_f32_scalar out len {} != rows {rows}", out.len());
    }
    for (r, dst) in out.iter_mut().enumerate() {
        let row = &matrix[r * cols..(r + 1) * cols];
        *dst = dot_f32_scalar(row, x);
    }
    Ok(())
}

/// Bounds-checked runtime-dispatched row-major matrix-vector multiply `out = matrix * x`.
pub fn matvec_f32(
    matrix: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    let expected = rows.checked_mul(cols).ok_or_else(|| anyhow!("matvec dimensions overflow: {rows} x {cols}"))?;
    if matrix.len() != expected {
        bail!("matvec_f32 matrix len {} != {rows} * {cols}", matrix.len());
    }
    if x.len() != cols {
        bail!("matvec_f32 x len {} != cols {cols}", x.len());
    }
    if out.len() != rows {
        bail!("matvec_f32 out len {} != rows {rows}", out.len());
    }
    for (r, dst) in out.iter_mut().enumerate() {
        let row = &matrix[r * cols..(r + 1) * cols];
        *dst = dot_f32(row, x);
    }
    Ok(())
}

/// Exact portable scalar orthonormal in-place Fast Walsh-Hadamard Transform (`H_N`).
///
/// Normalized by `1 / sqrt(N)` so `H_N` is symmetric orthonormal: `H_N(H_N(x)) == x`
/// and `||H_N(x)||_2 == ||x||_2`.
pub fn fwht_inplace_scalar(x: &mut [f32]) -> Result<()> {
    let n = x.len();
    if n == 0 || !n.is_power_of_two() {
        bail!("fwht_inplace_scalar requires a non-empty power-of-two length, got {n}");
    }
    if n == 1 {
        return Ok(());
    }
    let mut h = 1usize;
    while h < n {
        for chunk in x.chunks_exact_mut(h * 2) {
            let (left, right) = chunk.split_at_mut(h);
            for (a, b) in left.iter_mut().zip(right.iter_mut()) {
                let u = *a;
                let v = *b;
                *a = u + v;
                *b = u - v;
            }
        }
        h <<= 1;
    }
    let inv_sqrt_n = (1.0f64 / (n as f64).sqrt()) as f32;
    for v in x.iter_mut() {
        *v *= inv_sqrt_n;
    }
    Ok(())
}

/// Runtime-dispatched SIMD orthonormal in-place Fast Walsh-Hadamard Transform (`H_N`).
///
/// Validates non-empty power-of-two length at runtime before entering any SIMD butterfly.
/// Normalized by `1 / sqrt(N)` so `H_N(H_N(x)) == x` and `||H_N(x)||_2 == ||x||_2`.
pub fn fwht_inplace(x: &mut [f32]) -> Result<()> {
    let n = x.len();
    if n == 0 || !n.is_power_of_two() {
        bail!("fwht_inplace requires a non-empty power-of-two length, got {n}");
    }
    if n == 1 {
        return Ok(());
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: Power-of-two non-empty length verified above; NEON verified at runtime.
            unsafe { fwht_inplace_neon(x) };
            return Ok(());
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: Power-of-two non-empty length verified above; AVX2 verified at runtime.
            unsafe { fwht_inplace_avx2(x) };
            return Ok(());
        }
    }
    fwht_inplace_scalar(x)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn fwht_inplace_neon(x: &mut [f32]) {
    use std::arch::aarch64::{vaddq_f32, vdupq_n_f32, vld1q_f32, vmulq_f32, vst1q_f32, vsubq_f32};
    let n = x.len();
    assert!(n > 0 && n.is_power_of_two(), "fwht_inplace_neon requires power-of-two length");
    let mut h = 1usize;
    while h < n {
        if h < 4 {
            for chunk in x.chunks_exact_mut(h * 2) {
                let (left, right) = chunk.split_at_mut(h);
                for (a, b) in left.iter_mut().zip(right.iter_mut()) {
                    let u = *a;
                    let v = *b;
                    *a = u + v;
                    *b = u - v;
                }
            }
        } else {
            // h is a power of two >= 4, so h % 4 == 0 and left/right are strictly disjoint.
            for chunk in x.chunks_exact_mut(h * 2) {
                let (left, right) = chunk.split_at_mut(h);
                let lp = left.as_mut_ptr();
                let rp = right.as_mut_ptr();
                let mut j = 0usize;
                while j < h {
                    let va = vld1q_f32(lp.add(j));
                    let vb = vld1q_f32(rp.add(j));
                    vst1q_f32(lp.add(j), vaddq_f32(va, vb));
                    vst1q_f32(rp.add(j), vsubq_f32(va, vb));
                    j += 4;
                }
            }
        }
        h <<= 1;
    }
    let inv_sqrt_n = (1.0f64 / (n as f64).sqrt()) as f32;
    let vscale = vdupq_n_f32(inv_sqrt_n);
    let xp = x.as_mut_ptr();
    let mut i = 0usize;
    while i + 4 <= n {
        let v = vld1q_f32(xp.add(i));
        vst1q_f32(xp.add(i), vmulq_f32(v, vscale));
        i += 4;
    }
    while i < n {
        *xp.add(i) *= inv_sqrt_n;
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fwht_inplace_avx2(x: &mut [f32]) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_storeu_ps,
        _mm256_sub_ps,
    };
    let n = x.len();
    assert!(n > 0 && n.is_power_of_two(), "fwht_inplace_avx2 requires power-of-two length");
    let mut h = 1usize;
    while h < n {
        if h < 8 {
            for chunk in x.chunks_exact_mut(h * 2) {
                let (left, right) = chunk.split_at_mut(h);
                for (a, b) in left.iter_mut().zip(right.iter_mut()) {
                    let u = *a;
                    let v = *b;
                    *a = u + v;
                    *b = u - v;
                }
            }
        } else {
            // h is a power of two >= 8, so h % 8 == 0 and left/right are strictly disjoint.
            for chunk in x.chunks_exact_mut(h * 2) {
                let (left, right) = chunk.split_at_mut(h);
                let lp = left.as_mut_ptr();
                let rp = right.as_mut_ptr();
                let mut j = 0usize;
                while j < h {
                    let va = _mm256_loadu_ps(lp.add(j));
                    let vb = _mm256_loadu_ps(rp.add(j));
                    _mm256_storeu_ps(lp.add(j), _mm256_add_ps(va, vb));
                    _mm256_storeu_ps(rp.add(j), _mm256_sub_ps(va, vb));
                    j += 8;
                }
            }
        }
        h <<= 1;
    }
    let inv_sqrt_n = (1.0f64 / (n as f64).sqrt()) as f32;
    let vscale = _mm256_set1_ps(inv_sqrt_n);
    let xp = x.as_mut_ptr();
    let mut i = 0usize;
    while i + 8 <= n {
        let v = _mm256_loadu_ps(xp.add(i));
        _mm256_storeu_ps(xp.add(i), _mm256_mul_ps(v, vscale));
        i += 8;
    }
    while i < n {
        *xp.add(i) *= inv_sqrt_n;
        i += 1;
    }
}

// ============================================================================
// 3. SRHT Sketching & Sketched Subspace Spectral Analysis
// ============================================================================

/// Precomputed Subsampled Randomized Hadamard Transform (SRHT) operator:
///
/// `S(x) = sqrt(d_pad / s) * P_s * H_N * D * pad(x)`
///
/// where `d_pad = in_dim.next_power_of_two()`, `D` is a diagonal Rademacher matrix (`±1`),
/// `H_N` is the orthonormal FWHT, and `P_s` selects `s <= d_pad` sorted unique rows.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SrhtPlan {
    pub in_dim: usize,
    pub padded_dim: usize,
    pub sketch_dim: usize,
    pub seed: u64,
    pub scale: f32,
    /// Rademacher diagonal signs of length `padded_dim` (`+1.0` or `-1.0`).
    pub signs: Vec<f32>,
    /// Strictly sorted unique row indices in `0..padded_dim` of length `sketch_dim`.
    pub sample_rows: Vec<usize>,
}

impl SrhtPlan {
    /// Builds a deterministic SRHT plan from `(in_dim, sketch_dim, seed)`.
    pub fn new(in_dim: usize, sketch_dim: usize, seed: u64) -> Result<Self> {
        if in_dim == 0 {
            bail!("SrhtPlan requires in_dim >= 1");
        }
        let padded_dim = in_dim
            .checked_next_power_of_two()
            .ok_or_else(|| anyhow!("in_dim {in_dim} overflows next_power_of_two"))?;
        if padded_dim > MAX_FWHT_LEN {
            bail!("SRHT padded_dim {padded_dim} exceeds MAX_FWHT_LEN ({MAX_FWHT_LEN})");
        }
        if sketch_dim == 0 || sketch_dim > padded_dim {
            bail!("SrhtPlan requires 1 <= sketch_dim <= padded_dim ({padded_dim}), got {sketch_dim}");
        }
        let mut rng = SplitMix64::new(seed);
        let signs: Vec<f32> = (0..padded_dim).map(|_| rng.next_rademacher()).collect();
        let sample_rows = rng.sample_unique_sorted(padded_dim, sketch_dim);
        let scale = ((padded_dim as f64) / (sketch_dim as f64)).sqrt() as f32;
        Ok(Self {
            in_dim,
            padded_dim,
            sketch_dim,
            seed,
            scale,
            signs,
            sample_rows,
        })
    }

    /// Applies `S(x)` to a single vector of length `in_dim`, returning a vector of length `sketch_dim`.
    pub fn sketch_vector(&self, x: &[f32]) -> Result<Vec<f32>> {
        if x.len() != self.in_dim {
            bail!("SrhtPlan::sketch_vector len {} != in_dim {}", x.len(), self.in_dim);
        }
        if x.iter().any(|v| !v.is_finite()) {
            bail!("SrhtPlan::sketch_vector input contains non-finite values");
        }
        let mut buf = vec![0.0f32; self.padded_dim];
        for i in 0..self.in_dim {
            buf[i] = x[i] * self.signs[i];
        }
        fwht_inplace(&mut buf)?;
        let mut out = Vec::with_capacity(self.sketch_dim);
        for &r in &self.sample_rows {
            out.push(buf[r] * self.scale);
        }
        Ok(out)
    }

    /// Sketches each row vector of a row-major `[n_rows, n_cols]` matrix (where `n_cols == self.in_dim`),
    /// returning a row-major `[n_rows, sketch_dim]` matrix preserving pairwise row norms and inner products.
    pub fn sketch_rows(&self, x: &[f32], n_rows: usize, n_cols: usize) -> Result<Vec<f32>> {
        if n_rows == 0 || n_cols != self.in_dim {
            bail!(
                "SrhtPlan::sketch_rows expects n_rows >= 1 and n_cols == {}, got [{n_rows}, {n_cols}]",
                self.in_dim
            );
        }
        let expected = n_rows.checked_mul(n_cols).ok_or_else(|| anyhow!("matrix size overflow"))?;
        if x.len() != expected {
            bail!("SrhtPlan::sketch_rows len {} != {n_rows} * {n_cols}", x.len());
        }
        if x.iter().any(|v| !v.is_finite()) {
            bail!("SrhtPlan::sketch_rows input contains non-finite values");
        }
        let out_len = n_rows.checked_mul(self.sketch_dim).ok_or_else(|| {
            anyhow!(
                "SrhtPlan::sketch_rows output size overflow: {n_rows} * {}",
                self.sketch_dim
            )
        })?;
        let mut out = vec![0.0f32; out_len];
        let mut buf = vec![0.0f32; self.padded_dim];
        for r in 0..n_rows {
            let src = &x[r * n_cols..(r + 1) * n_cols];
            for i in 0..self.in_dim {
                buf[i] = src[i] * self.signs[i];
            }
            buf[self.in_dim..self.padded_dim].fill(0.0);
            fwht_inplace(&mut buf)?;
            let dst = &mut out[r * self.sketch_dim..(r + 1) * self.sketch_dim];
            for (dst_c, &src_idx) in dst.iter_mut().zip(self.sample_rows.iter()) {
                *dst_c = buf[src_idx] * self.scale;
            }
        }
        Ok(out)
    }
}

/// Applies the left-SRHT sketch `Y = S(X) = sqrt(d_pad / s) * P_s * H_N * D * X` to a
/// row-major `[n_rows, n_cols]` matrix `X` (`plan.in_dim == n_rows`), returning a row-major
/// `[plan.sketch_dim, n_cols]` matrix `Y` such that `Y^T Y ≈ X^T X`.
pub fn srht_sketch_matrix(
    plan: &SrhtPlan,
    x: &[f32],
    n_rows: usize,
    n_cols: usize,
) -> Result<Vec<f32>> {
    if n_rows != plan.in_dim || n_cols == 0 {
        bail!(
            "srht_sketch_matrix expects n_rows == {} and n_cols >= 1, got [{n_rows}, {n_cols}]",
            plan.in_dim
        );
    }
    let expected = n_rows.checked_mul(n_cols).ok_or_else(|| anyhow!("matrix size overflow"))?;
    if x.len() != expected {
        bail!("srht_sketch_matrix len {} != {n_rows} * {n_cols}", x.len());
    }
    if x.iter().any(|v| !v.is_finite()) {
        bail!("srht_sketch_matrix input contains non-finite values");
    }
    let s = plan.sketch_dim;
    let out_len = s
        .checked_mul(n_cols)
        .ok_or_else(|| anyhow!("srht_sketch_matrix output size overflow: {s} * {n_cols}"))?;
    let mut out = vec![0.0f32; out_len];
    let mut buf = vec![0.0f32; plan.padded_dim];
    for c in 0..n_cols {
        for r in 0..n_rows {
            buf[r] = x[r * n_cols + c] * plan.signs[r];
        }
        buf[n_rows..plan.padded_dim].fill(0.0);
        fwht_inplace(&mut buf)?;
        for (out_r, &src_r) in plan.sample_rows.iter().enumerate() {
            out[out_r * n_cols + c] = buf[src_r] * plan.scale;
        }
    }
    Ok(out)
}

/// Configuration for [`sketch_subspace_analysis`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SubspaceSketchConfig {
    /// Target SRHT sketch rows `s` (`0` defaults to `n_samples.next_power_of_two()`).
    pub sketch_dim: usize,
    /// Number of top singular/principal basis directions `r` to extract.
    pub rank: usize,
    /// Deterministic SplitMix64 seed.
    pub seed: u64,
    /// Whether to subtract the sample mean before sketching covariance.
    pub center: bool,
}

impl Default for SubspaceSketchConfig {
    fn default() -> Self {
        Self {
            sketch_dim: 64,
            rank: 8,
            seed: DEFAULT_SKETCH_SEED,
            center: true,
        }
    }
}

/// Spectral summary and orthonormal basis extracted from an SRHT-sketched activation matrix.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SubspaceSketchReport {
    pub n_samples: usize,
    pub dim: usize,
    pub padded_dim: usize,
    pub sketch_dim: usize,
    pub rank: usize,
    pub centered: bool,
    pub seed: u64,
    /// Top covariance eigenvalues (descending, length `>= rank`).
    pub eigenvalues: Vec<f64>,
    /// Per-component fraction of sketched variance explained.
    pub explained_variance_ratios: Vec<f64>,
    /// Total sketched variance (`trace(C_sketch)`).
    pub total_variance: f64,
    /// Roy-Vetterli spectral effective rank `exp(H(p))`.
    pub effective_rank: f64,
    /// Row-major `[rank, dim]` orthonormal basis `Q`.
    pub basis: Vec<f32>,
}

/// Computes Roy-Vetterli effective rank `exp(H(p))` from non-negative eigenvalues.
pub fn effective_rank_from_eigenvalues(eigenvalues: &[f64]) -> f64 {
    let total: f64 = eigenvalues.iter().copied().filter(|&v| v > 0.0 && v.is_finite()).sum();
    if total <= 0.0 {
        return 0.0;
    }
    let mut entropy = 0.0f64;
    for &ev in eigenvalues {
        if ev > 0.0 && ev.is_finite() {
            let p = ev / total;
            if p > 0.0 {
                entropy -= p * p.ln();
            }
        }
    }
    entropy.exp()
}

/// Sketches `[n_samples, dim]` activations via SRHT and extracts sketched covariance
/// eigenvalues, spectral effective rank `exp(H(p))`, and top-`r` orthonormal basis.
pub fn sketch_subspace_analysis(
    samples: &[f32],
    n_samples: usize,
    dim: usize,
    cfg: &SubspaceSketchConfig,
) -> Result<SubspaceSketchReport> {
    if n_samples == 0 || dim == 0 {
        bail!("sketch_subspace_analysis requires n_samples >= 1 and dim >= 1");
    }
    if cfg.rank == 0 {
        bail!("sketch_subspace_analysis requires rank >= 1");
    }
    let expected = n_samples.checked_mul(dim).ok_or_else(|| anyhow!("sample matrix overflow"))?;
    if samples.len() != expected {
        bail!("samples len {} != {n_samples} * {dim}", samples.len());
    }
    if samples.iter().any(|v| !v.is_finite()) {
        bail!("samples contain non-finite values");
    }

    let work: Vec<f32> = if cfg.center && n_samples > 1 {
        let mut mean = vec![0.0f64; dim];
        for r in 0..n_samples {
            let row = &samples[r * dim..(r + 1) * dim];
            for (m, &v) in mean.iter_mut().zip(row.iter()) {
                *m += v as f64;
            }
        }
        let inv_n = 1.0 / (n_samples as f64);
        for m in &mut mean {
            *m *= inv_n;
        }
        let mut centered = vec![0.0f32; expected];
        for r in 0..n_samples {
            for c in 0..dim {
                centered[r * dim + c] = (samples[r * dim + c] as f64 - mean[c]) as f32;
            }
        }
        centered
    } else {
        samples.to_vec()
    };

    let padded_dim = n_samples
        .checked_next_power_of_two()
        .ok_or_else(|| anyhow!("n_samples {n_samples} overflows next_power_of_two"))?;
    let sketch_dim = if cfg.sketch_dim == 0 {
        padded_dim
    } else {
        cfg.sketch_dim.min(padded_dim)
    };
    let plan = SrhtPlan::new(n_samples, sketch_dim, cfg.seed)?;
    let sketched = srht_sketch_matrix(&plan, &work, n_samples, dim)?;
    let denom = if cfg.center && n_samples > 1 {
        (n_samples - 1) as f64
    } else {
        n_samples as f64
    };

    let (all_evals, basis_f64) = svd_basis_from_rows_f32(&sketched, sketch_dim, dim, cfg.rank)?;
    let eigenvalues: Vec<f64> = all_evals.iter().map(|&ev| (ev / denom).max(0.0)).collect();
    let total_variance: f64 = eigenvalues.iter().sum();
    let effective_rank = effective_rank_from_eigenvalues(&eigenvalues);
    let explained_variance_ratios: Vec<f64> = if total_variance > 0.0 {
        eigenvalues.iter().map(|&ev| (ev / total_variance).clamp(0.0, 1.0)).collect()
    } else {
        vec![0.0; eigenvalues.len()]
    };

    let rank = basis_f64.len();
    let basis_len = rank
        .checked_mul(dim)
        .ok_or_else(|| anyhow!("subspace basis size overflow: {rank} * {dim}"))?;
    let mut basis = Vec::with_capacity(basis_len);
    for row in &basis_f64 {
        basis.extend(row.iter().map(|&v| v as f32));
    }

    Ok(SubspaceSketchReport {
        n_samples,
        dim,
        padded_dim,
        sketch_dim,
        rank,
        centered: cfg.center,
        seed: cfg.seed,
        eigenvalues,
        explained_variance_ratios,
        total_variance,
        effective_rank,
        basis,
    })
}

// ============================================================================
// 4. Subspace Energy Router
// ============================================================================

/// A named orthonormal subspace chart `Q_i` (`[rank, dim]`, row-major).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SubspaceChart {
    pub name: String,
    pub dim: usize,
    pub rank: usize,
    /// Row-major `[rank, dim]` orthonormal basis vectors.
    pub basis: Vec<f32>,
}

/// Projected energy fraction `rho_i(z) = ||Q_i^T z||^2 / ||z||^2` for one chart.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChartEnergyScore {
    pub name: String,
    pub energy_ratio: f64,
    pub projected_norm: f64,
}

/// Output of [`route_subspace_energy`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SubspaceRouteResult {
    /// Selected chart name, or `None` when OOD bailout triggered (`best_energy < ood_threshold`).
    pub selected_chart: Option<String>,
    /// Highest-energy chart name even when OOD bailout triggered.
    pub best_chart: String,
    /// Exact maximum energy ratio `max_i ||Q_i^T z||^2 / ||z||^2` in `[0.0, 1.0]`.
    pub best_energy: f64,
    /// Margin `best_energy - second_best_energy` (`best_energy` when only one chart exists).
    pub margin: f64,
    /// Input vector L2 norm `||z||_2`.
    pub query_norm: f64,
    /// Configured OOD threshold.
    pub ood_threshold: f64,
    /// `true` when `best_energy < ood_threshold` or `||z||_2 == 0`.
    pub is_ood: bool,
    /// Per-chart energy scores sorted descending by `energy_ratio`.
    pub scores: Vec<ChartEnergyScore>,
}

/// Routes a query activation `z` across named orthonormal subspace charts by exact
/// subspace energy ratio `rho_i(z) = ||Q_i^T z||^2 / ||z||^2` with OOD bailout.
pub fn route_subspace_energy(
    z: &[f32],
    charts: &[SubspaceChart],
    ood_threshold: f64,
) -> Result<SubspaceRouteResult> {
    if z.is_empty() {
        bail!("route_subspace_energy requires a non-empty query vector");
    }
    if z.iter().any(|v| !v.is_finite()) {
        bail!("route_subspace_energy query vector contains non-finite values");
    }
    if charts.is_empty() {
        bail!("route_subspace_energy requires at least one subspace chart");
    }
    if !ood_threshold.is_finite() || !(0.0..=1.0).contains(&ood_threshold) {
        bail!("ood_threshold must be finite and in [0.0, 1.0], got {ood_threshold}");
    }

    let dim = z.len();
    for (ci, chart) in charts.iter().enumerate() {
        if chart.dim != dim {
            bail!(
                "chart {ci} (`{}`) has dim {}, expected {dim}",
                chart.name,
                chart.dim
            );
        }
        let expected = chart
            .rank
            .checked_mul(chart.dim)
            .ok_or_else(|| anyhow!("chart `{}` basis size overflow", chart.name))?;
        if chart.basis.len() != expected {
            bail!(
                "chart {ci} (`{}`) basis len {} != rank {} * dim {}",
                chart.name,
                chart.basis.len(),
                chart.rank,
                chart.dim
            );
        }
        if chart.basis.iter().any(|v| !v.is_finite()) {
            bail!("chart {ci} (`{}`) basis contains non-finite values", chart.name);
        }
    }

    let z_norm_sq: f64 = z.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let query_norm = z_norm_sq.sqrt();

    let mut scores: Vec<ChartEnergyScore> = Vec::with_capacity(charts.len());
    for chart in charts {
        if z_norm_sq == 0.0 || chart.rank == 0 {
            scores.push(ChartEnergyScore {
                name: chart.name.clone(),
                energy_ratio: 0.0,
                projected_norm: 0.0,
            });
            continue;
        }
        let mut proj_sq = 0.0f64;
        for r in 0..chart.rank {
            let row = &chart.basis[r * dim..(r + 1) * dim];
            let dot: f64 = row
                .iter()
                .zip(z.iter())
                .map(|(&q, &zi)| (q as f64) * (zi as f64))
                .sum();
            proj_sq += dot * dot;
        }
        let ratio = (proj_sq / z_norm_sq).clamp(0.0, 1.0);
        scores.push(ChartEnergyScore {
            name: chart.name.clone(),
            energy_ratio: ratio,
            projected_norm: proj_sq.sqrt(),
        });
    }

    // Deterministic descending sort (preserves input order on exact ties).
    scores.sort_by(|a, b| b.energy_ratio.total_cmp(&a.energy_ratio));
    let best_chart = scores[0].name.clone();
    let best_energy = scores[0].energy_ratio;
    let second_energy = scores.get(1).map_or(0.0, |s| s.energy_ratio);
    let margin = (best_energy - second_energy).max(0.0);
    let is_ood = z_norm_sq == 0.0 || best_energy < ood_threshold;
    let selected_chart = if is_ood { None } else { Some(best_chart.clone()) };

    Ok(SubspaceRouteResult {
        selected_chart,
        best_chart,
        best_energy,
        margin,
        query_norm,
        ood_threshold,
        is_ood,
        scores,
    })
}

// ============================================================================
// 5. SPD Cholesky Solver & Cyclic Jacobi Eigendecomposition (f64)
// ============================================================================

/// Solves `A X = B` for symmetric positive-definite `A` (`[n, n]` row-major) and
/// multi-column RHS `B` (`[n, k_rhs]` row-major) in `f64` via lower-triangular Cholesky
/// factorization `A = L L^T`.
///
/// Returns `X` (`[n, k_rhs]` row-major). Rejects non-finite inputs and non-SPD matrices.
pub fn cholesky_solve_multi_rhs(
    a: &[f64],
    b: &[f64],
    n: usize,
    k_rhs: usize,
) -> Result<Vec<f64>> {
    if n == 0 || k_rhs == 0 {
        bail!("cholesky_solve_multi_rhs requires n >= 1 and k_rhs >= 1, got [{n}, {k_rhs}]");
    }
    let a_len = n.checked_mul(n).ok_or_else(|| anyhow!("Cholesky matrix size overflow"))?;
    let b_len = n.checked_mul(k_rhs).ok_or_else(|| anyhow!("Cholesky RHS size overflow"))?;
    if a.len() != a_len {
        bail!("cholesky_solve_multi_rhs A len {} != {n} * {n}", a.len());
    }
    if b.len() != b_len {
        bail!("cholesky_solve_multi_rhs B len {} != {n} * {k_rhs}", b.len());
    }
    if a.iter().any(|v| !v.is_finite()) {
        bail!("cholesky_solve_multi_rhs A contains non-finite values");
    }
    if b.iter().any(|v| !v.is_finite()) {
        bail!("cholesky_solve_multi_rhs B contains non-finite values");
    }

    // Symmetrize into L buffer and compute lower-triangular Cholesky factor L (A = L L^T).
    let mut l = vec![0.0f64; a_len];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = 0.5 * (a[i * n + j] + a[j * n + i]);
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 0.0 {
                    bail!(
                        "matrix is not symmetric positive definite at pivot {i} (pivot={sum:.3e}); increase ridge_lambda"
                    );
                }
                l[i * n + i] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }

    // Forward substitution: L Z = B.
    let mut x = b.to_vec();
    for i in 0..n {
        let diag = l[i * n + i];
        let row_i = i * k_rhs;
        for k in 0..i {
            let lik = l[i * n + k];
            if lik == 0.0 {
                continue;
            }
            let row_k = k * k_rhs;
            for c in 0..k_rhs {
                x[row_i + c] -= lik * x[row_k + c];
            }
        }
        for c in 0..k_rhs {
            x[row_i + c] /= diag;
        }
    }

    // Backward substitution: L^T X = Z.
    for i in (0..n).rev() {
        let diag = l[i * n + i];
        let row_i = i * k_rhs;
        for k in (i + 1)..n {
            let lki = l[k * n + i];
            if lki == 0.0 {
                continue;
            }
            let row_k = k * k_rhs;
            for c in 0..k_rhs {
                x[row_i + c] -= lki * x[row_k + c];
            }
        }
        for c in 0..k_rhs {
            x[row_i + c] /= diag;
        }
    }

    if x.iter().any(|v| !v.is_finite()) {
        bail!("cholesky_solve_multi_rhs produced non-finite solution");
    }
    Ok(x)
}

/// Cyclic Jacobi eigendecomposition of an `n x n` real symmetric matrix in `f64`.
///
/// Returns `(eigenvalues, eigenvectors)` sorted in descending eigenvalue order, where
/// `eigenvectors` is row-major `[n, n]` with row `k` being the unit eigenvector for
/// `eigenvalues[k]`.
pub fn jacobi_eigen_symmetric(sym: &[f64], n: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    if n == 0 {
        bail!("jacobi_eigen_symmetric requires n >= 1");
    }
    if n > MAX_JACOBI_DIM {
        bail!("jacobi_eigen_symmetric dim {n} exceeds MAX_JACOBI_DIM ({MAX_JACOBI_DIM})");
    }
    let expected = n.checked_mul(n).ok_or_else(|| anyhow!("matrix size overflow"))?;
    if sym.len() != expected {
        bail!("jacobi_eigen_symmetric len {} != {n} * {n}", sym.len());
    }
    if sym.iter().any(|v| !v.is_finite()) {
        bail!("jacobi_eigen_symmetric input contains non-finite values");
    }
    if n == 1 {
        return Ok((vec![sym[0]], vec![1.0]));
    }

    // Symmetrize A = 0.5 * (sym + sym^T) and initialize V = I_n (columns are eigenvectors).
    let mut a = vec![0.0f64; expected];
    let mut v = vec![0.0f64; expected];
    for i in 0..n {
        v[i * n + i] = 1.0;
        a[i * n + i] = sym[i * n + i];
        for j in (i + 1)..n {
            let avg = 0.5 * (sym[i * n + j] + sym[j * n + i]);
            a[i * n + j] = avg;
            a[j * n + i] = avg;
        }
    }

    const MAX_SWEEPS: usize = 100;
    for _sweep in 0..MAX_SWEEPS {
        let mut max_off = 0.0f64;
        let mut max_diag = 0.0f64;
        for i in 0..n {
            max_diag = max_diag.max(a[i * n + i].abs());
            for j in (i + 1)..n {
                max_off = max_off.max(a[i * n + j].abs());
            }
        }
        if max_off <= 1e-14 * max_diag.max(1.0) {
            break;
        }

        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                let scale = (a[p * n + p].abs() + a[q * n + q].abs()).max(1e-30);
                if apq.abs() <= 1e-15 * scale {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for r in 0..n {
                    if r != p && r != q {
                        let arp = a[r * n + p];
                        let arq = a[r * n + q];
                        let new_rp = c * arp - s * arq;
                        let new_rq = s * arp + c * arq;
                        a[r * n + p] = new_rp;
                        a[p * n + r] = new_rp;
                        a[r * n + q] = new_rq;
                        a[q * n + r] = new_rq;
                    }
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[j * n + j].total_cmp(&a[i * n + i]).then(i.cmp(&j)));

    let mut evals = Vec::with_capacity(n);
    let mut evecs = vec![0.0f64; expected];
    for (out_k, &src_k) in order.iter().enumerate() {
        evals.push(a[src_k * n + src_k]);
        let mut norm_sq = 0.0f64;
        for r in 0..n {
            let val = v[r * n + src_k];
            evecs[out_k * n + r] = val;
            norm_sq += val * val;
        }
        let norm = norm_sq.sqrt();
        if norm > 0.0 {
            for r in 0..n {
                evecs[out_k * n + r] /= norm;
            }
        }
    }
    Ok((evals, evecs))
}

/// Two-pass Modified Gram-Schmidt orthonormalization of a vector against an orthonormal basis.
fn mgs_orthonormalize_row(vec: &mut [f64], basis: &[Vec<f64>]) -> f64 {
    for _ in 0..2 {
        for q in basis {
            let dot: f64 = vec.iter().zip(q.iter()).map(|(&a, &b)| a * b).sum();
            for (v, &qi) in vec.iter_mut().zip(q.iter()) {
                *v -= dot * qi;
            }
        }
    }
    let norm = vec.iter().map(|&x| x * x).sum::<f64>().sqrt();
    if norm > 0.0 {
        for v in vec.iter_mut() {
            *v /= norm;
        }
    }
    norm
}

/// Computes top `max_rank` right singular vectors and all non-zero squared singular values
/// of an `f32` matrix `M` (`[n_rows, dim]`) using the smaller of `M M^T` and `M^T M`.
fn svd_basis_from_rows_f32(
    m: &[f32],
    n_rows: usize,
    dim: usize,
    max_rank: usize,
) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
    let m_f64: Vec<f64> = m.iter().map(|&v| v as f64).collect();
    svd_basis_from_rows_f64(&m_f64, n_rows, dim, max_rank)
}

/// Computes top `max_rank` right singular vectors and all squared singular values
/// of an `f64` matrix `M` (`[n_rows, dim]`) via cyclic Jacobi on `min(n_rows, dim)`.
fn svd_basis_from_rows_f64(
    m: &[f64],
    n_rows: usize,
    dim: usize,
    max_rank: usize,
) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
    let want_rank = max_rank.min(n_rows).min(dim);
    if dim <= n_rows {
        // Direct Gram C = M^T M [dim, dim]
        let gram_len = dim
            .checked_mul(dim)
            .ok_or_else(|| anyhow!("SVD Gram matrix size overflow: {dim} * {dim}"))?;
        let mut c = vec![0.0f64; gram_len];
        for r in 0..n_rows {
            let row = &m[r * dim..(r + 1) * dim];
            for i in 0..dim {
                let ri = row[i];
                for j in i..dim {
                    c[i * dim + j] += ri * row[j];
                }
            }
        }
        for i in 0..dim {
            for j in (i + 1)..dim {
                c[j * dim + i] = c[i * dim + j];
            }
        }
        let (evals, evecs) = jacobi_eigen_symmetric(&c, dim)?;
        let evals_clean: Vec<f64> = evals.into_iter().map(|v| v.max(0.0)).collect();
        let mut basis = Vec::with_capacity(want_rank);
        for k in 0..want_rank {
            let mut row = evecs[k * dim..(k + 1) * dim].to_vec();
            let norm = mgs_orthonormalize_row(&mut row, &basis);
            if norm > 1e-12 {
                basis.push(row);
            }
        }
        Ok((evals_clean, basis))
    } else {
        // Dual Gram G = M M^T [n_rows, n_rows]
        let dual_len = n_rows
            .checked_mul(n_rows)
            .ok_or_else(|| anyhow!("SVD dual Gram matrix size overflow: {n_rows} * {n_rows}"))?;
        let mut g = vec![0.0f64; dual_len];
        for i in 0..n_rows {
            let row_i = &m[i * dim..(i + 1) * dim];
            for j in i..n_rows {
                let row_j = &m[j * dim..(j + 1) * dim];
                let dot: f64 = row_i.iter().zip(row_j.iter()).map(|(&a, &b)| a * b).sum();
                g[i * n_rows + j] = dot;
                g[j * n_rows + i] = dot;
            }
        }
        let (evals, evecs) = jacobi_eigen_symmetric(&g, n_rows)?;
        let evals_clean: Vec<f64> = evals.into_iter().map(|v| v.max(0.0)).collect();
        let max_ev = evals_clean.first().copied().unwrap_or(0.0);
        let tol = max_ev * 1e-14;
        let mut basis = Vec::with_capacity(want_rank);
        for k in 0..want_rank {
            let ev = evals_clean[k];
            if ev <= tol {
                break;
            }
            let u = &evecs[k * n_rows..(k + 1) * n_rows];
            let inv_sigma = 1.0 / ev.sqrt();
            let mut v = vec![0.0f64; dim];
            for r in 0..n_rows {
                let ur = u[r] * inv_sigma;
                let row = &m[r * dim..(r + 1) * dim];
                for c in 0..dim {
                    v[c] += ur * row[c];
                }
            }
            let norm = mgs_orthonormalize_row(&mut v, &basis);
            if norm > 1e-10 {
                basis.push(v);
            }
        }
        Ok((evals_clean, basis))
    }
}

// ============================================================================
// 6. Additive Gram Algebra & Energy-Balanced Union SVD
// ============================================================================

/// Sufficient statistics `(X^T X, X^T Y)` of a linear regression problem for one domain,
/// supporting exact additive pooling across domains without revisiting raw samples.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GramSummary {
    pub domain: String,
    pub dim_in: usize,
    pub dim_out: usize,
    pub n_samples: usize,
    /// Row-major `[dim_in, dim_in]` symmetric PSD Gram matrix `X^T X` in `f64`.
    pub gram_xtx: Vec<f64>,
    /// Row-major `[dim_in, dim_out]` cross-moment matrix `X^T Y` in `f64`.
    pub rhs_xty: Vec<f64>,
}

impl GramSummary {
    /// Accumulates exact `f64` sufficient statistics `(X^T X, X^T Y)` from `f32` sample matrices
    /// `x: [n_samples, dim_in]` and `y: [n_samples, dim_out]`.
    pub fn from_samples(
        domain: impl Into<String>,
        x: &[f32],
        y: &[f32],
        n_samples: usize,
        dim_in: usize,
        dim_out: usize,
    ) -> Result<Self> {
        let x_f64: Vec<f64> = x.iter().map(|&v| v as f64).collect();
        let y_f64: Vec<f64> = y.iter().map(|&v| v as f64).collect();
        Self::from_samples_f64(domain, &x_f64, &y_f64, n_samples, dim_in, dim_out)
    }

    /// Accumulates exact `f64` sufficient statistics `(X^T X, X^T Y)` from `f64` sample matrices.
    pub fn from_samples_f64(
        domain: impl Into<String>,
        x: &[f64],
        y: &[f64],
        n_samples: usize,
        dim_in: usize,
        dim_out: usize,
    ) -> Result<Self> {
        if n_samples == 0 || dim_in == 0 || dim_out == 0 {
            bail!("GramSummary requires n_samples, dim_in, dim_out >= 1");
        }
        let x_len = n_samples.checked_mul(dim_in).ok_or_else(|| anyhow!("x size overflow"))?;
        let y_len = n_samples.checked_mul(dim_out).ok_or_else(|| anyhow!("y size overflow"))?;
        if x.len() != x_len {
            bail!("GramSummary x len {} != {n_samples} * {dim_in}", x.len());
        }
        if y.len() != y_len {
            bail!("GramSummary y len {} != {n_samples} * {dim_out}", y.len());
        }
        if x.iter().any(|v| !v.is_finite()) {
            bail!("GramSummary x contains non-finite values");
        }
        if y.iter().any(|v| !v.is_finite()) {
            bail!("GramSummary y contains non-finite values");
        }

        let g_len = dim_in
            .checked_mul(dim_in)
            .ok_or_else(|| anyhow!("GramSummary gram_xtx size overflow: {dim_in} * {dim_in}"))?;
        let r_len = dim_in
            .checked_mul(dim_out)
            .ok_or_else(|| anyhow!("GramSummary rhs_xty size overflow: {dim_in} * {dim_out}"))?;
        let mut gram_xtx = vec![0.0f64; g_len];
        let mut rhs_xty = vec![0.0f64; r_len];
        for s in 0..n_samples {
            let xr = &x[s * dim_in..(s + 1) * dim_in];
            let yr = &y[s * dim_out..(s + 1) * dim_out];
            for i in 0..dim_in {
                let xi = xr[i];
                for j in i..dim_in {
                    gram_xtx[i * dim_in + j] += xi * xr[j];
                }
                let rhs_row = &mut rhs_xty[i * dim_out..(i + 1) * dim_out];
                for (dst, &yj) in rhs_row.iter_mut().zip(yr.iter()) {
                    *dst += xi * yj;
                }
            }
        }
        for i in 0..dim_in {
            for j in (i + 1)..dim_in {
                gram_xtx[j * dim_in + i] = gram_xtx[i * dim_in + j];
            }
        }

        Ok(Self {
            domain: domain.into(),
            dim_in,
            dim_out,
            n_samples,
            gram_xtx,
            rhs_xty,
        })
    }

    /// Validates shapes, finiteness, and symmetry of this summary.
    pub fn validate(&self) -> Result<()> {
        if self.dim_in == 0 || self.dim_out == 0 {
            bail!("GramSummary `{}` has zero dimension", self.domain);
        }
        let g_len = self
            .dim_in
            .checked_mul(self.dim_in)
            .ok_or_else(|| anyhow!("GramSummary `{}` gram_xtx size overflow", self.domain))?;
        let r_len = self
            .dim_in
            .checked_mul(self.dim_out)
            .ok_or_else(|| anyhow!("GramSummary `{}` rhs_xty size overflow", self.domain))?;
        if self.gram_xtx.len() != g_len {
            bail!(
                "GramSummary `{}` gram_xtx len {} != {} * {}",
                self.domain,
                self.gram_xtx.len(),
                self.dim_in,
                self.dim_in
            );
        }
        if self.rhs_xty.len() != r_len {
            bail!(
                "GramSummary `{}` rhs_xty len {} != {} * {}",
                self.domain,
                self.rhs_xty.len(),
                self.dim_in,
                self.dim_out
            );
        }
        if self.gram_xtx.iter().any(|v| !v.is_finite()) {
            bail!("GramSummary `{}` gram_xtx contains non-finite values", self.domain);
        }
        if self.rhs_xty.iter().any(|v| !v.is_finite()) {
            bail!("GramSummary `{}` rhs_xty contains non-finite values", self.domain);
        }
        let mut max_abs = 1.0f64;
        for &v in &self.gram_xtx {
            max_abs = max_abs.max(v.abs());
        }
        let tol = GRAM_SYMMETRY_TOL * max_abs;
        for i in 0..self.dim_in {
            for j in (i + 1)..self.dim_in {
                let diff = (self.gram_xtx[i * self.dim_in + j] - self.gram_xtx[j * self.dim_in + i]).abs();
                if diff > tol {
                    bail!(
                        "GramSummary `{}` gram_xtx is asymmetric at ({i},{j}): diff={diff:.3e} > tol={tol:.3e}",
                        self.domain
                    );
                }
            }
        }
        Ok(())
    }

    /// Exact additive merge `G_U = G_1 + G_2`, `R_U = R_1 + R_2`, `n_U = n_1 + n_2`.
    pub fn merge(&self, other: &GramSummary, merged_domain: impl Into<String>) -> Result<Self> {
        self.validate()?;
        other.validate()?;
        if self.dim_in != other.dim_in || self.dim_out != other.dim_out {
            bail!(
                "cannot merge GramSummary `{}` ({}x{}) with `{}` ({}x{})",
                self.domain,
                self.dim_in,
                self.dim_out,
                other.domain,
                other.dim_in,
                other.dim_out
            );
        }
        let gram_xtx: Vec<f64> = self
            .gram_xtx
            .iter()
            .zip(other.gram_xtx.iter())
            .map(|(&a, &b)| a + b)
            .collect();
        let rhs_xty: Vec<f64> = self
            .rhs_xty
            .iter()
            .zip(other.rhs_xty.iter())
            .map(|(&a, &b)| a + b)
            .collect();
        Ok(Self {
            domain: merged_domain.into(),
            dim_in: self.dim_in,
            dim_out: self.dim_out,
            n_samples: self.n_samples.saturating_add(other.n_samples),
            gram_xtx,
            rhs_xty,
        })
    }
}

/// Solution of the exact additively pooled Ridge problem `(sum_d G_d + lambda I) W^T = sum_d R_d`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GramUnionResult {
    pub domains: Vec<String>,
    pub dim_in: usize,
    pub dim_out: usize,
    pub total_samples: usize,
    pub ridge_lambda: f64,
    /// Exact `f64` solution `W^T` of shape `[dim_in, dim_out]` (row-major).
    pub weights_in_out: Vec<f64>,
    /// Transposed `f32` weight matrix `W` of shape `[dim_out, dim_in]` (row-major, matching `Lin`).
    pub weights_out_in: Vec<f32>,
    /// Relative normal-equation residual `||(G_U + lambda I) W^T - R_U||_F / max(||R_U||_F, 1e-12)`.
    pub relative_residual: f64,
}

/// Pools domain [`GramSummary`] objects additively (`G_U = sum_d G_d`, `R_U = sum_d R_d`) and
/// solves `(G_U + ridge_lambda * I) W^T = R_U` in `f64` via SPD Cholesky factorization.
pub fn gram_add_cholesky_union(
    summaries: &[GramSummary],
    ridge_lambda: f64,
) -> Result<GramUnionResult> {
    if summaries.is_empty() {
        bail!("gram_add_cholesky_union requires at least one GramSummary");
    }
    if !ridge_lambda.is_finite() || ridge_lambda < 0.0 {
        bail!("ridge_lambda must be finite and >= 0.0, got {ridge_lambda}");
    }
    for s in summaries {
        s.validate()?;
    }
    let dim_in = summaries[0].dim_in;
    let dim_out = summaries[0].dim_out;
    for (idx, s) in summaries.iter().enumerate().skip(1) {
        if s.dim_in != dim_in || s.dim_out != dim_out {
            bail!(
                "summary {idx} (`{}`) has dims ({}x{}), expected ({dim_in}x{dim_out})",
                s.domain,
                s.dim_in,
                s.dim_out
            );
        }
    }

    let g_len = dim_in
        .checked_mul(dim_in)
        .ok_or_else(|| anyhow!("gram_add_cholesky_union gram size overflow: {dim_in} * {dim_in}"))?;
    let r_len = dim_in
        .checked_mul(dim_out)
        .ok_or_else(|| anyhow!("gram_add_cholesky_union rhs size overflow: {dim_in} * {dim_out}"))?;
    let mut gram_u = vec![0.0f64; g_len];
    let mut rhs_u = vec![0.0f64; r_len];
    let mut total_samples = 0usize;
    let mut domains = Vec::with_capacity(summaries.len());
    for s in summaries {
        domains.push(s.domain.clone());
        total_samples = total_samples.saturating_add(s.n_samples);
        for (dst, &v) in gram_u.iter_mut().zip(s.gram_xtx.iter()) {
            *dst += v;
        }
        for (dst, &v) in rhs_u.iter_mut().zip(s.rhs_xty.iter()) {
            *dst += v;
        }
    }
    for i in 0..dim_in {
        gram_u[i * dim_in + i] += ridge_lambda;
    }

    let weights_in_out = cholesky_solve_multi_rhs(&gram_u, &rhs_u, dim_in, dim_out)?;

    // Exact relative residual ||A X - B||_F / ||B||_F.
    let mut res_sq = 0.0f64;
    let mut rhs_sq = 0.0f64;
    for i in 0..dim_in {
        for c in 0..dim_out {
            let mut ax = 0.0f64;
            for j in 0..dim_in {
                ax += gram_u[i * dim_in + j] * weights_in_out[j * dim_out + c];
            }
            let b_ic = rhs_u[i * dim_out + c];
            let diff = ax - b_ic;
            res_sq += diff * diff;
            rhs_sq += b_ic * b_ic;
        }
    }
    let relative_residual = if rhs_sq > 0.0 {
        (res_sq / rhs_sq).sqrt()
    } else {
        res_sq.sqrt()
    };

    // Transpose W^T [dim_in, dim_out] -> W [dim_out, dim_in] for row-major Lin consumption.
    let w_len = dim_out
        .checked_mul(dim_in)
        .ok_or_else(|| anyhow!("gram_add_cholesky_union weight size overflow: {dim_out} * {dim_in}"))?;
    let mut weights_out_in = vec![0.0f32; w_len];
    for r in 0..dim_out {
        for c in 0..dim_in {
            let val_f64 = weights_in_out[c * dim_out + r];
            let val_f32 = val_f64 as f32;
            if !val_f32.is_finite() {
                bail!(
                    "gram_add_cholesky_union weight at ({r},{c}) overflowed f32 (f64={val_f64:.3e}); increase ridge_lambda"
                );
            }
            weights_out_in[r * dim_in + c] = val_f32;
        }
    }

    Ok(GramUnionResult {
        domains,
        dim_in,
        dim_out,
        total_samples,
        ridge_lambda,
        weights_in_out,
        weights_out_in,
        relative_residual,
    })
}

fn default_domain_weight() -> f64 {
    1.0
}

/// One domain's orthonormal subspace basis `Q_d` with optional singular values and mixing weight.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DomainBasis {
    pub domain: String,
    pub dim: usize,
    pub rank: usize,
    /// Row-major `[rank, dim]` basis vectors `Q_d`.
    pub basis: Vec<f32>,
    /// Optional positive singular values `[rank]` (defaults to uniform `1.0` per vector).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub singular_values: Option<Vec<f64>>,
    /// Positive domain mixing weight (defaults to `1.0`).
    #[serde(default = "default_domain_weight")]
    pub weight: f64,
}

/// Pairwise principal cosines between two domain subspaces `Q_a` and `Q_b`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DomainPrincipalCosines {
    pub domain_a: String,
    pub domain_b: String,
    /// Principal cosines `cos(theta_1) >= ... >= cos(theta_m)` in `[0.0, 1.0]`.
    pub cosines: Vec<f64>,
    pub max_cosine: f64,
    pub mean_cosine: f64,
    pub min_cosine: f64,
    /// Grassmann projection distance `sqrt(m - sum_k cos^2(theta_k))`.
    pub grassmann_distance: f64,
}

/// Per-domain subspace energy retention inside the unified basis `Q_U`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DomainUnionRetention {
    pub domain: String,
    /// Fraction `||Q_d Q_U^T||_F^2 / rank_d` in `[0.0, 1.0]`.
    pub retention: f64,
}

/// Output of [`energy_balanced_union_svd`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnergyBalancedUnionResult {
    pub domains: Vec<String>,
    pub dim: usize,
    pub union_rank: usize,
    /// Row-major `[union_rank, dim]` unified orthonormal basis `Q_U`.
    pub basis: Vec<f32>,
    /// Singular values of the energy-balanced stacked matrix (descending).
    pub singular_values: Vec<f64>,
    /// Effective rank `exp(H(p))` of the union spectrum (`sigma_k^2`).
    pub effective_rank: f64,
    /// Per-domain subspace retention inside `Q_U`.
    pub domain_retentions: Vec<DomainUnionRetention>,
    /// Pairwise principal cosines across all unordered pairs of input domains.
    pub principal_cosines: Vec<DomainPrincipalCosines>,
}

/// Computes an energy-balanced unified orthonormal basis `Q_U` across multiple domains
/// via cyclic Jacobi eigendecomposition (`f64`), together with exact pairwise principal
/// cosines between domains.
///
/// Each domain's basis rows are normalized to unit total squared energy (scaled by
/// `sqrt(weight_d)`) before stacking so high-magnitude domains cannot drown out lower-scale
/// domains.
pub fn energy_balanced_union_svd(
    domains: &[DomainBasis],
    target_rank: usize,
) -> Result<EnergyBalancedUnionResult> {
    if domains.is_empty() {
        bail!("energy_balanced_union_svd requires at least one domain basis");
    }
    if target_rank == 0 {
        bail!("energy_balanced_union_svd requires target_rank >= 1");
    }

    let dim = domains[0].dim;
    if dim == 0 {
        bail!("energy_balanced_union_svd requires dim >= 1");
    }

    // Validate and orthonormalize each domain basis in f64 for exact principal cosines.
    let mut ortho_domains: Vec<(String, Vec<Vec<f64>>, Vec<f64>, f64)> = Vec::with_capacity(domains.len());
    let mut total_rows = 0usize;

    for (idx, d) in domains.iter().enumerate() {
        if d.dim != dim {
            bail!("domain {idx} (`{}`) has dim {}, expected {dim}", d.domain, d.dim);
        }
        if d.rank == 0 {
            bail!("domain {idx} (`{}`) has rank 0", d.domain);
        }
        if !d.weight.is_finite() || d.weight <= 0.0 {
            bail!("domain {idx} (`{}`) weight must be finite and > 0, got {}", d.domain, d.weight);
        }
        let expected = d.rank.checked_mul(d.dim).ok_or_else(|| anyhow!("domain basis size overflow"))?;
        if d.basis.len() != expected {
            bail!("domain {idx} (`{}`) basis len {} != {} * {}", d.domain, d.basis.len(), d.rank, d.dim);
        }
        if d.basis.iter().any(|v| !v.is_finite()) {
            bail!("domain {idx} (`{}`) basis contains non-finite values", d.domain);
        }
        let sigmas: Vec<f64> = match &d.singular_values {
            Some(sv) => {
                if sv.len() != d.rank {
                    bail!(
                        "domain {idx} (`{}`) singular_values len {} != rank {}",
                        d.domain,
                        sv.len(),
                        d.rank
                    );
                }
                if sv.iter().any(|&v| !v.is_finite() || v < 0.0) {
                    bail!("domain {idx} (`{}`) singular_values must be finite and >= 0", d.domain);
                }
                sv.clone()
            }
            None => vec![1.0; d.rank],
        };

        let mut q_rows: Vec<Vec<f64>> = Vec::with_capacity(d.rank);
        let mut kept_sigmas: Vec<f64> = Vec::with_capacity(d.rank);
        for r in 0..d.rank {
            let mut row: Vec<f64> = d.basis[r * dim..(r + 1) * dim].iter().map(|&v| v as f64).collect();
            let norm = mgs_orthonormalize_row(&mut row, &q_rows);
            if norm > 1e-10 {
                q_rows.push(row);
                kept_sigmas.push(sigmas[r]);
            }
        }
        if q_rows.is_empty() {
            bail!("domain {idx} (`{}`) basis is numerically zero", d.domain);
        }
        let energy: f64 = kept_sigmas.iter().map(|&s| s * s).sum();
        if energy <= 0.0 {
            bail!("domain {idx} (`{}`) has zero singular-value energy", d.domain);
        }
        total_rows = total_rows
            .checked_add(q_rows.len())
            .ok_or_else(|| anyhow!("union SVD total_rows overflow"))?;
        ortho_domains.push((d.domain.clone(), q_rows, kept_sigmas, d.weight));
    }

    // Build energy-balanced stacked matrix M [total_rows, dim].
    let stacked_len = total_rows
        .checked_mul(dim)
        .ok_or_else(|| anyhow!("union SVD stacked matrix size overflow: {total_rows} * {dim}"))?;
    let mut stacked = vec![0.0f64; stacked_len];
    let mut cursor = 0usize;
    for (_, q_rows, sigmas, weight) in &ortho_domains {
        let energy: f64 = sigmas.iter().map(|&s| s * s).sum();
        let scale = (weight / energy).sqrt();
        for (row, &sigma) in q_rows.iter().zip(sigmas.iter()) {
            let w = scale * sigma;
            let dst = &mut stacked[cursor * dim..(cursor + 1) * dim];
            for (d_val, &q_val) in dst.iter_mut().zip(row.iter()) {
                *d_val = w * q_val;
            }
            cursor += 1;
        }
    }

    let (evals, union_rows) = svd_basis_from_rows_f64(&stacked, total_rows, dim, target_rank)?;
    let union_rank = union_rows.len();
    let singular_values: Vec<f64> = evals.iter().map(|&ev| ev.max(0.0).sqrt()).collect();
    let effective_rank = effective_rank_from_eigenvalues(&evals);

    // Compute per-domain subspace retention ||Q_d Q_U^T||_F^2 / rank_d.
    let mut domain_retentions = Vec::with_capacity(ortho_domains.len());
    for (name, q_rows, _, _) in &ortho_domains {
        let mut frob_sq = 0.0f64;
        for qd in q_rows {
            for qu in &union_rows {
                let dot: f64 = qd.iter().zip(qu.iter()).map(|(&a, &b)| a * b).sum();
                frob_sq += dot * dot;
            }
        }
        let retention = (frob_sq / (q_rows.len() as f64)).clamp(0.0, 1.0);
        domain_retentions.push(DomainUnionRetention {
            domain: name.clone(),
            retention,
        });
    }

    // Compute exact pairwise principal cosines via SVD of cross-Gram B = Q_a Q_b^T.
    let mut principal_cosines = Vec::new();
    for i in 0..ortho_domains.len() {
        for j in (i + 1)..ortho_domains.len() {
            let (name_a, qa, _, _) = &ortho_domains[i];
            let (name_b, qb, _, _) = &ortho_domains[j];
            let ra = qa.len();
            let rb = qb.len();
            let m = ra.min(rb);
            // Cross-Gram B [ra, rb]
            let b_len = ra
                .checked_mul(rb)
                .ok_or_else(|| anyhow!("cross-Gram size overflow: {ra} * {rb}"))?;
            let mut b = vec![0.0f64; b_len];
            for a_idx in 0..ra {
                for b_idx in 0..rb {
                    let dot: f64 = qa[a_idx].iter().zip(qb[b_idx].iter()).map(|(&x, &y)| x * y).sum();
                    b[a_idx * rb + b_idx] = dot;
                }
            }
            let (ev_cross, _) = if ra <= rb {
                let bbt_len = ra
                    .checked_mul(ra)
                    .ok_or_else(|| anyhow!("cross-Gram B*B^T size overflow: {ra} * {ra}"))?;
                let mut bbt = vec![0.0f64; bbt_len];
                for p in 0..ra {
                    for q in p..ra {
                        let mut sum = 0.0f64;
                        for k in 0..rb {
                            sum += b[p * rb + k] * b[q * rb + k];
                        }
                        bbt[p * ra + q] = sum;
                        bbt[q * ra + p] = sum;
                    }
                }
                jacobi_eigen_symmetric(&bbt, ra)?
            } else {
                let btb_len = rb
                    .checked_mul(rb)
                    .ok_or_else(|| anyhow!("cross-Gram B^T*B size overflow: {rb} * {rb}"))?;
                let mut btb = vec![0.0f64; btb_len];
                for p in 0..rb {
                    for q in p..rb {
                        let mut sum = 0.0f64;
                        for k in 0..ra {
                            sum += b[k * rb + p] * b[k * rb + q];
                        }
                        btb[p * rb + q] = sum;
                        btb[q * rb + p] = sum;
                    }
                }
                jacobi_eigen_symmetric(&btb, rb)?
            };
            let cosines: Vec<f64> = ev_cross
                .iter()
                .take(m)
                .map(|&ev| ev.clamp(0.0, 1.0).sqrt().clamp(0.0, 1.0))
                .collect();
            let max_cosine = cosines.first().copied().unwrap_or(0.0);
            let min_cosine = cosines.last().copied().unwrap_or(0.0);
            let mean_cosine = if cosines.is_empty() {
                0.0
            } else {
                cosines.iter().sum::<f64>() / (cosines.len() as f64)
            };
            let cos_sq_sum: f64 = cosines.iter().map(|&c| c * c).sum();
            let grassmann_distance = ((m as f64) - cos_sq_sum).max(0.0).sqrt();
            principal_cosines.push(DomainPrincipalCosines {
                domain_a: name_a.clone(),
                domain_b: name_b.clone(),
                cosines,
                max_cosine,
                mean_cosine,
                min_cosine,
                grassmann_distance,
            });
        }
    }

    let basis_len = union_rank
        .checked_mul(dim)
        .ok_or_else(|| anyhow!("union basis size overflow: {union_rank} * {dim}"))?;
    let mut basis = Vec::with_capacity(basis_len);
    for row in &union_rows {
        basis.extend(row.iter().map(|&v| v as f32));
    }

    Ok(EnergyBalancedUnionResult {
        domains: ortho_domains.into_iter().map(|(name, _, _, _)| name).collect(),
        dim,
        union_rank,
        basis,
        singular_values,
        effective_rank,
        domain_retentions,
        principal_cosines,
    })
}

// ============================================================================
// 7. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn deterministic_vec(len: usize, seed: u64) -> Vec<f32> {
        let mut rng = SplitMix64::new(seed);
        (0..len)
            .map(|_| {
                let u = ((rng.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
                ((u * 2.0) - 1.0) as f32
            })
            .collect()
    }

    #[test]
    fn fwht_involution_and_norm_preservation() {
        for &n in &[16usize, 64, 256, 1024] {
            let orig = deterministic_vec(n, 0xF100 + n as u64);
            let norm_orig: f64 = orig.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();

            let mut v = orig.clone();
            fwht_inplace(&mut v).expect("fwht forward");
            let norm_after: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
            assert!(
                (norm_after - norm_orig).abs() / norm_orig < 1e-5,
                "N={n}: norm mismatch orig={norm_orig} after={norm_after}"
            );

            // Second transform recovers x exactly (H(H(x)) == x).
            fwht_inplace(&mut v).expect("fwht inverse");
            let max_err = orig
                .iter()
                .zip(v.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_err < 1e-5, "N={n}: involution max_err={max_err}");
        }
        assert!(fwht_inplace(&mut []).is_err());
        assert!(fwht_inplace(&mut [1.0, 2.0, 3.0]).is_err());
    }

    #[test]
    fn simd_vs_scalar_parity_all_kernels() {
        for &n in &[1usize, 3, 7, 15, 16, 33, 127, 257] {
            let a = deterministic_vec(n, 101 + n as u64);
            let b = deterministic_vec(n, 202 + n as u64);

            let d_fast = dot_f32(&a, &b);
            let d_ref = dot_f32_scalar(&a, &b);
            assert!(
                (d_fast - d_ref).abs() < 1e-5,
                "dot parity failed for n={n} ({}): fast={d_fast} ref={d_ref}",
                active_simd_backend()
            );

            let mut y_fast = b.clone();
            let mut y_ref = b.clone();
            axpy_f32(1.375, &a, &mut y_fast);
            axpy_f32_scalar(1.375, &a, &mut y_ref);
            let max_axpy = y_fast
                .iter()
                .zip(y_ref.iter())
                .map(|(&u, &v)| (u - v).abs())
                .fold(0.0f32, f32::max);
            assert!(max_axpy < 1e-5, "axpy parity failed for n={n}: {max_axpy}");
        }

        // matvec parity + bounds checking
        let rows = 19;
        let cols = 37;
        let m = deterministic_vec(rows * cols, 303);
        let x = deterministic_vec(cols, 404);
        let mut o_fast = vec![0.0f32; rows];
        let mut o_ref = vec![0.0f32; rows];
        matvec_f32(&m, rows, cols, &x, &mut o_fast).unwrap();
        matvec_f32_scalar(&m, rows, cols, &x, &mut o_ref).unwrap();
        let max_mv = o_fast
            .iter()
            .zip(o_ref.iter())
            .map(|(&u, &v)| (u - v).abs())
            .fold(0.0f32, f32::max);
        assert!(max_mv < 1e-5, "matvec parity failed: {max_mv}");
        assert!(matvec_f32(&m, rows, cols, &x[..cols - 1], &mut o_fast).is_err());

        // FWHT SIMD vs scalar parity
        for &n in &[16usize, 64, 256] {
            let mut v_fast = deterministic_vec(n, 505 + n as u64);
            let mut v_ref = v_fast.clone();
            fwht_inplace(&mut v_fast).unwrap();
            fwht_inplace_scalar(&mut v_ref).unwrap();
            let max_fwht = v_fast
                .iter()
                .zip(v_ref.iter())
                .map(|(&u, &v)| (u - v).abs())
                .fold(0.0f32, f32::max);
            assert!(max_fwht < 1e-5, "fwht parity failed for n={n}: {max_fwht}");
        }
    }

    #[test]
    fn srht_preserves_norms_inner_products_and_subspace_rank() {
        // Test SRHT Johnson-Lindenstrauss norm & inner-product preservation averaged over seeds,
        // plus exact preservation when sketch_dim == padded_dim.
        let dim = 200;
        let u = deterministic_vec(dim, 777);
        let v = deterministic_vec(dim, 888);
        let true_uu = dot_f32(&u, &u) as f64;
        let true_uv = dot_f32(&u, &v) as f64;

        // Exact when sketch_dim == padded_dim (256): S^T S = I.
        let exact_plan = SrhtPlan::new(dim, 256, 12345).unwrap();
        let su_exact = exact_plan.sketch_vector(&u).unwrap();
        let sv_exact = exact_plan.sketch_vector(&v).unwrap();
        assert!(((dot_f32(&su_exact, &su_exact) as f64) - true_uu).abs() / true_uu < 1e-5);
        assert!(((dot_f32(&su_exact, &sv_exact) as f64) - true_uv).abs() < 1e-4);

        // Unbiased expectation across independent SRHT draws at s = 128 (< 256).
        let trials = 32usize;
        let mut sum_uu = 0.0f64;
        let mut sum_uv = 0.0f64;
        for t in 0..trials {
            let plan = SrhtPlan::new(dim, 128, 0xABCD_0000 + t as u64).unwrap();
            let su = plan.sketch_vector(&u).unwrap();
            let sv = plan.sketch_vector(&v).unwrap();
            sum_uu += dot_f32(&su, &su) as f64;
            sum_uv += dot_f32(&su, &sv) as f64;
        }
        let mean_uu = sum_uu / (trials as f64);
        let mean_uv = sum_uv / (trials as f64);
        assert!(
            (mean_uu - true_uu).abs() / true_uu < 0.08,
            "SRHT mean norm^2 {mean_uu} drifted from {true_uu}"
        );
        assert!(
            (mean_uv - true_uv).abs() / true_uu < 0.08,
            "SRHT mean dot {mean_uv} drifted from {true_uv}"
        );

        // Rank-3 synthetic matrix sketched via sketch_subspace_analysis recovers effective rank ~ 3.
        let n_samples = 96;
        let d = 24;
        let mut samples = vec![0.0f32; n_samples * d];
        let coeffs = deterministic_vec(n_samples * 3, 999);
        for i in 0..n_samples {
            samples[i * d] = coeffs[i * 3] * 2.0;
            samples[i * d + 1] = coeffs[i * 3 + 1] * 1.8;
            samples[i * d + 2] = coeffs[i * 3 + 2] * 1.6;
        }
        let rep = sketch_subspace_analysis(
            &samples,
            n_samples,
            d,
            &SubspaceSketchConfig {
                sketch_dim: 64,
                rank: 4,
                seed: 42,
                center: true,
            },
        )
        .unwrap();
        assert!(
            rep.effective_rank > 2.4 && rep.effective_rank < 3.5,
            "expected effective rank ~3, got {}",
            rep.effective_rank
        );
        assert_eq!(rep.basis.len(), rep.rank * d);
    }

    #[test]
    fn route_subspace_energy_selects_chart_and_detects_ood() {
        let dim = 8;
        // Chart A spans dims {0, 1}; Chart B spans dims {2, 3}.
        let mut basis_a = vec![0.0f32; 2 * dim];
        basis_a[0] = 1.0;
        basis_a[dim + 1] = 1.0;
        let mut basis_b = vec![0.0f32; 2 * dim];
        basis_b[2] = 1.0;
        basis_b[dim + 3] = 1.0;
        let charts = vec![
            SubspaceChart { name: "chart_a".into(), dim, rank: 2, basis: basis_a },
            SubspaceChart { name: "chart_b".into(), dim, rank: 2, basis: basis_b },
        ];

        // Query aligned with chart B
        let q_b = vec![0.1, 0.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0];
        let res_b = route_subspace_energy(&q_b, &charts, 0.7).unwrap();
        assert!(!res_b.is_ood);
        assert_eq!(res_b.selected_chart.as_deref(), Some("chart_b"));
        assert!(res_b.best_energy > 0.99);

        // Orthogonal OOD query lying in dims {4, 5, 6, 7}
        let q_ood = vec![0.0, 0.0, 0.0, 0.0, 1.0, -2.0, 0.5, 1.5];
        let res_ood = route_subspace_energy(&q_ood, &charts, 0.25).unwrap();
        assert!(res_ood.is_ood);
        assert_eq!(res_ood.selected_chart, None);
        assert!(res_ood.best_energy < 1e-12);

        // Zero query vector safely triggers OOD without NaN.
        let res_zero = route_subspace_energy(&vec![0.0; dim], &charts, 0.1).unwrap();
        assert!(res_zero.is_ood);
        assert_eq!(res_zero.selected_chart, None);
    }

    #[test]
    fn additive_gram_union_matches_pooled_raw_ridge_exactly() {
        let dim_in = 12;
        let dim_out = 6;
        let n_a = 40;
        let n_b = 55;
        let n_c = 35;
        let lambda = 0.25;

        let xa = deterministic_vec(n_a * dim_in, 1001);
        let ya = deterministic_vec(n_a * dim_out, 1002);
        let xb = deterministic_vec(n_b * dim_in, 1003);
        let yb = deterministic_vec(n_b * dim_out, 1004);
        let xc = deterministic_vec(n_c * dim_in, 1005);
        let yc = deterministic_vec(n_c * dim_out, 1006);

        let sa = GramSummary::from_samples("dom_a", &xa, &ya, n_a, dim_in, dim_out).unwrap();
        let sb = GramSummary::from_samples("dom_b", &xb, &yb, n_b, dim_in, dim_out).unwrap();
        let sc = GramSummary::from_samples("dom_c", &xc, &yc, n_c, dim_in, dim_out).unwrap();
        let union = gram_add_cholesky_union(&[sa, sb, sc], lambda).unwrap();

        // Direct pooled raw Ridge on concatenated [xa; xb; xc] and [ya; yb; yc].
        let mut x_all = Vec::with_capacity((n_a + n_b + n_c) * dim_in);
        x_all.extend_from_slice(&xa);
        x_all.extend_from_slice(&xb);
        x_all.extend_from_slice(&xc);
        let mut y_all = Vec::with_capacity((n_a + n_b + n_c) * dim_out);
        y_all.extend_from_slice(&ya);
        y_all.extend_from_slice(&yb);
        y_all.extend_from_slice(&yc);
        let s_all = GramSummary::from_samples("pooled", &x_all, &y_all, n_a + n_b + n_c, dim_in, dim_out).unwrap();
        let direct = gram_add_cholesky_union(&[s_all], lambda).unwrap();

        let max_diff = union
            .weights_in_out
            .iter()
            .zip(direct.weights_in_out.iter())
            .map(|(&u, &d)| (u - d).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_diff < 1e-9,
            "additive Gram union differed from pooled raw Ridge by {max_diff:.3e}"
        );
        assert!(union.relative_residual < 1e-12);
        assert_eq!(union.total_samples, n_a + n_b + n_c);
    }

    #[test]
    fn energy_balanced_union_svd_orthonormality_and_principal_cosines() {
        let dim = 10;
        // Domain 1: span{e0, e1} with HUGE singular values [1000, 1000].
        let mut b1 = vec![0.0f32; 2 * dim];
        b1[0] = 1.0;
        b1[dim + 1] = 1.0;
        // Domain 2: span{e1, e2} with TINY singular values [0.01, 0.01].
        // Shares e1 (cos = 1.0) and is orthogonal on e0 vs e2 (cos = 0.0).
        let mut b2 = vec![0.0f32; 2 * dim];
        b2[1] = 1.0;
        b2[dim + 2] = 1.0;

        let res = energy_balanced_union_svd(
            &[
                DomainBasis {
                    domain: "high_scale".into(),
                    dim,
                    rank: 2,
                    basis: b1,
                    singular_values: Some(vec![1000.0, 1000.0]),
                    weight: 1.0,
                },
                DomainBasis {
                    domain: "low_scale".into(),
                    dim,
                    rank: 2,
                    basis: b2,
                    singular_values: Some(vec![0.01, 0.01]),
                    weight: 1.0,
                },
            ],
            3,
        )
        .unwrap();

        assert_eq!(res.union_rank, 3);
        // Check exact orthonormality Q_U Q_U^T == I_3
        for i in 0..res.union_rank {
            for j in 0..res.union_rank {
                let row_i = &res.basis[i * dim..(i + 1) * dim];
                let row_j = &res.basis[j * dim..(j + 1) * dim];
                let dot: f64 = row_i
                    .iter()
                    .zip(row_j.iter())
                    .map(|(&a, &b)| (a as f64) * (b as f64))
                    .sum();
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (dot - expected).abs() < 1e-5,
                    "union basis not orthonormal at ({i},{j}): dot={dot}"
                );
            }
        }
        // Both domains must have 100% retention despite 100,000x singular-value scale difference!
        for ret in &res.domain_retentions {
            assert!(
                ret.retention > 0.9999,
                "domain `{}` lost energy under scale imbalance: {}",
                ret.domain,
                ret.retention
            );
        }
        // Principal cosines between span{e0, e1} and span{e1, e2} are exactly [1.0, 0.0].
        assert_eq!(res.principal_cosines.len(), 1);
        let pc = &res.principal_cosines[0];
        assert_eq!(pc.cosines.len(), 2);
        assert!((pc.cosines[0] - 1.0).abs() < 1e-9, "expected cos_1=1, got {}", pc.cosines[0]);
        assert!(pc.cosines[1].abs() < 1e-9, "expected cos_2=0, got {}", pc.cosines[1]);
        assert!((pc.grassmann_distance - 1.0).abs() < 1e-9);
    }

    #[test]
    fn gram_union_rejects_f64_to_f32_overflow_instead_of_emitting_inf() {
        let summary = GramSummary {
            domain: "huge_rhs".into(),
            dim_in: 1,
            dim_out: 1,
            n_samples: 1,
            gram_xtx: vec![1.0],
            rhs_xty: vec![1e45],
        };
        let err = gram_add_cholesky_union(&[summary], 0.0).unwrap_err();
        assert!(
            err.to_string().contains("overflowed f32"),
            "expected explicit f32 overflow error, got: {err}"
        );
    }
}
