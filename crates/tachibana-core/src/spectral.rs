//! Pure-Rust, network-free (`wasm32`-compatible) spectral linear algebra primitives for
//! Tachibana: thin Householder QR, one-sided Jacobi SVD, exact factored LoRA / `LNLR`
//! spectrum analysis, and matrix-free adapter overlap & quantization-damage metrics.
//!
//! All decompositions run in `f64` precision and never materialize dense `[out_dim, in_dim]`
//! delta matrices.

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

/// Hard upper bound on factored rank supported by exact small-core QR-SVD.
pub const MAX_FACTORED_RANK: usize = 1024;

/// Exact singular-value spectrum summary of a factored matrix `ΔW = gain * B * A`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FactoredSpectrum {
    /// Factored rank `r` of `(A [r x in_dim], B [out_dim x r])`.
    pub rank: usize,
    /// Frobenius norm `‖ΔW‖_F = sqrt(sum_i sigma_i^2)`.
    pub frob: f64,
    /// Descending singular values `sigma_1 >= sigma_2 >= ... >= 0`.
    pub sigma: Vec<f64>,
    /// Stable rank `‖ΔW‖_F^2 / sigma_1^2` (0.0 if `ΔW == 0`).
    pub stable_rank: f64,
    /// Roy–Vetterli Shannon effective rank `exp(-sum p_i ln p_i)`, where `p_i = sigma_i^2 / ‖ΔW‖_F^2`.
    pub shannon_rank: f64,
    /// Energy fraction carried by the dominant singular direction `sigma_1^2 / ‖ΔW‖_F^2`.
    pub top1_share: f64,
    /// Minimum rank `k` whose cumulative squared singular-value energy reaches `energy_target`.
    pub rank_at_energy: usize,
    /// Requested cumulative energy threshold in `(0, 1]`.
    pub energy_target: f64,
}

/// Matrix-free inner-product / overlap summary between two factored matrices on the same shape.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FactoredOverlap {
    /// Frobenius inner product `⟨ΔW_1, ΔW_2⟩_F = g_1 g_2 tr((A_1 A_2^T)(B_2^T B_1))`.
    pub frob_inner: f64,
    /// Frobenius norm of `ΔW_1`.
    pub frob_a: f64,
    /// Frobenius norm of `ΔW_2`.
    pub frob_b: f64,
    /// Cosine similarity `⟨ΔW_1, ΔW_2⟩_F / (‖ΔW_1‖_F ‖ΔW_2‖_F)`, `None` if either is zero.
    pub cosine: Option<f64>,
    /// Exact Frobenius distance `‖ΔW_1 - ΔW_2‖_F`.
    pub diff_frob: f64,
    /// Relative distance `‖ΔW_1 - ΔW_2‖_F / ‖ΔW_2‖_F`, `None` if `ΔW_2` is zero.
    pub rel_diff_to_b: Option<f64>,
}

/// Computes the thin upper-trapezoidal factor `R` (`[k x cols]`, `k = min(rows, cols)`) of
/// row-major `X` (`[rows x cols]`) via Householder reflections in `f64`, such that
/// `X^T X == R^T R` up to floating-point rounding.
pub fn householder_r_f64(x: &[f64], rows: usize, cols: usize) -> Result<(Vec<f64>, usize)> {
    if rows == 0 || cols == 0 {
        bail!("householder_r_f64: matrix dimensions must be non-zero ({rows}x{cols})");
    }
    if x.len() != rows.saturating_mul(cols) {
        bail!(
            "householder_r_f64: length {} does not match {rows}x{cols}",
            x.len()
        );
    }
    let k = rows.min(cols);
    let mut a = x.to_vec();
    let mut v = vec![0.0f64; rows];

    for j in 0..k {
        let mut norm_sq = 0.0f64;
        for i in j..rows {
            let val = a[i * cols + j];
            norm_sq += val * val;
        }
        let norm = norm_sq.sqrt();
        if norm == 0.0 {
            continue;
        }
        let x0 = a[j * cols + j];
        let alpha = if x0 >= 0.0 { -norm } else { norm };
        let v0 = x0 - alpha;
        v[j] = v0;
        let mut v_norm_sq = v0 * v0;
        for i in (j + 1)..rows {
            let val = a[i * cols + j];
            v[i] = val;
            v_norm_sq += val * val;
        }
        if v_norm_sq == 0.0 {
            continue;
        }
        let beta = 2.0 / v_norm_sq;
        a[j * cols + j] = alpha;
        for i in (j + 1)..rows {
            a[i * cols + j] = 0.0;
        }
        for c in (j + 1)..cols {
            let mut dot = 0.0f64;
            for i in j..rows {
                dot += v[i] * a[i * cols + c];
            }
            let scale = beta * dot;
            for i in j..rows {
                a[i * cols + c] -= scale * v[i];
            }
        }
    }

    let mut r = vec![0.0f64; k * cols];
    for i in 0..k {
        for c in i..cols {
            r[i * cols + c] = a[i * cols + c];
        }
    }
    Ok((r, k))
}

/// Computes all descending singular values of a small row-major matrix `M` (`[rows x cols]`)
/// via one-sided Jacobi orthogonalization in `f64`.
pub fn jacobi_svd_values(m: &[f64], rows: usize, cols: usize) -> Result<Vec<f64>> {
    if rows == 0 || cols == 0 {
        return Ok(Vec::new());
    }
    if m.len() != rows.saturating_mul(cols) {
        bail!(
            "jacobi_svd_values: length {} does not match {rows}x{cols}",
            m.len()
        );
    }

    // Ensure tall-or-square (`p >= q`) by transposing when `rows < cols`.
    let (p, q, mut a) = if rows >= cols {
        (rows, cols, m.to_vec())
    } else {
        let mut t = vec![0.0f64; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                t[c * rows + r] = m[r * cols + c];
            }
        }
        (cols, rows, t)
    };

    if q == 1 {
        let norm = a.iter().map(|&v| v * v).sum::<f64>().sqrt();
        return Ok(vec![norm]);
    }

    let max_sweeps = 64usize;
    let eps = 1e-14f64;

    for _ in 0..max_sweeps {
        let mut converged = true;
        for i in 0..q {
            for j in (i + 1)..q {
                let (mut aii, mut ajj, mut aij) = (0.0f64, 0.0f64, 0.0f64);
                for r in 0..p {
                    let xi = a[r * q + i];
                    let xj = a[r * q + j];
                    aii += xi * xi;
                    ajj += xj * xj;
                    aij += xi * xj;
                }
                let denom = (aii * ajj).sqrt();
                if denom == 0.0 || aij.abs() <= eps * denom {
                    continue;
                }
                converged = false;
                let tau = (ajj - aii) / (2.0 * aij);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                for r in 0..p {
                    let xi = a[r * q + i];
                    let xj = a[r * q + j];
                    a[r * q + i] = c * xi - s * xj;
                    a[r * q + j] = s * xi + c * xj;
                }
            }
        }
        if converged {
            break;
        }
    }

    let mut sigmas = Vec::with_capacity(q);
    for j in 0..q {
        let mut s2 = 0.0f64;
        for r in 0..p {
            let v = a[r * q + j];
            s2 += v * v;
        }
        sigmas.push(s2.sqrt());
    }
    sigmas.sort_by(|x, y| y.total_cmp(x));
    Ok(sigmas)
}

/// Computes the exact singular-value spectrum of `ΔW = gain * B * A` where `A` is `[rank x in_dim]`
/// and `B` is `[out_dim x rank]`, without materializing `[out_dim x in_dim]`.
pub fn factored_lora_spectrum(
    a: &[f32],
    b: &[f32],
    rank: usize,
    in_dim: usize,
    out_dim: usize,
    gain: f64,
    energy_target: f64,
) -> Result<FactoredSpectrum> {
    if rank == 0 || rank > MAX_FACTORED_RANK {
        bail!("factored_lora_spectrum: rank {rank} outside 1..={MAX_FACTORED_RANK}");
    }
    if in_dim == 0 || out_dim == 0 {
        bail!("factored_lora_spectrum: dimensions must be non-zero ({out_dim}x{in_dim})");
    }
    if a.len() != rank.saturating_mul(in_dim) {
        bail!("factored_lora_spectrum: A length {} != {}x{}", a.len(), rank, in_dim);
    }
    if b.len() != out_dim.saturating_mul(rank) {
        bail!("factored_lora_spectrum: B length {} != {}x{}", b.len(), out_dim, rank);
    }
    if !gain.is_finite() {
        bail!("factored_lora_spectrum: non-finite gain {gain}");
    }
    let energy_target = energy_target.clamp(1e-6, 1.0);

    // B is [out_dim x rank] -> thin R_B is [k_b x rank]
    let b_f64: Vec<f64> = b.iter().map(|&v| v as f64).collect();
    let (r_b, k_b) = householder_r_f64(&b_f64, out_dim, rank)?;

    // A^T is [in_dim x rank] -> thin R_A is [k_a x rank]
    let mut at_f64 = vec![0.0f64; in_dim * rank];
    for r in 0..rank {
        for c in 0..in_dim {
            at_f64[c * rank + r] = a[r * in_dim + c] as f64;
        }
    }
    let (r_a, k_a) = householder_r_f64(&at_f64, in_dim, rank)?;

    // Small core M = gain * R_B * R_A^T has shape [k_b x k_a].
    let mut core = vec![0.0f64; k_b * k_a];
    for i in 0..k_b {
        for j in 0..k_a {
            let mut acc = 0.0f64;
            for k in 0..rank {
                acc += r_b[i * rank + k] * r_a[j * rank + k];
            }
            core[i * k_a + j] = gain * acc;
        }
    }

    let sigma = jacobi_svd_values(&core, k_b, k_a)?;
    Ok(summarize_spectrum(rank, sigma, energy_target))
}

/// Summarizes a descending singular-value slice into spectral forensics metrics.
pub fn summarize_spectrum(rank: usize, mut sigma: Vec<f64>, energy_target: f64) -> FactoredSpectrum {
    sigma.sort_by(|x, y| y.total_cmp(x));
    let energy_target = energy_target.clamp(1e-6, 1.0);
    let total_e: f64 = sigma.iter().map(|&s| s * s).sum();
    let frob = total_e.sqrt();
    if total_e <= 0.0 || !total_e.is_finite() {
        return FactoredSpectrum {
            rank,
            frob: 0.0,
            sigma,
            stable_rank: 0.0,
            shannon_rank: 0.0,
            top1_share: 0.0,
            rank_at_energy: 0,
            energy_target,
        };
    }
    let s1_sq = sigma[0] * sigma[0];
    let stable_rank = if s1_sq > 0.0 { total_e / s1_sq } else { 0.0 };
    let top1_share = (s1_sq / total_e).clamp(0.0, 1.0);
    let mut entropy = 0.0f64;
    let mut cum = 0.0f64;
    let mut rank_at_energy = sigma.len();
    let mut found = false;
    for (idx, &s) in sigma.iter().enumerate() {
        let p = (s * s) / total_e;
        if p > 0.0 {
            entropy -= p * p.ln();
        }
        cum += p;
        if !found && cum + 1e-12 >= energy_target {
            rank_at_energy = idx + 1;
            found = true;
        }
    }
    let shannon_rank = entropy.exp();
    FactoredSpectrum {
        rank,
        frob,
        sigma,
        stable_rank,
        shannon_rank,
        top1_share,
        rank_at_energy,
        energy_target,
    }
}

/// Exact Frobenius inner product `g1 * g2 * tr((A1 A2^T)(B2^T B1))` without materializing ΔW.
pub fn factored_inner_product(
    a1: &[f32],
    b1: &[f32],
    r1: usize,
    g1: f64,
    a2: &[f32],
    b2: &[f32],
    r2: usize,
    g2: f64,
    in_dim: usize,
    out_dim: usize,
) -> Result<f64> {
    if a1.len() != r1.saturating_mul(in_dim)
        || b1.len() != out_dim.saturating_mul(r1)
        || a2.len() != r2.saturating_mul(in_dim)
        || b2.len() != out_dim.saturating_mul(r2)
    {
        bail!(
            "factored_inner_product: matrix dimensions mismatch for r1={r1}, r2={r2}, in={in_dim}, out={out_dim}"
        );
    }
    // G_A = A1 * A2^T [r1 x r2]
    let mut ga = vec![0.0f64; r1 * r2];
    for i in 0..r1 {
        let row1 = &a1[i * in_dim..(i + 1) * in_dim];
        for j in 0..r2 {
            let row2 = &a2[j * in_dim..(j + 1) * in_dim];
            let mut acc = 0.0f64;
            for c in 0..in_dim {
                acc += (row1[c] as f64) * (row2[c] as f64);
            }
            ga[i * r2 + j] = acc;
        }
    }
    // G_B = B1^T * B2 [r1 x r2]; notice tr((A1 A2^T)(B2^T B1)) = sum_{i,j} (A1 A2^T)_{i,j} (B1^T B2)_{i,j}.
    let mut gb = vec![0.0f64; r1 * r2];
    for row in 0..out_dim {
        let b1_row = &b1[row * r1..(row + 1) * r1];
        let b2_row = &b2[row * r2..(row + 1) * r2];
        for i in 0..r1 {
            let v1 = b1_row[i] as f64;
            for j in 0..r2 {
                gb[i * r2 + j] += v1 * (b2_row[j] as f64);
            }
        }
    }
    let mut tr = 0.0f64;
    for idx in 0..(r1 * r2) {
        tr += ga[idx] * gb[idx];
    }
    Ok(g1 * g2 * tr)
}

/// Computes exact matrix-free overlap and Frobenius distance between two factored LoRA deltas
/// targeting the same `(out_dim, in_dim)` weight matrix.
pub fn factored_lora_overlap(
    a1: &[f32],
    b1: &[f32],
    r1: usize,
    g1: f64,
    a2: &[f32],
    b2: &[f32],
    r2: usize,
    g2: f64,
    in_dim: usize,
    out_dim: usize,
) -> Result<FactoredOverlap> {
    let e1 = factored_inner_product(a1, b1, r1, g1, a1, b1, r1, g1, in_dim, out_dim)?.max(0.0);
    let e2 = factored_inner_product(a2, b2, r2, g2, a2, b2, r2, g2, in_dim, out_dim)?.max(0.0);
    let inner = factored_inner_product(a1, b1, r1, g1, a2, b2, r2, g2, in_dim, out_dim)?;
    let frob_a = e1.sqrt();
    let frob_b = e2.sqrt();
    let cosine = if frob_a > 0.0 && frob_b > 0.0 {
        Some((inner / (frob_a * frob_b)).clamp(-1.0, 1.0))
    } else {
        None
    };
    let diff_sq = (e1 + e2 - 2.0 * inner).max(0.0);
    let diff_frob = diff_sq.sqrt();
    let rel_diff_to_b = if frob_b > 0.0 {
        Some(diff_frob / frob_b)
    } else {
        None
    };
    Ok(FactoredOverlap {
        frob_inner: inner,
        frob_a,
        frob_b,
        cosine,
        diff_frob,
        rel_diff_to_b,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn factored_spectrum_matches_dense_svd() {
        let (out_dim, in_dim, rank) = (24, 32, 4);
        let gain = 1.75f64;
        let a: Vec<f32> = (0..rank * in_dim)
            .map(|i| ((i as f32 * 0.37).sin()) * 0.5)
            .collect();
        let b: Vec<f32> = (0..out_dim * rank)
            .map(|i| ((i as f32 * 0.23).cos()) * 0.4)
            .collect();

        let spec = factored_lora_spectrum(&a, &b, rank, in_dim, out_dim, gain, 0.95).unwrap();

        // Form dense ΔW = gain * B * A and compute dense SVD via Jacobi.
        let mut dense = vec![0.0f64; out_dim * in_dim];
        for r in 0..out_dim {
            for c in 0..in_dim {
                let mut acc = 0.0f64;
                for k in 0..rank {
                    acc += (b[r * rank + k] as f64) * (a[k * in_dim + c] as f64);
                }
                dense[r * in_dim + c] = gain * acc;
            }
        }
        let dense_sigmas = jacobi_svd_values(&dense, out_dim, in_dim).unwrap();
        for k in 0..rank {
            assert!(
                (spec.sigma[k] - dense_sigmas[k]).abs() < 1e-10,
                "sigma[{k}]: factored={} dense={}",
                spec.sigma[k],
                dense_sigmas[k]
            );
        }
        let dense_frob = dense.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!((spec.frob - dense_frob).abs() < 1e-10);
        assert!(spec.stable_rank >= 1.0 && spec.stable_rank <= rank as f64 + 1e-9);
        assert!(spec.shannon_rank >= 1.0 && spec.shannon_rank <= rank as f64 + 1e-9);
    }

    #[test]
    fn factored_overlap_and_diff_match_dense() {
        let (out_dim, in_dim, r1, r2) = (16, 20, 3, 2);
        let a1: Vec<f32> = (0..r1 * in_dim).map(|i| (i as f32 * 0.19).sin()).collect();
        let b1: Vec<f32> = (0..out_dim * r1).map(|i| (i as f32 * 0.31).cos()).collect();
        let a2: Vec<f32> = (0..r2 * in_dim).map(|i| (i as f32 * 0.29).cos()).collect();
        let b2: Vec<f32> = (0..out_dim * r2).map(|i| (i as f32 * 0.41).sin()).collect();

        let ov = factored_lora_overlap(&a1, &b1, r1, 0.5, &a2, &b2, r2, 1.25, in_dim, out_dim).unwrap();

        let mut d1 = vec![0.0f64; out_dim * in_dim];
        let mut d2 = vec![0.0f64; out_dim * in_dim];
        for r in 0..out_dim {
            for c in 0..in_dim {
                for k in 0..r1 {
                    d1[r * in_dim + c] += 0.5 * (b1[r * r1 + k] as f64) * (a1[k * in_dim + c] as f64);
                }
                for k in 0..r2 {
                    d2[r * in_dim + c] += 1.25 * (b2[r * r2 + k] as f64) * (a2[k * in_dim + c] as f64);
                }
            }
        }
        let inner: f64 = d1.iter().zip(&d2).map(|(x, y)| x * y).sum();
        let diff_frob = d1.iter().zip(&d2).map(|(x, y)| (x - y).powi(2)).sum::<f64>().sqrt();
        assert!((ov.frob_inner - inner).abs() < 1e-10);
        assert!((ov.diff_frob - diff_frob).abs() < 1e-10);
    }

    #[test]
    fn rank_one_spectrum_has_unit_ranks_and_top1_share() {
        let a = vec![1.0f32, 0.0, 0.0, 0.0];
        let b = vec![0.0f32, 3.0, 4.0];
        let spec = factored_lora_spectrum(&a, &b, 1, 4, 3, 2.0, 0.99).unwrap();
        assert!((spec.frob - 10.0).abs() < 1e-10);
        assert!((spec.top1_share - 1.0).abs() < 1e-10);
        assert!((spec.stable_rank - 1.0).abs() < 1e-10);
        assert!((spec.shannon_rank - 1.0).abs() < 1e-10);
        assert_eq!(spec.rank_at_energy, 1);
    }
}
