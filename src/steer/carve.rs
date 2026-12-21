//! 0-SGD structured MLP neuron carving with parent-anchored closed-form Ridge folding,
//! sequential layer-by-layer activation calibration, and unified action entry points for
//! `plan_and_eval`, `gram_union`, and `sketch_subspace`.
//!
//! # Key Guarantees
//! - **Exact activation fidelity**: Supports `Relu2`, `SwiGlu`, `GeGlu` (`gelu_tanh`), and
//!   `Gelu` — never substituting SiLU for GeGLU.
//! - **Parent-anchored closed-form Ridge folding**: Solves
//!   `(Phi^T Phi + lambda I) Theta = Phi^T Y + lambda Anchor` in `f64` via SPD Cholesky
//!   factorization, folding the correlated signal of pruned neurons into the surviving
//!   `W_down` columns while anchoring shrinkage toward the parent's unpruned weights (never
//!   toward zero).
//! - **Sequential layer-by-layer calibration**: Propagates carved layer `l`'s patched
//!   `Site::FfnOut(l)` forward through the `Session` before capturing layer `l + 1`,
//!   eliminating single-pass distribution shift without mutating on-disk checkpoints.

use super::subspace_sketch::{
    cholesky_solve_multi_rhs, energy_balanced_union_svd, gram_add_cholesky_union,
    route_subspace_energy, sketch_subspace_analysis, DomainBasis, EnergyBalancedUnionResult,
    GramSummary, GramUnionResult, SubspaceChart, SubspaceRouteResult, SubspaceSketchConfig,
    SubspaceSketchReport, DEFAULT_SKETCH_SEED,
};
use super::{check_tokens, clip, kl, logprob, session, Quant};
use crate::model::{Edit, ExtSite, Ffn, Lin, Mixer, Model, Probe, QuantPlan, Site};
use crate::quant::act_quant_g32;
use crate::sample::argmax;
use anyhow::{anyhow, bail, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Canonical schema identifier for neuron-carving, Gram-union, and subspace-sketch reports.
pub const SCHEMA_NEURON_CARVE: &str = "tachibana/neuron-carve/v1";
/// Default parent-anchored Ridge penalty `lambda`.
pub const DEFAULT_RIDGE_LAMBDA: f64 = 1e-2;
/// Default fraction of hidden neurons retained per FFN block.
pub const DEFAULT_KEEP_RATIO: f64 = 0.75;
/// Constant `sqrt(2 / pi)` used in the tanh GeLU approximation.
const SQRT_2_OVER_PI: f64 = 0.797_884_560_802_865_4;
/// Cubic coefficient in the Hendrycks & Gimpel tanh GeLU approximation.
const GELU_TANH_COEFF: f64 = 0.044_715;

// ============================================================================
// 1. Parent-Anchored Closed-Form Ridge Solver
// ============================================================================

/// Result of solving `(Phi^T Phi + lambda I) Theta = Phi^T Y + lambda Anchor` in `f64`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnchoredRidgeSolution {
    pub k: usize,
    pub d_out: usize,
    pub n_samples: usize,
    pub ridge_lambda: f64,
    /// Folded weight matrix `Theta` (`W_down_folded^T`) of shape `[k, d_out]` (row-major `f32`).
    pub theta: Vec<f32>,
    /// Exact `f64` solution `Theta` of shape `[k, d_out]`.
    pub theta_f64: Vec<f64>,
    /// Exact relative L2 reconstruction error `||Phi Theta - Y||_F / ||Y||_F`.
    pub rel_l2_error: f64,
    /// Unfolded raw-pruning baseline error `||Phi Anchor - Y||_F / ||Y||_F`.
    pub anchor_rel_l2_error: f64,
    /// Relative improvement `1 - rel_l2_error / anchor_rel_l2_error` (`0.0` if baseline error is `0`).
    pub error_reduction_ratio: f64,
    /// Relative Frobenius drift from the parent anchor `||Theta - Anchor||_F / max(||Anchor||_F, 1e-12)`.
    pub relative_drift_from_anchor: f64,
}

/// Solves the parent-anchored closed-form Ridge objective
///
/// `min_Theta ||Phi * Theta - Y||_F^2 + ridge_lambda * ||Theta - Anchor||_F^2`
///
/// via the normal equations `(Phi^T Phi + lambda I) Theta = Phi^T Y + lambda Anchor`
/// in `f64` using SPD Cholesky factorization.
///
/// - `phi`: row-major `[n_samples, k]` surviving neuron activations.
/// - `y`: row-major `[n_samples, d_out]` unpruned target block outputs.
/// - `anchor`: row-major `[k, d_out]` parent down-projection columns transposed (`W_down[:, kept]^T`).
pub fn solve_anchored_ridge(
    phi: &[f32],
    y: &[f32],
    anchor: &[f32],
    n_samples: usize,
    k: usize,
    d_out: usize,
    ridge_lambda: f64,
) -> Result<AnchoredRidgeSolution> {
    if n_samples == 0 || k == 0 || d_out == 0 {
        bail!("solve_anchored_ridge requires n_samples, k, d_out >= 1");
    }
    if !ridge_lambda.is_finite() || ridge_lambda < 0.0 {
        bail!("ridge_lambda must be finite and >= 0.0, got {ridge_lambda}");
    }
    let phi_len = n_samples.checked_mul(k).ok_or_else(|| anyhow!("phi size overflow"))?;
    let y_len = n_samples.checked_mul(d_out).ok_or_else(|| anyhow!("y size overflow"))?;
    let anchor_len = k.checked_mul(d_out).ok_or_else(|| anyhow!("anchor size overflow"))?;
    if phi.len() != phi_len {
        bail!("phi len {} != {n_samples} * {k}", phi.len());
    }
    if y.len() != y_len {
        bail!("y len {} != {n_samples} * {d_out}", y.len());
    }
    if anchor.len() != anchor_len {
        bail!("anchor len {} != {k} * {d_out}", anchor.len());
    }
    if phi.iter().any(|v| !v.is_finite()) {
        bail!("solve_anchored_ridge rejected non-finite value in phi");
    }
    if y.iter().any(|v| !v.is_finite()) {
        bail!("solve_anchored_ridge rejected non-finite value in y");
    }
    if anchor.iter().any(|v| !v.is_finite()) {
        bail!("solve_anchored_ridge rejected non-finite value in anchor");
    }

    let phi_f64: Vec<f64> = phi.iter().map(|&v| v as f64).collect();
    let y_f64: Vec<f64> = y.iter().map(|&v| v as f64).collect();
    let anchor_f64: Vec<f64> = anchor.iter().map(|&v| v as f64).collect();
    solve_anchored_ridge_f64(&phi_f64, &y_f64, &anchor_f64, n_samples, k, d_out, ridge_lambda)
}

/// High-precision `f64` entry point for parent-anchored closed-form Ridge folding.
pub fn solve_anchored_ridge_f64(
    phi: &[f64],
    y: &[f64],
    anchor: &[f64],
    n_samples: usize,
    k: usize,
    d_out: usize,
    ridge_lambda: f64,
) -> Result<AnchoredRidgeSolution> {
    if n_samples == 0 || k == 0 || d_out == 0 {
        bail!("solve_anchored_ridge_f64 requires n_samples, k, d_out >= 1");
    }
    if !ridge_lambda.is_finite() || ridge_lambda < 0.0 {
        bail!("ridge_lambda must be finite and >= 0.0, got {ridge_lambda}");
    }
    let phi_len = n_samples.checked_mul(k).ok_or_else(|| anyhow!("phi size overflow"))?;
    let y_len = n_samples.checked_mul(d_out).ok_or_else(|| anyhow!("y size overflow"))?;
    let anchor_len = k.checked_mul(d_out).ok_or_else(|| anyhow!("anchor size overflow"))?;
    if phi.len() != phi_len || y.len() != y_len || anchor.len() != anchor_len {
        bail!("solve_anchored_ridge_f64 slice length mismatch");
    }
    if phi.iter().any(|v| !v.is_finite())
        || y.iter().any(|v| !v.is_finite())
        || anchor.iter().any(|v| !v.is_finite())
    {
        bail!("solve_anchored_ridge_f64 rejected non-finite input");
    }

    // Form normal matrix A = Phi^T Phi + lambda I [k, k] and RHS B = Phi^T Y + lambda Anchor [k, d_out].
    let mut gram = vec![0.0f64; k * k];
    let mut rhs = vec![0.0f64; k * d_out];
    for s in 0..n_samples {
        let p_row = &phi[s * k..(s + 1) * k];
        let y_row = &y[s * d_out..(s + 1) * d_out];
        for i in 0..k {
            let pi = p_row[i];
            if pi == 0.0 {
                continue;
            }
            for j in i..k {
                gram[i * k + j] += pi * p_row[j];
            }
            let rhs_row = &mut rhs[i * d_out..(i + 1) * d_out];
            for (dst, &yc) in rhs_row.iter_mut().zip(y_row.iter()) {
                *dst += pi * yc;
            }
        }
    }
    for i in 0..k {
        for j in (i + 1)..k {
            gram[j * k + i] = gram[i * k + j];
        }
        gram[i * k + i] += ridge_lambda;
    }
    if ridge_lambda > 0.0 {
        for (dst, &anc) in rhs.iter_mut().zip(anchor.iter()) {
            *dst += ridge_lambda * anc;
        }
    }

    let theta_f64 = cholesky_solve_multi_rhs(&gram, &rhs, k, d_out)?;

    // Exact relative L2 reconstruction errors for folded Theta and unpruned Anchor.
    let mut err_folded_sq = 0.0f64;
    let mut err_anchor_sq = 0.0f64;
    let mut y_norm_sq = 0.0f64;
    for s in 0..n_samples {
        let p_row = &phi[s * k..(s + 1) * k];
        let y_row = &y[s * d_out..(s + 1) * d_out];
        for c in 0..d_out {
            let mut pred_f = 0.0f64;
            let mut pred_a = 0.0f64;
            for i in 0..k {
                let pi = p_row[i];
                pred_f += pi * theta_f64[i * d_out + c];
                pred_a += pi * anchor[i * d_out + c];
            }
            let target = y_row[c];
            let df = pred_f - target;
            let da = pred_a - target;
            err_folded_sq += df * df;
            err_anchor_sq += da * da;
            y_norm_sq += target * target;
        }
    }
    let rel_l2_error = if y_norm_sq > 0.0 {
        (err_folded_sq / y_norm_sq).sqrt()
    } else {
        err_folded_sq.sqrt()
    };
    let anchor_rel_l2_error = if y_norm_sq > 0.0 {
        (err_anchor_sq / y_norm_sq).sqrt()
    } else {
        err_anchor_sq.sqrt()
    };
    let error_reduction_ratio = if anchor_rel_l2_error > 1e-15 {
        1.0 - (rel_l2_error / anchor_rel_l2_error)
    } else {
        0.0
    };

    let mut drift_sq = 0.0f64;
    let mut anchor_sq = 0.0f64;
    for (&t, &a) in theta_f64.iter().zip(anchor.iter()) {
        let d = t - a;
        drift_sq += d * d;
        anchor_sq += a * a;
    }
    let relative_drift_from_anchor = drift_sq.sqrt() / anchor_sq.sqrt().max(1e-12);
    let theta: Vec<f32> = theta_f64.iter().map(|&v| v as f32).collect();

    Ok(AnchoredRidgeSolution {
        k,
        d_out,
        n_samples,
        ridge_lambda,
        theta,
        theta_f64,
        rel_l2_error,
        anchor_rel_l2_error,
        error_reduction_ratio,
        relative_drift_from_anchor,
    })
}

// ============================================================================
// 2. Exact Activation Matching & Wanda-Style MLP Neuron Carving
// ============================================================================

/// Exact MLP nonlinearity family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActivationKind {
    /// Squared ReLU: `relu(W_1 x)^2`.
    Relu2,
    /// SwiGLU gated MLP: `silu(W_1 x) * (W_3 x)`.
    SwiGlu,
    /// GeGLU gated MLP: `gelu_tanh(W_1 x) * (W_3 x)`.
    GeGlu,
    /// Standard GeLU (tanh approximation): `gelu_tanh(W_1 x)`.
    Gelu,
}

impl ActivationKind {
    /// Whether this activation requires a separate up-projection `W_3`.
    pub const fn is_gated(self) -> bool {
        matches!(self, ActivationKind::SwiGlu | ActivationKind::GeGlu)
    }

    pub const fn label(self) -> &'static str {
        match self {
            ActivationKind::Relu2 => "relu2",
            ActivationKind::SwiGlu => "swiglu",
            ActivationKind::GeGlu => "geglu",
            ActivationKind::Gelu => "gelu",
        }
    }
}

#[inline]
fn gelu_tanh_f64(x: f64) -> f64 {
    let inner = SQRT_2_OVER_PI * (x + GELU_TANH_COEFF * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

#[inline]
fn silu_f64(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

/// Evaluates the exact elementwise MLP activation into `out`.
pub fn eval_activation(
    kind: ActivationKind,
    gate_pre: &[f32],
    up_pre: Option<&[f32]>,
    out: &mut [f32],
) -> Result<()> {
    if gate_pre.len() != out.len() {
        bail!(
            "eval_activation length mismatch: gate_pre={} vs out={}",
            gate_pre.len(),
            out.len()
        );
    }
    match kind {
        ActivationKind::Relu2 => {
            if up_pre.is_some() {
                bail!("Relu2 activation does not take an up_pre projection");
            }
            for (dst, &g) in out.iter_mut().zip(gate_pre.iter()) {
                let r = (g as f64).max(0.0);
                *dst = (r * r) as f32;
            }
        }
        ActivationKind::Gelu => {
            if up_pre.is_some() {
                bail!("Gelu activation does not take an up_pre projection");
            }
            for (dst, &g) in out.iter_mut().zip(gate_pre.iter()) {
                *dst = gelu_tanh_f64(g as f64) as f32;
            }
        }
        ActivationKind::SwiGlu => {
            let up = up_pre.ok_or_else(|| anyhow!("SwiGlu requires up_pre tensor"))?;
            if up.len() != gate_pre.len() {
                bail!("SwiGlu up_pre len {} != gate_pre len {}", up.len(), gate_pre.len());
            }
            for ((dst, &g), &u) in out.iter_mut().zip(gate_pre.iter()).zip(up.iter()) {
                *dst = (silu_f64(g as f64) * (u as f64)) as f32;
            }
        }
        ActivationKind::GeGlu => {
            let up = up_pre.ok_or_else(|| anyhow!("GeGlu requires up_pre tensor"))?;
            if up.len() != gate_pre.len() {
                bail!("GeGlu up_pre len {} != gate_pre len {}", up.len(), gate_pre.len());
            }
            for ((dst, &g), &u) in out.iter_mut().zip(gate_pre.iter()).zip(up.iter()) {
                *dst = (gelu_tanh_f64(g as f64) * (u as f64)) as f32;
            }
        }
    }
    Ok(())
}

/// Borrowed weight matrices for one MLP block to carve.
#[derive(Debug, Clone, Copy)]
pub struct MlpBlockWeights<'a> {
    pub activation: ActivationKind,
    pub d_model: usize,
    pub d_hidden: usize,
    /// Row-major `[d_hidden, d_model]` (`w1` / `gate_proj`).
    pub w_gate: &'a [f32],
    /// Row-major `[d_hidden, d_model]` (`w3` / `up_proj`), required iff `activation.is_gated()`.
    pub w_up: Option<&'a [f32]>,
    /// Row-major `[d_model, d_hidden]` (`w2` / `down_proj`).
    pub w_down: &'a [f32],
    /// Optional `[d_hidden]` post-activation gain vector (scale-free ternary `expert_gain`).
    pub expert_gain: Option<&'a [f32]>,
}

/// Carved down-projection result produced directly from captured hidden activations `H`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CarvedDownProjection {
    pub activation: ActivationKind,
    pub d_model: usize,
    pub d_hidden_orig: usize,
    pub d_hidden_kept: usize,
    /// Sorted ascending indices of retained hidden units (`len == d_hidden_kept`).
    pub kept_indices: Vec<usize>,
    /// Sorted ascending indices of pruned hidden units.
    pub dropped_indices: Vec<usize>,
    /// Exact Wanda-style functional importance `rms(h[:, j]) * ||W_down[:, j]||_2` for every unit.
    pub importance_scores: Vec<f64>,
    /// Fraction of total importance mass preserved by `kept_indices`.
    pub kept_importance_fraction: f64,
    /// Baseline relative L2 error from raw pruning without Ridge folding.
    pub raw_prune_rel_l2_error: f64,
    /// Relative L2 error after parent-anchored Ridge folding into `w_down_folded`.
    pub folded_rel_l2_error: f64,
    /// Fractional error reduction `1 - folded / raw`.
    pub error_reduction_ratio: f64,
    /// Relative Frobenius drift of folded `W_down` from the parent kept columns.
    pub relative_drift_from_anchor: f64,
    /// Row-major `[d_model, d_hidden_kept]` folded down-projection matrix `W_down_folded`.
    pub w_down_folded: Vec<f32>,
}

/// Complete carved MLP block returned by [`carve_mlp_block`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CarvedMlpBlock {
    pub activation: ActivationKind,
    pub d_model: usize,
    pub d_hidden_orig: usize,
    pub d_hidden_kept: usize,
    pub kept_indices: Vec<usize>,
    pub dropped_indices: Vec<usize>,
    pub importance_scores: Vec<f64>,
    pub kept_importance_fraction: f64,
    pub raw_prune_rel_l2_error: f64,
    pub folded_rel_l2_error: f64,
    pub error_reduction_ratio: f64,
    pub relative_drift_from_anchor: f64,
    /// Row-major `[d_hidden_kept, d_model]` sliced gate/up projection.
    pub w_gate_kept: Vec<f32>,
    /// Row-major `[d_hidden_kept, d_model]` sliced up projection (for gated MLPs).
    pub w_up_kept: Option<Vec<f32>>,
    /// Row-major `[d_model, d_hidden_kept]` parent-anchored Ridge-folded down projection.
    pub w_down_folded: Vec<f32>,
    /// Optional `[d_hidden_kept]` sliced post-activation gain vector.
    pub expert_gain_kept: Option<Vec<f32>>,
    pub params_before: usize,
    pub params_after: usize,
    pub param_reduction_fraction: f64,
}

/// Scores every hidden neuron `j` by exact Wanda-style functional importance
/// `importance[j] = rms(H[:, j]) * ||W_down[:, j]||_2`, selects top `keep_k` neurons
/// (preserving ascending elementwise basis order), and folds discarded neurons' correlated
/// signal into `W_down` via [`solve_anchored_ridge_f64`].
pub fn carve_from_hidden_activations(
    activation: ActivationKind,
    d_model: usize,
    d_hidden: usize,
    w_down: &[f32],
    hidden_acts: &[f32],
    n_samples: usize,
    keep_k: usize,
    ridge_lambda: f64,
) -> Result<CarvedDownProjection> {
    if d_model == 0 || d_hidden == 0 || n_samples == 0 {
        bail!("carve_from_hidden_activations requires non-zero d_model, d_hidden, n_samples");
    }
    if keep_k == 0 || keep_k > d_hidden {
        bail!("keep_k ({keep_k}) must be in 1..={d_hidden}");
    }
    if !ridge_lambda.is_finite() || ridge_lambda < 0.0 {
        bail!("ridge_lambda must be finite and >= 0.0, got {ridge_lambda}");
    }
    let w2_len = d_model.checked_mul(d_hidden).ok_or_else(|| anyhow!("w_down size overflow"))?;
    let h_len = n_samples.checked_mul(d_hidden).ok_or_else(|| anyhow!("hidden_acts size overflow"))?;
    if w_down.len() != w2_len {
        bail!("w_down len {} != {d_model} * {d_hidden}", w_down.len());
    }
    if hidden_acts.len() != h_len {
        bail!("hidden_acts len {} != {n_samples} * {d_hidden}", hidden_acts.len());
    }
    if w_down.iter().any(|v| !v.is_finite()) {
        bail!("w_down contains non-finite values");
    }
    if hidden_acts.iter().any(|v| !v.is_finite()) {
        bail!("hidden_acts contains non-finite values");
    }

    // 1. Exact Wanda-style functional neuron scoring: rms(H[:, j]) * ||W_down[:, j]||_2.
    let mut act_sq = vec![0.0f64; d_hidden];
    for s in 0..n_samples {
        let row = &hidden_acts[s * d_hidden..(s + 1) * d_hidden];
        for j in 0..d_hidden {
            let v = row[j] as f64;
            act_sq[j] += v * v;
        }
    }
    let inv_n = 1.0 / (n_samples as f64);

    let mut col_sq = vec![0.0f64; d_hidden];
    for r in 0..d_model {
        let row = &w_down[r * d_hidden..(r + 1) * d_hidden];
        for j in 0..d_hidden {
            let v = row[j] as f64;
            col_sq[j] += v * v;
        }
    }

    let mut importance_scores = Vec::with_capacity(d_hidden);
    let mut total_importance = 0.0f64;
    for j in 0..d_hidden {
        let rms_j = (act_sq[j] * inv_n).sqrt();
        let col_norm_j = col_sq[j].sqrt();
        let score = rms_j * col_norm_j;
        importance_scores.push(score);
        total_importance += score;
    }

    // 2. Keep exact top-keep_k neurons, then sort ascending to preserve elementwise basis order.
    let mut rank_order: Vec<usize> = (0..d_hidden).collect();
    rank_order.sort_by(|&a, &b| importance_scores[b].total_cmp(&importance_scores[a]).then(a.cmp(&b)));
    let mut kept_indices: Vec<usize> = rank_order[..keep_k].to_vec();
    let mut dropped_indices: Vec<usize> = rank_order[keep_k..].to_vec();
    kept_indices.sort_unstable();
    dropped_indices.sort_unstable();

    let kept_importance: f64 = kept_indices.iter().map(|&j| importance_scores[j]).sum();
    let kept_importance_fraction = if total_importance > 0.0 {
        (kept_importance / total_importance).clamp(0.0, 1.0)
    } else {
        (keep_k as f64) / (d_hidden as f64)
    };

    // 3. Compute exact unpruned target output Y = H * W_down^T [n_samples, d_model] in f64.
    let mut y_target = vec![0.0f64; n_samples * d_model];
    for s in 0..n_samples {
        let h_row = &hidden_acts[s * d_hidden..(s + 1) * d_hidden];
        let y_row = &mut y_target[s * d_model..(s + 1) * d_model];
        for r in 0..d_model {
            let w_row = &w_down[r * d_hidden..(r + 1) * d_hidden];
            let mut acc = 0.0f64;
            for j in 0..d_hidden {
                acc += (h_row[j] as f64) * (w_row[j] as f64);
            }
            y_row[r] = acc;
        }
    }

    // 4. Gather Phi = H[:, kept] [n_samples, keep_k] and Anchor = W_down[:, kept]^T [keep_k, d_model].
    let mut phi = vec![0.0f64; n_samples * keep_k];
    for s in 0..n_samples {
        let h_row = &hidden_acts[s * d_hidden..(s + 1) * d_hidden];
        let p_row = &mut phi[s * keep_k..(s + 1) * keep_k];
        for (i, &j) in kept_indices.iter().enumerate() {
            p_row[i] = h_row[j] as f64;
        }
    }

    let mut anchor = vec![0.0f64; keep_k * d_model];
    for (i, &j) in kept_indices.iter().enumerate() {
        let a_row = &mut anchor[i * d_model..(i + 1) * d_model];
        for r in 0..d_model {
            a_row[r] = w_down[r * d_hidden + j] as f64;
        }
    }

    // 5. Parent-anchored closed-form Ridge folding.
    let sol = solve_anchored_ridge_f64(&phi, &y_target, &anchor, n_samples, keep_k, d_model, ridge_lambda)?;

    // Transpose Theta [keep_k, d_model] -> W_down_folded [d_model, keep_k].
    let mut w_down_folded = vec![0.0f32; d_model * keep_k];
    for r in 0..d_model {
        let dst = &mut w_down_folded[r * keep_k..(r + 1) * keep_k];
        for i in 0..keep_k {
            dst[i] = sol.theta_f64[i * d_model + r] as f32;
        }
    }

    Ok(CarvedDownProjection {
        activation,
        d_model,
        d_hidden_orig: d_hidden,
        d_hidden_kept: keep_k,
        kept_indices,
        dropped_indices,
        importance_scores,
        kept_importance_fraction,
        raw_prune_rel_l2_error: sol.anchor_rel_l2_error,
        folded_rel_l2_error: sol.rel_l2_error,
        error_reduction_ratio: sol.error_reduction_ratio,
        relative_drift_from_anchor: sol.relative_drift_from_anchor,
        w_down_folded,
    })
}

/// Carves one standalone MLP block end-to-end from calibration inputs `x_calib: [n_samples, d_model]`.
///
/// Computes exact post-activation hidden features matching `weights.activation` (`Relu2`,
/// `SwiGlu`, `GeGlu`, or `Gelu`), scores units via Wanda-style functional importance, slices
/// surviving rows of `w_gate` / `w_up` / `expert_gain`, and folds pruned signal into `w_down`
/// via parent-anchored closed-form Ridge regression.
pub fn carve_mlp_block(
    weights: &MlpBlockWeights<'_>,
    x_calib: &[f32],
    n_samples: usize,
    keep_k: usize,
    ridge_lambda: f64,
) -> Result<CarvedMlpBlock> {
    let d = weights.d_model;
    let h = weights.d_hidden;
    if d == 0 || h == 0 || n_samples == 0 {
        bail!("carve_mlp_block requires non-zero d_model, d_hidden, n_samples");
    }
    let x_len = n_samples.checked_mul(d).ok_or_else(|| anyhow!("x_calib size overflow"))?;
    let w1_len = h.checked_mul(d).ok_or_else(|| anyhow!("w_gate size overflow"))?;
    let w2_len = d.checked_mul(h).ok_or_else(|| anyhow!("w_down size overflow"))?;
    if x_calib.len() != x_len {
        bail!("x_calib len {} != {n_samples} * {d}", x_calib.len());
    }
    if weights.w_gate.len() != w1_len {
        bail!("w_gate len {} != {h} * {d}", weights.w_gate.len());
    }
    if weights.w_down.len() != w2_len {
        bail!("w_down len {} != {d} * {h}", weights.w_down.len());
    }
    if weights.activation.is_gated() {
        let up = weights.w_up.ok_or_else(|| {
            anyhow!("{} MLP block requires w_up (`w3`) weight matrix", weights.activation.label())
        })?;
        if up.len() != w1_len {
            bail!("w_up len {} != {h} * {d}", up.len());
        }
        if up.iter().any(|v| !v.is_finite()) {
            bail!("w_up contains non-finite values");
        }
    } else if weights.w_up.is_some() {
        bail!("{} MLP block does not take w_up (`w3`)", weights.activation.label());
    }
    if let Some(g) = weights.expert_gain {
        if g.len() != h {
            bail!("expert_gain len {} != d_hidden {h}", g.len());
        }
        if g.iter().any(|v| !v.is_finite()) {
            bail!("expert_gain contains non-finite values");
        }
    }
    if x_calib.iter().any(|v| !v.is_finite()) || weights.w_gate.iter().any(|v| !v.is_finite()) {
        bail!("carve_mlp_block rejected non-finite input or w_gate weights");
    }

    // Compute exact pre-activations and post-activation hidden matrix H [n_samples, h].
    let mut hidden_acts = vec![0.0f32; n_samples * h];
    let mut gate_pre = vec![0.0f32; h];
    let mut up_pre = if weights.w_up.is_some() { vec![0.0f32; h] } else { Vec::new() };

    for s in 0..n_samples {
        let x_row = &x_calib[s * d..(s + 1) * d];
        for j in 0..h {
            let row = &weights.w_gate[j * d..(j + 1) * d];
            let mut acc = 0.0f64;
            for c in 0..d {
                acc += (row[c] as f64) * (x_row[c] as f64);
            }
            gate_pre[j] = acc as f32;
        }
        if let Some(w_up) = weights.w_up {
            for j in 0..h {
                let row = &w_up[j * d..(j + 1) * d];
                let mut acc = 0.0f64;
                for c in 0..d {
                    acc += (row[c] as f64) * (x_row[c] as f64);
                }
                up_pre[j] = acc as f32;
            }
        }
        let dst = &mut hidden_acts[s * h..(s + 1) * h];
        eval_activation(
            weights.activation,
            &gate_pre,
            weights.w_up.map(|_| up_pre.as_slice()),
            dst,
        )?;
        if let Some(gain) = weights.expert_gain {
            for (v, &g) in dst.iter_mut().zip(gain.iter()) {
                *v *= g;
            }
        }
    }

    let carved = carve_from_hidden_activations(
        weights.activation,
        d,
        h,
        weights.w_down,
        &hidden_acts,
        n_samples,
        keep_k,
        ridge_lambda,
    )?;

    // Slice surviving rows of w_gate, w_up, and expert_gain in ascending kept_indices order.
    let mut w_gate_kept = Vec::with_capacity(keep_k * d);
    for &j in &carved.kept_indices {
        w_gate_kept.extend_from_slice(&weights.w_gate[j * d..(j + 1) * d]);
    }
    let w_up_kept = weights.w_up.map(|w_up| {
        let mut out = Vec::with_capacity(keep_k * d);
        for &j in &carved.kept_indices {
            out.extend_from_slice(&w_up[j * d..(j + 1) * d]);
        }
        out
    });
    let expert_gain_kept = weights
        .expert_gain
        .map(|g| carved.kept_indices.iter().map(|&j| g[j]).collect::<Vec<f32>>());

    let n_mats = if weights.activation.is_gated() { 3 } else { 2 };
    let gain_extra = usize::from(weights.expert_gain.is_some());
    let params_before = h * (n_mats * d + gain_extra);
    let params_after = keep_k * (n_mats * d + gain_extra);
    let param_reduction_fraction = if params_before > 0 {
        1.0 - (params_after as f64) / (params_before as f64)
    } else {
        0.0
    };

    Ok(CarvedMlpBlock {
        activation: weights.activation,
        d_model: d,
        d_hidden_orig: h,
        d_hidden_kept: keep_k,
        kept_indices: carved.kept_indices,
        dropped_indices: carved.dropped_indices,
        importance_scores: carved.importance_scores,
        kept_importance_fraction: carved.kept_importance_fraction,
        raw_prune_rel_l2_error: carved.raw_prune_rel_l2_error,
        folded_rel_l2_error: carved.folded_rel_l2_error,
        error_reduction_ratio: carved.error_reduction_ratio,
        relative_drift_from_anchor: carved.relative_drift_from_anchor,
        w_gate_kept,
        w_up_kept,
        w_down_folded: carved.w_down_folded,
        expert_gain_kept,
        params_before,
        params_after,
        param_reduction_fraction,
    })
}

// ============================================================================
// 3. End-to-End Sequential Dry-Run Carving & Evaluation on Loaded Models
// ============================================================================

fn default_keep_ratio() -> f64 {
    DEFAULT_KEEP_RATIO
}
fn default_ridge_lambda() -> f64 {
    DEFAULT_RIDGE_LAMBDA
}
fn default_carve_quant() -> Quant {
    Quant::Fp32
}
fn default_true() -> bool {
    true
}
fn default_min_expert_tokens() -> usize {
    4
}

/// Configuration for [`carve_model_dry_run`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CarveModelSpec {
    /// Token sequences used for sequential layer-by-layer calibration.
    pub calib_tokens: Vec<Vec<u32>>,
    /// Optional held-out token sequences used for out-of-sample CE / KL evaluation.
    #[serde(default)]
    pub eval_tokens: Vec<Vec<u32>>,
    /// Fraction of hidden neurons retained in `(0.0, 1.0]` when `keep_k_per_layer` has no override.
    #[serde(default = "default_keep_ratio")]
    pub keep_ratio: f64,
    /// Optional explicit per-layer `keep_k` overrides (`layer_idx -> keep_k`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub keep_k_per_layer: BTreeMap<usize, usize>,
    /// Optional subset of layer indices to carve (`None` carves every layer).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layers: Option<Vec<usize>>,
    /// Parent-anchored Ridge penalty `lambda >= 0.0` (default `1e-2`).
    #[serde(default = "default_ridge_lambda")]
    pub ridge_lambda: f64,
    /// Quantization mode used for calibration and evaluation (default `Quant::Fp32`).
    #[serde(default = "default_carve_quant")]
    pub quant: Quant,
    /// Optional MoE `top_k` override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<usize>,
    /// Whether to carve MoE shared experts when present (default `true`).
    #[serde(default = "default_true")]
    pub carve_moe_shared: bool,
    /// Whether to carve routed MoE experts that see at least `min_expert_tokens` (default `true`).
    #[serde(default = "default_true")]
    pub carve_moe_experts: bool,
    /// Minimum calibration tokens an individual MoE routed expert must see before carving.
    #[serde(default = "default_min_expert_tokens")]
    pub min_expert_tokens: usize,
}

/// Per-FFN-block carving telemetry inside [`CarveModelReport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerCarveReport {
    pub layer: usize,
    /// `"ffn"`, `"shared"`, or `"expert"`.
    pub target: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expert: Option<usize>,
    pub activation: ActivationKind,
    pub d_hidden_orig: usize,
    pub d_hidden_kept: usize,
    pub kept_indices: Vec<usize>,
    pub calib_tokens_seen: usize,
    pub kept_importance_fraction: f64,
    pub raw_prune_rel_l2_error: f64,
    pub folded_rel_l2_error: f64,
    pub error_reduction_ratio: f64,
    pub relative_drift_from_anchor: f64,
    pub params_before: u64,
    pub params_after: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skipped_reason: Option<String>,
}

/// Before-vs-after cross-entropy and next-token distribution drift metrics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CarveEvalMetrics {
    pub n_sequences: usize,
    pub n_positions: usize,
    pub n_scored_tokens: usize,
    pub base_ce: f64,
    pub carved_ce: f64,
    /// `carved_ce - base_ce` in nats per token (lower is closer to uncarved parent).
    pub ce_delta: f64,
    /// Mean `KL(base || carved)` across all token positions, in nats.
    pub mean_kl: f64,
    /// Maximum `KL(base || carved)` across all token positions, in nats.
    pub max_kl: f64,
    /// Fraction of positions where top-1 argmax token agrees between base and carved models.
    pub argmax_agreement: f64,
}

/// Complete dry-run carving & evaluation report returned by [`carve_model_dry_run`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CarveModelReport {
    pub schema: String,
    pub action: String,
    pub model_id: String,
    pub quant: String,
    pub exact: bool,
    pub keep_ratio: f64,
    pub ridge_lambda: f64,
    pub sequential_calibration: bool,
    pub total_model_params: u64,
    pub total_ffn_params_before: u64,
    pub total_ffn_params_after: u64,
    pub ffn_param_reduction_fraction: f64,
    pub model_param_reduction_fraction: f64,
    pub layers: Vec<LayerCarveReport>,
    pub calib_eval: CarveEvalMetrics,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heldout_eval: Option<CarveEvalMetrics>,
}

/// Internal solved down-projection plan for replaying a carved layer on held-out sequences.
struct SolvedSubFfn {
    d_model: usize,
    d_hidden: usize,
    w_down_orig_eff: Vec<f32>,
    kept_indices: Vec<usize>,
    w_down_folded: Vec<f32>,
    apply_act_bf8: bool,
}

impl SolvedSubFfn {
    /// Computes `delta_out = W_down_folded * h_kept - W_down_orig * h_full` for one token vector.
    fn delta_out(&self, h_gained: &[f32], q_buf: &mut Vec<f32>) -> Vec<f32> {
        let h_in: &[f32] = if self.apply_act_bf8 {
            act_quant_g32(h_gained, q_buf);
            &q_buf[..self.d_hidden]
        } else {
            h_gained
        };
        let k = self.kept_indices.len();
        let mut delta = vec![0.0f32; self.d_model];
        for r in 0..self.d_model {
            let orig_row = &self.w_down_orig_eff[r * self.d_hidden..(r + 1) * self.d_hidden];
            let fold_row = &self.w_down_folded[r * k..(r + 1) * k];
            let mut orig_acc = 0.0f64;
            for j in 0..self.d_hidden {
                orig_acc += (orig_row[j] as f64) * (h_in[j] as f64);
            }
            let mut fold_acc = 0.0f64;
            for (i, &j) in self.kept_indices.iter().enumerate() {
                fold_acc += (fold_row[i] as f64) * (h_in[j] as f64);
            }
            delta[r] = (fold_acc - orig_acc) as f32;
        }
        delta
    }
}

enum LayerCarvePlan {
    Dense {
        layer: usize,
        sub: SolvedSubFfn,
    },
    Moe {
        layer: usize,
        shared: Option<SolvedSubFfn>,
        experts: BTreeMap<usize, SolvedSubFfn>,
    },
}

fn is_cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.map(|c| c.load(Ordering::Relaxed)).unwrap_or(false)
}

fn ffn_activation_kind(f: &Ffn) -> ActivationKind {
    match f {
        Ffn::Relu2(_) => ActivationKind::Relu2,
        Ffn::Swiglu(_) => ActivationKind::SwiGlu,
    }
}

fn ffn_down_lin(f: &Ffn) -> &Lin {
    match f {
        Ffn::Relu2(r) => &r.w2,
        Ffn::Swiglu(s) => &s.w2,
    }
}

fn ffn_param_count(f: &Ffn, kept_hidden: Option<usize>) -> u64 {
    match f {
        Ffn::Relu2(r) => {
            let h = kept_hidden.unwrap_or(r.w1.rows) as u64;
            let d = r.w1.cols as u64;
            let gain = if r.gain.is_some() { h } else { 0 };
            let anchor = r
                .anchor
                .as_ref()
                .map_or(0, |(a1, a2)| (a1.rows * a1.cols + a2.rows * a2.cols) as u64);
            2 * h * d + gain + anchor
        }
        Ffn::Swiglu(s) => {
            let h = kept_hidden.unwrap_or(s.w1.rows) as u64;
            let d = s.w1.cols as u64;
            3 * h * d
        }
    }
}

fn effective_lin_weights(lin: &Lin, wi: usize) -> Vec<f32> {
    let w = lin.weights(wi);
    if let (Some(si), Some(so)) = (&lin.scale_in, &lin.scale_out) {
        let mut eff = vec![0.0f32; lin.rows * lin.cols];
        for r in 0..lin.rows {
            let sr = so[r];
            let off = r * lin.cols;
            for c in 0..lin.cols {
                eff[off + c] = w[off + c] * si[c] * sr;
            }
        }
        eff
    } else {
        w.to_vec()
    }
}

fn resolve_keep_k(d_hidden: usize, layer: usize, spec: &CarveModelSpec) -> usize {
    if let Some(&k) = spec.keep_k_per_layer.get(&layer) {
        k.clamp(1, d_hidden)
    } else {
        ((d_hidden as f64 * spec.keep_ratio).round() as usize).clamp(1, d_hidden)
    }
}

/// Runs a sequence set under optional per-sequence edits, returning per-sequence logit trajectories.
fn collect_logits_for_seqs(
    model: &Arc<Model>,
    quant: Quant,
    top_k: Option<usize>,
    seqs: &[Vec<u32>],
    edits_per_seq: Option<&[Vec<Edit>]>,
    cancel: Option<&AtomicBool>,
) -> Option<Vec<Vec<Vec<f32>>>> {
    let mut all_logits = Vec::with_capacity(seqs.len());
    for (si, seq) in seqs.iter().enumerate() {
        if is_cancelled(cancel) {
            return None;
        }
        let tokens = clip(model, seq);
        let probe = edits_per_seq.and_then(|e| {
            if e[si].is_empty() {
                None
            } else {
                Some(Probe::edits(e[si].clone()))
            }
        });
        let mut s = session(model, quant, top_k, probe);
        let mut seq_logits = Vec::with_capacity(tokens.len());
        for &tok in tokens {
            seq_logits.push(s.step(tok).to_vec());
        }
        all_logits.push(seq_logits);
    }
    Some(all_logits)
}

fn summarize_eval_metrics(
    model: &Model,
    seqs: &[Vec<u32>],
    base_logits: &[Vec<Vec<f32>>],
    carved_logits: &[Vec<Vec<f32>>],
) -> CarveEvalMetrics {
    let mut n_positions = 0usize;
    let mut n_scored_tokens = 0usize;
    let mut base_nll = 0.0f64;
    let mut carved_nll = 0.0f64;
    let mut kl_sum = 0.0f64;
    let mut max_kl = 0.0f64;
    let mut agree = 0usize;

    for (si, seq) in seqs.iter().enumerate() {
        let tokens = clip(model, seq);
        let b_seq = &base_logits[si];
        let c_seq = &carved_logits[si];
        for pos in 0..tokens.len() {
            let lb = &b_seq[pos];
            let lc = &c_seq[pos];
            let k_val = kl(lb, lc);
            kl_sum += k_val;
            max_kl = max_kl.max(k_val);
            if argmax(lb) == argmax(lc) {
                agree += 1;
            }
            n_positions += 1;
            if pos + 1 < tokens.len() {
                let next_tok = tokens[pos + 1];
                base_nll -= logprob(lb, next_tok);
                carved_nll -= logprob(lc, next_tok);
                n_scored_tokens += 1;
            }
        }
    }

    let base_ce = if n_scored_tokens > 0 {
        base_nll / (n_scored_tokens as f64)
    } else {
        0.0
    };
    let carved_ce = if n_scored_tokens > 0 {
        carved_nll / (n_scored_tokens as f64)
    } else {
        0.0
    };
    let mean_kl = if n_positions > 0 {
        kl_sum / (n_positions as f64)
    } else {
        0.0
    };
    let argmax_agreement = if n_positions > 0 {
        (agree as f64) / (n_positions as f64)
    } else {
        1.0
    };

    CarveEvalMetrics {
        n_sequences: seqs.len(),
        n_positions,
        n_scored_tokens,
        base_ce,
        carved_ce,
        ce_delta: carved_ce - base_ce,
        mean_kl,
        max_kl,
        argmax_agreement,
    }
}

/// Replays solved layer carve plans sequentially on unseen sequences to generate exact
/// per-sequence `Site::FfnOut(l)` patches without re-fitting on the evaluation data.
fn replay_plans_on_seqs(
    model: &Arc<Model>,
    quant: Quant,
    top_k: Option<usize>,
    seqs: &[Vec<u32>],
    plans: &[LayerCarvePlan],
    cancel: Option<&AtomicBool>,
) -> Option<Vec<Vec<Edit>>> {
    let mut patches: Vec<Vec<Edit>> = vec![Vec::new(); seqs.len()];
    let mut q_buf = Vec::new();
    for plan in plans {
        if is_cancelled(cancel) {
            return None;
        }
        match plan {
            LayerCarvePlan::Dense { layer, sub } => {
                for (si, seq) in seqs.iter().enumerate() {
                    if is_cancelled(cancel) {
                        return None;
                    }
                    let tokens = clip(model, seq);
                    let mut probe = Probe::edits(patches[si].clone());
                    probe.capture.push(Site::FfnOut(*layer));
                    probe.capture_ext.push(ExtSite::FfnGained(*layer));
                    let mut s = session(model, quant, top_k, Some(probe));
                    let traces = s.trace_tokens(tokens);
                    let mut patched_outs = Vec::with_capacity(traces.len());
                    for tr in &traces {
                        let orig_out = tr.get(Site::FfnOut(*layer)).unwrap_or(&[]);
                        let h_gained = tr.get_ext(ExtSite::FfnGained(*layer)).unwrap_or(&[]);
                        let delta = sub.delta_out(h_gained, &mut q_buf);
                        let combined: Vec<f32> = orig_out.iter().zip(delta.iter()).map(|(&o, &d)| o + d).collect();
                        patched_outs.push(combined);
                    }
                    patches[si].extend(Edit::patch_run(Site::FfnOut(*layer), 0, patched_outs));
                }
            }
            LayerCarvePlan::Moe { layer, shared, experts } => {
                if shared.is_none() && experts.is_empty() {
                    continue;
                }
                for (si, seq) in seqs.iter().enumerate() {
                    if is_cancelled(cancel) {
                        return None;
                    }
                    let tokens = clip(model, seq);
                    let mut probe = Probe::edits(patches[si].clone());
                    probe.capture.push(Site::FfnOut(*layer));
                    probe.capture_ext.push(ExtSite::ExpertGates(*layer));
                    if shared.is_some() {
                        probe.capture_ext.push(ExtSite::FfnGained(*layer));
                    }
                    for &e in experts.keys() {
                        probe.capture_ext.push(ExtSite::ExpertGained(*layer, e));
                    }
                    let mut s = session(model, quant, top_k, Some(probe));
                    let traces = s.trace_tokens(tokens);
                    let mut patched_outs = Vec::with_capacity(traces.len());
                    for tr in &traces {
                        let mut out = tr.get(Site::FfnOut(*layer)).unwrap_or(&[]).to_vec();
                        if let (Some(sh_sub), Some(h_sh)) = (shared, tr.get_ext(ExtSite::FfnGained(*layer))) {
                            let delta = sh_sub.delta_out(h_sh, &mut q_buf);
                            for (o, &d) in out.iter_mut().zip(delta.iter()) {
                                *o += d;
                            }
                        }
                        if let Some(gates) = tr.get_ext(ExtSite::ExpertGates(*layer)) {
                            for (&e, ex_sub) in experts {
                                let g = gates.get(e).copied().unwrap_or(0.0);
                                if g > 0.0 {
                                    if let Some(h_e) = tr.get_ext(ExtSite::ExpertGained(*layer, e)) {
                                        let delta = ex_sub.delta_out(h_e, &mut q_buf);
                                        for (o, &d) in out.iter_mut().zip(delta.iter()) {
                                            *o += g * d;
                                        }
                                    }
                                }
                            }
                        }
                        patched_outs.push(out);
                    }
                    patches[si].extend(Edit::patch_run(Site::FfnOut(*layer), 0, patched_outs));
                }
            }
        }
    }
    Some(patches)
}

/// Executes end-to-end 0-SGD structured MLP neuron carving in dry-run mode on a loaded
/// Tachibana [`Model`] (both Dense `Relu2` / `SwiGLU` and MoE models) without mutating any
/// on-disk checkpoints.
///
/// Calibrates every selected layer **sequentially** (layer `l + 1` sees exact post-carve
/// activations propagated from carved layers `0..=l`), then evaluates exact before-vs-after
/// cross-entropy, next-token KL divergence, argmax agreement, and FFN/model parameter savings.
///
/// Returns `Ok(None)` if cancelled via `cancel`.
pub fn carve_model_dry_run(
    model: &Arc<Model>,
    spec: &CarveModelSpec,
    cancel: Option<&AtomicBool>,
) -> Result<Option<CarveModelReport>> {
    let cfg = &model.cfg;
    if spec.calib_tokens.is_empty() {
        bail!("carve_model_dry_run requires at least one calibration sequence");
    }
    for (i, seq) in spec.calib_tokens.iter().enumerate() {
        if seq.is_empty() {
            bail!("calibration sequence {i} is empty");
        }
    }
    for (i, seq) in spec.eval_tokens.iter().enumerate() {
        if seq.is_empty() {
            bail!("eval sequence {i} is empty");
        }
    }
    check_tokens(model, &spec.calib_tokens, "calibration sequence")?;
    check_tokens(model, &spec.eval_tokens, "eval sequence")?;

    if !spec.keep_ratio.is_finite() || spec.keep_ratio <= 0.0 || spec.keep_ratio > 1.0 {
        bail!("keep_ratio must be finite and in (0.0, 1.0], got {}", spec.keep_ratio);
    }
    if !spec.ridge_lambda.is_finite() || spec.ridge_lambda < 0.0 {
        bail!("ridge_lambda must be finite and >= 0.0, got {}", spec.ridge_lambda);
    }
    for (&l, &k) in &spec.keep_k_per_layer {
        if l >= cfg.n_layers {
            bail!("keep_k_per_layer layer {l} out of range (model has {} layers)", cfg.n_layers);
        }
        if k == 0 {
            bail!("keep_k_per_layer[{l}] must be >= 1");
        }
    }

    let selected_layers: BTreeSet<usize> = match &spec.layers {
        Some(list) => {
            let mut set = BTreeSet::new();
            for &l in list {
                if l >= cfg.n_layers {
                    bail!("requested layer {l} out of range (model has {} layers)", cfg.n_layers);
                }
                set.insert(l);
            }
            set
        }
        None => (0..cfg.n_layers).collect(),
    };

    let top_k = match spec.top_k {
        Some(k) if cfg.is_moe() => {
            if k == 0 || k > cfg.n_experts {
                bail!("top_k {k} out of range 1..={}", cfg.n_experts);
            }
            Some(k)
        }
        _ => cfg.is_moe().then_some(model.native_top_k()),
    };

    let qplan: QuantPlan = spec.quant.mode().into();
    let wi_ffn = usize::from(qplan.ffn);
    let wi_shared = usize::from(qplan.anchor_shared);
    let act_bf8_on = qplan.act_bf8 && model.act_bf8;

    // 1. Baseline uncarved passes on calibration (and optional held-out eval) sequences.
    let Some(calib_base_logits) =
        collect_logits_for_seqs(model, spec.quant, top_k, &spec.calib_tokens, None, cancel)
    else {
        return Ok(None);
    };
    let eval_base_logits = if spec.eval_tokens.is_empty() {
        None
    } else {
        match collect_logits_for_seqs(model, spec.quant, top_k, &spec.eval_tokens, None, cancel) {
            Some(v) => Some(v),
            None => return Ok(None),
        }
    };

    // 2. Sequential layer-by-layer calibration and carving.
    let mut calib_patches: Vec<Vec<Edit>> = vec![Vec::new(); spec.calib_tokens.len()];
    let mut solved_plans: Vec<LayerCarvePlan> = Vec::new();
    let mut layer_reports: Vec<LayerCarveReport> = Vec::new();
    let mut total_ffn_params_before = 0u64;
    let mut total_ffn_params_after = 0u64;
    let mut q_buf = Vec::new();

    for l in 0..cfg.n_layers {
        if is_cancelled(cancel) {
            return Ok(None);
        }
        let layer_selected = selected_layers.contains(&l);
        match &model.layers[l].mixer {
            Mixer::Dense(ffn) => {
                let p_before = ffn_param_count(ffn, None);
                total_ffn_params_before += p_before;
                if !layer_selected {
                    total_ffn_params_after += p_before;
                    continue;
                }
                let act_kind = ffn_activation_kind(ffn);
                let w2 = ffn_down_lin(ffn);
                let d_model = w2.rows;
                let d_hidden = w2.cols;
                let keep_k = resolve_keep_k(d_hidden, l, spec);
                let apply_act_bf8 = act_bf8_on && matches!(ffn, Ffn::Relu2(_));

                // Capture post-carve FfnGained(l) and FfnOut(l) with all layers < l patched.
                let mut h_flat = Vec::new();
                let mut per_seq_orig_out: Vec<Vec<Vec<f32>>> = Vec::with_capacity(spec.calib_tokens.len());
                let mut per_seq_h: Vec<Vec<Vec<f32>>> = Vec::with_capacity(spec.calib_tokens.len());
                let mut n_toks = 0usize;

                for (si, seq) in spec.calib_tokens.iter().enumerate() {
                    if is_cancelled(cancel) {
                        return Ok(None);
                    }
                    let tokens = clip(model, seq);
                    let mut probe = Probe::edits(calib_patches[si].clone());
                    probe.capture.push(Site::FfnOut(l));
                    probe.capture_ext.push(ExtSite::FfnGained(l));
                    let mut s = session(model, spec.quant, top_k, Some(probe));
                    let traces = s.trace_tokens(tokens);
                    let mut seq_outs = Vec::with_capacity(traces.len());
                    let mut seq_hs = Vec::with_capacity(traces.len());
                    for tr in &traces {
                        let ffn_out = tr
                            .get(Site::FfnOut(l))
                            .ok_or_else(|| anyhow!("missing Site::FfnOut({l}) trace"))?;
                        let h_gained = tr
                            .get_ext(ExtSite::FfnGained(l))
                            .ok_or_else(|| anyhow!("missing ExtSite::FfnGained({l}) trace"))?;
                        let h_in: Vec<f32> = if apply_act_bf8 {
                            act_quant_g32(h_gained, &mut q_buf);
                            q_buf[..d_hidden].to_vec()
                        } else {
                            h_gained.to_vec()
                        };
                        h_flat.extend_from_slice(&h_in);
                        seq_outs.push(ffn_out.to_vec());
                        seq_hs.push(h_gained.to_vec());
                        n_toks += 1;
                    }
                    per_seq_orig_out.push(seq_outs);
                    per_seq_h.push(seq_hs);
                }

                let w_down_eff = effective_lin_weights(w2, wi_ffn);
                let carved = carve_from_hidden_activations(
                    act_kind,
                    d_model,
                    d_hidden,
                    &w_down_eff,
                    &h_flat,
                    n_toks,
                    keep_k,
                    spec.ridge_lambda,
                )?;

                let p_after = ffn_param_count(ffn, Some(carved.d_hidden_kept));
                total_ffn_params_after += p_after;

                let sub = SolvedSubFfn {
                    d_model,
                    d_hidden,
                    w_down_orig_eff: w_down_eff,
                    kept_indices: carved.kept_indices.clone(),
                    w_down_folded: carved.w_down_folded,
                    apply_act_bf8,
                };

                // Patch calib_patches so layer l+1 calibrates on exact post-carve activations.
                for si in 0..spec.calib_tokens.len() {
                    let mut patched_outs = Vec::with_capacity(per_seq_orig_out[si].len());
                    for (orig_out, h_raw) in per_seq_orig_out[si].iter().zip(per_seq_h[si].iter()) {
                        let delta = sub.delta_out(h_raw, &mut q_buf);
                        let combined: Vec<f32> = orig_out.iter().zip(delta.iter()).map(|(&o, &d)| o + d).collect();
                        patched_outs.push(combined);
                    }
                    calib_patches[si].extend(Edit::patch_run(Site::FfnOut(l), 0, patched_outs));
                }

                layer_reports.push(LayerCarveReport {
                    layer: l,
                    target: "ffn".into(),
                    expert: None,
                    activation: act_kind,
                    d_hidden_orig: d_hidden,
                    d_hidden_kept: carved.d_hidden_kept,
                    kept_indices: carved.kept_indices,
                    calib_tokens_seen: n_toks,
                    kept_importance_fraction: carved.kept_importance_fraction,
                    raw_prune_rel_l2_error: carved.raw_prune_rel_l2_error,
                    folded_rel_l2_error: carved.folded_rel_l2_error,
                    error_reduction_ratio: carved.error_reduction_ratio,
                    relative_drift_from_anchor: carved.relative_drift_from_anchor,
                    params_before: p_before,
                    params_after: p_after,
                    skipped_reason: None,
                });

                solved_plans.push(LayerCarvePlan::Dense { layer: l, sub });
            }
            Mixer::Moe(moe) => {
                let shared_before = moe.shared.as_ref().map_or(0, |s| ffn_param_count(s, None));
                let experts_before: u64 = moe.experts.iter().map(|e| ffn_param_count(e, None)).sum();
                total_ffn_params_before += shared_before + experts_before;

                let do_shared = layer_selected && spec.carve_moe_shared && moe.shared.is_some();
                let do_experts = layer_selected && spec.carve_moe_experts && !moe.experts.is_empty();
                if !do_shared && !do_experts {
                    total_ffn_params_after += shared_before + experts_before;
                    continue;
                }

                let n_experts = moe.experts.len();
                let mut per_seq_orig_out: Vec<Vec<Vec<f32>>> = Vec::with_capacity(spec.calib_tokens.len());
                let mut per_seq_shared_h: Vec<Vec<Vec<f32>>> = Vec::with_capacity(spec.calib_tokens.len());
                let mut per_seq_gates: Vec<Vec<Vec<f32>>> = Vec::with_capacity(spec.calib_tokens.len());
                let mut per_seq_expert_h: Vec<Vec<BTreeMap<usize, Vec<f32>>>> =
                    Vec::with_capacity(spec.calib_tokens.len());

                let mut shared_h_flat = Vec::new();
                let mut shared_tokens = 0usize;
                let mut expert_h_flat: Vec<Vec<f32>> = vec![Vec::new(); n_experts];
                let mut expert_tokens = vec![0usize; n_experts];

                for (si, seq) in spec.calib_tokens.iter().enumerate() {
                    if is_cancelled(cancel) {
                        return Ok(None);
                    }
                    let tokens = clip(model, seq);
                    let mut probe = Probe::edits(calib_patches[si].clone());
                    probe.capture.push(Site::FfnOut(l));
                    probe.capture_ext.push(ExtSite::ExpertGates(l));
                    if do_shared {
                        probe.capture_ext.push(ExtSite::FfnGained(l));
                    }
                    if do_experts {
                        for e in 0..n_experts {
                            probe.capture_ext.push(ExtSite::ExpertGained(l, e));
                        }
                    }
                    let mut s = session(model, spec.quant, top_k, Some(probe));
                    let traces = s.trace_tokens(tokens);
                    let mut seq_outs = Vec::with_capacity(traces.len());
                    let mut seq_sh = Vec::with_capacity(traces.len());
                    let mut seq_g = Vec::with_capacity(traces.len());
                    let mut seq_eh = Vec::with_capacity(traces.len());
                    for tr in &traces {
                        let ffn_out = tr
                            .get(Site::FfnOut(l))
                            .ok_or_else(|| anyhow!("missing Site::FfnOut({l}) trace"))?;
                        seq_outs.push(ffn_out.to_vec());
                        seq_g.push(tr.get_ext(ExtSite::ExpertGates(l)).unwrap_or(&[]).to_vec());
                        if do_shared {
                            if let (Some(sh_ffn), Some(h_sh)) = (&moe.shared, tr.get_ext(ExtSite::FfnGained(l))) {
                                let apply_bf8 = act_bf8_on && matches!(sh_ffn, Ffn::Relu2(_));
                                if apply_bf8 {
                                    act_quant_g32(h_sh, &mut q_buf);
                                    shared_h_flat.extend_from_slice(&q_buf[..h_sh.len()]);
                                } else {
                                    shared_h_flat.extend_from_slice(h_sh);
                                }
                                seq_sh.push(h_sh.to_vec());
                                shared_tokens += 1;
                            }
                        }
                        let mut pos_experts = BTreeMap::new();
                        if do_experts {
                            for e in 0..n_experts {
                                if let Some(h_e) = tr.get_ext(ExtSite::ExpertGained(l, e)) {
                                    let apply_bf8 = act_bf8_on && matches!(moe.experts[e], Ffn::Relu2(_));
                                    if apply_bf8 {
                                        act_quant_g32(h_e, &mut q_buf);
                                        expert_h_flat[e].extend_from_slice(&q_buf[..h_e.len()]);
                                    } else {
                                        expert_h_flat[e].extend_from_slice(h_e);
                                    }
                                    expert_tokens[e] += 1;
                                    pos_experts.insert(e, h_e.to_vec());
                                }
                            }
                        }
                        seq_eh.push(pos_experts);
                    }
                    per_seq_orig_out.push(seq_outs);
                    per_seq_shared_h.push(seq_sh);
                    per_seq_gates.push(seq_g);
                    per_seq_expert_h.push(seq_eh);
                }

                // Carve shared expert if enabled.
                let mut solved_shared: Option<SolvedSubFfn> = None;
                if let Some(sh_ffn) = &moe.shared {
                    if do_shared && shared_tokens > 0 {
                        let act_kind = ffn_activation_kind(sh_ffn);
                        let w2 = ffn_down_lin(sh_ffn);
                        let d_model = w2.rows;
                        let d_hidden = w2.cols;
                        let keep_k = resolve_keep_k(d_hidden, l, spec);
                        let apply_act_bf8 = act_bf8_on && matches!(sh_ffn, Ffn::Relu2(_));
                        let w_down_eff = effective_lin_weights(w2, wi_shared);
                        let carved = carve_from_hidden_activations(
                            act_kind,
                            d_model,
                            d_hidden,
                            &w_down_eff,
                            &shared_h_flat,
                            shared_tokens,
                            keep_k,
                            spec.ridge_lambda,
                        )?;
                        let p_after = ffn_param_count(sh_ffn, Some(carved.d_hidden_kept));
                        total_ffn_params_after += p_after;
                        layer_reports.push(LayerCarveReport {
                            layer: l,
                            target: "shared".into(),
                            expert: None,
                            activation: act_kind,
                            d_hidden_orig: d_hidden,
                            d_hidden_kept: carved.d_hidden_kept,
                            kept_indices: carved.kept_indices.clone(),
                            calib_tokens_seen: shared_tokens,
                            kept_importance_fraction: carved.kept_importance_fraction,
                            raw_prune_rel_l2_error: carved.raw_prune_rel_l2_error,
                            folded_rel_l2_error: carved.folded_rel_l2_error,
                            error_reduction_ratio: carved.error_reduction_ratio,
                            relative_drift_from_anchor: carved.relative_drift_from_anchor,
                            params_before: shared_before,
                            params_after: p_after,
                            skipped_reason: None,
                        });
                        solved_shared = Some(SolvedSubFfn {
                            d_model,
                            d_hidden,
                            w_down_orig_eff: w_down_eff,
                            kept_indices: carved.kept_indices,
                            w_down_folded: carved.w_down_folded,
                            apply_act_bf8,
                        });
                    } else {
                        total_ffn_params_after += shared_before;
                    }
                }

                // Carve each sufficiently-observed routed expert.
                let mut solved_experts: BTreeMap<usize, SolvedSubFfn> = BTreeMap::new();
                for (e, ex_ffn) in moe.experts.iter().enumerate() {
                    let p_before_e = ffn_param_count(ex_ffn, None);
                    if !do_experts {
                        total_ffn_params_after += p_before_e;
                        continue;
                    }
                    let act_kind = ffn_activation_kind(ex_ffn);
                    let w2 = ffn_down_lin(ex_ffn);
                    let d_model = w2.rows;
                    let d_hidden = w2.cols;
                    if expert_tokens[e] < spec.min_expert_tokens {
                        total_ffn_params_after += p_before_e;
                        layer_reports.push(LayerCarveReport {
                            layer: l,
                            target: "expert".into(),
                            expert: Some(e),
                            activation: act_kind,
                            d_hidden_orig: d_hidden,
                            d_hidden_kept: d_hidden,
                            kept_indices: (0..d_hidden).collect(),
                            calib_tokens_seen: expert_tokens[e],
                            kept_importance_fraction: 1.0,
                            raw_prune_rel_l2_error: 0.0,
                            folded_rel_l2_error: 0.0,
                            error_reduction_ratio: 0.0,
                            relative_drift_from_anchor: 0.0,
                            params_before: p_before_e,
                            params_after: p_before_e,
                            skipped_reason: Some(format!(
                                "observed {} tokens < min_expert_tokens ({})",
                                expert_tokens[e], spec.min_expert_tokens
                            )),
                        });
                        continue;
                    }
                    let keep_k = resolve_keep_k(d_hidden, l, spec);
                    let apply_act_bf8 = act_bf8_on && matches!(ex_ffn, Ffn::Relu2(_));
                    let w_down_eff = effective_lin_weights(w2, wi_ffn);
                    let carved = carve_from_hidden_activations(
                        act_kind,
                        d_model,
                        d_hidden,
                        &w_down_eff,
                        &expert_h_flat[e],
                        expert_tokens[e],
                        keep_k,
                        spec.ridge_lambda,
                    )?;
                    let p_after_e = ffn_param_count(ex_ffn, Some(carved.d_hidden_kept));
                    total_ffn_params_after += p_after_e;
                    layer_reports.push(LayerCarveReport {
                        layer: l,
                        target: "expert".into(),
                        expert: Some(e),
                        activation: act_kind,
                        d_hidden_orig: d_hidden,
                        d_hidden_kept: carved.d_hidden_kept,
                        kept_indices: carved.kept_indices.clone(),
                        calib_tokens_seen: expert_tokens[e],
                        kept_importance_fraction: carved.kept_importance_fraction,
                        raw_prune_rel_l2_error: carved.raw_prune_rel_l2_error,
                        folded_rel_l2_error: carved.folded_rel_l2_error,
                        error_reduction_ratio: carved.error_reduction_ratio,
                        relative_drift_from_anchor: carved.relative_drift_from_anchor,
                        params_before: p_before_e,
                        params_after: p_after_e,
                        skipped_reason: None,
                    });
                    solved_experts.insert(
                        e,
                        SolvedSubFfn {
                            d_model,
                            d_hidden,
                            w_down_orig_eff: w_down_eff,
                            kept_indices: carved.kept_indices,
                            w_down_folded: carved.w_down_folded,
                            apply_act_bf8,
                        },
                    );
                }

                // Propagate carved MoE FfnOut(l) into calib_patches for subsequent layers.
                if solved_shared.is_some() || !solved_experts.is_empty() {
                    for si in 0..spec.calib_tokens.len() {
                        let n_pos = per_seq_orig_out[si].len();
                        let mut patched_outs = Vec::with_capacity(n_pos);
                        for pos in 0..n_pos {
                            let mut out = per_seq_orig_out[si][pos].clone();
                            if let (Some(sh_sub), Some(h_sh)) = (&solved_shared, per_seq_shared_h[si].get(pos)) {
                                let delta = sh_sub.delta_out(h_sh, &mut q_buf);
                                for (o, &d) in out.iter_mut().zip(delta.iter()) {
                                    *o += d;
                                }
                            }
                            let gates = &per_seq_gates[si][pos];
                            for (&e, ex_sub) in &solved_experts {
                                let g = gates.get(e).copied().unwrap_or(0.0);
                                if g > 0.0 {
                                    if let Some(h_e) = per_seq_expert_h[si][pos].get(&e) {
                                        let delta = ex_sub.delta_out(h_e, &mut q_buf);
                                        for (o, &d) in out.iter_mut().zip(delta.iter()) {
                                            *o += g * d;
                                        }
                                    }
                                }
                            }
                            patched_outs.push(out);
                        }
                        calib_patches[si].extend(Edit::patch_run(Site::FfnOut(l), 0, patched_outs));
                    }
                    solved_plans.push(LayerCarvePlan::Moe {
                        layer: l,
                        shared: solved_shared,
                        experts: solved_experts,
                    });
                }
            }
        }
    }

    // 3. Final post-carve evaluation pass on calibration tokens (all carved layers active).
    let Some(calib_carved_logits) = collect_logits_for_seqs(
        model,
        spec.quant,
        top_k,
        &spec.calib_tokens,
        Some(&calib_patches),
        cancel,
    ) else {
        return Ok(None);
    };
    let calib_eval = summarize_eval_metrics(model, &spec.calib_tokens, &calib_base_logits, &calib_carved_logits);

    // 4. Held-out evaluation (exact sequential replay of solved plans on unseen sequences).
    let heldout_eval = if let Some(eval_base) = eval_base_logits {
        let Some(eval_patches) =
            replay_plans_on_seqs(model, spec.quant, top_k, &spec.eval_tokens, &solved_plans, cancel)
        else {
            return Ok(None);
        };
        let Some(eval_carved) = collect_logits_for_seqs(
            model,
            spec.quant,
            top_k,
            &spec.eval_tokens,
            Some(&eval_patches),
            cancel,
        ) else {
            return Ok(None);
        };
        Some(summarize_eval_metrics(model, &spec.eval_tokens, &eval_base, &eval_carved))
    } else {
        None
    };

    let ffn_param_reduction_fraction = if total_ffn_params_before > 0 {
        1.0 - (total_ffn_params_after as f64) / (total_ffn_params_before as f64)
    } else {
        0.0
    };
    let total_model_params = model.n_params;
    let params_saved = total_ffn_params_before.saturating_sub(total_ffn_params_after);
    let model_param_reduction_fraction = if total_model_params > 0 {
        (params_saved as f64) / (total_model_params as f64)
    } else {
        0.0
    };

    Ok(Some(CarveModelReport {
        schema: SCHEMA_NEURON_CARVE.into(),
        action: "plan_and_eval".into(),
        model_id: model.id.clone(),
        quant: spec.quant.label().into(),
        exact: spec.quant.exact(),
        keep_ratio: spec.keep_ratio,
        ridge_lambda: spec.ridge_lambda,
        sequential_calibration: true,
        total_model_params,
        total_ffn_params_before,
        total_ffn_params_after,
        ffn_param_reduction_fraction,
        model_param_reduction_fraction,
        layers: layer_reports,
        calib_eval,
        heldout_eval,
    }))
}

// ============================================================================
// 4. Unified Action Entry Points (`plan_and_eval`, `gram_union`, `sketch_subspace`)
// ============================================================================

/// Clean alias for the `plan_and_eval` action of a unified `neuron_carve` operation.
pub fn run_plan_and_eval(
    model: &Arc<Model>,
    spec: &CarveModelSpec,
    cancel: Option<&AtomicBool>,
) -> Result<Option<CarveModelReport>> {
    carve_model_dry_run(model, spec, cancel)
}

/// Request payload for the `gram_union` action.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GramUnionRequest {
    pub summaries: Vec<GramSummary>,
    #[serde(default = "default_ridge_lambda")]
    pub ridge_lambda: f64,
}

/// Schema-wrapped response for the `gram_union` action.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GramUnionActionReport {
    pub schema: String,
    pub action: String,
    pub result: GramUnionResult,
}

/// Executes the `gram_union` action: exact additive Gram pooling + `f64` SPD Cholesky solve.
pub fn run_gram_union(req: &GramUnionRequest) -> Result<GramUnionActionReport> {
    let result = gram_add_cholesky_union(&req.summaries, req.ridge_lambda)?;
    Ok(GramUnionActionReport {
        schema: SCHEMA_NEURON_CARVE.into(),
        action: "gram_union".into(),
        result,
    })
}

fn default_sketch_rank() -> usize {
    8
}
fn default_sketch_seed() -> u64 {
    DEFAULT_SKETCH_SEED
}
fn default_ood_threshold() -> f64 {
    0.5
}

/// Request payload for the `sketch_subspace` action.
///
/// Supports SRHT subspace sketching of raw `samples`, energy-balanced union SVD across
/// `domain_bases`, and optional subspace-energy routing of `query_vectors` against
/// explicit `charts` (or against `domain_bases` / the sketched basis when `charts` is empty).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SketchSubspaceRequest {
    #[serde(default)]
    pub samples: Vec<Vec<f32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sketch_dim: Option<usize>,
    #[serde(default = "default_sketch_rank")]
    pub rank: usize,
    #[serde(default = "default_sketch_seed")]
    pub seed: u64,
    #[serde(default = "default_true")]
    pub center: bool,
    #[serde(default)]
    pub domain_bases: Vec<DomainBasis>,
    #[serde(default)]
    pub charts: Vec<SubspaceChart>,
    #[serde(default)]
    pub query_vectors: Vec<Vec<f32>>,
    #[serde(default = "default_ood_threshold")]
    pub ood_threshold: f64,
}

/// Schema-wrapped response for the `sketch_subspace` action.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SketchSubspaceActionReport {
    pub schema: String,
    pub action: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sketch: Option<SubspaceSketchReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub union: Option<EnergyBalancedUnionResult>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub routes: Vec<SubspaceRouteResult>,
}

/// Executes the `sketch_subspace` action combining SRHT spectral sketching, energy-balanced
/// union SVD, and subspace energy routing.
pub fn run_sketch_subspace(req: &SketchSubspaceRequest) -> Result<SketchSubspaceActionReport> {
    if req.samples.is_empty() && req.domain_bases.is_empty() && req.charts.is_empty() {
        bail!("sketch_subspace requires at least one of `samples`, `domain_bases`, or `charts`");
    }

    let sketch = if !req.samples.is_empty() {
        let n_samples = req.samples.len();
        let dim = req.samples[0].len();
        if dim == 0 {
            bail!("samples[0] must be non-empty");
        }
        let mut flat = Vec::with_capacity(n_samples * dim);
        for (i, row) in req.samples.iter().enumerate() {
            if row.len() != dim {
                bail!("samples[{i}] has dim {}, expected {dim}", row.len());
            }
            flat.extend_from_slice(row);
        }
        let cfg = SubspaceSketchConfig {
            sketch_dim: req.sketch_dim.unwrap_or(0),
            rank: req.rank,
            seed: req.seed,
            center: req.center,
        };
        Some(sketch_subspace_analysis(&flat, n_samples, dim, &cfg)?)
    } else {
        None
    };

    let union = if !req.domain_bases.is_empty() {
        Some(energy_balanced_union_svd(&req.domain_bases, req.rank)?)
    } else {
        None
    };

    let routes = if !req.query_vectors.is_empty() {
        let effective_charts: Vec<SubspaceChart> = if !req.charts.is_empty() {
            req.charts.clone()
        } else if !req.domain_bases.is_empty() {
            req.domain_bases
                .iter()
                .map(|d| SubspaceChart {
                    name: d.domain.clone(),
                    dim: d.dim,
                    rank: d.rank,
                    basis: d.basis.clone(),
                })
                .collect()
        } else if let Some(sk) = &sketch {
            vec![SubspaceChart {
                name: "sketched_subspace".into(),
                dim: sk.dim,
                rank: sk.rank,
                basis: sk.basis.clone(),
            }]
        } else {
            bail!("query_vectors provided without any charts, domain_bases, or samples");
        };
        let mut out = Vec::with_capacity(req.query_vectors.len());
        for q in &req.query_vectors {
            out.push(route_subspace_energy(q, &effective_charts, req.ood_threshold)?);
        }
        out
    } else {
        Vec::new()
    };

    Ok(SketchSubspaceActionReport {
        schema: SCHEMA_NEURON_CARVE.into(),
        action: "sketch_subspace".into(),
        sketch,
        union,
        routes,
    })
}

// ============================================================================
// 5. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn det_vec(len: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..len)
            .map(|_| {
                s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = s;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                let u = ((z >> 11) as f64) / ((1u64 << 53) as f64);
                ((u * 2.0) - 1.0) as f32
            })
            .collect()
    }

    #[test]
    fn solve_anchored_ridge_exact_recovery_and_anchor_shrinkage() {
        let n = 48;
        let k = 8;
        let d_out = 5;
        let phi = det_vec(n * k, 11);
        let true_w = det_vec(k * d_out, 22);

        // Exact noiseless Y = Phi * true_w.
        let mut y = vec![0.0f32; n * d_out];
        for s in 0..n {
            for c in 0..d_out {
                let mut acc = 0.0f64;
                for j in 0..k {
                    acc += (phi[s * k + j] as f64) * (true_w[j * d_out + c] as f64);
                }
                y[s * d_out + c] = acc as f32;
            }
        }

        // Unpruned case (Anchor == true_w): zero error for any lambda >= 0.
        let exact = solve_anchored_ridge(&phi, &y, &true_w, n, k, d_out, 0.5).unwrap();
        assert!(exact.rel_l2_error < 1e-6, "expected zero error, got {}", exact.rel_l2_error);
        assert!(exact.relative_drift_from_anchor < 1e-6);

        // Perturbed anchor: small lambda recovers true_w; huge lambda shrinks monotonically toward Anchor.
        let mut perturbed_anchor = true_w.clone();
        for (idx, v) in perturbed_anchor.iter_mut().enumerate() {
            *v += if idx % 2 == 0 { 0.75 } else { -0.5 };
        }
        let sol_small = solve_anchored_ridge(&phi, &y, &perturbed_anchor, n, k, d_out, 1e-6).unwrap();
        let sol_med = solve_anchored_ridge(&phi, &y, &perturbed_anchor, n, k, d_out, 10.0).unwrap();
        let sol_huge = solve_anchored_ridge(&phi, &y, &perturbed_anchor, n, k, d_out, 1e9).unwrap();

        assert!(sol_small.rel_l2_error < 1e-5, "small lambda should recover true_w");
        assert!(
            sol_huge.relative_drift_from_anchor < sol_med.relative_drift_from_anchor
                && sol_med.relative_drift_from_anchor < sol_small.relative_drift_from_anchor,
            "drift from anchor must decrease monotonically as lambda grows"
        );
        assert!(
            sol_huge.relative_drift_from_anchor < 1e-5,
            "huge lambda must converge to anchor, got drift {}",
            sol_huge.relative_drift_from_anchor
        );

        // Non-finite inputs must be rejected cleanly.
        let mut bad_phi = phi.clone();
        bad_phi[0] = f32::NAN;
        assert!(solve_anchored_ridge(&bad_phi, &y, &true_w, n, k, d_out, 1e-2).is_err());
    }

    #[test]
    fn carve_mlp_block_beats_raw_pruning_across_relu2_swiglu_geglu() {
        let d_model = 16;
        let d_hidden = 32;
        let keep_k = 16;
        let n_samples = 96;

        // Build correlated hidden neurons (pairs of duplicate/correlated rows) so Ridge folding
        // can cleanly absorb pruned neurons' signal into surviving twins!
        let x_calib = det_vec(n_samples * d_model, 3001);
        let base_gate = det_vec(keep_k * d_model, 3002);
        let base_up = det_vec(keep_k * d_model, 3003);
        let noise_g = det_vec(keep_k * d_model, 3004);
        let noise_u = det_vec(keep_k * d_model, 3005);

        let mut w_gate = vec![0.0f32; d_hidden * d_model];
        let mut w_up = vec![0.0f32; d_hidden * d_model];
        for j in 0..keep_k {
            for c in 0..d_model {
                let g = base_gate[j * d_model + c];
                let u = base_up[j * d_model + c];
                w_gate[j * d_model + c] = g;
                w_gate[(keep_k + j) * d_model + c] = 0.85 * g + 0.05 * noise_g[j * d_model + c];
                w_up[j * d_model + c] = u;
                w_up[(keep_k + j) * d_model + c] = 0.85 * u + 0.05 * noise_u[j * d_model + c];
            }
        }
        let mut w_down = det_vec(d_model * d_hidden, 3006);
        // Ensure each pair's primary neuron (0..keep_k) has higher Wanda importance than its
        // correlated twin (keep_k..d_hidden) so top-k keeps one representative per twin pair.
        for r in 0..d_model {
            for j in 0..keep_k {
                w_down[r * d_hidden + j] *= 1.5;
                w_down[r * d_hidden + (keep_k + j)] *= 0.7;
            }
        }

        for kind in [ActivationKind::Relu2, ActivationKind::SwiGlu, ActivationKind::GeGlu] {
            let weights = MlpBlockWeights {
                activation: kind,
                d_model,
                d_hidden,
                w_gate: &w_gate,
                w_up: kind.is_gated().then_some(w_up.as_slice()),
                w_down: &w_down,
                expert_gain: None,
            };
            let carved = carve_mlp_block(&weights, &x_calib, n_samples, keep_k, 1e-3).unwrap();
            assert_eq!(carved.d_hidden_kept, keep_k);
            assert_eq!(carved.w_gate_kept.len(), keep_k * d_model);
            assert_eq!(carved.w_down_folded.len(), d_model * keep_k);
            assert_eq!(carved.w_up_kept.is_some(), kind.is_gated());
            assert!(
                carved.folded_rel_l2_error < carved.raw_prune_rel_l2_error * 0.5,
                "{}: anchored Ridge ({:.4}) should dramatically beat raw pruning ({:.4})",
                kind.label(),
                carved.folded_rel_l2_error,
                carved.raw_prune_rel_l2_error
            );
            assert!((carved.param_reduction_fraction - 0.5).abs() < 1e-9);
        }

        // Verify GeGLU differs from SwiGLU on negative gate pre-activations (no SiLU-on-GeGLU bug!).
        let gate_pre = [-1.5f32, -0.5, 0.5, 1.5];
        let up_pre = [1.0f32, 1.0, 1.0, 1.0];
        let mut out_geglu = [0.0f32; 4];
        let mut out_swiglu = [0.0f32; 4];
        eval_activation(ActivationKind::GeGlu, &gate_pre, Some(&up_pre), &mut out_geglu).unwrap();
        eval_activation(ActivationKind::SwiGlu, &gate_pre, Some(&up_pre), &mut out_swiglu).unwrap();
        let diff = out_geglu
            .iter()
            .zip(out_swiglu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff > 0.05, "GeGLU and SwiGLU must produce distinct outputs, diff={diff}");
    }

    #[test]
    fn carve_model_dry_run_smoke_on_tiny_dense_and_tiny_moe() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/root_tiny/models");
        let calib_tokens = vec![
            vec![1, 12, 34, 56, 78, 90, 111, 42, 7, 19],
            vec![2, 23, 45, 67, 89, 101, 13, 29, 31, 53],
        ];
        let eval_tokens = vec![vec![3, 17, 25, 49, 81, 121, 14, 28]];

        // 1. Dense ReLU^2 fixture (`tiny-dense`): exact identity at keep_ratio=1.0, clean carving at 0.5.
        let dense = Arc::new(Model::load(&root.join("tiny-dense")).expect("load tiny-dense"));
        let id_spec = CarveModelSpec {
            calib_tokens: calib_tokens.clone(),
            eval_tokens: eval_tokens.clone(),
            keep_ratio: 1.0,
            keep_k_per_layer: BTreeMap::new(),
            layers: None,
            ridge_lambda: 1e-2,
            quant: Quant::Fp32,
            top_k: None,
            carve_moe_shared: true,
            carve_moe_experts: true,
            min_expert_tokens: 4,
        };
        let id_rep = carve_model_dry_run(&dense, &id_spec, None).unwrap().unwrap();
        assert_eq!(id_rep.schema, SCHEMA_NEURON_CARVE);
        assert_eq!(id_rep.layers.len(), dense.cfg.n_layers);
        assert!(id_rep.calib_eval.ce_delta.abs() < 1e-4, "keep_ratio=1.0 ce_delta={}", id_rep.calib_eval.ce_delta);
        assert!(id_rep.calib_eval.mean_kl < 1e-6, "keep_ratio=1.0 mean_kl={}", id_rep.calib_eval.mean_kl);
        let held_id = id_rep.heldout_eval.as_ref().expect("heldout_eval present");
        assert!(held_id.ce_delta.abs() < 1e-4);

        let carve_spec = CarveModelSpec {
            keep_ratio: 0.5,
            ..id_spec.clone()
        };
        let carved_rep = carve_model_dry_run(&dense, &carve_spec, None).unwrap().unwrap();
        assert!((carved_rep.ffn_param_reduction_fraction - 0.5).abs() < 0.02);
        assert!(carved_rep.calib_eval.base_ce.is_finite() && carved_rep.calib_eval.carved_ce.is_finite());
        assert!(carved_rep.heldout_eval.is_some());
        for lr in &carved_rep.layers {
            assert!(
                lr.folded_rel_l2_error <= lr.raw_prune_rel_l2_error + 1e-6,
                "layer {} folded error {} exceeded raw prune error {}",
                lr.layer,
                lr.folded_rel_l2_error,
                lr.raw_prune_rel_l2_error
            );
        }

        // 2. MoE SwiGLU fixture (`tiny-moe`): handles shared + routed experts cleanly.
        let moe = Arc::new(Model::load(&root.join("tiny-moe")).expect("load tiny-moe"));
        let moe_rep = carve_model_dry_run(&moe, &carve_spec, None).unwrap().unwrap();
        assert!(moe_rep.calib_eval.base_ce.is_finite() && moe_rep.calib_eval.carved_ce.is_finite());
        assert!(moe_rep.ffn_param_reduction_fraction > 0.0);
        assert!(!moe_rep.layers.is_empty());

        // 3. Cancellation check returns Ok(None) cleanly.
        let cancelled = AtomicBool::new(true);
        assert!(carve_model_dry_run(&dense, &carve_spec, Some(&cancelled)).unwrap().is_none());
    }

    #[test]
    fn action_entry_points_gram_union_and_sketch_subspace() {
        let x1 = det_vec(24 * 6, 4001);
        let y1 = det_vec(24 * 4, 4002);
        let x2 = det_vec(18 * 6, 4003);
        let y2 = det_vec(18 * 4, 4004);
        let s1 = GramSummary::from_samples("a", &x1, &y1, 24, 6, 4).unwrap();
        let s2 = GramSummary::from_samples("b", &x2, &y2, 18, 6, 4).unwrap();
        let gu = run_gram_union(&GramUnionRequest {
            summaries: vec![s1, s2],
            ridge_lambda: 0.1,
        })
        .unwrap();
        assert_eq!(gu.schema, SCHEMA_NEURON_CARVE);
        assert_eq!(gu.action, "gram_union");
        assert_eq!(gu.result.total_samples, 42);
        assert!(gu.result.relative_residual < 1e-12);

        let samples: Vec<Vec<f32>> = (0..32).map(|i| det_vec(8, 5000 + i as u64)).collect();
        let sk = run_sketch_subspace(&SketchSubspaceRequest {
            samples,
            sketch_dim: Some(16),
            rank: 3,
            seed: 99,
            center: true,
            domain_bases: Vec::new(),
            charts: Vec::new(),
            query_vectors: vec![det_vec(8, 6000)],
            ood_threshold: 0.2,
        })
        .unwrap();
        assert_eq!(sk.schema, SCHEMA_NEURON_CARVE);
        assert_eq!(sk.action, "sketch_subspace");
        assert!(sk.sketch.is_some());
        assert_eq!(sk.routes.len(), 1);
    }
}
