//! Honest Logit Lens vs. Tuned Lens & Multi-Depth Concept-Basis Projection.
//!
//! Raw logit-lens probing applies the final unembedding head directly to intermediate
//! residual-stream vectors. In early and middle layers, the residual stream often lives in
//! a rotated basis relative to the output classifier, producing high KL divergence to final
//! logits and misleading subword artifacts if read literally.
//!
//! This module provides three complementary primitives:
//!
//! 1. **Basis-Rotation & High-KL Honest Guard** ([`diagnose_raw_lens`], [`BasisRotationDiagnostic`]):
//!    classifies each depth as `BasisRotatedNoise`, `EmergentPrecursor`, or `AlignedSurface`
//!    and surfaces explicit scientific honesty warnings plus `first_reliable_layer`.
//! 2. **Mid-Generation Tuned Lens Affine Translator** ([`TunedLensModel`], [`fit_tuned_lens`],
//!    [`run_tuned_lens`]): fits residual-preserving diagonal + low-rank affine translators
//!    `h' = h + diag(s) * h + U (V^T h) + b` using ridge-regularized subspace least squares,
//!    guarded by [`MidGenFilter`] against turn-boundary / single-token collapse, and runs
//!    side-by-side raw vs. tuned evaluation.
//! 3. **Multi-Depth Concept-Basis Projection** ([`ConceptBasis`], [`DepthProjectionSpec`],
//!    [`run_depth_projection`]): projects residual streams across depth directly onto named
//!    unit concept directions without invoking the LM head, quantifying adjacent-layer cosine
//!    drift and `suppression_gap` (`early_or_mid_peak - surface_score`).

use super::lens::{lens_sites, LensReport, LensSpec, TokenId, TopToken};
use super::{argmax, capture_run, check_tokens, check_top_k, invalid, log_softmax, need, site_name, Common, Header, Progress, TraceError};
use crate::model::{Model, QuantPlan, Site};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Schema version for persisted [`TunedLensModel`] translator artifacts.
pub const SCHEMA: &str = "tachibana/tuned-lens/v1";
/// Schema version for side-by-side [`TunedLensReport`] evaluations.
pub const REPORT_SCHEMA: &str = "tachibana/tuned-lens-report/v1";
/// Schema version for [`DepthProjectionReport`] concept-basis projections.
pub const DEPTH_PROJECTION_SCHEMA: &str = "tachibana/depth-projection/v1";

fn d_k() -> usize {
    5
}
fn d_true() -> bool {
    true
}
fn d_skip_first() -> usize {
    1
}
fn d_min_unique_targets() -> usize {
    4
}
fn d_max_dominant_share() -> f32 {
    0.65
}
fn d_rank() -> usize {
    32
}
fn d_ridge_lambda() -> f32 {
    1e-2
}

// =========================================================================
// 1. Basis-Rotation & High-KL Honest Guard
// =========================================================================

/// Honest classification of whether a depth's residual stream is aligned with
/// the model's unembedding basis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerBasisState {
    /// High KL to the final distribution and negligible top-1/top-5 agreement:
    /// raw unembedding outputs are basis-rotated subword noise, not reliable predictions.
    BasisRotatedNoise,
    /// Partially aligned intermediate representation where KL has decreased or
    /// top-5 overlap is emerging, but top-1 agreement is not yet surface-stable.
    EmergentPrecursor,
    /// Aligned with the unembedding basis (low KL and strong top-1/top-5 agreement).
    AlignedSurface,
}

/// Configurable thresholds for [`diagnose_raw_lens_with_thresholds`] and [`diagnose_layer_stats`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BasisGuardThresholds {
    /// Mean KL(final || layer) in nats at or above which a low-agreement layer is
    /// classified as [`LayerBasisState::BasisRotatedNoise`]. Default: `5.5`.
    pub noise_kl_nats: f32,
    /// Maximum top-1 agreement (`0.0..=1.0`) for [`LayerBasisState::BasisRotatedNoise`]. Default: `0.05`.
    pub noise_max_top1: f32,
    /// Maximum top-5 agreement (`0.0..=1.0`) for [`LayerBasisState::BasisRotatedNoise`]. Default: `0.15`.
    pub noise_max_top5: f32,
    /// Maximum mean KL(final || layer) in nats for [`LayerBasisState::AlignedSurface`]. Default: `1.5`.
    pub aligned_max_kl_nats: f32,
    /// Minimum top-1 agreement (`0.0..=1.0`) for [`LayerBasisState::AlignedSurface`]. Default: `0.50`.
    pub aligned_min_top1: f32,
    /// Minimum top-5 agreement (`0.0..=1.0`) for [`LayerBasisState::AlignedSurface`]. Default: `0.75`.
    pub aligned_min_top5: f32,
}

impl Default for BasisGuardThresholds {
    fn default() -> Self {
        Self {
            noise_kl_nats: 5.5,
            noise_max_top1: 0.05,
            noise_max_top5: 0.15,
            aligned_max_kl_nats: 1.5,
            aligned_min_top1: 0.50,
            aligned_min_top5: 0.75,
        }
    }
}

/// Per-depth basis-alignment metrics and classification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerBasisMetric {
    pub depth_index: usize,
    pub layer: Option<usize>,
    pub site: String,
    pub mean_kl_to_final: f32,
    pub max_kl_to_final: f32,
    pub top1_match_rate: f32,
    pub top5_match_rate: f32,
    pub state: LayerBasisState,
}

/// Honest basis-rotation diagnostic over a logit-lens (or tuned-lens) depth profile.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BasisRotationDiagnostic {
    pub thresholds: BasisGuardThresholds,
    pub layers: Vec<LayerBasisMetric>,
    /// Earliest *intermediate* layer index (excluding the trivial final surface depth)
    /// from which every subsequent intermediate depth stays in `AlignedSurface`
    /// (`mean_kl <= aligned_max_kl_nats`, `top1 >= aligned_min_top1`, `top5 >= aligned_min_top5`).
    /// `None` if no intermediate depth is reliably aligned.
    pub first_reliable_layer: Option<usize>,
    /// Earliest *intermediate* layer index classified as `AlignedSurface` that stays aligned
    /// through the penultimate depth (`None` if no intermediate depth is aligned).
    pub first_aligned_layer: Option<usize>,
    /// Fraction of evaluated depths classified as `BasisRotatedNoise`.
    pub rotated_noise_fraction: f32,
    /// Scientifically honest warnings explaining rotated-basis artifacts.
    pub warnings: Vec<String>,
}

/// Classify one depth from `(mean_kl_to_final, top1_match_rate, top5_match_rate)`.
pub fn classify_layer_basis(mean_kl: f32, top1_match: f32, top5_match: f32, t: &BasisGuardThresholds) -> LayerBasisState {
    if !mean_kl.is_finite() || (mean_kl >= t.noise_kl_nats && top1_match <= t.noise_max_top1 && top5_match <= t.noise_max_top5) {
        LayerBasisState::BasisRotatedNoise
    } else if mean_kl <= t.aligned_max_kl_nats && top1_match >= t.aligned_min_top1 && top5_match >= t.aligned_min_top5 {
        LayerBasisState::AlignedSurface
    } else {
        LayerBasisState::EmergentPrecursor
    }
}

/// Diagnose a raw [`LensReport`] using the default [`BasisGuardThresholds`].
pub fn diagnose_raw_lens(report: &LensReport) -> BasisRotationDiagnostic {
    diagnose_raw_lens_with_thresholds(report, &BasisGuardThresholds::default())
}

/// Diagnose a raw [`LensReport`] using custom [`BasisGuardThresholds`].
pub fn diagnose_raw_lens_with_thresholds(report: &LensReport, thresholds: &BasisGuardThresholds) -> BasisRotationDiagnostic {
    let n_depths = report.cells.len();
    let n_pos = report.positions.len();
    if n_depths == 0 || n_pos == 0 {
        return BasisRotationDiagnostic {
            thresholds: thresholds.clone(),
            layers: Vec::new(),
            first_reliable_layer: None,
            first_aligned_layer: None,
            rotated_noise_fraction: 0.0,
            warnings: vec!["Empty lens report: no depths or positions available to diagnose.".to_string()],
        };
    }

    let final_row = &report.cells[n_depths - 1];
    let final_tops: Vec<Option<u32>> = (0..n_pos)
        .map(|pi| final_row.get(pi).and_then(|c| c.top.first().map(|t| t.id)).or_else(|| report.targets.get(pi).copied()))
        .collect();

    let mut metrics = Vec::with_capacity(n_depths);
    for (di, row) in report.cells.iter().enumerate() {
        let site = report.depth.get(di).cloned().unwrap_or_else(|| format!("depth.{di}"));
        let layer = parse_layer_index(&site);
        let mut kl_sum = 0.0f64;
        let mut kl_max = 0.0f32;
        let mut top1_hits = 0usize;
        let mut top5_hits = 0usize;
        let count = row.len().min(n_pos);

        for pi in 0..count {
            let cell = &row[pi];
            kl_sum += cell.kl_to_final as f64;
            if cell.kl_to_final > kl_max {
                kl_max = cell.kl_to_final;
            }
            if let Some(ft) = final_tops[pi] {
                if cell.top.first().map(|t| t.id) == Some(ft) {
                    top1_hits += 1;
                }
                if cell.top.iter().take(5).any(|t| t.id == ft) {
                    top5_hits += 1;
                }
            }
        }

        let denom = count.max(1) as f64;
        let mean_kl = (kl_sum / denom) as f32;
        let top1_rate = (top1_hits as f64 / denom) as f32;
        let top5_rate = (top5_hits as f64 / denom) as f32;
        let state = classify_layer_basis(mean_kl, top1_rate, top5_rate, thresholds);

        metrics.push(LayerBasisMetric {
            depth_index: di,
            layer,
            site,
            mean_kl_to_final: mean_kl,
            max_kl_to_final: kl_max,
            top1_match_rate: top1_rate,
            top5_match_rate: top5_rate,
            state,
        });
    }

    finalize_basis_diagnostic(metrics, thresholds)
}

/// Diagnose per-layer `(kl_to_final, top1_match, top5_match)` tuples directly without a full [`LensReport`].
pub fn diagnose_layer_stats(stats: &[(f32, f32, f32)], thresholds: &BasisGuardThresholds) -> BasisRotationDiagnostic {
    let metrics: Vec<LayerBasisMetric> = stats
        .iter()
        .enumerate()
        .map(|(i, &(kl, top1, top5))| LayerBasisMetric {
            depth_index: i,
            layer: Some(i),
            site: format!("resid_post.{i}"),
            mean_kl_to_final: kl,
            max_kl_to_final: kl,
            top1_match_rate: top1,
            top5_match_rate: top5,
            state: classify_layer_basis(kl, top1, top5, thresholds),
        })
        .collect();
    finalize_basis_diagnostic(metrics, thresholds)
}

fn finalize_basis_diagnostic(metrics: Vec<LayerBasisMetric>, thresholds: &BasisGuardThresholds) -> BasisRotationDiagnostic {
    if metrics.is_empty() {
        return BasisRotationDiagnostic {
            thresholds: thresholds.clone(),
            layers: metrics,
            first_reliable_layer: None,
            first_aligned_layer: None,
            rotated_noise_fraction: 0.0,
            warnings: vec!["No layer statistics provided to basis-rotation guard.".to_string()],
        };
    }

    // Exclude the final surface depth (`metrics.len() - 1`), which is trivially compared to
    // itself with KL = 0 and 100% top-1 agreement. A depth is only reliable when it genuinely
    // satisfies `AlignedSurface` (low KL and high top-1/top-5 agreement).
    let intermediate = &metrics[..metrics.len().saturating_sub(1)];

    let mut first_aligned_layer: Option<usize> = None;
    for m in intermediate.iter().rev() {
        let strictly_aligned = m.state == LayerBasisState::AlignedSurface
            && m.mean_kl_to_final <= thresholds.aligned_max_kl_nats
            && m.top1_match_rate >= thresholds.aligned_min_top1;
        if strictly_aligned {
            if let Some(l) = m.layer {
                first_aligned_layer = Some(l);
            } else if first_aligned_layer.is_none() {
                first_aligned_layer = Some(m.depth_index);
            }
        } else {
            break;
        }
    }
    let first_reliable_layer = first_aligned_layer;

    let noise_layers: Vec<&LayerBasisMetric> = metrics.iter().filter(|m| m.state == LayerBasisState::BasisRotatedNoise).collect();
    let rotated_noise_fraction = noise_layers.len() as f32 / metrics.len() as f32;

    let mut warnings = Vec::new();
    if !noise_layers.is_empty() {
        let peak_kl = noise_layers.iter().map(|m| m.mean_kl_to_final).fold(0.0f32, f32::max);
        let first_noise = &noise_layers[0].site;
        let last_noise = &noise_layers[noise_layers.len() - 1].site;
        warnings.push(format!(
            "Basis-rotated noise detected in {}/{} depths ({}..{}, peak mean KL = {:.2} nats >= {:.2}): \
             raw logit-lens tokens at these depths reflect unaligned residual coordinates rather than \
             faithful predictions or inner thoughts. Use a fitted Tuned Lens translator or concept-basis projection.",
            noise_layers.len(),
            metrics.len(),
            first_noise,
            last_noise,
            peak_kl,
            thresholds.noise_kl_nats
        ));
    }

    if rotated_noise_fraction >= 0.5 {
        warnings.push(format!(
            "{:.0}% of probed depths are in a basis-rotated regime; direct LM-head readout is unreliable across most of the network.",
            rotated_noise_fraction * 100.0
        ));
    }

    if first_reliable_layer.is_none() {
        warnings.push(
            "No intermediate depth reached AlignedSurface (excluding the trivial final surface layer); \
             raw logit-lens readout is untrustworthy at all intermediate layers."
                .to_string(),
        );
    } else if let Some(l) = first_reliable_layer {
        if !noise_layers.is_empty() {
            warnings.push(format!(
                "Earliest reliable intermediate raw readout (AlignedSurface) begins at layer {l}; ignore raw token labels prior to layer {l}."
            ));
        }
    }

    BasisRotationDiagnostic {
        thresholds: thresholds.clone(),
        layers: metrics,
        first_reliable_layer,
        first_aligned_layer,
        rotated_noise_fraction,
        warnings,
    }
}

fn parse_layer_index(site: &str) -> Option<usize> {
    let (_, rest) = site.split_once('.')?;
    let first = rest.split('.').next()?;
    first.parse::<usize>().ok()
}

// =========================================================================
// 2. Mid-Generation Tuned Lens Affine Translator + Turn-Boundary Guard
// =========================================================================

/// Turn-boundary overfit guard for Tuned Lens training data.
///
/// Prompt/turn-start boundary positions often predict a single structural control token.
/// Training an affine translator on those positions collapses the translator toward a
/// rank-1 bias for that token instead of learning residual-stream basis alignment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MidGenFilter {
    /// Leading positions to skip in every sequence (default: `1`).
    #[serde(default = "d_skip_first")]
    pub skip_first_n_positions: usize,
    /// Additional trailing positions to skip before the final token (default: `0`).
    #[serde(default)]
    pub skip_last_n_positions: usize,
    /// Optional target token IDs to exclude (e.g., turn-start delimiters or control tokens).
    #[serde(default)]
    pub excluded_target_tokens: Vec<u32>,
    /// Minimum distinct target tokens required across all retained positions (default: `4`).
    #[serde(default = "d_min_unique_targets")]
    pub min_unique_targets: usize,
    /// Maximum fraction of retained positions allowed to share a single target token (default: `0.65`).
    #[serde(default = "d_max_dominant_share")]
    pub max_dominant_target_share: f32,
    /// If `true` (default), failing diversity checks returns `Err(TraceError::Invalid(..))`.
    /// If `false`, returns the report with `passed = false` and warnings populated.
    #[serde(default = "d_true")]
    pub strict: bool,
}

impl Default for MidGenFilter {
    fn default() -> Self {
        Self {
            skip_first_n_positions: d_skip_first(),
            skip_last_n_positions: 0,
            excluded_target_tokens: Vec::new(),
            min_unique_targets: d_min_unique_targets(),
            max_dominant_target_share: d_max_dominant_share(),
            strict: true,
        }
    }
}

/// Result of running [`MidGenFilter`] over candidate training sequences.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MidGenFilterReport {
    /// Kept token positions per input sequence.
    pub kept_positions: Vec<Vec<usize>>,
    /// Total candidate next-token prediction positions across all sequences.
    pub total_positions: usize,
    /// Total positions kept after boundary and target-token filtering.
    pub kept_count: usize,
    /// Positions skipped due to `skip_first_n_positions` or `skip_last_n_positions`.
    pub skipped_boundary_count: usize,
    /// Positions skipped because their target token is in `excluded_target_tokens`.
    pub skipped_excluded_token_count: usize,
    /// Number of unique next-token target IDs among kept positions.
    pub unique_targets: usize,
    /// Most frequent target token ID among kept positions.
    pub dominant_target: Option<u32>,
    /// Fraction (`0.0..=1.0`) of kept positions targeting `dominant_target`.
    pub dominant_target_share: f32,
    /// True iff all diversity checks passed.
    pub passed: bool,
    /// Diagnostic warnings if collapse or insufficient diversity was detected.
    pub warnings: Vec<String>,
}

impl MidGenFilter {
    /// Filter next-token prediction positions across `sequences` and verify target diversity.
    ///
    /// For a sequence `seq` of length `L`, position `p` predicts `seq[p + 1]` for `p < L - 1`.
    /// Positions with `p < skip_first_n_positions` or `p >= L - 1 - skip_last_n_positions`
    /// are excluded as boundary positions.
    pub fn evaluate(&self, sequences: &[Vec<u32>]) -> Result<MidGenFilterReport, TraceError> {
        let excluded: BTreeSet<u32> = self.excluded_target_tokens.iter().copied().collect();
        let mut kept_positions = Vec::with_capacity(sequences.len());
        let mut total_positions = 0usize;
        let mut kept_count = 0usize;
        let mut skipped_boundary_count = 0usize;
        let mut skipped_excluded_token_count = 0usize;
        let mut target_counts: BTreeMap<u32, usize> = BTreeMap::new();

        for seq in sequences {
            let mut kept = Vec::new();
            let pred_len = seq.len().saturating_sub(1);
            total_positions += pred_len;
            let end_limit = pred_len.saturating_sub(self.skip_last_n_positions);
            for p in 0..pred_len {
                if p < self.skip_first_n_positions || p >= end_limit {
                    skipped_boundary_count += 1;
                    continue;
                }
                let target = seq[p + 1];
                if excluded.contains(&target) {
                    skipped_excluded_token_count += 1;
                    continue;
                }
                kept.push(p);
                *target_counts.entry(target).or_insert(0) += 1;
                kept_count += 1;
            }
            kept_positions.push(kept);
        }

        let unique_targets = target_counts.len();
        let (dominant_target, dominant_count) = target_counts
            .iter()
            .max_by(|(t1, c1), (t2, c2)| c1.cmp(c2).then_with(|| t2.cmp(t1)))
            .map(|(&t, &c)| (Some(t), c))
            .unwrap_or((None, 0));
        let dominant_target_share = if kept_count > 0 { dominant_count as f32 / kept_count as f32 } else { 0.0 };

        let mut warnings = Vec::new();
        if kept_count == 0 {
            warnings.push(format!(
                "MidGenFilter retained 0 training positions (total={total_positions}, skipped_boundary={skipped_boundary_count}, \
                 skipped_excluded={skipped_excluded_token_count}). Provide longer mid-generation sequences."
            ));
        } else {
            if unique_targets < self.min_unique_targets {
                warnings.push(format!(
                    "Turn-boundary / mode collapse guard triggered: only {unique_targets} unique target token(s) \
                     across {kept_count} retained positions (minimum required: {}).",
                    self.min_unique_targets
                ));
            }
            if dominant_target_share > self.max_dominant_target_share {
                warnings.push(format!(
                    "Target token collapse detected: token {:?} accounts for {:.1}% of retained samples \
                     (limit: {:.1}%). Translator would overfit to a single token instead of residual basis alignment.",
                    dominant_target,
                    dominant_target_share * 100.0,
                    self.max_dominant_target_share * 100.0
                ));
            }
        }

        let passed = warnings.is_empty();
        let report = MidGenFilterReport {
            kept_positions,
            total_positions,
            kept_count,
            skipped_boundary_count,
            skipped_excluded_token_count,
            unique_targets,
            dominant_target,
            dominant_target_share,
            passed,
            warnings,
        };

        if !report.passed && self.strict {
            return invalid(format!("tuned_lens mid-gen filter refused training set: {}", report.warnings.join(" ")));
        }
        Ok(report)
    }
}

/// Configuration for [`fit_tuned_lens`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TunedLensFitConfig {
    #[serde(flatten)]
    pub common: Common,
    /// Low-rank bottleneck `r` for the residual affine translator `diag(s) + U V^T`.
    /// Set to `0` for diagonal + bias only, or `>= dim` for full-rank ridge regression.
    /// Default: `32`.
    #[serde(default = "d_rank")]
    pub rank: usize,
    /// L2 ridge regularization strength `lambda` (default: `1e-2`).
    #[serde(default = "d_ridge_lambda")]
    pub ridge_lambda: f32,
    /// Also fit translators for `resid_mid.L` sites (default: `false`).
    #[serde(default)]
    pub include_mid: bool,
    /// Turn-boundary overfit guard applied to the training sequences.
    #[serde(default)]
    pub filter: MidGenFilter,
}

impl Default for TunedLensFitConfig {
    fn default() -> Self {
        Self {
            common: Common::default(),
            rank: d_rank(),
            ridge_lambda: d_ridge_lambda(),
            include_mid: false,
            filter: MidGenFilter::default(),
        }
    }
}

/// Per-layer residual-preserving affine translator:
///
/// `h' = h + diag_scale * h + U (V^T h) + bias`
///
/// where `U` and `V` are stored row-major as `[dim, rank]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TunedLensLayer {
    pub site: String,
    pub layer_index: Option<usize>,
    pub dim: usize,
    pub rank: usize,
    /// Diagonal residual scale (`[dim]`); all zeros yields identity.
    pub diag_scale: Vec<f32>,
    /// Left low-rank factor `U` (`[dim * rank]`, row-major `[i * rank + r]`).
    pub u: Vec<f32>,
    /// Right low-rank factor `V` (`[dim * rank]`, row-major `[i * rank + r]`).
    pub v: Vec<f32>,
    /// Additive residual bias (`[dim]`).
    pub bias: Vec<f32>,
    /// Training MSE before translation (`mean ||y - h||^2 / dim`).
    pub train_mse_raw: f32,
    /// Training MSE after translation (`mean ||y - h'||^2 / dim`).
    pub train_mse_tuned: f32,
    /// Number of mid-generation residual pairs used to fit this layer.
    pub n_samples: usize,
    /// Held-out validation MSE before translation (when a validation split was available).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub val_mse_raw: Option<f32>,
    /// Held-out validation MSE after translation (when a validation split was available).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub val_mse_tuned: Option<f32>,
    /// Held-out validation KL(final || raw) in nats (when holdout logits were available).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub val_kl_raw: Option<f64>,
    /// Held-out validation KL(final || tuned) in nats (when holdout logits were available).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub val_kl_tuned: Option<f64>,
    /// Ridge regularization `lambda` selected on the held-out validation split.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_ridge_lambda: Option<f32>,
    /// `true` if held-out `val_kl_tuned >= val_kl_raw` OR `val_mse_tuned >= val_mse_raw` (translator did not generalize).
    #[serde(default)]
    pub overfit_warning: bool,
    /// Diagnostic warnings emitted during fitting (e.g., rank clamping, Cholesky fallback, overfit).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

impl TunedLensLayer {
    /// Construct an exact identity translator (`h' = h`).
    pub fn identity(site: impl Into<String>, layer_index: Option<usize>, dim: usize, rank: usize) -> Self {
        Self {
            site: site.into(),
            layer_index,
            dim,
            rank,
            diag_scale: vec![0.0; dim],
            u: vec![0.0; dim * rank],
            v: vec![0.0; dim * rank],
            bias: vec![0.0; dim],
            train_mse_raw: 0.0,
            train_mse_tuned: 0.0,
            n_samples: 0,
            val_mse_raw: None,
            val_mse_tuned: None,
            val_kl_raw: None,
            val_kl_tuned: None,
            selected_ridge_lambda: None,
            overfit_warning: false,
            warnings: Vec::new(),
        }
    }

    /// Validate internal buffer shapes and finiteness.
    pub fn validate(&self) -> Result<(), TraceError> {
        if self.dim == 0 {
            return invalid(format!("tuned_lens layer {}: dim must be > 0", self.site));
        }
        if self.diag_scale.len() != self.dim || self.bias.len() != self.dim {
            return invalid(format!("tuned_lens layer {}: diag_scale/bias length mismatch (expected {})", self.site, self.dim));
        }
        let expected_lr = self.dim.saturating_mul(self.rank);
        if self.u.len() != expected_lr || self.v.len() != expected_lr {
            return invalid(format!("tuned_lens layer {}: low-rank factor length mismatch (expected {})", self.site, expected_lr));
        }
        if self.diag_scale.iter().any(|x| !x.is_finite())
            || self.bias.iter().any(|x| !x.is_finite())
            || self.u.iter().any(|x| !x.is_finite())
            || self.v.iter().any(|x| !x.is_finite())
        {
            return invalid(format!("tuned_lens layer {}: parameters contain non-finite values", self.site));
        }
        Ok(())
    }

    /// Apply `h' = h + diag_scale * h + U (V^T h) + bias`.
    pub fn translate(&self, h: &[f32]) -> Result<Vec<f32>, TraceError> {
        if h.len() != self.dim {
            return invalid(format!("tuned_lens layer {}: input len {} != translator dim {}", self.site, h.len(), self.dim));
        }
        let mut z = vec![0.0f64; self.rank];
        if self.rank > 0 {
            for (i, &hi) in h.iter().enumerate() {
                let row = &self.v[i * self.rank..(i + 1) * self.rank];
                let hf = hi as f64;
                for r in 0..self.rank {
                    z[r] += row[r] as f64 * hf;
                }
            }
        }

        let mut out = Vec::with_capacity(self.dim);
        for i in 0..self.dim {
            let mut acc = h[i] as f64 * (1.0 + self.diag_scale[i] as f64) + self.bias[i] as f64;
            if self.rank > 0 {
                let row = &self.u[i * self.rank..(i + 1) * self.rank];
                for r in 0..self.rank {
                    acc += row[r] as f64 * z[r];
                }
            }
            out.push(acc as f32);
        }
        Ok(out)
    }
}

/// Fitted collection of per-depth Tuned Lens affine translators for one model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TunedLensModel {
    pub schema: String,
    pub model_id: String,
    pub dim: usize,
    pub n_layers: usize,
    pub rank: usize,
    pub ridge_lambda: f32,
    pub quant: QuantPlan,
    pub filter_report: MidGenFilterReport,
    pub layers: Vec<TunedLensLayer>,
    /// Mean held-out raw MSE across non-final layers (when validation split was available).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub val_mse_raw: Option<f32>,
    /// Mean held-out tuned MSE across non-final layers (when validation split was available).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub val_mse_tuned: Option<f32>,
    /// `true` if held-out `val_mse_tuned >= val_mse_raw` overall or on any non-final layer.
    #[serde(default)]
    pub overfit_warning: bool,
    /// SHA-256 hex digests of every unique training sequence seen during `fit_tuned_lens` (for overlap detection).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub train_sequence_hashes: Vec<String>,
    /// SHA-256 hex digests of training sequence prefixes (lengths `2..=4`, capped) for shared-prefix overlap detection.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub train_prefix_hashes: Vec<String>,
    /// Model-level scientific honesty warnings emitted during fitting.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

impl TunedLensModel {
    /// Look up the translator for a named probe site (e.g., `"resid_post.2"`).
    pub fn layer_for_site(&self, site: &str) -> Option<&TunedLensLayer> {
        self.layers.iter().find(|l| l.site == site)
    }

    /// Validate schema and every layer's tensor shapes.
    pub fn validate(&self) -> Result<(), TraceError> {
        if self.schema != SCHEMA {
            return invalid(format!("tuned_lens: unsupported schema {:?} (expected {:?})", self.schema, SCHEMA));
        }
        if self.dim == 0 || self.n_layers == 0 {
            return invalid("tuned_lens: dim and n_layers must be > 0");
        }
        for layer in &self.layers {
            layer.validate()?;
            if layer.dim != self.dim {
                return invalid(format!("tuned_lens: layer {} dim {} != model dim {}", layer.site, layer.dim, self.dim));
            }
        }
        Ok(())
    }

    /// Serialize this translator set to canonical JSON.
    pub fn to_json(&self) -> Result<String, TraceError> {
        serde_json::to_string_pretty(self).map_err(|e| TraceError::Invalid(format!("tuned_lens serialize error: {e}")))
    }

    /// Deserialize and validate a translator set from JSON.
    pub fn from_json(json: &str) -> Result<Self, TraceError> {
        let model: Self = serde_json::from_str(json).map_err(|e| TraceError::Invalid(format!("tuned_lens deserialize error: {e}")))?;
        model.validate()?;
        Ok(model)
    }

    /// Persist this translator set to disk as JSON.
    pub fn save(&self, path: &Path) -> Result<(), TraceError> {
        let json = self.to_json()?;
        std::fs::write(path, json).map_err(|e| TraceError::Invalid(format!("tuned_lens write failed: {e}")))
    }

    /// Load and validate a translator set from disk.
    pub fn load(path: &Path) -> Result<Self, TraceError> {
        let raw = std::fs::read_to_string(path).map_err(|e| TraceError::Invalid(format!("tuned_lens read failed: {e}")))?;
        Self::from_json(&raw)
    }
}

/// Maximum number of prefix hashes stored on [`TunedLensModel`] to avoid artifact bloat.
const MAX_TRAIN_PREFIX_HASHES: usize = 4096;
/// Minimum shared prefix length required to flag overlap for sequences of length `>= 4`.
const MIN_PREFIX_OVERLAP_LEN: usize = 4;

/// Deterministic SHA-256 hex digest of a token sequence (used to detect train/eval overlap).
fn hash_token_sequence(tokens: &[u32]) -> String {
    let mut hasher = Sha256::new();
    hasher.update((tokens.len() as u64).to_le_bytes());
    for &t in tokens {
        hasher.update(t.to_le_bytes());
    }
    let digest = hasher.finalize();
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Deduplicates exact token sequences while preserving first-seen order.
/// Returns `(unique_sequences, duplicates_removed)`.
fn deduplicate_sequences(sequences: &[Vec<u32>]) -> (Vec<Vec<u32>>, usize) {
    let mut seen = BTreeSet::new();
    let mut unique = Vec::with_capacity(sequences.len());
    let mut removed = 0usize;
    for seq in sequences {
        let h = hash_token_sequence(seq);
        if seen.insert(h) {
            unique.push(seq.clone());
        } else {
            removed += 1;
        }
    }
    (unique, removed)
}

/// Collects capped rolling prefix hashes (prioritizing length `4`, then lengths `3` and `2`
/// for short-sequence overlap detection) across unique training sequences.
fn collect_train_prefix_hashes(sequences: &[Vec<u32>]) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for prefix_len in [MIN_PREFIX_OVERLAP_LEN, 3, 2] {
        for seq in sequences {
            if out.len() >= MAX_TRAIN_PREFIX_HASHES {
                return out;
            }
            if seq.len() >= prefix_len {
                let h = hash_token_sequence(&seq[..prefix_len]);
                if seen.insert(h.clone()) {
                    out.push(h);
                }
            }
        }
    }
    out
}

/// Checks whether `eval_tokens` overlaps with training sequences by exact sequence hash
/// or by sharing a prefix of length `>= min(4, eval_tokens.len())` (when `eval_tokens.len() >= 2`)
/// or having an entire training sequence of length `>= 2` as a prefix (catching `train = eval[..n-1]`).
fn detect_train_eval_overlap(
    eval_tokens: &[u32],
    train_sequence_hashes: &[String],
    train_prefix_hashes: &[String],
) -> Option<&'static str> {
    let eval_hash = hash_token_sequence(eval_tokens);
    if train_sequence_hashes.iter().any(|h| h == &eval_hash) {
        return Some("exact sequence match");
    }
    if eval_tokens.len() < 2 {
        return None;
    }

    let min_prefix = eval_tokens.len().min(MIN_PREFIX_OVERLAP_LEN);
    let eval_prefix_hash = hash_token_sequence(&eval_tokens[..min_prefix]);
    if train_prefix_hashes.iter().any(|h| h == &eval_prefix_hash) {
        return Some("shared prefix match");
    }

    // Also catch any training sequence that is an exact prefix of `eval_tokens` (e.g., `train = eval[..n-1]`,
    // including short `train.len() < 4` or legacy artifacts without `train_prefix_hashes`).
    let mut candidate_lens = Vec::with_capacity(4);
    if eval_tokens.len() > 2 {
        candidate_lens.push(eval_tokens.len() - 1);
    }
    for k in 2..eval_tokens.len().min(MIN_PREFIX_OVERLAP_LEN) {
        if !candidate_lens.contains(&k) {
            candidate_lens.push(k);
        }
    }
    for k in candidate_lens {
        let h = hash_token_sequence(&eval_tokens[..k]);
        if train_sequence_hashes.iter().any(|th| th == &h) {
            return Some("shared prefix match (training sequence is a prefix of eval)");
        }
    }

    None
}

/// Computes a safe regularized rank given `n_samples` to prevent small-sample memorization.
///
/// Requires `n_samples >= (rank.max(1) * 2).max(16)` for non-zero low-rank bottlenecks;
/// when fewer samples are available, clamps `rank` down (`0` for `n_samples < 16`, or
/// `n_samples / 2` otherwise) and emits an explicit warning.
fn safe_effective_rank(site: &str, requested_rank: usize, n_samples: usize, dim: usize) -> (usize, Option<String>) {
    let capped_req = requested_rank.min(dim);
    if capped_req == 0 {
        return (0, None);
    }
    let min_needed = (capped_req.max(1) * 2).max(16);
    if n_samples >= min_needed {
        return (capped_req, None);
    }
    let safe_rank = if n_samples < 16 { 0 } else { (n_samples / 2).min(capped_req) };
    let warning = format!(
        "tuned_lens fit {site}: clamped rank {requested_rank} -> {safe_rank} because n_samples={n_samples} < {min_needed} \
         (minimum (rank*2).max(16) required to avoid overfitting)."
    );
    (safe_rank, Some(warning))
}

/// Fit one residual-preserving diagonal + low-rank affine translator `h' = h + diag(s) h + U(V^T h) + b`
/// mapping `inputs[i] -> targets[i]` by ridge-regularized subspace least squares.
///
/// Automatically clamps `rank` when `n_samples < (rank.max(1) * 2).max(16)` to prevent
/// small-sample memorization, validates inputs for NaN/Inf, uses a zero-matmul fast path when
/// `target_rank == dim`, and cleanly falls back to `rank = 0` with a warning if Cholesky fails.
pub fn fit_layer_translator(
    site: impl Into<String>,
    layer_index: Option<usize>,
    inputs: &[Vec<f32>],
    targets: &[Vec<f32>],
    rank: usize,
    ridge_lambda: f32,
) -> Result<TunedLensLayer, TraceError> {
    let site = site.into();
    if inputs.is_empty() || inputs.len() != targets.len() {
        return invalid(format!("tuned_lens fit {site}: inputs and targets must be non-empty and equal length"));
    }
    if !ridge_lambda.is_finite() || ridge_lambda < 0.0 {
        return invalid(format!("tuned_lens fit {site}: ridge_lambda must be finite and >= 0"));
    }
    let n = inputs.len();
    let dim = inputs[0].len();
    if dim == 0 {
        return invalid(format!("tuned_lens fit {site}: residual dim must be > 0"));
    }
    for (i, (x, y)) in inputs.iter().zip(targets).enumerate() {
        if x.len() != dim || y.len() != dim {
            return invalid(format!("tuned_lens fit {site}: sample {i} dimension mismatch"));
        }
        if x.iter().any(|v| !v.is_finite()) {
            return invalid(format!("tuned_lens fit {site}: input sample {i} contains non-finite value (NaN/Inf)"));
        }
        if y.iter().any(|v| !v.is_finite()) {
            return invalid(format!("tuned_lens fit {site}: target sample {i} contains non-finite value (NaN/Inf)"));
        }
    }

    let mut warnings = Vec::new();
    let (safe_rank, rank_warn) = safe_effective_rank(&site, rank, n, dim);
    if let Some(w) = rank_warn {
        warnings.push(w);
    }

    let nf = n as f64;
    let lambda = (ridge_lambda as f64).max(1e-9);

    // 1. Compute raw MSE and sample means of inputs H and deltas D = Y - H.
    let mut h_mean = vec![0.0f64; dim];
    let mut d_mean = vec![0.0f64; dim];
    let mut raw_sq_err = 0.0f64;
    for (x, y) in inputs.iter().zip(targets) {
        for j in 0..dim {
            let xj = x[j] as f64;
            let dj = y[j] as f64 - xj;
            h_mean[j] += xj;
            d_mean[j] += dj;
            raw_sq_err += dj * dj;
        }
    }
    for j in 0..dim {
        h_mean[j] /= nf;
        d_mean[j] /= nf;
    }
    let train_mse_raw = (raw_sq_err / (nf * dim as f64)) as f32;

    // Centered inputs Hc [n, dim] and centered deltas Dc [n, dim].
    let mut hc = vec![0.0f64; n * dim];
    let mut dc = vec![0.0f64; n * dim];
    for i in 0..n {
        let base = i * dim;
        for j in 0..dim {
            hc[base + j] = inputs[i][j] as f64 - h_mean[j];
            dc[base + j] = (targets[i][j] as f64 - inputs[i][j] as f64) - d_mean[j];
        }
    }

    // 2. Exact ridge-regularized diagonal term: s_j = sum(hc_ij * dc_ij) / (sum(hc_ij^2) + N * lambda).
    let mut diag_scale = vec![0.0f64; dim];
    for j in 0..dim {
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for i in 0..n {
            let x = hc[i * dim + j];
            num += x * dc[i * dim + j];
            den += x * x;
        }
        diag_scale[j] = num / (den + nf * lambda);
    }

    // Remaining centered residual after diagonal term: R = Dc - Hc * diag(s).
    let mut residual = vec![0.0f64; n * dim];
    for i in 0..n {
        let base = i * dim;
        for j in 0..dim {
            residual[base + j] = dc[base + j] - hc[base + j] * diag_scale[j];
        }
    }

    // 3. Low-rank subspace ridge term: find orthonormal input subspace V [dim, eff_rank]
    //    and solve exact ridge normal equations (Z^T Z + N*lambda*I) U^T = Z^T R where Z = Hc V.
    let target_rank = safe_rank.min(dim).min(n);
    let full_identity_fast_path = target_rank > 0 && target_rank == dim;
    let v_cols: Vec<Vec<f64>> = if target_rank == 0 || full_identity_fast_path {
        Vec::new()
    } else {
        compute_input_subspace(&hc, n, dim, target_rank)
    };
    let mut eff_rank = if full_identity_fast_path { dim } else { v_cols.len() };

    let mut u_flat = Vec::new();
    let mut v_flat = Vec::new();
    let mut u_f64 = Vec::new();

    if eff_rank > 0 {
        // Fast path: when target_rank == dim, V = I_dim so Z = Hc directly (zero O(n * dim^2) matmul).
        let z_owned: Vec<f64>;
        let z_slice: &[f64] = if full_identity_fast_path {
            &hc
        } else {
            let mut z = vec![0.0f64; n * eff_rank];
            for i in 0..n {
                let h_row = &hc[i * dim..(i + 1) * dim];
                for r in 0..eff_rank {
                    let mut acc = 0.0f64;
                    let v_col = &v_cols[r];
                    for j in 0..dim {
                        acc += h_row[j] * v_col[j];
                    }
                    z[i * eff_rank + r] = acc;
                }
            }
            z_owned = z;
            &z_owned
        };

        // G = Z^T Z + N * lambda * I  [eff_rank, eff_rank]
        let mut gram = vec![0.0f64; eff_rank * eff_rank];
        for r1 in 0..eff_rank {
            for r2 in r1..eff_rank {
                let mut acc = 0.0f64;
                for i in 0..n {
                    acc += z_slice[i * eff_rank + r1] * z_slice[i * eff_rank + r2];
                }
                gram[r1 * eff_rank + r2] = acc;
                gram[r2 * eff_rank + r1] = acc;
            }
            gram[r1 * eff_rank + r1] += nf * lambda;
        }

        // Factorize G = L L^T once, then solve for all dim output coordinates.
        if let Some(chol) = cholesky_lower(&gram, eff_rank) {
            u_flat = vec![0.0f32; dim * eff_rank];
            v_flat = vec![0.0f32; dim * eff_rank];
            u_f64 = vec![0.0f64; dim * eff_rank];

            let mut rhs = vec![0.0f64; eff_rank];
            for j in 0..dim {
                for r in 0..eff_rank {
                    let mut acc = 0.0f64;
                    for i in 0..n {
                        acc += z_slice[i * eff_rank + r] * residual[i * dim + j];
                    }
                    rhs[r] = acc;
                }
                let sol = cholesky_solve(&chol, eff_rank, &rhs);
                for r in 0..eff_rank {
                    u_f64[j * eff_rank + r] = sol[r];
                    u_flat[j * eff_rank + r] = sol[r] as f32;
                }
            }
            if full_identity_fast_path {
                for j in 0..dim {
                    v_flat[j * eff_rank + j] = 1.0;
                }
            } else {
                for r in 0..eff_rank {
                    for j in 0..dim {
                        v_flat[j * eff_rank + r] = v_cols[r][j] as f32;
                    }
                }
            }
        } else {
            // Cholesky failed: explicitly clear low-rank factors and set rank = 0 with a warning.
            eff_rank = 0;
            u_flat.clear();
            v_flat.clear();
            u_f64.clear();
            warnings.push(format!(
                "tuned_lens fit {site}: Cholesky factorization of regularized Gram matrix failed; \
                 fell back to diagonal+bias translator (rank = 0)."
            ));
        }
    }

    // 4. Exact bias: b = d_mean - diag(s) * h_mean - U (V^T h_mean).
    let vh_mean: Vec<f64> = if eff_rank == 0 {
        Vec::new()
    } else if full_identity_fast_path {
        h_mean.clone()
    } else {
        (0..eff_rank)
            .map(|r| {
                let mut acc = 0.0f64;
                for j in 0..dim {
                    acc += v_cols[r][j] * h_mean[j];
                }
                acc
            })
            .collect()
    };

    let mut bias = vec![0.0f32; dim];
    for j in 0..dim {
        let mut lr_term = 0.0f64;
        for r in 0..eff_rank {
            lr_term += u_f64[j * eff_rank + r] * vh_mean[r];
        }
        bias[j] = (d_mean[j] - diag_scale[j] * h_mean[j] - lr_term) as f32;
    }

    let mut layer = TunedLensLayer {
        site,
        layer_index,
        dim,
        rank: eff_rank,
        diag_scale: diag_scale.into_iter().map(|x| x as f32).collect(),
        u: u_flat,
        v: v_flat,
        bias,
        train_mse_raw,
        train_mse_tuned: 0.0,
        n_samples: n,
        val_mse_raw: None,
        val_mse_tuned: None,
        val_kl_raw: None,
        val_kl_tuned: None,
        selected_ridge_lambda: Some(ridge_lambda),
        overfit_warning: false,
        warnings,
    };

    // 5. Measure post-translation training MSE in f32 (exact runtime precision).
    layer.train_mse_tuned = eval_translator_mse(&layer, inputs, targets)?;
    Ok(layer)
}

fn eval_raw_mse(inputs: &[Vec<f32>], targets: &[Vec<f32>]) -> f32 {
    if inputs.is_empty() || inputs[0].is_empty() {
        return 0.0;
    }
    let dim = inputs[0].len();
    let mut sq = 0.0f64;
    for (x, y) in inputs.iter().zip(targets) {
        for j in 0..dim {
            let d = y[j] as f64 - x[j] as f64;
            sq += d * d;
        }
    }
    (sq / (inputs.len() as f64 * dim as f64)) as f32
}

fn eval_translator_mse(layer: &TunedLensLayer, inputs: &[Vec<f32>], targets: &[Vec<f32>]) -> Result<f32, TraceError> {
    if inputs.is_empty() || inputs[0].is_empty() {
        return Ok(0.0);
    }
    let dim = inputs[0].len();
    let mut sq = 0.0f64;
    for (x, y) in inputs.iter().zip(targets) {
        let pred = layer.translate(x)?;
        for j in 0..dim {
            let err = pred[j] as f64 - y[j] as f64;
            sq += err * err;
        }
    }
    Ok((sq / (inputs.len() as f64 * dim as f64)) as f32)
}

/// Deterministic subspace power iteration with modified Gram-Schmidt orthonormalization
/// to extract up to `rank` dominant right singular directions of `hc` (`[n, dim]`).
/// Runs up to 16 iterations and stops early once the Grassmannian subspace residual `< 1e-5`.
fn compute_input_subspace(hc: &[f64], n: usize, dim: usize, rank: usize) -> Vec<Vec<f64>> {
    let mut rng_state: u64 = 0x9E37_79B9_7F4A_7C15 ^ ((n as u64) << 32) ^ (dim as u64);
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(rank);
    for _ in 0..rank {
        let mut col = Vec::with_capacity(dim);
        for _ in 0..dim {
            // xorshift64*
            rng_state ^= rng_state >> 12;
            rng_state ^= rng_state << 25;
            rng_state ^= rng_state >> 27;
            let val = (rng_state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / ((1u64 << 53) as f64);
            col.push(val * 2.0 - 1.0);
        }
        basis.push(col);
    }

    orthonormalize_columns(&mut basis);
    const MAX_POWER_ITERS: usize = 16;
    const SUBSPACE_RESIDUAL_TOL: f64 = 1e-5;
    let mut tmp = vec![0.0f64; n];
    for _ in 0..MAX_POWER_ITERS {
        if basis.is_empty() {
            break;
        }
        let prev_basis = basis.clone();
        for col in &mut basis {
            // tmp = Hc * col
            for i in 0..n {
                let row = &hc[i * dim..(i + 1) * dim];
                let mut acc = 0.0f64;
                for j in 0..dim {
                    acc += row[j] * col[j];
                }
                tmp[i] = acc;
            }
            // col = Hc^T * tmp
            col.fill(0.0);
            for i in 0..n {
                let ti = tmp[i];
                if ti != 0.0 {
                    let row = &hc[i * dim..(i + 1) * dim];
                    for j in 0..dim {
                        col[j] += row[j] * ti;
                    }
                }
            }
        }
        orthonormalize_columns(&mut basis);
        if basis.is_empty() {
            break;
        }
        if basis.len() == prev_basis.len() {
            let k = basis.len();
            let mut frob_sq = 0.0f64;
            for p_col in &prev_basis {
                for c_col in &basis {
                    let dot: f64 = p_col.iter().zip(c_col).map(|(a, b)| a * b).sum();
                    frob_sq += dot * dot;
                }
            }
            let residual = ((k as f64) - frob_sq).max(0.0).sqrt();
            if residual < SUBSPACE_RESIDUAL_TOL {
                break;
            }
        }
    }
    basis
}

fn orthonormalize_columns(cols: &mut Vec<Vec<f64>>) {
    let mut kept: Vec<Vec<f64>> = Vec::with_capacity(cols.len());
    for mut v in cols.drain(..) {
        // Two passes of Modified Gram-Schmidt for numerical stability.
        for _ in 0..2 {
            for q in &kept {
                let dot: f64 = v.iter().zip(q).map(|(a, b)| a * b).sum();
                for (vi, &qi) in v.iter_mut().zip(q) {
                    *vi -= dot * qi;
                }
            }
        }
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 1e-10 {
            for vi in &mut v {
                *vi /= norm;
            }
            kept.push(v);
        }
    }
    *cols = kept;
}

/// Lower-triangular Cholesky factorization `A = L L^T` for an SPD `k x k` matrix.
fn cholesky_lower(a: &[f64], k: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0f64; k * k];
    for i in 0..k {
        for j in 0..=i {
            let mut sum = a[i * k + j];
            for p in 0..j {
                sum -= l[i * k + p] * l[j * k + p];
            }
            if i == j {
                if sum <= 0.0 || !sum.is_finite() {
                    return None;
                }
                l[i * k + j] = sum.sqrt();
            } else {
                l[i * k + j] = sum / l[j * k + j];
            }
        }
    }
    Some(l)
}

/// Solve `L L^T x = b` given lower-triangular Cholesky factor `L`.
fn cholesky_solve(l: &[f64], k: usize, b: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0f64; k];
    for i in 0..k {
        let mut sum = b[i];
        for p in 0..i {
            sum -= l[i * k + p] * y[p];
        }
        y[i] = sum / l[i * k + i];
    }
    let mut x = vec![0.0f64; k];
    for i in (0..k).rev() {
        let mut sum = y[i];
        for p in (i + 1)..k {
            sum -= l[p * k + i] * x[p];
        }
        x[i] = sum / l[i * k + i];
    }
    x
}

/// Deterministic SplitMix64 helper for reproducible validation splits and random-direction baselines.
struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_open01(&mut self) -> f64 {
        let bits = (self.next_u64() >> 11) as f64;
        (bits + 0.5) / ((1u64 << 53) as f64)
    }

    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_open01();
        let u2 = self.next_open01();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

/// Build deduplicated ascending ridge grid including `[1e-2, 1e-1, 1.0, 10.0]` and `base_lambda`.
fn ridge_candidate_grid(base_lambda: f32) -> Vec<f32> {
    let mut grid = vec![1e-2f32, 1e-1, 1.0, 10.0];
    if base_lambda.is_finite() && base_lambda >= 0.0 && !grid.iter().any(|&v| (v - base_lambda).abs() <= 1e-9) {
        grid.push(base_lambda);
    }
    grid.sort_by(f32::total_cmp);
    grid
}

/// Evaluates mean `KL(final || layer)` across validation residuals using `unembed`.
fn eval_validation_kl<F>(
    val_x: &[Vec<f32>],
    val_final_lps: &[Vec<f64>],
    unembed: &F,
    layer: Option<&TunedLensLayer>,
) -> Result<f64, TraceError>
where
    F: Fn(&[f32]) -> Vec<f32>,
{
    if val_x.is_empty() || val_final_lps.is_empty() {
        return Ok(0.0);
    }
    let n = val_x.len().min(val_final_lps.len());
    let mut kl_sum = 0.0f64;
    for (x, final_lp) in val_x.iter().zip(val_final_lps.iter()).take(n) {
        let logits = match layer {
            Some(l) => {
                let translated = l.translate(x)?;
                unembed(&translated)
            }
            None => unembed(x),
        };
        let lp = log_softmax(&logits);
        let kl: f64 = final_lp
            .iter()
            .zip(&lp)
            .map(|(&f, &s)| f.exp() * (f - s))
            .sum::<f64>()
            .max(0.0);
        kl_sum += kl;
    }
    Ok(kl_sum / n as f64)
}

/// Fit one layer translator with held-out validation ridge selection (minimizing holdout KL
/// when unembedding logits are available, falling back to MSE otherwise) and overfit detection.
fn fit_layer_with_kl_validation<F>(
    site: String,
    layer_index: Option<usize>,
    train_x: &[Vec<f32>],
    train_y: &[Vec<f32>],
    val_x: &[Vec<f32>],
    val_y: &[Vec<f32>],
    val_kl_ctx: Option<(&[Vec<f64>], &F)>,
    rank: usize,
    base_lambda: f32,
) -> Result<TunedLensLayer, TraceError>
where
    F: Fn(&[f32]) -> Vec<f32>,
{
    let val_mse_raw = eval_raw_mse(val_x, val_y);
    let val_kl_raw = match val_kl_ctx {
        Some((val_final_lps, unembed)) if !val_x.is_empty() && val_final_lps.len() == val_x.len() => {
            Some(eval_validation_kl(val_x, val_final_lps, unembed, None)?)
        }
        _ => None,
    };
    let grid = ridge_candidate_grid(base_lambda);

    let mut best_layer: Option<TunedLensLayer> = None;
    let mut best_val_mse = f32::INFINITY;
    let mut best_val_kl: Option<f64> = None;
    let mut best_lambda = base_lambda;

    for &cand_lambda in &grid {
        let candidate = fit_layer_translator(site.clone(), layer_index, train_x, train_y, rank, cand_lambda)?;
        let val_mse = eval_translator_mse(&candidate, val_x, val_y)?;
        let cand_kl = match (val_kl_raw, val_kl_ctx) {
            (Some(_), Some((val_final_lps, unembed))) => {
                Some(eval_validation_kl(val_x, val_final_lps, unembed, Some(&candidate))?)
            }
            _ => None,
        };

        let better = match (cand_kl, best_val_kl) {
            (Some(ck), Some(bk)) => {
                ck + 1e-7 < bk
                    || ((ck - bk).abs() <= 1e-7
                        && (val_mse + 1e-7 < best_val_mse
                            || ((val_mse - best_val_mse).abs() <= 1e-7 && cand_lambda > best_lambda)))
            }
            (Some(_), None) => true,
            _ => {
                val_mse + 1e-7 < best_val_mse
                    || ((val_mse - best_val_mse).abs() <= 1e-7 && cand_lambda > best_lambda)
            }
        };

        if better || best_layer.is_none() {
            best_val_mse = val_mse;
            best_val_kl = cand_kl;
            best_lambda = cand_lambda;
            best_layer = Some(candidate);
        }
    }

    let mut chosen = best_layer.expect("ridge grid is non-empty");
    chosen.val_mse_raw = Some(val_mse_raw);
    chosen.val_mse_tuned = Some(best_val_mse);
    chosen.val_kl_raw = val_kl_raw;
    chosen.val_kl_tuned = best_val_kl;
    chosen.selected_ridge_lambda = Some(best_lambda);

    let kl_overfit = match (val_kl_raw, best_val_kl) {
        (Some(raw_kl), Some(tuned_kl)) => tuned_kl >= raw_kl,
        _ => false,
    };
    let mse_overfit = best_val_mse >= val_mse_raw;
    chosen.overfit_warning = kl_overfit || mse_overfit;
    if chosen.overfit_warning {
        if let (Some(raw_kl), Some(tuned_kl)) = (val_kl_raw, best_val_kl) {
            chosen.warnings.push(format!(
                "tuned_lens fit {}: overfit warning — held-out val_kl_tuned ({:.5}) vs val_kl_raw ({:.5}), \
                 val_mse_tuned ({:.5}) vs val_mse_raw ({:.5}) at best ridge_lambda={:.3e}.",
                chosen.site, tuned_kl, raw_kl, best_val_mse, val_mse_raw, best_lambda
            ));
        } else {
            chosen.warnings.push(format!(
                "tuned_lens fit {}: overfit warning — held-out val_mse_tuned ({:.5}) >= val_mse_raw ({:.5}) even at best ridge_lambda={:.3e}.",
                chosen.site, best_val_mse, val_mse_raw, best_lambda
            ));
        }
    }
    Ok(chosen)
}

/// Fit one layer translator with held-out MSE validation ridge selection and overfit detection.
#[cfg_attr(not(test), allow(dead_code))]
fn fit_layer_with_validation(
    site: String,
    layer_index: Option<usize>,
    train_x: &[Vec<f32>],
    train_y: &[Vec<f32>],
    val_x: &[Vec<f32>],
    val_y: &[Vec<f32>],
    rank: usize,
    base_lambda: f32,
) -> Result<TunedLensLayer, TraceError> {
    let no_unembed: Option<(&[Vec<f64>], &fn(&[f32]) -> Vec<f32>)> = None;
    fit_layer_with_kl_validation(site, layer_index, train_x, train_y, val_x, val_y, no_unembed, rank, base_lambda)
}

/// Fit per-layer Tuned Lens affine translators across mid-generation tokens from `sequences`.
///
/// Holds out a deterministic 20% sequence validation split (when `>= 2` active sequences exist)
/// to select `ridge_lambda` over `[1e-2, 1e-1, 1.0, 10.0]` and detect overfitting, enforces
/// minimum sample count relative to `rank`, and records training sequence hashes to flag
/// train/eval overlap during [`run_tuned_lens`].
pub fn fit_tuned_lens(
    model: &Arc<Model>,
    sequences: &[Vec<u32>],
    cfg: &TunedLensFitConfig,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(Progress),
) -> Result<TunedLensModel, TraceError> {
    if sequences.is_empty() {
        return invalid("tuned_lens.fit: no training sequences provided");
    }
    if !cfg.ridge_lambda.is_finite() || cfg.ridge_lambda < 0.0 {
        return invalid("tuned_lens.fit: ridge_lambda must be finite and >= 0");
    }
    check_top_k(model, cfg.common.top_k)?;
    for seq in sequences {
        check_tokens(model, seq, "tuned_lens.fit")?;
    }

    let (unique_sequences, duplicates_removed) = deduplicate_sequences(sequences);

    let filter_report = cfg.filter.evaluate(&unique_sequences)?;
    if filter_report.kept_count == 0 {
        return invalid("tuned_lens.fit: no positions remained after MidGenFilter");
    }

    // Record deterministic SHA-256 hashes of every unique sequence and its rolling prefixes.
    let train_sequence_hashes: Vec<String> = unique_sequences.iter().map(|s| hash_token_sequence(s)).collect();
    let train_prefix_hashes = collect_train_prefix_hashes(&unique_sequences);

    // Determine sequence-level deterministic validation split (20% holdout when >= 2 active unique seqs).
    let active_seq_indices: Vec<usize> = filter_report
        .kept_positions
        .iter()
        .enumerate()
        .filter(|(_, kept)| !kept.is_empty())
        .map(|(idx, _)| idx)
        .collect();
    let mut val_seq_set = BTreeSet::new();
    if active_seq_indices.len() >= 2 {
        let mut perm = active_seq_indices.clone();
        let mut split_rng = DeterministicRng::new(0x7AC4_1B4A_704E_0001 ^ (active_seq_indices.len() as u64));
        split_rng.shuffle(&mut perm);
        let n_val = ((active_seq_indices.len() as f64) * 0.20)
            .round()
            .clamp(1.0, (active_seq_indices.len() - 1) as f64) as usize;
        for &idx in perm.iter().take(n_val) {
            val_seq_set.insert(idx);
        }
    }

    let sites = lens_sites(model, cfg.include_mid);
    let mut val_capture_sites = sites.clone();
    val_capture_sites.push(Site::Logits);
    let last_site = Site::ResidPost(model.cfg.n_layers - 1);
    let plan = cfg.common.quant;

    let total_tokens: usize = unique_sequences
        .iter()
        .zip(&filter_report.kept_positions)
        .filter(|(_, kept)| !kept.is_empty())
        .map(|(s, _)| s.len())
        .sum();
    let total = total_tokens + sites.len();
    let mut done = 0usize;

    let mut train_inputs_by_site: Vec<Vec<Vec<f32>>> = vec![Vec::new(); sites.len()];
    let mut train_targets_final: Vec<Vec<f32>> = Vec::new();
    let mut val_inputs_by_site: Vec<Vec<Vec<f32>>> = vec![Vec::new(); sites.len()];
    let mut val_targets_final: Vec<Vec<f32>> = Vec::new();
    let mut val_final_lps: Vec<Vec<f64>> = Vec::new();

    for (seq_idx, (seq, kept)) in unique_sequences.iter().zip(&filter_report.kept_positions).enumerate() {
        if kept.is_empty() {
            continue;
        }
        let is_val = val_seq_set.contains(&seq_idx);
        let capture_sites = if is_val { val_capture_sites.clone() } else { sites.clone() };
        let base_done = done;
        let traces = capture_run(model, plan, cfg.common.top_k, seq, capture_sites, cancel, |step| {
            progress(Progress { done: base_done + step, total, label: "capture".into() });
        })?;
        done += seq.len();

        for &p in kept {
            let trace = &traces[p];
            let y = need(trace, last_site)?.to_vec();
            if is_val {
                val_targets_final.push(y);
                val_final_lps.push(log_softmax(need(trace, Site::Logits)?));
                for (si, &site) in sites.iter().enumerate() {
                    val_inputs_by_site[si].push(need(trace, site)?.to_vec());
                }
            } else {
                train_targets_final.push(y);
                for (si, &site) in sites.iter().enumerate() {
                    train_inputs_by_site[si].push(need(trace, site)?.to_vec());
                }
            }
        }
    }

    let has_val = !val_targets_final.is_empty();
    let mut model_warnings = Vec::new();
    if duplicates_removed > 0 {
        model_warnings.push(format!(
            "Removed {duplicates_removed} duplicate training sequence(s) before train/validation split \
             ({} unique sequence(s) retained) to prevent holdout leakage.",
            unique_sequences.len()
        ));
    }
    if !has_val {
        model_warnings.push(
            "Only 1 active unique training sequence provided: cannot hold out a sequence-level validation split to check generalization."
                .to_string(),
        );
    }

    let mut layers = Vec::with_capacity(sites.len());
    let mut val_raw_sum = 0.0f64;
    let mut val_tuned_sum = 0.0f64;
    let mut val_layer_count = 0usize;
    let mut any_layer_overfit = false;
    let mut effective_max_rank = 0usize;
    let unembed_fn = |vec: &[f32]| model.unembed(plan, vec);

    for (si, &site) in sites.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err(TraceError::Cancelled);
        }
        let sname = site_name(site);
        let lidx = parse_layer_index(&sname);
        let layer = if site == last_site {
            let mut id = TunedLensLayer::identity(sname.clone(), lidx, model.cfg.dim, 0);
            id.n_samples = train_targets_final.len();
            if has_val {
                id.val_mse_raw = Some(0.0);
                id.val_mse_tuned = Some(0.0);
                id.val_kl_raw = Some(0.0);
                id.val_kl_tuned = Some(0.0);
            }
            id
        } else if has_val {
            let l = fit_layer_with_kl_validation(
                sname.clone(),
                lidx,
                &train_inputs_by_site[si],
                &train_targets_final,
                &val_inputs_by_site[si],
                &val_targets_final,
                Some((&val_final_lps, &unembed_fn)),
                cfg.rank,
                cfg.ridge_lambda,
            )?;
            if let (Some(vr), Some(vt)) = (l.val_mse_raw, l.val_mse_tuned) {
                val_raw_sum += vr as f64;
                val_tuned_sum += vt as f64;
                val_layer_count += 1;
            }
            if l.overfit_warning {
                any_layer_overfit = true;
            }
            effective_max_rank = effective_max_rank.max(l.rank);
            l
        } else {
            let l = fit_layer_translator(
                sname.clone(),
                lidx,
                &train_inputs_by_site[si],
                &train_targets_final,
                cfg.rank,
                cfg.ridge_lambda,
            )?;
            effective_max_rank = effective_max_rank.max(l.rank);
            l
        };
        for w in &layer.warnings {
            if !model_warnings.contains(w) {
                model_warnings.push(w.clone());
            }
        }
        layers.push(layer);
        done += 1;
        progress(Progress { done, total, label: format!("fit:{sname}") });
    }

    let (val_mse_raw, val_mse_tuned) = if val_layer_count > 0 {
        (
            Some((val_raw_sum / val_layer_count as f64) as f32),
            Some((val_tuned_sum / val_layer_count as f64) as f32),
        )
    } else {
        (None, None)
    };
    let overfit_warning = match (val_mse_raw, val_mse_tuned) {
        (Some(vr), Some(vt)) => vt >= vr || any_layer_overfit,
        _ => any_layer_overfit,
    };
    if overfit_warning {
        let summary_warn = format!(
            "TunedLensModel overfit warning: held-out validation KL or MSE did not improve over raw residuals \
             (val_mse_raw={:?}, val_mse_tuned={:?}). Gather more diverse training sequences or lower rank.",
            val_mse_raw, val_mse_tuned
        );
        if !model_warnings.contains(&summary_warn) {
            model_warnings.push(summary_warn);
        }
    }

    Ok(TunedLensModel {
        schema: SCHEMA.to_string(),
        model_id: model.id.clone(),
        dim: model.cfg.dim,
        n_layers: model.cfg.n_layers,
        rank: effective_max_rank.min(cfg.rank.min(model.cfg.dim)),
        ridge_lambda: cfg.ridge_lambda,
        quant: plan,
        filter_report,
        layers,
        val_mse_raw,
        val_mse_tuned,
        overfit_warning,
        train_sequence_hashes,
        train_prefix_hashes,
        warnings: model_warnings,
    })
}

/// Side-by-side raw vs. tuned logit-lens readout at one `(depth, position)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TunedLensCell {
    pub raw_top: Vec<TopToken>,
    pub tuned_top: Vec<TopToken>,
    /// KL(final || raw_layer), nats.
    pub kl_raw: f32,
    /// KL(final || tuned_layer), nats.
    pub kl_tuned: f32,
    /// `kl_raw - kl_tuned` (positive means the translator reduced KL divergence).
    pub kl_improvement: f32,
    pub raw_target_logprob: f32,
    pub tuned_target_logprob: f32,
    pub raw_target_rank: u32,
    pub tuned_target_rank: u32,
    pub raw_entropy: f32,
    pub tuned_entropy: f32,
}

/// Aggregate raw vs. tuned alignment metrics at one probed depth.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TunedLensLayerSummary {
    pub site: String,
    pub layer: Option<usize>,
    pub mean_kl_raw: f32,
    pub mean_kl_tuned: f32,
    pub mean_kl_improvement: f32,
    pub raw_top1_match_rate: f32,
    pub tuned_top1_match_rate: f32,
    pub raw_top5_match_rate: f32,
    pub tuned_top5_match_rate: f32,
}

/// Full side-by-side Raw vs. Tuned Lens evaluation report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TunedLensReport {
    #[serde(flatten)]
    pub header: Header,
    pub tokens: Vec<TokenId>,
    pub positions: Vec<usize>,
    pub targets: Vec<u32>,
    pub depth: Vec<String>,
    /// `[depth][position]`.
    pub cells: Vec<Vec<TunedLensCell>>,
    pub layer_summary: Vec<TunedLensLayerSummary>,
    pub raw_diagnostic: BasisRotationDiagnostic,
    pub tuned_diagnostic: BasisRotationDiagnostic,
    /// `true` iff `spec.tokens` matched a sequence hash stored in `tuned_lens.train_sequence_hashes`.
    #[serde(default)]
    pub train_eval_overlap: bool,
    /// Explicit evaluation warnings (e.g., train/eval overlap or translator overfit warning).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

fn top_k_tokens(lp: &[f64], k: usize) -> Vec<TopToken> {
    let mut order: Vec<u32> = (0..lp.len() as u32).collect();
    let k = k.min(order.len());
    if k > 0 && k < order.len() {
        order.select_nth_unstable_by(k - 1, |&a, &b| lp[b as usize].total_cmp(&lp[a as usize]).then(a.cmp(&b)));
    }
    order.truncate(k);
    order.sort_by(|&a, &b| lp[b as usize].total_cmp(&lp[a as usize]).then(a.cmp(&b)));
    order.into_iter().map(|id| TopToken { id, logprob: lp[id as usize] as f32 }).collect()
}

fn kl_and_entropy(final_lp: &[f64], lp: &[f64]) -> (f32, f32) {
    let entropy: f64 = -lp.iter().map(|&x| x.exp() * x).sum::<f64>();
    let kl: f64 = final_lp.iter().zip(lp).map(|(&f, &s)| f.exp() * (f - s)).sum::<f64>().max(0.0);
    (kl as f32, entropy as f32)
}

/// Evaluate Raw Logit Lens vs. Tuned Lens side-by-side on `spec.tokens`.
pub fn run_tuned_lens(
    model: &Arc<Model>,
    tuned_lens: &TunedLensModel,
    spec: &LensSpec,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(Progress),
) -> Result<TunedLensReport, TraceError> {
    tuned_lens.validate()?;
    if tuned_lens.dim != model.cfg.dim {
        return invalid(format!("tuned_lens: translator dim {} != model dim {}", tuned_lens.dim, model.cfg.dim));
    }
    if tuned_lens.n_layers != model.cfg.n_layers {
        return invalid(format!("tuned_lens: translator n_layers {} != model n_layers {}", tuned_lens.n_layers, model.cfg.n_layers));
    }
    check_tokens(model, &spec.tokens, "tuned_lens")?;
    check_top_k(model, spec.common.top_k)?;

    let t = spec.tokens.len();
    let positions: Vec<usize> = match &spec.positions {
        Some(p) => p.clone(),
        None => (0..t).collect(),
    };
    if positions.is_empty() {
        return invalid("tuned_lens: no positions selected");
    }
    if let Some(&p) = positions.iter().find(|&&p| p >= t) {
        return invalid(format!("tuned_lens: position {p} is past the last token ({})", t - 1));
    }

    let sites = lens_sites(model, spec.include_mid);
    let plan = spec.common.quant;
    let total = t + positions.len() * sites.len();
    let mut capture = sites.clone();
    capture.push(Site::Logits);

    let traces = capture_run(model, plan, spec.common.top_k, &spec.tokens, capture, cancel, |done| {
        progress(Progress { done, total, label: "forward".into() });
    })?;

    let last = Site::ResidPost(model.cfg.n_layers - 1);
    let depth_names: Vec<String> = sites.iter().map(|s| site_name(*s)).collect();
    let mut cells: Vec<Vec<TunedLensCell>> = sites.iter().map(|_| Vec::with_capacity(positions.len())).collect();
    let mut targets = Vec::with_capacity(positions.len());
    let mut final_tops = Vec::with_capacity(positions.len());
    let mut done = t;

    for &p in &positions {
        let trace = &traces[p];
        let final_logits = need(trace, Site::Logits)?;
        let final_lp = log_softmax(final_logits);
        let final_top = argmax(final_logits);
        let target = if p + 1 < t { spec.tokens[p + 1] } else { final_top };
        targets.push(target);
        final_tops.push(final_top);

        for (si, &site) in sites.iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                return Err(TraceError::Cancelled);
            }
            let raw_logits = if site == last { final_logits.to_vec() } else { model.unembed(plan, need(trace, site)?) };
            let raw_lp = log_softmax(&raw_logits);
            let (kl_raw, raw_entropy) = kl_and_entropy(&final_lp, &raw_lp);
            let raw_tl = raw_lp[target as usize];
            let raw_rank = raw_lp.iter().filter(|&&x| x > raw_tl).count() as u32;
            let raw_top = top_k_tokens(&raw_lp, spec.k);

            let tuned_logits = if site == last {
                final_logits.to_vec()
            } else if let Some(layer) = tuned_lens.layer_for_site(&depth_names[si]) {
                let translated = layer.translate(need(trace, site)?)?;
                model.unembed(plan, &translated)
            } else {
                raw_logits
            };
            let tuned_lp = log_softmax(&tuned_logits);
            let (kl_tuned, tuned_entropy) = kl_and_entropy(&final_lp, &tuned_lp);
            let tuned_tl = tuned_lp[target as usize];
            let tuned_rank = tuned_lp.iter().filter(|&&x| x > tuned_tl).count() as u32;
            let tuned_top = top_k_tokens(&tuned_lp, spec.k);

            cells[si].push(TunedLensCell {
                raw_top,
                tuned_top,
                kl_raw,
                kl_tuned,
                kl_improvement: kl_raw - kl_tuned,
                raw_target_logprob: raw_tl as f32,
                tuned_target_logprob: tuned_tl as f32,
                raw_target_rank: raw_rank,
                tuned_target_rank: tuned_rank,
                raw_entropy,
                tuned_entropy,
            });
            done += 1;
            progress(Progress { done, total, label: depth_names[si].clone() });
        }
    }

    let thresholds = BasisGuardThresholds::default();
    let mut layer_summary = Vec::with_capacity(sites.len());
    let mut raw_metrics = Vec::with_capacity(sites.len());
    let mut tuned_metrics = Vec::with_capacity(sites.len());

    let n_pos = positions.len().max(1) as f64;
    for (si, row) in cells.iter().enumerate() {
        let sname = depth_names[si].clone();
        let lidx = parse_layer_index(&sname);
        let mut raw_kl_sum = 0.0f64;
        let mut tuned_kl_sum = 0.0f64;
        let mut raw_kl_max = 0.0f32;
        let mut tuned_kl_max = 0.0f32;
        let mut raw_t1 = 0usize;
        let mut raw_t5 = 0usize;
        let mut tuned_t1 = 0usize;
        let mut tuned_t5 = 0usize;

        for (pi, cell) in row.iter().enumerate() {
            let ft = final_tops[pi];
            raw_kl_sum += cell.kl_raw as f64;
            tuned_kl_sum += cell.kl_tuned as f64;
            raw_kl_max = raw_kl_max.max(cell.kl_raw);
            tuned_kl_max = tuned_kl_max.max(cell.kl_tuned);
            if cell.raw_top.first().map(|x| x.id) == Some(ft) {
                raw_t1 += 1;
            }
            if cell.raw_top.iter().take(5).any(|x| x.id == ft) {
                raw_t5 += 1;
            }
            if cell.tuned_top.first().map(|x| x.id) == Some(ft) {
                tuned_t1 += 1;
            }
            if cell.tuned_top.iter().take(5).any(|x| x.id == ft) {
                tuned_t5 += 1;
            }
        }

        let mean_kl_raw = (raw_kl_sum / n_pos) as f32;
        let mean_kl_tuned = (tuned_kl_sum / n_pos) as f32;
        let raw_top1_rate = (raw_t1 as f64 / n_pos) as f32;
        let raw_top5_rate = (raw_t5 as f64 / n_pos) as f32;
        let tuned_top1_rate = (tuned_t1 as f64 / n_pos) as f32;
        let tuned_top5_rate = (tuned_t5 as f64 / n_pos) as f32;

        layer_summary.push(TunedLensLayerSummary {
            site: sname.clone(),
            layer: lidx,
            mean_kl_raw,
            mean_kl_tuned,
            mean_kl_improvement: mean_kl_raw - mean_kl_tuned,
            raw_top1_match_rate: raw_top1_rate,
            tuned_top1_match_rate: tuned_top1_rate,
            raw_top5_match_rate: raw_top5_rate,
            tuned_top5_match_rate: tuned_top5_rate,
        });

        raw_metrics.push(LayerBasisMetric {
            depth_index: si,
            layer: lidx,
            site: sname.clone(),
            mean_kl_to_final: mean_kl_raw,
            max_kl_to_final: raw_kl_max,
            top1_match_rate: raw_top1_rate,
            top5_match_rate: raw_top5_rate,
            state: classify_layer_basis(mean_kl_raw, raw_top1_rate, raw_top5_rate, &thresholds),
        });
        tuned_metrics.push(LayerBasisMetric {
            depth_index: si,
            layer: lidx,
            site: sname,
            mean_kl_to_final: mean_kl_tuned,
            max_kl_to_final: tuned_kl_max,
            top1_match_rate: tuned_top1_rate,
            top5_match_rate: tuned_top5_rate,
            state: classify_layer_basis(mean_kl_tuned, tuned_top1_rate, tuned_top5_rate, &thresholds),
        });
    }

    let overlap_reason = detect_train_eval_overlap(
        &spec.tokens,
        &tuned_lens.train_sequence_hashes,
        &tuned_lens.train_prefix_hashes,
    );
    let train_eval_overlap = overlap_reason.is_some();
    let mut warnings = Vec::new();
    if let Some(reason) = overlap_reason {
        warnings.push(format!(
            "Train/eval overlap detected ({reason}): evaluation token sequence overlaps a training sequence \
             in tuned_lens; tuned-lens KL gains may reflect memorization rather than generalization."
        ));
    }
    if tuned_lens.overfit_warning {
        warnings.push(
            "Translator was flagged with overfit_warning during validation (val_kl_tuned >= val_kl_raw or val_mse_tuned >= val_mse_raw); \
             treat tuned-lens outputs with caution."
                .to_string(),
        );
    }

    Ok(TunedLensReport {
        header: Header::new(REPORT_SCHEMA, model, plan, spec.common.top_k, &sites),
        tokens: spec.tokens.iter().map(|&id| TokenId { id }).collect(),
        positions,
        targets,
        depth: depth_names,
        cells,
        layer_summary,
        raw_diagnostic: finalize_basis_diagnostic(raw_metrics, &thresholds),
        tuned_diagnostic: finalize_basis_diagnostic(tuned_metrics, &thresholds),
        train_eval_overlap,
        warnings,
    })
}

// =========================================================================
// 3. Multi-Depth Concept-Basis Projection (LM-Head-Free)
// =========================================================================

/// One named unit concept direction in residual-stream space (`[dim]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConceptDirection {
    pub name: String,
    pub vector: Vec<f32>,
}

/// Collection of named concept unit directions in residual-stream space.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConceptBasis {
    pub dim: usize,
    pub concepts: Vec<ConceptDirection>,
    pub orthogonalized: bool,
}

impl ConceptBasis {
    /// Build a concept basis by unit-normalizing each supplied `(name, direction)` vector.
    pub fn new(dim: usize, raw_concepts: Vec<(String, Vec<f32>)>) -> Result<Self, TraceError> {
        if dim == 0 {
            return invalid("concept_basis: dim must be > 0");
        }
        if raw_concepts.is_empty() {
            return invalid("concept_basis: at least one concept direction is required");
        }
        let mut concepts = Vec::with_capacity(raw_concepts.len());
        for (name, v) in raw_concepts {
            if v.len() != dim {
                return invalid(format!("concept_basis: concept {name:?} has len {} (expected {dim})", v.len()));
            }
            let norm = l2_norm_f64(&v);
            if !norm.is_finite() || norm < 1e-12 {
                return invalid(format!("concept_basis: concept {name:?} has near-zero or non-finite norm"));
            }
            let unit: Vec<f32> = v.iter().map(|&x| (x as f64 / norm) as f32).collect();
            concepts.push(ConceptDirection { name, vector: unit });
        }
        Ok(Self { dim, concepts, orthogonalized: false })
    }

    /// Build an orthonormal concept basis via two-pass Modified Gram-Schmidt.
    /// Returns `Err` if any direction is linearly dependent on earlier directions.
    pub fn orthonormal(dim: usize, raw_concepts: Vec<(String, Vec<f32>)>) -> Result<Self, TraceError> {
        if dim == 0 {
            return invalid("concept_basis: dim must be > 0");
        }
        if raw_concepts.is_empty() {
            return invalid("concept_basis: at least one concept direction is required");
        }
        let mut ortho_vecs: Vec<Vec<f64>> = Vec::with_capacity(raw_concepts.len());
        let mut concepts = Vec::with_capacity(raw_concepts.len());

        for (name, v) in raw_concepts {
            if v.len() != dim {
                return invalid(format!("concept_basis: concept {name:?} has len {} (expected {dim})", v.len()));
            }
            let mut w: Vec<f64> = v.iter().map(|&x| x as f64).collect();
            for _ in 0..2 {
                for q in &ortho_vecs {
                    let dot: f64 = w.iter().zip(q).map(|(a, b)| a * b).sum();
                    for (wi, &qi) in w.iter_mut().zip(q) {
                        *wi -= dot * qi;
                    }
                }
            }
            let norm = w.iter().map(|x| x * x).sum::<f64>().sqrt();
            if !norm.is_finite() || norm < 1e-6 {
                return invalid(format!("concept_basis: concept {name:?} is linearly dependent or zero after orthogonalization"));
            }
            for wi in &mut w {
                *wi /= norm;
            }
            let unit: Vec<f32> = w.iter().map(|&x| x as f32).collect();
            ortho_vecs.push(w);
            concepts.push(ConceptDirection { name, vector: unit });
        }
        Ok(Self { dim, concepts, orthogonalized: true })
    }

    /// Validate that all concept directions match `self.dim` and have finite unit norm.
    pub fn validate(&self) -> Result<(), TraceError> {
        if self.dim == 0 || self.concepts.is_empty() {
            return invalid("concept_basis: dim and concepts must be non-empty");
        }
        for c in &self.concepts {
            if c.vector.len() != self.dim {
                return invalid(format!("concept_basis: concept {:?} len {} != dim {}", c.name, c.vector.len(), self.dim));
            }
            let norm = l2_norm_f64(&c.vector);
            if !norm.is_finite() || norm < 1e-12 {
                return invalid(format!("concept_basis: concept {:?} has zero or non-finite vector", c.name));
            }
        }
        Ok(())
    }

    /// Maximum absolute off-diagonal cosine similarity between distinct concept directions.
    pub fn max_abs_off_diagonal_cosine(&self) -> f32 {
        let mut worst = 0.0f32;
        for i in 0..self.concepts.len() {
            for j in (i + 1)..self.concepts.len() {
                let c = cosine_similarity(&self.concepts[i].vector, &self.concepts[j].vector).abs();
                if c > worst {
                    worst = c;
                }
            }
        }
        worst
    }
}

/// Specification for [`run_depth_projection`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DepthProjectionSpec {
    pub tokens: Vec<u32>,
    #[serde(flatten)]
    pub common: Common,
    /// Positions to project (all when omitted).
    #[serde(default)]
    pub positions: Option<Vec<usize>>,
    /// Specific layer indices to inspect (e.g., `[early, mid, surface]`).
    /// When omitted, inspects every layer `0..n_layers` (`resid_post.L`).
    #[serde(default)]
    pub layers: Option<Vec<usize>>,
    /// Also include `embed` prior to the first layer (default: `false`).
    #[serde(default)]
    pub include_embed: bool,
    /// Number of top concepts to keep per depth (default: `5`).
    #[serde(default = "d_k")]
    pub top_k_concepts: usize,
    /// Normalize residual vectors to unit norm before projection (cosine similarity).
    /// Default: `true`, making scores comparable across depth regardless of residual norm growth.
    #[serde(default = "d_true")]
    pub cosine_normalize: bool,
}

impl DepthProjectionSpec {
    pub fn new(tokens: Vec<u32>) -> Self {
        Self {
            tokens,
            common: Common::default(),
            positions: None,
            layers: None,
            include_embed: false,
            top_k_concepts: d_k(),
            cosine_normalize: true,
        }
    }
}

/// One concept's projection score at a given depth.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConceptScore {
    pub concept_index: usize,
    pub name: String,
    pub score: f32,
}

/// Concept-basis projection summary at one depth slice.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DepthSliceProjection {
    pub site: String,
    pub layer: Option<usize>,
    pub mean_residual_norm: f32,
    /// Mean projection score across selected positions, in `basis.concepts` order.
    pub scores: Vec<f32>,
    /// Per-position scores: `[position][concept]`.
    pub position_scores: Vec<Vec<f32>>,
    /// Top-k concepts at this depth ordered by descending mean score.
    pub top_concepts: Vec<ConceptScore>,
    /// Mean cosine drift `1 - cos(h_prev, h_curr)` from the previous evaluated depth.
    pub adjacent_cosine_drift: Option<f32>,
    /// Mean cosine similarity `cos(h_prev, h_curr)` from the previous evaluated depth.
    pub adjacent_cosine_similarity: Option<f32>,
}

/// Depth trajectory and suppression gap for one concept direction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConceptTrajectory {
    pub concept_index: usize,
    pub name: String,
    /// Mean projection score at each evaluated depth.
    pub depth_scores: Vec<f32>,
    /// Highest score achieved at early/mid depths (prior to the final surface depth).
    pub early_or_mid_peak: f32,
    /// Index into `depths` where `early_or_mid_peak` occurred.
    pub peak_depth_index: usize,
    /// Site name where `early_or_mid_peak` occurred.
    pub peak_site: String,
    /// Score at the final (surface) evaluated depth.
    pub surface_score: f32,
    /// `early_or_mid_peak - surface_score`: positive values reveal internally active
    /// concepts that are attenuated or suppressed before output.
    pub suppression_gap: f32,
}

/// Full LM-head-free multi-depth concept-basis projection report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DepthProjectionReport {
    #[serde(flatten)]
    pub header: Header,
    pub tokens: Vec<TokenId>,
    pub positions: Vec<usize>,
    pub concept_names: Vec<String>,
    pub cosine_normalized: bool,
    pub depths: Vec<DepthSliceProjection>,
    /// One trajectory per concept in `basis.concepts` order.
    pub trajectories: Vec<ConceptTrajectory>,
    /// Concepts sorted by descending `suppression_gap`.
    pub top_suppressed: Vec<ConceptTrajectory>,
    /// Mean adjacent-depth cosine drift across all consecutive depth pairs.
    pub mean_adjacent_cosine_drift: f32,
    /// Mean `suppression_gap` of deterministic random unit directions on the same residual trajectory.
    #[serde(default)]
    pub null_mean_gap: f32,
    /// 95th percentile `suppression_gap` of deterministic random unit directions on the same trajectory.
    #[serde(default)]
    pub null_suppression_gap_p95: f32,
}

/// Intermediate pure-math result of projecting pre-captured residual trajectories.
#[derive(Debug, Clone, PartialEq)]
pub struct TrajectoryProjection {
    pub depths: Vec<DepthSliceProjection>,
    pub trajectories: Vec<ConceptTrajectory>,
    pub top_suppressed: Vec<ConceptTrajectory>,
    pub mean_adjacent_cosine_drift: f32,
    pub null_mean_gap: f32,
    pub null_suppression_gap_p95: f32,
}

fn compute_null_suppression_gap_baseline(
    residuals: &[Vec<Vec<f32>>],
    dim: usize,
    cosine_normalize: bool,
) -> (f32, f32) {
    let n_depths = residuals.len();
    if n_depths == 0 || dim == 0 {
        return (0.0, 0.0);
    }
    let n_pos = residuals[0].len();
    if n_pos == 0 {
        return (0.0, 0.0);
    }

    // By linearity of inner products, projecting each random unit vector `u` onto the
    // position-mean (normalized or raw) residual vector per depth is exact and O(n_depths * dim).
    let mut mean_vecs: Vec<Vec<f64>> = Vec::with_capacity(n_depths);
    for pos_vecs in residuals {
        let mut acc = vec![0.0f64; dim];
        for vec in pos_vecs {
            let scale = if cosine_normalize {
                let norm = l2_norm_f64(vec);
                if norm > 1e-12 { 1.0 / norm } else { 0.0 }
            } else {
                1.0
            };
            for (dst, &x) in acc.iter_mut().zip(vec.iter()) {
                *dst += (x as f64) * scale;
            }
        }
        let inv_pos = 1.0 / (n_pos as f64);
        for v in &mut acc {
            *v *= inv_pos;
        }
        mean_vecs.push(acc);
    }

    const N_NULL_DIRS: usize = 128;
    let mut rng = DeterministicRng::new(0x7AC4_1B4A_D397_0001 ^ ((dim as u64) << 16) ^ (n_depths as u64));
    let surface_idx = n_depths - 1;
    let search_end = if n_depths > 1 { surface_idx } else { 1 };
    let mut null_gaps = Vec::with_capacity(N_NULL_DIRS);
    let mut dir = vec![0.0f64; dim];

    for _ in 0..N_NULL_DIRS {
        let mut sq = 0.0f64;
        for v in &mut dir {
            let g = rng.next_normal();
            *v = g;
            sq += g * g;
        }
        let norm = sq.sqrt();
        if norm <= 1e-12 {
            null_gaps.push(0.0);
            continue;
        }
        let inv_n = 1.0 / norm;
        for v in &mut dir {
            *v *= inv_n;
        }

        let surface_score: f64 = mean_vecs[surface_idx].iter().zip(&dir).map(|(a, b)| a * b).sum();
        let mut peak = mean_vecs[0].iter().zip(&dir).map(|(a, b)| a * b).sum::<f64>();
        for di in 1..search_end {
            let s: f64 = mean_vecs[di].iter().zip(&dir).map(|(a, b)| a * b).sum();
            if s > peak {
                peak = s;
            }
        }
        null_gaps.push(peak - surface_score);
    }

    let mean_gap = (null_gaps.iter().sum::<f64>() / (null_gaps.len() as f64)) as f32;
    null_gaps.sort_by(f64::total_cmp);
    let pos = 0.95 * ((null_gaps.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    let p95 = (null_gaps[lo] * (1.0 - frac) + null_gaps[hi] * frac) as f32;
    (mean_gap, p95)
}

/// Project pre-captured residual vectors (`residuals[depth][position][dim]`) onto `basis`
/// without invoking any LM head.
pub fn project_residual_trajectory(
    basis: &ConceptBasis,
    depth_labels: &[(String, Option<usize>)],
    residuals: &[Vec<Vec<f32>>],
    top_k_concepts: usize,
    cosine_normalize: bool,
) -> Result<TrajectoryProjection, TraceError> {
    basis.validate()?;
    if depth_labels.is_empty() || depth_labels.len() != residuals.len() {
        return invalid("depth_projection: depth_labels and residuals must be non-empty and equal length");
    }
    let n_pos = residuals[0].len();
    if n_pos == 0 {
        return invalid("depth_projection: at least one position residual is required");
    }
    for (di, pos_vecs) in residuals.iter().enumerate() {
        if pos_vecs.len() != n_pos {
            return invalid(format!("depth_projection: depth {di} position count {} != {n_pos}", pos_vecs.len()));
        }
        for (pi, vec) in pos_vecs.iter().enumerate() {
            if vec.len() != basis.dim {
                return invalid(format!("depth_projection: depth {di} pos {pi} len {} != basis dim {}", vec.len(), basis.dim));
            }
            if vec.iter().any(|x| !x.is_finite()) {
                return invalid(format!("depth_projection: depth {di} pos {pi} contains non-finite values"));
            }
        }
    }

    let n_concepts = basis.concepts.len();
    let k = top_k_concepts.min(n_concepts);
    let mut depths = Vec::with_capacity(residuals.len());
    let mut drift_sum = 0.0f64;
    let mut drift_count = 0usize;

    for (di, pos_vecs) in residuals.iter().enumerate() {
        let (site, layer) = &depth_labels[di];
        let mut norm_sum = 0.0f64;
        let mut mean_scores = vec![0.0f64; n_concepts];
        let mut position_scores = Vec::with_capacity(n_pos);

        for vec in pos_vecs {
            let norm = l2_norm_f64(vec);
            norm_sum += norm;
            let mut p_scores = Vec::with_capacity(n_concepts);
            for (ci, concept) in basis.concepts.iter().enumerate() {
                let dot = dot_f64(vec, &concept.vector);
                let score = if cosine_normalize {
                    if norm > 1e-12 { (dot / norm) as f32 } else { 0.0 }
                } else {
                    dot as f32
                };
                mean_scores[ci] += score as f64;
                p_scores.push(score);
            }
            position_scores.push(p_scores);
        }

        let scores: Vec<f32> = mean_scores.iter().map(|&s| (s / n_pos as f64) as f32).collect();
        let mut ranked: Vec<ConceptScore> = scores
            .iter()
            .enumerate()
            .map(|(ci, &score)| ConceptScore { concept_index: ci, name: basis.concepts[ci].name.clone(), score })
            .collect();
        ranked.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.concept_index.cmp(&b.concept_index)));
        ranked.truncate(k);

        let (adjacent_cosine_similarity, adjacent_cosine_drift) = if di > 0 {
            let prev = &residuals[di - 1];
            let mut sim_sum = 0.0f64;
            for pi in 0..n_pos {
                sim_sum += cosine_similarity(&prev[pi], &pos_vecs[pi]) as f64;
            }
            let mean_sim = (sim_sum / n_pos as f64).clamp(-1.0, 1.0);
            let mean_drift = (1.0 - mean_sim) as f32;
            drift_sum += mean_drift as f64;
            drift_count += 1;
            (Some(mean_sim as f32), Some(mean_drift))
        } else {
            (None, None)
        };

        depths.push(DepthSliceProjection {
            site: site.clone(),
            layer: *layer,
            mean_residual_norm: (norm_sum / n_pos as f64) as f32,
            scores,
            position_scores,
            top_concepts: ranked,
            adjacent_cosine_drift,
            adjacent_cosine_similarity,
        });
    }

    let n_depths = depths.len();
    let surface_idx = n_depths - 1;
    let mut trajectories = Vec::with_capacity(n_concepts);
    for (ci, concept) in basis.concepts.iter().enumerate() {
        let depth_scores: Vec<f32> = depths.iter().map(|d| d.scores[ci]).collect();
        let surface_score = depth_scores[surface_idx];
        let search_end = if n_depths > 1 { surface_idx } else { 1 };

        let mut peak_depth_index = 0usize;
        let mut early_or_mid_peak = depth_scores[0];
        for (di, &s) in depth_scores.iter().enumerate().take(search_end).skip(1) {
            if s > early_or_mid_peak {
                early_or_mid_peak = s;
                peak_depth_index = di;
            }
        }
        let suppression_gap = early_or_mid_peak - surface_score;
        trajectories.push(ConceptTrajectory {
            concept_index: ci,
            name: concept.name.clone(),
            depth_scores,
            early_or_mid_peak,
            peak_depth_index,
            peak_site: depths[peak_depth_index].site.clone(),
            surface_score,
            suppression_gap,
        });
    }

    let mut top_suppressed = trajectories.clone();
    top_suppressed.sort_by(|a, b| b.suppression_gap.total_cmp(&a.suppression_gap).then(a.concept_index.cmp(&b.concept_index)));

    let mean_adjacent_cosine_drift = if drift_count > 0 { (drift_sum / drift_count as f64) as f32 } else { 0.0 };
    let (null_mean_gap, null_suppression_gap_p95) =
        compute_null_suppression_gap_baseline(residuals, basis.dim, cosine_normalize);

    Ok(TrajectoryProjection {
        depths,
        trajectories,
        top_suppressed,
        mean_adjacent_cosine_drift,
        null_mean_gap,
        null_suppression_gap_p95,
    })
}

/// Capture residual streams across the requested depths and project onto `basis`
/// without invoking `Model::unembed` or reading `Site::Logits`.
pub fn run_depth_projection(
    model: &Arc<Model>,
    basis: &ConceptBasis,
    spec: &DepthProjectionSpec,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(Progress),
) -> Result<DepthProjectionReport, TraceError> {
    basis.validate()?;
    if basis.dim != model.cfg.dim {
        return invalid(format!("depth_projection: basis dim {} != model dim {}", basis.dim, model.cfg.dim));
    }
    check_tokens(model, &spec.tokens, "depth_projection")?;
    check_top_k(model, spec.common.top_k)?;

    let t = spec.tokens.len();
    let positions: Vec<usize> = match &spec.positions {
        Some(p) => p.clone(),
        None => (0..t).collect(),
    };
    if positions.is_empty() {
        return invalid("depth_projection: no positions selected");
    }
    if let Some(&p) = positions.iter().find(|&&p| p >= t) {
        return invalid(format!("depth_projection: position {p} is past the last token ({})", t - 1));
    }

    let layer_indices: Vec<usize> = match &spec.layers {
        Some(ls) => {
            if ls.is_empty() && !spec.include_embed {
                return invalid("depth_projection: no layers selected");
            }
            for &l in ls {
                if l >= model.cfg.n_layers {
                    return invalid(format!("depth_projection: layer {l} is outside 0..{}", model.cfg.n_layers));
                }
            }
            // Sort and dedupe in ascending depth order so unsorted requests like `[7, 3, 0]`
            // never treat layer 0 as the final surface depth.
            let mut sorted = ls.clone();
            sorted.sort_unstable();
            sorted.dedup();
            sorted
        }
        None => (0..model.cfg.n_layers).collect(),
    };

    let mut sites: Vec<Site> = Vec::with_capacity(layer_indices.len() + usize::from(spec.include_embed));
    if spec.include_embed {
        sites.push(Site::Embed);
    }
    for l in layer_indices {
        sites.push(Site::ResidPost(l));
    }

    let plan = spec.common.quant;
    let total = t + sites.len();
    let traces = capture_run(model, plan, spec.common.top_k, &spec.tokens, sites.clone(), cancel, |done| {
        progress(Progress { done, total, label: "forward".into() });
    })?;

    let mut depth_labels = Vec::with_capacity(sites.len());
    let mut residuals = Vec::with_capacity(sites.len());
    for (si, &site) in sites.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err(TraceError::Cancelled);
        }
        let sname = site_name(site);
        let lidx = parse_layer_index(&sname);
        let mut pos_vecs = Vec::with_capacity(positions.len());
        for &p in &positions {
            pos_vecs.push(need(&traces[p], site)?.to_vec());
        }
        depth_labels.push((sname.clone(), lidx));
        residuals.push(pos_vecs);
        progress(Progress { done: t + si + 1, total, label: format!("project:{sname}") });
    }

    let proj = project_residual_trajectory(basis, &depth_labels, &residuals, spec.top_k_concepts, spec.cosine_normalize)?;

    Ok(DepthProjectionReport {
        header: Header::new(DEPTH_PROJECTION_SCHEMA, model, plan, spec.common.top_k, &sites),
        tokens: spec.tokens.iter().map(|&id| TokenId { id }).collect(),
        positions,
        concept_names: basis.concepts.iter().map(|c| c.name.clone()).collect(),
        cosine_normalized: spec.cosine_normalize,
        depths: proj.depths,
        trajectories: proj.trajectories,
        top_suppressed: proj.top_suppressed,
        mean_adjacent_cosine_drift: proj.mean_adjacent_cosine_drift,
        null_mean_gap: proj.null_mean_gap,
        null_suppression_gap_p95: proj.null_suppression_gap_p95,
    })
}

fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum()
}

fn l2_norm_f64(v: &[f32]) -> f64 {
    v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt()
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let na = l2_norm_f64(a);
    let nb = l2_norm_f64(b);
    if na < 1e-12 || nb < 1e-12 {
        return 0.0;
    }
    (dot_f64(a, b) / (na * nb)).clamp(-1.0, 1.0) as f32
}

// =========================================================================
// Unit Tests
// =========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trace::lens::{LensCell, LensSummary};
    use std::path::PathBuf;

    fn synthetic_lens_report(per_layer: &[(f32, u32, Vec<u32>)]) -> LensReport {
        // One position; final top token is the top token of the last depth.
        let depth: Vec<String> = (0..per_layer.len()).map(|l| format!("resid_post.{l}")).collect();
        let cells: Vec<Vec<LensCell>> = per_layer
            .iter()
            .map(|(kl, _target, tops)| {
                let top = tops.iter().enumerate().map(|(i, &id)| TopToken { id, logprob: -(i as f32) }).collect();
                vec![LensCell { top, target_logprob: -1.0, target_rank: 0, entropy: 2.0, kl_to_final: *kl }]
            })
            .collect();
        let target = per_layer.last().map(|x| x.1).unwrap_or(0);
        LensReport {
            header: Header {
                schema: super::super::lens::SCHEMA.to_string(),
                model_id: "synthetic-test".to_string(),
                quant: QuantPlan::FP32,
                quant_label: "fp32".to_string(),
                exact: true,
                sites: depth.clone(),
                top_k: None,
            },
            tokens: vec![TokenId { id: 1 }, TokenId { id: 2 }],
            positions: vec![0],
            targets: vec![target],
            depth,
            cells,
            summary: LensSummary { first_layer_top1: vec![per_layer.len().saturating_sub(1)] },
        }
    }

    #[test]
    fn diagnose_raw_lens_flags_rotated_noise_vs_emergent_and_surface() {
        // Final top token is 42.
        // Layers 0, 1: high KL (>= 5.5) and final token 42 absent from top-5 -> BasisRotatedNoise.
        // Layer 2: moderate KL (3.1), token 42 appears in top-5 -> EmergentPrecursor (NOT reliable!).
        // Layer 3: low KL (0.8), token 42 is top-1 -> AlignedSurface (earliest reliable intermediate layer!).
        // Layer 4: final surface depth (KL = 0.0, trivially compared to itself -> excluded from scan).
        let report = synthetic_lens_report(&[
            (9.4, 42, vec![1, 2, 3, 4, 5]),
            (6.2, 42, vec![6, 7, 8, 9, 10]),
            (3.1, 42, vec![11, 42, 12, 13, 14]),
            (0.8, 42, vec![42, 11, 12, 13, 14]),
            (0.0, 42, vec![42, 11, 12, 13, 14]),
        ]);

        let diag = diagnose_raw_lens(&report);
        assert_eq!(diag.layers.len(), 5);
        assert_eq!(diag.layers[0].state, LayerBasisState::BasisRotatedNoise);
        assert_eq!(diag.layers[1].state, LayerBasisState::BasisRotatedNoise);
        assert_eq!(diag.layers[2].state, LayerBasisState::EmergentPrecursor);
        assert_eq!(diag.layers[3].state, LayerBasisState::AlignedSurface);
        assert_eq!(diag.layers[4].state, LayerBasisState::AlignedSurface);
        assert_eq!(diag.first_reliable_layer, Some(3));
        assert_eq!(diag.first_aligned_layer, Some(3));
        assert!((diag.rotated_noise_fraction - 0.4).abs() < 1e-6);
        assert!(!diag.warnings.is_empty());
        assert!(diag.warnings.iter().any(|w| w.contains("Basis-rotated noise")), "expected rotation warning, got {:?}", diag.warnings);
    }

    #[test]
    fn diagnose_layer_stats_all_noise_reports_none_reliable() {
        let diag = diagnose_layer_stats(&[(8.0, 0.0, 0.0), (7.5, 0.0, 0.05), (6.0, 0.02, 0.10)], &BasisGuardThresholds::default());
        assert_eq!(diag.first_reliable_layer, None);
        assert_eq!(diag.first_aligned_layer, None);
        assert!((diag.rotated_noise_fraction - 1.0).abs() < 1e-6);
        assert!(diag.warnings.iter().any(|w| w.contains("No intermediate depth")));
    }

    #[test]
    fn basis_diagnostic_excludes_final_surface_and_never_calls_high_kl_emergent_reliable() {
        // Case 1: All intermediate layers are BasisRotatedNoise, final surface layer is trivially KL=0.
        let diag_all_noise_plus_surface = diagnose_layer_stats(
            &[
                (9.0, 0.0, 0.0),
                (7.2, 0.01, 0.05),
                (6.1, 0.02, 0.10),
                (0.0, 1.0, 1.0), // trivial final surface layer
            ],
            &BasisGuardThresholds::default(),
        );
        assert_eq!(diag_all_noise_plus_surface.first_reliable_layer, None);
        assert_eq!(diag_all_noise_plus_surface.first_aligned_layer, None);
        assert!(diag_all_noise_plus_surface.warnings.iter().any(|w| w.contains("No intermediate depth")));

        // Case 2: Intermediate layer has KL=2.96, top1=14% (EmergentPrecursor), followed by trivial surface KL=0.
        // Must NEVER be called reliable!
        let diag_emergent_only = diagnose_layer_stats(
            &[
                (8.5, 0.0, 0.02),
                (2.96, 0.14, 0.40), // EmergentPrecursor, NOT AlignedSurface!
                (0.0, 1.0, 1.0),    // trivial final surface layer
            ],
            &BasisGuardThresholds::default(),
        );
        assert_eq!(diag_emergent_only.layers[1].state, LayerBasisState::EmergentPrecursor);
        assert_eq!(diag_emergent_only.first_reliable_layer, None);
        assert_eq!(diag_emergent_only.first_aligned_layer, None);
    }

    #[test]
    fn mid_gen_filter_catches_turn_boundary_collapse_and_passes_diverse_tokens() {
        let strict_filter = MidGenFilter::default();

        // Degenerate case: every mid-generation position predicts the same token (e.g., 99).
        let collapsed = vec![vec![1, 99, 99, 99, 99, 99], vec![2, 99, 99, 99, 99]];
        let err = strict_filter.evaluate(&collapsed).expect_err("must reject single-token collapse");
        assert!(err.to_string().contains("collapse"), "unexpected error: {err}");

        // Non-strict mode should return warnings and passed=false rather than failing hard.
        let warn_filter = MidGenFilter { strict: false, ..MidGenFilter::default() };
        let warn_rep = warn_filter.evaluate(&collapsed).expect("non-strict should return report");
        assert!(!warn_rep.passed);
        assert_eq!(warn_rep.unique_targets, 1);
        assert_eq!(warn_rep.dominant_target, Some(99));
        assert!((warn_rep.dominant_target_share - 1.0).abs() < 1e-6);
        assert!(!warn_rep.warnings.is_empty());

        // Turn-boundary position 0 predicts a single delimiter token (99), while mid-gen
        // positions 1.. predict diverse tokens. Skipping first position removes the spike.
        let diverse = vec![vec![0, 99, 10, 11, 12, 13, 14], vec![0, 99, 15, 16, 17, 18, 19]];
        let ok_rep = strict_filter.evaluate(&diverse).expect("diverse mid-gen tokens must pass");
        assert!(ok_rep.passed);
        assert!(ok_rep.warnings.is_empty());
        assert_eq!(ok_rep.skipped_boundary_count, 2);
        assert_eq!(ok_rep.kept_positions[0], vec![1, 2, 3, 4, 5]);
        assert_eq!(ok_rep.unique_targets, 10);
        assert!(ok_rep.dominant_target_share <= 0.15);
    }

    #[test]
    fn fit_tuned_lens_recovers_rotated_residual_stream_and_reduces_kl() {
        let dim = 8usize;
        let vocab = 12usize;
        let n_samples = 96usize;

        // Construct an orthogonal block-rotation Q (90-degree rotations in 4 pairs) + shift b_true,
        // so raw h has huge L2 error and high KL against y = Q h + b_true.
        let mut h_samples = Vec::with_capacity(n_samples);
        let mut y_samples = Vec::with_capacity(n_samples);
        let b_true = [0.4f32, -0.3, 0.25, -0.5, 0.35, -0.2, 0.15, -0.45];

        let mut seed: u64 = 0x1234_5678_9ABC_DEF0;
        let mut next_f32 = || -> f32 {
            seed ^= seed >> 12;
            seed ^= seed << 25;
            seed ^= seed >> 27;
            let u = (seed.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / ((1u64 << 53) as f64);
            (u * 2.0 - 1.0) as f32 * 2.5
        };

        for _ in 0..n_samples {
            let mut h = vec![0.0f32; dim];
            for v in &mut h {
                *v = next_f32();
            }
            // Rotate each (2k, 2k+1) pair by 90 degrees + scale + bias.
            let mut y = vec![0.0f32; dim];
            for k in 0..(dim / 2) {
                y[2 * k] = -1.2 * h[2 * k + 1] + b_true[2 * k];
                y[2 * k + 1] = 1.2 * h[2 * k] + b_true[2 * k + 1];
            }
            h_samples.push(h);
            y_samples.push(y);
        }

        let translator = fit_layer_translator("resid_post.0", Some(0), &h_samples, &y_samples, dim, 1e-4).expect("fit translator");
        assert!(
            translator.train_mse_tuned < translator.train_mse_raw * 0.001,
            "expected massive MSE drop: raw={} tuned={}",
            translator.train_mse_raw,
            translator.train_mse_tuned
        );

        // Verify KL divergence reduction through a synthetic unembedding matrix W [vocab, dim].
        let mut w_unembed = vec![0.0f32; vocab * dim];
        for v in &mut w_unembed {
            *v = next_f32();
        }
        let unembed = |vec: &[f32]| -> Vec<f32> {
            (0..vocab)
                .map(|t| vec.iter().enumerate().map(|(j, &x)| x * w_unembed[t * dim + j]).sum::<f32>())
                .collect()
        };

        let mut kl_raw_sum = 0.0f64;
        let mut kl_tuned_sum = 0.0f64;
        for (h, y) in h_samples.iter().zip(&y_samples) {
            let h_tuned = translator.translate(h).expect("translate");
            let final_lp = log_softmax(&unembed(y));
            let raw_lp = log_softmax(&unembed(h));
            let tuned_lp = log_softmax(&unembed(&h_tuned));
            kl_raw_sum += kl_and_entropy(&final_lp, &raw_lp).0 as f64;
            kl_tuned_sum += kl_and_entropy(&final_lp, &tuned_lp).0 as f64;
        }
        let mean_kl_raw = kl_raw_sum / n_samples as f64;
        let mean_kl_tuned = kl_tuned_sum / n_samples as f64;
        assert!(mean_kl_raw > 3.0, "expected high raw KL on rotated stream, got {mean_kl_raw}");
        assert!(mean_kl_tuned < 0.01, "expected near-zero tuned KL, got {mean_kl_tuned}");

        // Round-trip serde JSON persistence check.
        let artifact = TunedLensModel {
            schema: SCHEMA.to_string(),
            model_id: "synthetic-rot".to_string(),
            dim,
            n_layers: 2,
            rank: dim,
            ridge_lambda: 1e-4,
            quant: QuantPlan::FP32,
            filter_report: MidGenFilter::default()
                .evaluate(&[vec![0, 1, 2, 3, 4, 5, 6]])
                .expect("filter report"),
            layers: vec![translator],
            val_mse_raw: None,
            val_mse_tuned: None,
            overfit_warning: false,
            train_sequence_hashes: vec![hash_token_sequence(&[0, 1, 2, 3, 4, 5, 6])],
            train_prefix_hashes: collect_train_prefix_hashes(&[vec![0, 1, 2, 3, 4, 5, 6]]),
            warnings: Vec::new(),
        };
        let json = artifact.to_json().expect("serialize");
        let loaded = TunedLensModel::from_json(&json).expect("deserialize");
        assert_eq!(loaded.schema, SCHEMA);
        assert_eq!(loaded.layers.len(), 1);
        assert_eq!(loaded.layers[0].dim, dim);
        assert_eq!(loaded.train_sequence_hashes.len(), 1);
    }

    #[test]
    fn fit_layer_translator_clamps_small_sample_rank_rejects_nan_and_handles_validation_overfit() {
        let dim = 16usize;
        let mut rng = DeterministicRng::new(0xABCD_EF01_2345_6789);

        // 1) 12 samples with rank=32 must NOT fit a rank-32 translator with 0.0000 train MSE.
        let mut small_x = Vec::with_capacity(12);
        let mut small_y = Vec::with_capacity(12);
        for _ in 0..12 {
            small_x.push((0..dim).map(|_| rng.next_normal() as f32).collect::<Vec<_>>());
            small_y.push((0..dim).map(|_| rng.next_normal() as f32).collect::<Vec<_>>());
        }
        let clamped = fit_layer_translator("resid_post.0", Some(0), &small_x, &small_y, 32, 1e-2).expect("clamped fit");
        assert_eq!(clamped.rank, 0, "expected rank clamped to 0 for n_samples=12 < 16");
        assert!(clamped.u.is_empty() && clamped.v.is_empty());
        assert!(clamped.train_mse_tuned > 0.1, "diagonal-only fit on 12 random samples must not memorize to 0 MSE, got {}", clamped.train_mse_tuned);
        assert!(clamped.warnings.iter().any(|w| w.contains("clamped rank")), "expected clamping warning, got {:?}", clamped.warnings);

        // 2) NaN / Inf inputs must be rejected before fitting.
        let mut bad_x = small_x.clone();
        bad_x[0][3] = f32::NAN;
        assert!(fit_layer_translator("resid_post.0", Some(0), &bad_x, &small_y, 4, 1e-2).is_err());
        let mut bad_y = small_y.clone();
        bad_y[1][0] = f32::INFINITY;
        assert!(fit_layer_translator("resid_post.0", Some(0), &small_x, &bad_y, 4, 1e-2).is_err());

        // 3) Validation ridge selection flags overfit when targets are uncorrelated pure noise
        //    (raw residual h already equals y + tiny noise so fitting random offsets hurts val MSE).
        let mut train_x = Vec::with_capacity(40);
        let mut train_y = Vec::with_capacity(40);
        for _ in 0..40 {
            let x: Vec<f32> = (0..dim).map(|_| rng.next_normal() as f32).collect();
            let y: Vec<f32> = x.iter().map(|&v| v + (rng.next_normal() * 0.5) as f32).collect();
            train_x.push(x);
            train_y.push(y);
        }
        let mut val_x = Vec::with_capacity(20);
        let mut val_y = Vec::with_capacity(20);
        for _ in 0..20 {
            let x: Vec<f32> = (0..dim).map(|_| rng.next_normal() as f32).collect();
            let y: Vec<f32> = x.iter().map(|&v| v + (rng.next_normal() * 0.5) as f32).collect();
            val_x.push(x);
            val_y.push(y);
        }
        let noise_layer = fit_layer_with_validation(
            "resid_post.1".into(),
            Some(1),
            &train_x,
            &train_y,
            &val_x,
            &val_y,
            8,
            1e-2,
        )
        .expect("val fit");
        assert!(noise_layer.val_mse_raw.is_some());
        assert!(noise_layer.val_mse_tuned.is_some());
        assert!(
            noise_layer.overfit_warning,
            "pure noise delta should trigger overfit_warning (val_raw={:?}, val_tuned={:?})",
            noise_layer.val_mse_raw,
            noise_layer.val_mse_tuned
        );
        assert!(noise_layer.warnings.iter().any(|w| w.contains("overfit warning")));

        // 4) Non-SPD Gram matrix triggers None in cholesky_lower, and overflow-induced Cholesky failure
        //    in fit_layer_translator falls back cleanly to rank = 0 with empty u/v and a warning.
        assert!(cholesky_lower(&[1.0, 2.0, 2.0, 1.0], 2).is_none());
        let huge_x: Vec<Vec<f32>> = (0..20)
            .map(|i| vec![if i % 2 == 0 { 1e38f32 } else { -1e38f32 }, (i as f32) * 1e36])
            .collect();
        let huge_y: Vec<Vec<f32>> = (0..20).map(|_| vec![0.0f32, 0.0]).collect();
        // Even if internal Gram overflows, validate() must pass and rank must drop to 0 if Cholesky fails.
        if let Ok(huge_layer) = fit_layer_translator("resid_post.huge", Some(0), &huge_x, &huge_y, 2, 1e-2) {
            if huge_layer.warnings.iter().any(|w| w.contains("Cholesky")) {
                assert_eq!(huge_layer.rank, 0);
                assert!(huge_layer.u.is_empty());
                assert!(huge_layer.v.is_empty());
            }
        }
    }

    #[test]
    fn depth_projection_computes_suppression_gap_drift_and_rankings() {
        let basis = ConceptBasis::orthonormal(
            4,
            vec![
                ("suppressed_concept".to_string(), vec![1.0, 0.0, 0.0, 0.0]),
                ("emergent_surface".to_string(), vec![0.0, 1.0, 0.0, 0.0]),
                ("steady_background".to_string(), vec![0.0, 0.0, 1.0, 0.0]),
            ],
        )
        .expect("orthonormal basis");
        assert!(basis.orthogonalized);
        assert!(basis.max_abs_off_diagonal_cosine() < 1e-6);

        // Trajectory across L_early -> L_mid -> L_surface (2 positions):
        // - "suppressed_concept" peaks strongly at L_mid (~0.95) and drops to 0.10 at L_surface -> large positive suppression_gap (~0.85).
        // - "emergent_surface" rises monotonically from 0.10 -> 0.30 -> 0.95 -> negative suppression_gap (~-0.65).
        // - "steady_background" stays near 0.20 across depths -> suppression_gap ~0.0.
        let labels = vec![
            ("resid_post.0".to_string(), Some(0)),
            ("resid_post.2".to_string(), Some(2)),
            ("resid_post.4".to_string(), Some(4)),
        ];
        let v_early = vec![0.4f32, 0.1, 0.2, 0.8888194];
        let v_mid = vec![0.95f32, 0.2, 0.2, 0.1322876];
        let v_surface = vec![0.10f32, 0.95, 0.2, 0.2179449];
        // Scale L_surface by 5.0 to verify cosine_normalize=true stays invariant to norm growth.
        let v_surface_scaled: Vec<f32> = v_surface.iter().map(|&x| x * 5.0).collect();

        let residuals = vec![
            vec![v_early.clone(), v_early],
            vec![v_mid.clone(), v_mid],
            vec![v_surface_scaled.clone(), v_surface_scaled],
        ];

        let proj = project_residual_trajectory(&basis, &labels, &residuals, 3, true).expect("project");
        assert_eq!(proj.depths.len(), 3);
        assert!(proj.depths[0].adjacent_cosine_drift.is_none());
        assert!(proj.depths[1].adjacent_cosine_drift.unwrap() > 0.0);
        assert!(proj.depths[2].adjacent_cosine_drift.unwrap() > 0.4);
        assert!(proj.mean_adjacent_cosine_drift > 0.2);

        // Top concept at L_mid is suppressed_concept; top concept at L_surface is emergent_surface.
        assert_eq!(proj.depths[1].top_concepts[0].name, "suppressed_concept");
        assert_eq!(proj.depths[2].top_concepts[0].name, "emergent_surface");

        // Suppression gap ranking: suppressed_concept must be #1 with gap ~ 0.85.
        assert_eq!(proj.top_suppressed[0].name, "suppressed_concept");
        assert_eq!(proj.top_suppressed[0].peak_depth_index, 1);
        assert_eq!(proj.top_suppressed[0].peak_site, "resid_post.2");
        assert!((proj.top_suppressed[0].suppression_gap - 0.85).abs() < 0.02, "got {}", proj.top_suppressed[0].suppression_gap);

        // Emergent surface concept has negative suppression gap.
        let emergent = proj.trajectories.iter().find(|t| t.name == "emergent_surface").unwrap();
        assert!(emergent.suppression_gap < -0.5, "got {}", emergent.suppression_gap);

        // Deterministic random-direction null baseline must be finite and ordered.
        assert!(proj.null_mean_gap.is_finite());
        assert!(proj.null_suppression_gap_p95.is_finite());
        assert!(proj.null_suppression_gap_p95 >= proj.null_mean_gap);
        assert!(
            proj.top_suppressed[0].suppression_gap > proj.null_mean_gap,
            "true suppressed concept ({}) should exceed random-direction mean gap ({})",
            proj.top_suppressed[0].suppression_gap,
            proj.null_mean_gap
        );

        // In higher-dimensional space (dim = 64), a strong suppressed concept cleanly beats random p95.
        let hd_dim = 64usize;
        let mut c_supp = vec![0.0f32; hd_dim];
        let mut c_surf = vec![0.0f32; hd_dim];
        c_supp[0] = 1.0;
        c_surf[1] = 1.0;
        let hd_basis = ConceptBasis::orthonormal(
            hd_dim,
            vec![("suppressed".into(), c_supp), ("surface".into(), c_surf)],
        )
        .expect("hd basis");
        let mut hd_early = vec![0.0f32; hd_dim];
        let mut hd_mid = vec![0.0f32; hd_dim];
        let mut hd_surf = vec![0.0f32; hd_dim];
        hd_early[0] = 0.4;
        hd_early[2] = 0.9165151;
        hd_mid[0] = 0.95;
        hd_mid[2] = 0.3122499;
        hd_surf[0] = 0.05;
        hd_surf[1] = 0.9987492;
        let hd_proj = project_residual_trajectory(
            &hd_basis,
            &labels,
            &[vec![hd_early], vec![hd_mid], vec![hd_surf]],
            2,
            true,
        )
        .expect("hd project");
        assert!(
            hd_proj.top_suppressed[0].suppression_gap > hd_proj.null_suppression_gap_p95,
            "64-D suppressed concept ({}) must exceed random-direction p95 ({})",
            hd_proj.top_suppressed[0].suppression_gap,
            hd_proj.null_suppression_gap_p95
        );
    }

    #[test]
    fn end_to_end_fit_run_tuned_lens_and_depth_projection_on_tiny_fixture() {
        let fixture_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny");
        let Some(first_model_dir) = std::fs::read_dir(&fixture_dir)
            .ok()
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .find(|p| p.join("config.json").is_file())
        else {
            return;
        };

        let model = Arc::new(Model::load(&first_model_dir).expect("load tiny fixture"));
        let vocab = model.cfg.vocab_size as u32;
        let seqs: Vec<Vec<u32>> = (0..4)
            .map(|s| (0..12).map(|i| ((s * 13 + i * 7 + 1) as u32) % vocab).collect())
            .collect();

        let cancel = AtomicBool::new(false);
        let cfg = TunedLensFitConfig {
            rank: 8.min(model.cfg.dim),
            ridge_lambda: 1e-2,
            ..TunedLensFitConfig::default()
        };
        let tuned = fit_tuned_lens(&model, &seqs, &cfg, &cancel, &mut |_| {}).expect("fit_tuned_lens");
        assert_eq!(tuned.schema, SCHEMA);
        assert!(tuned.filter_report.passed);
        assert!(!tuned.layers.is_empty());
        assert_eq!(tuned.train_sequence_hashes.len(), seqs.len());
        assert!(tuned.val_mse_raw.is_some());
        assert!(tuned.val_mse_tuned.is_some());

        // Evaluating on a training sequence must flag train_eval_overlap = true with an explicit warning.
        let overlap_spec = LensSpec {
            tokens: seqs[0].clone(),
            common: Common::default(),
            k: 5,
            positions: Some(vec![2, 5, 8]),
            include_mid: false,
        };
        let overlap_report = run_tuned_lens(&model, &tuned, &overlap_spec, &cancel, &mut |_| {}).expect("run_tuned_lens");
        assert_eq!(overlap_report.header.schema, REPORT_SCHEMA);
        assert_eq!(overlap_report.cells.len(), overlap_report.depth.len());
        assert_eq!(overlap_report.layer_summary.len(), overlap_report.depth.len());
        assert!(overlap_report.train_eval_overlap);
        assert!(overlap_report.warnings.iter().any(|w| w.contains("Train/eval overlap")));

        // Evaluating on an unseen held-out sequence must report train_eval_overlap = false.
        let unseen_seq: Vec<u32> = (0..12).map(|i| ((99 + i * 11) as u32) % vocab).collect();
        let unseen_spec = LensSpec {
            tokens: unseen_seq,
            common: Common::default(),
            k: 5,
            positions: Some(vec![2, 5, 8]),
            include_mid: false,
        };
        let unseen_report = run_tuned_lens(&model, &tuned, &unseen_spec, &cancel, &mut |_| {}).expect("run_tuned_lens unseen");
        assert!(!unseen_report.train_eval_overlap);

        // End-to-end LM-head-free depth projection on orthogonal axis directions.
        let dim = model.cfg.dim;
        let mut e0 = vec![0.0f32; dim];
        let mut e1 = vec![0.0f32; dim];
        e0[0] = 1.0;
        e1[1 % dim] = 1.0;
        let basis = ConceptBasis::orthonormal(dim, vec![("axis_0".into(), e0), ("axis_1".into(), e1)]).expect("basis");
        let last_layer = model.cfg.n_layers - 1;
        let unsorted_layers = if last_layer > 0 {
            vec![last_layer, 0, last_layer]
        } else {
            vec![0, 0]
        };
        let proj_spec = DepthProjectionSpec {
            tokens: seqs[0].clone(),
            positions: Some(vec![2, 5, 8]),
            layers: Some(unsorted_layers),
            ..DepthProjectionSpec::new(seqs[0].clone())
        };
        let proj_report = run_depth_projection(&model, &basis, &proj_spec, &cancel, &mut |_| {}).expect("run_depth_projection");
        assert_eq!(proj_report.header.schema, DEPTH_PROJECTION_SCHEMA);
        assert_eq!(proj_report.trajectories.len(), 2);
        // Confirm layers were sorted and deduped in ascending depth order.
        let out_layers: Vec<usize> = proj_report.depths.iter().filter_map(|d| d.layer).collect();
        let expected_layers = if last_layer > 0 { vec![0, last_layer] } else { vec![0] };
        assert_eq!(out_layers, expected_layers);
        assert!(proj_report.null_mean_gap.is_finite());
        assert!(proj_report.null_suppression_gap_p95.is_finite());
        // Confirm LM head (`logits`) was never captured.
        assert!(!proj_report.header.sites.iter().any(|s| s == "logits"));
    }

    #[test]
    fn duplicate_sequences_deduplicated_before_holdout_split() {
        let seq_a = vec![0, 1, 2, 3, 4, 5, 6, 7];
        let copies = vec![seq_a.clone(); 5];
        let (unique, removed) = deduplicate_sequences(&copies);
        assert_eq!(unique.len(), 1);
        assert_eq!(removed, 4);

        // End-to-end check on tiny fixture if present: 5 copies of 1 sequence must NEVER
        // leak into a validation holdout split and must emit a duplicate-removal warning.
        let fixture_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny");
        let Some(first_model_dir) = std::fs::read_dir(&fixture_dir)
            .ok()
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .find(|p| p.join("config.json").is_file())
        else {
            return;
        };

        let model = Arc::new(Model::load(&first_model_dir).expect("load tiny fixture"));
        let vocab = model.cfg.vocab_size as u32;
        let single_seq: Vec<u32> = (0..12).map(|i| ((i * 7 + 1) as u32) % vocab).collect();
        let five_copies = vec![single_seq.clone(); 5];
        let cancel = AtomicBool::new(false);
        let cfg = TunedLensFitConfig {
            rank: 4.min(model.cfg.dim),
            ridge_lambda: 1e-2,
            ..TunedLensFitConfig::default()
        };
        let tuned = fit_tuned_lens(&model, &five_copies, &cfg, &cancel, &mut |_| {}).expect("fit deduped");
        assert_eq!(tuned.train_sequence_hashes.len(), 1);
        assert!(
            tuned.val_mse_raw.is_none() && tuned.val_mse_tuned.is_none(),
            "5 copies of 1 sequence must NOT produce a leaked holdout validation split"
        );
        assert!(
            tuned.warnings.iter().any(|w| w.contains("Removed 4 duplicate")),
            "expected duplicate removal warning, got {:?}",
            tuned.warnings
        );
        assert!(
            tuned.layers.iter().all(|l| l.val_kl_raw.is_none() && l.val_kl_tuned.is_none()),
            "no holdout KL should exist when only 1 unique sequence remains"
        );
    }

    #[test]
    fn kl_validation_selects_lambda_and_flags_kl_overfit() {
        // Construct a scenario where raw h already produces identical logits to y along the
        // unembedding subspace (zero KL!), while y has large orthogonal noise that a low-lambda
        // translator chases and spills into the unembedding directions on held-out tokens,
        // increasing KL even when residual MSE might look tempting or close.
        let dim = 8usize;
        let vocab = 6usize;
        let mut rng = DeterministicRng::new(0x517C_C1B7_2722_0A95);

        // Unembedding W only reads coordinates 0..2 with high gain (logits insensitive to coords 2..8).
        let unembed = move |v: &[f32]| -> Vec<f32> {
            let mut logits = vec![0.0f32; vocab];
            for t in 0..vocab {
                let angle = (t as f32) * std::f32::consts::TAU / (vocab as f32);
                logits[t] = 4.0 * (angle.cos() * v[0] + angle.sin() * v[1]);
            }
            logits
        };

        let mut make_pair = || {
            let mut x = vec![0.0f32; dim];
            for v in &mut x {
                *v = rng.next_normal() as f32;
            }
            // Coordinates 0..2 are ALREADY aligned (y[0..2] == x[0..2]), so raw KL == 0.0!
            // Coordinates 2..8 carry uncorrelated noise so any non-zero cross-coupling leaks
            // error into coords 0..2 and increases holdout KL above 0.0.
            let mut y = x.clone();
            y[0] += (rng.next_normal() * 0.05) as f32;
            y[1] += (rng.next_normal() * 0.05) as f32;
            for v in y.iter_mut().skip(2) {
                *v = (rng.next_normal() * 2.0) as f32;
            }
            (x, y)
        };

        let mut train_x = Vec::with_capacity(48);
        let mut train_y = Vec::with_capacity(48);
        for _ in 0..48 {
            let (x, y) = make_pair();
            train_x.push(x);
            train_y.push(y);
        }
        let mut val_x = Vec::with_capacity(24);
        let mut val_y = Vec::with_capacity(24);
        let mut val_final_lps = Vec::with_capacity(24);
        for _ in 0..24 {
            let (x, y) = make_pair();
            val_final_lps.push(log_softmax(&unembed(&y)));
            val_x.push(x);
            val_y.push(y);
        }

        let layer = fit_layer_with_kl_validation(
            "resid_post.0".into(),
            Some(0),
            &train_x,
            &train_y,
            &val_x,
            &val_y,
            Some((&val_final_lps, &unembed)),
            6,
            1e-2,
        )
        .expect("kl validation fit");

        let kl_raw = layer.val_kl_raw.expect("val_kl_raw must be populated");
        let kl_tuned = layer.val_kl_tuned.expect("val_kl_tuned must be populated");
        assert!(kl_raw.is_finite() && kl_tuned.is_finite());
        assert!(
            kl_tuned >= kl_raw,
            "expected tuned KL ({kl_tuned}) >= raw KL ({kl_raw}) on already-aligned logit subspace"
        );
        assert!(
            layer.overfit_warning,
            "val_kl_tuned >= val_kl_raw must set overfit_warning = true"
        );
        assert!(
            layer.warnings.iter().any(|w| w.contains("val_kl_tuned")),
            "expected KL overfit warning message, got {:?}",
            layer.warnings
        );
        // High ridge lambda should be preferred to minimize KL distortion.
        assert!(
            layer.selected_ridge_lambda.unwrap_or(0.0) >= 1.0,
            "expected KL validation to favor stronger ridge regularization, got {:?}",
            layer.selected_ridge_lambda
        );
    }

    #[test]
    fn shared_prefix_overlap_catches_n_minus_1_and_four_token_prefix() {
        let eval_seq = vec![10u32, 20, 30, 40, 50, 60];
        let train_n_minus_1 = vec![eval_seq[..eval_seq.len() - 1].to_vec()];
        let seq_hashes: Vec<String> = train_n_minus_1.iter().map(|s| hash_token_sequence(s)).collect();
        let prefix_hashes = collect_train_prefix_hashes(&train_n_minus_1);

        // `train = eval[..n-1]` must be caught both with prefix hashes AND via legacy seq hashes alone.
        assert!(
            detect_train_eval_overlap(&eval_seq, &seq_hashes, &prefix_hashes).is_some(),
            "train = eval[..n-1] must flag overlap"
        );
        assert!(
            detect_train_eval_overlap(&eval_seq, &seq_hashes, &[]).is_some(),
            "legacy artifact without prefix hashes must still catch train = eval[..n-1]"
        );

        // Eval sharing first 4 tokens with a different suffix must flag overlap.
        let same_prefix_diff_tail = vec![10u32, 20, 30, 40, 99, 100];
        assert!(
            detect_train_eval_overlap(&same_prefix_diff_tail, &seq_hashes, &prefix_hashes).is_some(),
            "shared 4-token prefix must flag overlap"
        );

        // Short eval (`len = 3`) sharing all 3 tokens with training sequence must flag overlap.
        let short_eval = vec![10u32, 20, 30];
        assert!(
            detect_train_eval_overlap(&short_eval, &seq_hashes, &prefix_hashes).is_some(),
            "short eval matching 3-token prefix must flag overlap"
        );

        // Short `train = eval[..n-1]` where `n = 4` (`train.len() == 3`) must flag overlap.
        let short_train = vec![vec![10u32, 20, 30]];
        let short_seq_hashes: Vec<String> = short_train.iter().map(|s| hash_token_sequence(s)).collect();
        let short_prefix_hashes = collect_train_prefix_hashes(&short_train);
        assert!(
            detect_train_eval_overlap(&[10, 20, 30, 40], &short_seq_hashes, &short_prefix_hashes).is_some(),
            "train = eval[..3] must flag overlap with 4-token eval"
        );

        // Long eval sharing only 2 tokens (`< 4`) must NOT false-positive.
        let unrelated_after_two = vec![10u32, 20, 77, 88, 99, 111];
        assert!(
            detect_train_eval_overlap(&unrelated_after_two, &seq_hashes, &prefix_hashes).is_none(),
            "sharing fewer than 4 tokens on a 6-token eval must not false-positive"
        );

        // Also verify end-to-end `run_tuned_lens` on tiny fixture flags `eval = train + 1 token`
        // (i.e. `train = eval[..n-1]`).
        let fixture_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny");
        let Some(first_model_dir) = std::fs::read_dir(&fixture_dir)
            .ok()
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .find(|p| p.join("config.json").is_file())
        else {
            return;
        };

        let model = Arc::new(Model::load(&first_model_dir).expect("load tiny fixture"));
        let vocab = model.cfg.vocab_size as u32;
        let train_seqs: Vec<Vec<u32>> = (0..3)
            .map(|s| (0..10).map(|i| ((s * 17 + i * 5 + 2) as u32) % vocab).collect())
            .collect();
        let cancel = AtomicBool::new(false);
        let cfg = TunedLensFitConfig {
            rank: 4.min(model.cfg.dim),
            ridge_lambda: 1e-2,
            ..TunedLensFitConfig::default()
        };
        let tuned = fit_tuned_lens(&model, &train_seqs, &cfg, &cancel, &mut |_| {}).expect("fit");
        // Verify validation KL was computed on non-final layers.
        assert!(
            tuned.layers.first().and_then(|l| l.val_kl_raw).is_some(),
            "expected val_kl_raw populated on non-final layer"
        );
        assert!(
            tuned.layers.first().and_then(|l| l.val_kl_tuned).is_some(),
            "expected val_kl_tuned populated on non-final layer"
        );

        let mut eval_plus_one = train_seqs[0].clone();
        eval_plus_one.push((eval_plus_one[0] + 1) % vocab);
        let spec = LensSpec {
            tokens: eval_plus_one,
            common: Common::default(),
            k: 5,
            positions: Some(vec![2, 5]),
            include_mid: false,
        };
        let report = run_tuned_lens(&model, &tuned, &spec, &cancel, &mut |_| {}).expect("run");
        assert!(
            report.train_eval_overlap,
            "eval with train = eval[..n-1] must set train_eval_overlap = true"
        );
        assert!(
            report.warnings.iter().any(|w| w.contains("shared prefix")),
            "expected shared-prefix warning, got {:?}",
            report.warnings
        );
    }
}
