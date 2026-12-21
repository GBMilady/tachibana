//! Skeptical mechanistic-interpretability controls and calibrated GGUF v3 control-vector export.
//!
//! Provides bias-resistant direction estimation, leakage-free validation, matched null controls,
//! dose-coherence window analysis, and `llama.cpp`-compatible GGUF v3 control-vector I/O:
//!
//! 1. **Paired Difference-in-Means & Neutral PCA Denoising** ([`paired_difference_in_means`],
//!    [`neutral_pca_denoise`]): cancels scenario/domain confounds before averaging and projects
//!    out top nuisance principal components estimated from neutral activations.
//! 2. **Skeptical Validation Suite** ([`evaluate_probe_controls`]): enforces zero scenario
//!    leakage in grouped held-out AUROC, runs Leave-One-Domain-Out (LODO) cross-domain transfer,
//!    and computes a deterministic shuffled-label permutation null (`p`-value, `p95`, `p99`).
//! 3. **Matched Orthogonal Random-Direction Null** ([`matched_orthogonal_null`],
//!    [`matched_orthogonal_null_layers`]): constructs deterministic unit-random directions strictly
//!    orthogonal to target vectors (and optional nuisance subspaces) rescaled to the exact target
//!    L2 norm.
//! 4. **Relative-Norm Dose–Coherence Sweep Analyzer** ([`summarize_dose_curve`]): compares target
//!    shift and coherence metrics against the matched orthogonal null arm at identical relative
//!    perturbation norm `||alpha * v|| / ||h_l||` to locate the verified safe operating window.
//! 5. **Standard GGUF v3 Control-Vector Export & Import** ([`write_control_vector_gguf`],
//!    [`read_control_vector_gguf`], [`export_calibrated_pair`]): writes and roundtrips
//!    `llama.cpp`-compatible GGUF v3 files (`general.type = "controlvector"`, `direction.<layer>`
//!    F32 tensors, 32-byte alignment).

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use tachibana_core::gguf::{GgmlType, GgufBuilder, GgufFile, GgufValue};

/// Required GGUF version for exported control vectors.
pub const CONTROL_VECTOR_GGUF_VERSION: u32 = 3;
/// Required GGUF byte alignment for control-vector headers and tensor payloads.
pub const CONTROL_VECTOR_GGUF_ALIGNMENT: usize = 32;
/// Canonical `general.type` value for `llama.cpp` control-vector GGUF files.
pub const CONTROL_VECTOR_GGUF_TYPE: &str = "controlvector";
/// Default number of permutations for the shuffled-label null distribution.
pub const DEFAULT_PERMUTATIONS: usize = 1000;
/// Default deterministic PRNG seed for splits, permutations, and orthogonal null vectors.
pub const DEFAULT_SEED: u64 = 0x7AC4_1B4A_5EE0_0001;

// ---------------------------------------------------------------------------
// Deterministic PRNG & Linear Algebra Helpers
// ---------------------------------------------------------------------------

/// Self-contained deterministic SplitMix64 generator for reproducible splits,
/// permutations, and orthogonal null synthesis across all platforms.
#[derive(Debug, Clone)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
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

    /// Uniform double strictly inside `(0.0, 1.0)` (safe for `ln`).
    fn next_open01(&mut self) -> f64 {
        let bits = (self.next_u64() >> 11) as f64;
        (bits + 0.5) / ((1u64 << 53) as f64)
    }

    /// Standard normal draw via Box-Muller transform.
    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_open01();
        let u2 = self.next_open01();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    /// Deterministic in-place Fisher-Yates shuffle.
    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

fn l2_norm_f64(v: &[f64]) -> f64 {
    v.iter().map(|&x| x * x).sum::<f64>().sqrt()
}

fn l2_norm_f32(v: &[f32]) -> f64 {
    v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt()
}

fn dot_f32(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| (x as f64) * (y as f64)).sum()
}

fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

/// Cosine similarity in `f64` precision, returning `0.0` if either vector has zero norm.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let na = l2_norm_f32(a);
    let nb = l2_norm_f32(b);
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    (dot_f32(a, b) / (na * nb)).clamp(-1.0, 1.0)
}

fn normalize_f64_to_f32(v: &[f64]) -> Vec<f32> {
    let norm = l2_norm_f64(v);
    if norm == 0.0 {
        return vec![0.0; v.len()];
    }
    v.iter().map(|&x| (x / norm) as f32).collect()
}

fn validate_finite(v: &[f32], label: &str) -> Result<()> {
    if v.is_empty() {
        bail!("{label} must not be empty");
    }
    if v.iter().any(|x| !x.is_finite()) {
        bail!("{label} contains non-finite values");
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 1. Paired Difference-in-Means & Neutral PCA Denoising
// ---------------------------------------------------------------------------

/// One labeled residual/hidden activation from a contrastive elicitation pair.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContrastiveSample {
    /// Scenario identifier matching a positive activation to its neutral baseline.
    pub scenario_id: String,
    /// Domain or topic tag used for Leave-One-Domain-Out (LODO) cross-domain validation.
    pub domain: String,
    /// `true` for target/positive condition, `false` for matched neutral/baseline condition.
    pub positive: bool,
    /// Captured hidden or residual activation vector `[d_model]`.
    pub activation: Vec<f32>,
}

/// Result of estimating a steering direction via scenario-paired difference-in-means.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairedDirectionReport {
    /// Activation dimensionality.
    pub dim: usize,
    /// Number of scenarios contributing both positive and neutral activations.
    pub paired_scenarios: usize,
    /// Number of scenarios skipped because only one side of the pair was present.
    pub unpaired_scenarios: usize,
    /// Sorted unique domains represented among paired scenarios.
    pub domains: Vec<String>,
    /// Raw mean paired delta `mean_s (mean_pos(s) - mean_neg(s))`.
    pub direction: Vec<f32>,
    /// Unit-normalized direction (`||unit_direction|| == 1` when `norm > 0`).
    pub unit_direction: Vec<f32>,
    /// L2 norm of `direction`.
    pub norm: f64,
    /// Mean cosine similarity between individual scenario deltas and the aggregate direction.
    pub mean_pair_cosine: f64,
    /// Mean L2 norm of neutral baseline activations across paired scenarios.
    pub mean_neutral_norm: f64,
}

/// Computes the scenario-paired difference-in-means direction across [`ContrastiveSample`]s.
///
/// Pairing by `scenario_id` subtracts each scenario's neutral baseline from its positive
/// activation *before* averaging across scenarios, canceling additive topic, prompt-template,
/// and domain offsets that would bias an unpaired difference of means.
pub fn paired_difference_in_means(samples: &[ContrastiveSample]) -> Result<PairedDirectionReport> {
    if samples.is_empty() {
        bail!("paired_difference_in_means requires at least one sample");
    }
    let dim = samples[0].activation.len();
    if dim == 0 {
        bail!("activation vectors must be non-empty");
    }

    // Group indices deterministically by scenario_id.
    let mut by_scenario: BTreeMap<&str, (Vec<usize>, Vec<usize>, BTreeSet<&str>)> = BTreeMap::new();
    for (idx, sample) in samples.iter().enumerate() {
        if sample.activation.len() != dim {
            bail!(
                "sample {idx} (scenario `{}`) has dim {}, expected {dim}",
                sample.scenario_id,
                sample.activation.len()
            );
        }
        validate_finite(&sample.activation, &format!("sample {idx} activation"))?;
        let entry = by_scenario.entry(sample.scenario_id.as_str()).or_default();
        if sample.positive {
            entry.0.push(idx);
        } else {
            entry.1.push(idx);
        }
        entry.2.insert(sample.domain.as_str());
    }

    let mut deltas: Vec<Vec<f64>> = Vec::new();
    let mut mean_delta = vec![0.0f64; dim];
    let mut unpaired_scenarios = 0usize;
    let mut domain_set: BTreeSet<String> = BTreeSet::new();
    let mut neutral_norm_sum = 0.0f64;
    let mut neutral_count = 0usize;

    for (pos_idxs, neg_idxs, domains) in by_scenario.values() {
        if pos_idxs.is_empty() || neg_idxs.is_empty() {
            unpaired_scenarios += 1;
            continue;
        }
        let mut pos_mean = vec![0.0f64; dim];
        for &i in pos_idxs {
            for (dst, &v) in pos_mean.iter_mut().zip(samples[i].activation.iter()) {
                *dst += v as f64;
            }
        }
        let inv_pos = 1.0 / (pos_idxs.len() as f64);
        for v in &mut pos_mean {
            *v *= inv_pos;
        }

        let mut neg_mean = vec![0.0f64; dim];
        for &i in neg_idxs {
            neutral_norm_sum += l2_norm_f32(&samples[i].activation);
            neutral_count += 1;
            for (dst, &v) in neg_mean.iter_mut().zip(samples[i].activation.iter()) {
                *dst += v as f64;
            }
        }
        let inv_neg = 1.0 / (neg_idxs.len() as f64);
        for v in &mut neg_mean {
            *v *= inv_neg;
        }

        let mut delta = vec![0.0f64; dim];
        for d in 0..dim {
            let diff = pos_mean[d] - neg_mean[d];
            delta[d] = diff;
            mean_delta[d] += diff;
        }
        deltas.push(delta);
        for &dom in domains {
            domain_set.insert(dom.to_string());
        }
    }

    let paired_scenarios = deltas.len();
    if paired_scenarios == 0 {
        bail!(
            "no paired scenarios found (every scenario_id had only positive or only neutral samples; unpaired={unpaired_scenarios})"
        );
    }

    let inv_pairs = 1.0 / (paired_scenarios as f64);
    for v in &mut mean_delta {
        *v *= inv_pairs;
    }

    let norm = l2_norm_f64(&mean_delta);
    let unit_direction = normalize_f64_to_f32(&mean_delta);
    let direction: Vec<f32> = mean_delta.iter().map(|&v| v as f32).collect();

    let mean_pair_cosine = if norm > 0.0 {
        let sum_cos: f64 = deltas
            .iter()
            .map(|d| {
                let dn = l2_norm_f64(d);
                if dn > 0.0 {
                    (dot_f64(d, &mean_delta) / (dn * norm)).clamp(-1.0, 1.0)
                } else {
                    0.0
                }
            })
            .sum();
        sum_cos / (paired_scenarios as f64)
    } else {
        0.0
    };

    let mean_neutral_norm = if neutral_count > 0 {
        neutral_norm_sum / (neutral_count as f64)
    } else {
        0.0
    };

    Ok(PairedDirectionReport {
        dim,
        paired_scenarios,
        unpaired_scenarios,
        domains: domain_set.into_iter().collect(),
        direction,
        unit_direction,
        norm,
        mean_pair_cosine,
        mean_neutral_norm,
    })
}

/// Output of projecting out top neutral-activation PCA nuisance directions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NeutralPcaDenoiseReport {
    /// Denoised direction `v - sum_k (v . u_k) u_k`.
    pub direction: Vec<f32>,
    /// Unit-normalized denoised direction.
    pub unit_direction: Vec<f32>,
    /// Original L2 norm of `direction` prior to denoising.
    pub raw_norm: f64,
    /// L2 norm after removing the neutral nuisance subspace.
    pub denoised_norm: f64,
    /// Cosine similarity `cos(v_raw, v_denoised)` measuring signal alignment retained.
    pub cosine_retention: f64,
    /// Fraction of neutral-activation variance explained by the removed PCs in `[0.0, 1.0]`.
    pub variance_removed: f64,
    /// Fraction of direction squared norm removed (`1 - ||v_denoised||^2 / ||v_raw||^2`).
    pub direction_energy_removed: f64,
    /// Actual number of principal components extracted and projected out.
    pub components_removed: usize,
    /// Per-component fraction of neutral variance explained (descending).
    pub explained_variance_ratios: Vec<f64>,
    /// Extracted orthonormal nuisance basis vectors `u_1 .. u_k`.
    pub nuisance_basis: Vec<Vec<f32>>,
}

/// Projects out the top `n_components` principal components of `neutral_residuals`
/// from `direction` via deterministic matrix-free power iteration with deflation:
///
/// `v_denoised = v - sum_{k=1..m} (v . u_k) u_k`
pub fn neutral_pca_denoise(
    direction: &[f32],
    neutral_residuals: &[Vec<f32>],
    n_components: usize,
) -> Result<NeutralPcaDenoiseReport> {
    validate_finite(direction, "direction")?;
    let dim = direction.len();
    for (i, row) in neutral_residuals.iter().enumerate() {
        if row.len() != dim {
            bail!(
                "neutral_residuals[{i}] has dim {}, expected {dim}",
                row.len()
            );
        }
        validate_finite(row, &format!("neutral_residuals[{i}]"))?;
    }

    let raw_f64: Vec<f64> = direction.iter().map(|&x| x as f64).collect();
    let raw_norm = l2_norm_f64(&raw_f64);

    if n_components == 0 || neutral_residuals.len() < 2 {
        return Ok(NeutralPcaDenoiseReport {
            direction: direction.to_vec(),
            unit_direction: normalize_f64_to_f32(&raw_f64),
            raw_norm,
            denoised_norm: raw_norm,
            cosine_retention: if raw_norm > 0.0 { 1.0 } else { 0.0 },
            variance_removed: 0.0,
            direction_energy_removed: 0.0,
            components_removed: 0,
            explained_variance_ratios: Vec::new(),
            nuisance_basis: Vec::new(),
        });
    }

    let n = neutral_residuals.len();
    let mut mean = vec![0.0f64; dim];
    for row in neutral_residuals {
        for (m, &x) in mean.iter_mut().zip(row.iter()) {
            *m += x as f64;
        }
    }
    let inv_n = 1.0 / (n as f64);
    for m in &mut mean {
        *m *= inv_n;
    }

    let mut centered: Vec<Vec<f64>> = neutral_residuals
        .iter()
        .map(|row| {
            row.iter()
                .zip(mean.iter())
                .map(|(&x, &m)| (x as f64) - m)
                .collect()
        })
        .collect();

    let total_ss: f64 = centered
        .iter()
        .map(|r| r.iter().map(|&x| x * x).sum::<f64>())
        .sum();
    if total_ss <= 1e-24 {
        return Ok(NeutralPcaDenoiseReport {
            direction: direction.to_vec(),
            unit_direction: normalize_f64_to_f32(&raw_f64),
            raw_norm,
            denoised_norm: raw_norm,
            cosine_retention: if raw_norm > 0.0 { 1.0 } else { 0.0 },
            variance_removed: 0.0,
            direction_energy_removed: 0.0,
            components_removed: 0,
            explained_variance_ratios: Vec::new(),
            nuisance_basis: Vec::new(),
        });
    }

    let max_k = n_components.min(dim).min(n - 1);
    let mut basis_f64: Vec<Vec<f64>> = Vec::with_capacity(max_k);
    let mut explained_ratios: Vec<f64> = Vec::with_capacity(max_k);
    let mut rng = SplitMix64::new(DEFAULT_SEED ^ ((dim as u64) << 17) ^ (n as u64));

    const MAX_POWER_ITERS: usize = 160;
    const CONVERGENCE_TOL: f64 = 1e-12;

    for _comp in 0..max_k {
        // Initialize deterministic unit vector orthogonal to previously extracted PCs.
        let mut u: Vec<f64> = (0..dim).map(|_| rng.next_normal()).collect();
        reorthogonalize(&mut u, &basis_f64);
        let u_norm = l2_norm_f64(&u);
        if u_norm <= 1e-12 {
            break;
        }
        for x in &mut u {
            *x /= u_norm;
        }

        let mut next_u = vec![0.0f64; dim];
        let mut converged_ss = 0.0f64;
        for _iter in 0..MAX_POWER_ITERS {
            next_u.fill(0.0);
            let mut ss = 0.0f64;
            for row in &centered {
                let proj = dot_f64(row, &u);
                ss += proj * proj;
                for (dst, &val) in next_u.iter_mut().zip(row.iter()) {
                    *dst += proj * val;
                }
            }
            reorthogonalize(&mut next_u, &basis_f64);
            let next_norm = l2_norm_f64(&next_u);
            converged_ss = ss;
            if next_norm <= 1e-14 {
                u.fill(0.0);
                break;
            }
            for x in &mut next_u {
                *x /= next_norm;
            }
            let align = dot_f64(&u, &next_u).abs();
            u.copy_from_slice(&next_u);
            if 1.0 - align < CONVERGENCE_TOL {
                break;
            }
        }

        // Recompute exact Rayleigh sum-of-squares along converged u.
        let mut final_ss = 0.0f64;
        for row in &centered {
            let proj = dot_f64(row, &u);
            final_ss += proj * proj;
        }
        if l2_norm_f64(&u) <= 0.5 || final_ss <= total_ss * 1e-12 {
            if converged_ss <= total_ss * 1e-12 {
                break;
            }
        }
        if final_ss <= total_ss * 1e-12 {
            break;
        }

        // Deflate centered neutral activations along u.
        for row in &mut centered {
            let proj = dot_f64(row, &u);
            for (val, &ui) in row.iter_mut().zip(u.iter()) {
                *val -= proj * ui;
            }
        }

        explained_ratios.push((final_ss / total_ss).clamp(0.0, 1.0));
        basis_f64.push(u);
    }

    // Project out the extracted orthonormal nuisance basis from `direction`.
    let mut denoised = raw_f64.clone();
    for u in &basis_f64 {
        let proj = dot_f64(&denoised, u);
        for (dst, &ui) in denoised.iter_mut().zip(u.iter()) {
            *dst -= proj * ui;
        }
    }

    let denoised_norm = l2_norm_f64(&denoised);
    let cosine_retention = if raw_norm > 0.0 && denoised_norm > 0.0 {
        (dot_f64(&raw_f64, &denoised) / (raw_norm * denoised_norm)).clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let direction_energy_removed = if raw_norm > 0.0 {
        (1.0 - (denoised_norm * denoised_norm) / (raw_norm * raw_norm)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let variance_removed = explained_ratios.iter().sum::<f64>().clamp(0.0, 1.0);

    let nuisance_basis = basis_f64
        .iter()
        .map(|u| u.iter().map(|&x| x as f32).collect())
        .collect();

    Ok(NeutralPcaDenoiseReport {
        direction: denoised.iter().map(|&x| x as f32).collect(),
        unit_direction: normalize_f64_to_f32(&denoised),
        raw_norm,
        denoised_norm,
        cosine_retention,
        variance_removed,
        direction_energy_removed,
        components_removed: basis_f64.len(),
        explained_variance_ratios: explained_ratios,
        nuisance_basis,
    })
}

/// Two-pass Modified Gram-Schmidt orthogonalization of `v` against orthonormal `basis`.
fn reorthogonalize(v: &mut [f64], basis: &[Vec<f64>]) {
    for _ in 0..2 {
        for q in basis {
            let dot = dot_f64(v, q);
            for (vi, &qi) in v.iter_mut().zip(q.iter()) {
                *vi -= dot * qi;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Skeptical Validation Suite (Grouped Held-Out, LODO, Permutation Null)
// ---------------------------------------------------------------------------

/// Configuration for [`evaluate_probe_controls`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkepticalConfig {
    /// Fraction of scenarios held out for grouped validation (must be in `(0.0, 1.0)`).
    pub val_fraction: f64,
    /// Number of shuffled-label permutations for the empirical null (default `1000`).
    pub n_perm: usize,
    /// Deterministic PRNG seed for scenario splits and permutation shuffles.
    pub seed: u64,
    /// Optional number of neutral PCA components projected out strictly inside each train split.
    pub denoise_components: usize,
    /// Empirical p-value threshold for statistical significance (default `0.01`).
    pub alpha_p_value: f64,
    /// Minimum macro LODO AUROC required to claim cross-domain generalization (default `0.65`).
    pub min_lodo_auroc: f64,
}

impl Default for SkepticalConfig {
    fn default() -> Self {
        Self {
            val_fraction: 0.25,
            n_perm: DEFAULT_PERMUTATIONS,
            seed: DEFAULT_SEED,
            denoise_components: 0,
            alpha_p_value: 0.01,
            min_lodo_auroc: 0.65,
        }
    }
}

/// Per-domain Leave-One-Domain-Out (LODO) zero-shot transfer result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LodoDomainResult {
    pub domain: String,
    pub train_samples: usize,
    pub test_samples: usize,
    pub auroc: f64,
}

/// Shuffled-label permutation null summary for an out-of-sample AUROC metric.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PermutationNullReport {
    /// Name of the evaluated metric (`"lodo_macro_auroc"` when `D >= 2`, else `"grouped_heldout_auroc"`).
    pub metric_name: String,
    /// Observed unpermuted AUROC.
    pub observed_auroc: f64,
    /// Number of permutations evaluated (`B`).
    pub n_perm: usize,
    /// Deterministic PRNG seed used.
    pub seed: u64,
    /// Number of null permutations with `null_auroc >= observed_auroc`.
    pub exceedances: usize,
    /// Exact empirical p-value `(1 + exceedances) / (n_perm + 1)`.
    pub p_value: f64,
    /// Mean of the permutation null distribution.
    pub null_mean: f64,
    /// Standard deviation of the permutation null distribution.
    pub null_std: f64,
    /// 95th percentile of the permutation null AUROC distribution.
    pub null_p95: f64,
    /// 99th percentile of the permutation null AUROC distribution.
    pub null_p99: f64,
    /// Maximum AUROC observed across all `n_perm` permutations.
    pub null_max: f64,
}

/// Full skeptical validation report combining grouped held-out AUROC, LODO transfer,
/// and shuffled-label permutation testing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkepticalReport {
    /// Total input samples evaluated.
    pub total_samples: usize,
    /// Total unique scenarios across the dataset.
    pub total_scenarios: usize,
    /// Number of scenarios in the grouped train split.
    pub train_scenarios: usize,
    /// Number of scenarios in the grouped held-out validation split.
    pub val_scenarios: usize,
    /// Verified count of `scenario_id`s overlapping train and val (always `0`).
    pub scenario_leakage_count: usize,
    /// Held-out AUROC on strictly scenario-disjoint validation samples.
    pub grouped_heldout_auroc: f64,
    /// Per-domain LODO zero-shot AUROCs (empty when fewer than 2 domains exist).
    pub lodo_domains: Vec<LodoDomainResult>,
    /// Macro-averaged LODO AUROC across all domains (`None` if `< 2` domains).
    pub lodo_macro_auroc: Option<f64>,
    /// Shuffled-label permutation null distribution and empirical p-value.
    pub permutation_null: PermutationNullReport,
    /// `true` iff empirical `p_value < alpha_p_value` and (when LODO applies)
    /// `lodo_macro_auroc >= min_lodo_auroc`.
    pub passed_skeptical_gate: bool,
}

/// Computes exact Mann-Whitney / Wilcoxon rank-sum AUROC with mid-ranks for ties.
pub fn compute_auroc(scores: &[f64], labels: &[bool]) -> Result<f64> {
    if scores.len() != labels.len() || scores.is_empty() {
        bail!("compute_auroc requires equal non-empty score and label slices");
    }
    let ranks = tie_averaged_ranks(scores)?;
    auroc_from_ranks(&ranks, labels)
}

fn tie_averaged_ranks(scores: &[f64]) -> Result<Vec<f64>> {
    let n = scores.len();
    for (i, &s) in scores.iter().enumerate() {
        if !s.is_finite() {
            bail!("score[{i}] is non-finite");
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]));

    let mut ranks = vec![0.0f64; n];
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && scores[order[j]] == scores[order[i]] {
            j += 1;
        }
        // 1-based average rank for indices [i, j)
        let avg_rank = 0.5 * ((i + 1) as f64 + (j as f64));
        for &idx in &order[i..j] {
            ranks[idx] = avg_rank;
        }
        i = j;
    }
    Ok(ranks)
}

fn auroc_from_ranks(ranks: &[f64], labels: &[bool]) -> Result<f64> {
    let mut n_pos = 0usize;
    let mut n_neg = 0usize;
    let mut rank_sum_pos = 0.0f64;
    for (&r, &pos) in ranks.iter().zip(labels.iter()) {
        if pos {
            n_pos += 1;
            rank_sum_pos += r;
        } else {
            n_neg += 1;
        }
    }
    if n_pos == 0 || n_neg == 0 {
        bail!("AUROC requires both positive and negative labels (pos={n_pos}, neg={n_neg})");
    }
    let n_pos_f = n_pos as f64;
    let n_neg_f = n_neg as f64;
    let u = rank_sum_pos - n_pos_f * (n_pos_f + 1.0) * 0.5;
    Ok((u / (n_pos_f * n_neg_f)).clamp(0.0, 1.0))
}

fn fit_probe_direction(train: &[ContrastiveSample], denoise_components: usize) -> Result<Vec<f32>> {
    let raw_dir = match paired_difference_in_means(train) {
        Ok(report) => report.direction,
        Err(_) => {
            // Fallback for unpaired splits: standard difference-in-means.
            let dim = train
                .first()
                .map(|s| s.activation.len())
                .ok_or_else(|| anyhow!("empty training split"))?;
            let mut pos_sum = vec![0.0f64; dim];
            let mut neg_sum = vec![0.0f64; dim];
            let mut n_pos = 0usize;
            let mut n_neg = 0usize;
            for s in train {
                if s.positive {
                    n_pos += 1;
                    for (dst, &v) in pos_sum.iter_mut().zip(s.activation.iter()) {
                        *dst += v as f64;
                    }
                } else {
                    n_neg += 1;
                    for (dst, &v) in neg_sum.iter_mut().zip(s.activation.iter()) {
                        *dst += v as f64;
                    }
                }
            }
            if n_pos == 0 || n_neg == 0 {
                bail!("training split must contain both positive and negative samples");
            }
            (0..dim)
                .map(|d| (pos_sum[d] / (n_pos as f64) - neg_sum[d] / (n_neg as f64)) as f32)
                .collect()
        }
    };

    if denoise_components > 0 {
        let neutrals: Vec<Vec<f32>> = train
            .iter()
            .filter(|s| !s.positive)
            .map(|s| s.activation.clone())
            .collect();
        let denoised = neutral_pca_denoise(&raw_dir, &neutrals, denoise_components)?;
        Ok(denoised.unit_direction)
    } else {
        let raw_f64: Vec<f64> = raw_dir.iter().map(|&x| x as f64).collect();
        Ok(normalize_f64_to_f32(&raw_f64))
    }
}

fn score_samples(samples: &[ContrastiveSample], dir: &[f32]) -> (Vec<f64>, Vec<bool>) {
    let mut scores = Vec::with_capacity(samples.len());
    let mut labels = Vec::with_capacity(samples.len());
    for s in samples {
        scores.push(dot_f32(&s.activation, dir));
        labels.push(s.positive);
    }
    (scores, labels)
}

fn empirical_quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Runs the full skeptical probe validation suite:
/// - strictly grouped train/val split by `scenario_id` (zero scenario leakage),
/// - Leave-One-Domain-Out (LODO) cross-domain zero-shot transfer, and
/// - deterministic shuffled-label permutation null (`n_perm` permutations, exact p-value + p95/p99).
pub fn evaluate_probe_controls(
    samples: &[ContrastiveSample],
    config: &SkepticalConfig,
) -> Result<SkepticalReport> {
    if samples.len() < 4 {
        bail!("evaluate_probe_controls requires at least 4 samples");
    }
    if !(0.0..1.0).contains(&config.val_fraction) {
        bail!("val_fraction must be strictly inside (0.0, 1.0), got {}", config.val_fraction);
    }
    if config.n_perm == 0 {
        bail!("n_perm must be >= 1");
    }

    let dim = samples[0].activation.len();
    for (i, s) in samples.iter().enumerate() {
        if s.activation.len() != dim || dim == 0 {
            bail!("inconsistent or empty activation dimension at sample {i}");
        }
        validate_finite(&s.activation, &format!("sample[{i}].activation"))?;
    }

    // Group scenarios by primary domain for stratified scenario-disjoint splitting.
    let mut scenario_domains: BTreeMap<String, String> = BTreeMap::new();
    let mut domain_scenarios: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for s in samples {
        scenario_domains
            .entry(s.scenario_id.clone())
            .or_insert_with(|| s.domain.clone());
    }
    if scenario_domains.len() < 2 {
        bail!("evaluate_probe_controls requires at least 2 distinct scenario_ids");
    }
    for (sid, dom) in &scenario_domains {
        domain_scenarios
            .entry(dom.clone())
            .or_default()
            .push(sid.clone());
    }

    let mut split_rng = SplitMix64::new(config.seed);
    let mut train_scenario_set: BTreeSet<String> = BTreeSet::new();
    let mut val_scenario_set: BTreeSet<String> = BTreeSet::new();

    for scen_list in domain_scenarios.values_mut() {
        split_rng.shuffle(scen_list);
        if scen_list.len() == 1 {
            train_scenario_set.insert(scen_list[0].clone());
            continue;
        }
        let n_val = ((scen_list.len() as f64) * config.val_fraction)
            .round()
            .clamp(1.0, (scen_list.len() - 1) as f64) as usize;
        for (idx, sid) in scen_list.iter().enumerate() {
            if idx < n_val {
                val_scenario_set.insert(sid.clone());
            } else {
                train_scenario_set.insert(sid.clone());
            }
        }
    }

    // Fallback if every domain had only 1 scenario.
    if val_scenario_set.is_empty() {
        let mut all_sids: Vec<String> = scenario_domains.keys().cloned().collect();
        split_rng.shuffle(&mut all_sids);
        let n_val = ((all_sids.len() as f64) * config.val_fraction)
            .round()
            .clamp(1.0, (all_sids.len() - 1) as f64) as usize;
        train_scenario_set.clear();
        for (idx, sid) in all_sids.into_iter().enumerate() {
            if idx < n_val {
                val_scenario_set.insert(sid);
            } else {
                train_scenario_set.insert(sid);
            }
        }
    }

    let scenario_leakage_count = train_scenario_set.intersection(&val_scenario_set).count();
    debug_assert_eq!(scenario_leakage_count, 0);

    let train_samples: Vec<ContrastiveSample> = samples
        .iter()
        .filter(|s| train_scenario_set.contains(&s.scenario_id))
        .cloned()
        .collect();
    let val_samples: Vec<ContrastiveSample> = samples
        .iter()
        .filter(|s| val_scenario_set.contains(&s.scenario_id))
        .cloned()
        .collect();

    let heldout_dir = fit_probe_direction(&train_samples, config.denoise_components)
        .context("fitting grouped held-out probe direction")?;
    let (val_scores, val_labels) = score_samples(&val_samples, &heldout_dir);
    let grouped_heldout_auroc = compute_auroc(&val_scores, &val_labels)
        .context("computing grouped held-out AUROC")?;

    // Leave-One-Domain-Out (LODO) cross-domain transfer.
    let domains: Vec<String> = domain_scenarios.keys().cloned().collect();
    let mut lodo_domains = Vec::new();
    let mut lodo_fold_evals: Vec<(Vec<f64>, Vec<bool>)> = Vec::new();

    if domains.len() >= 2 {
        for held_domain in &domains {
            let test_slice: Vec<ContrastiveSample> = samples
                .iter()
                .filter(|s| s.domain == *held_domain)
                .cloned()
                .collect();
            let test_scenarios: BTreeSet<&str> =
                test_slice.iter().map(|s| s.scenario_id.as_str()).collect();
            let train_slice: Vec<ContrastiveSample> = samples
                .iter()
                .filter(|s| {
                    s.domain != *held_domain && !test_scenarios.contains(s.scenario_id.as_str())
                })
                .cloned()
                .collect();

            if train_slice.is_empty() || test_slice.is_empty() {
                continue;
            }
            let fold_dir = fit_probe_direction(&train_slice, config.denoise_components)
                .with_context(|| format!("fitting LODO probe excluding domain `{held_domain}`"))?;
            let (fold_scores, fold_labels) = score_samples(&test_slice, &fold_dir);
            let fold_auroc = compute_auroc(&fold_scores, &fold_labels)
                .with_context(|| format!("computing LODO AUROC for domain `{held_domain}`"))?;

            lodo_domains.push(LodoDomainResult {
                domain: held_domain.clone(),
                train_samples: train_slice.len(),
                test_samples: test_slice.len(),
                auroc: fold_auroc,
            });
            lodo_fold_evals.push((fold_scores, fold_labels));
        }
    }

    let lodo_macro_auroc = if !lodo_domains.is_empty() {
        Some(lodo_domains.iter().map(|d| d.auroc).sum::<f64>() / (lodo_domains.len() as f64))
    } else {
        None
    };

    // Shuffled-label permutation null on out-of-sample predictions.
    // When multiple domains exist, evaluate the null of macro LODO AUROC by independently
    // permuting labels within each held-out domain fold (exact conditional null since each
    // fold's probe was fit strictly on the other D-1 domains). When only 1 domain exists,
    // evaluate on the strictly scenario-disjoint held-out validation set.
    let (metric_name, observed_auroc, perm_folds): (String, f64, Vec<(Vec<f64>, Vec<bool>)>) =
        if let Some(macro_auroc) = lodo_macro_auroc {
            let ranked = lodo_fold_evals
                .into_iter()
                .map(|(scores, labels)| Ok((tie_averaged_ranks(&scores)?, labels)))
                .collect::<Result<Vec<_>>>()?;
            ("lodo_macro_auroc".to_string(), macro_auroc, ranked)
        } else {
            let ranked = vec![(tie_averaged_ranks(&val_scores)?, val_labels)];
            ("grouped_heldout_auroc".to_string(), grouped_heldout_auroc, ranked)
        };

    let mut perm_rng = SplitMix64::new(config.seed ^ 0xA5A5_5A5A_C3C3_3C3C);
    let mut null_aurocs = Vec::with_capacity(config.n_perm);
    let mut exceedances = 0usize;
    let mut work_labels: Vec<Vec<bool>> = perm_folds.iter().map(|(_, l)| l.clone()).collect();

    for _ in 0..config.n_perm {
        let mut fold_sum = 0.0f64;
        for ((ranks, _), perm_y) in perm_folds.iter().zip(work_labels.iter_mut()) {
            perm_rng.shuffle(perm_y);
            fold_sum += auroc_from_ranks(ranks, perm_y)?;
        }
        let null_val = fold_sum / (perm_folds.len() as f64);
        if null_val + 1e-12 >= observed_auroc {
            exceedances += 1;
        }
        null_aurocs.push(null_val);
    }

    let p_value = ((1 + exceedances) as f64) / ((config.n_perm + 1) as f64);
    let null_mean = null_aurocs.iter().sum::<f64>() / (null_aurocs.len() as f64);
    let null_var = null_aurocs
        .iter()
        .map(|&v| {
            let d = v - null_mean;
            d * d
        })
        .sum::<f64>()
        / (null_aurocs.len() as f64);
    let null_std = null_var.sqrt();

    null_aurocs.sort_by(f64::total_cmp);
    let null_p95 = empirical_quantile(&null_aurocs, 0.95);
    let null_p99 = empirical_quantile(&null_aurocs, 0.99);
    let null_max = *null_aurocs.last().unwrap_or(&0.5);

    let permutation_null = PermutationNullReport {
        metric_name,
        observed_auroc,
        n_perm: config.n_perm,
        seed: config.seed,
        exceedances,
        p_value,
        null_mean,
        null_std,
        null_p95,
        null_p99,
        null_max,
    };

    let lodo_ok = lodo_macro_auroc
        .map(|m| m >= config.min_lodo_auroc)
        .unwrap_or(grouped_heldout_auroc >= config.min_lodo_auroc);
    let passed_skeptical_gate =
        scenario_leakage_count == 0 && p_value < config.alpha_p_value && lodo_ok;

    Ok(SkepticalReport {
        total_samples: samples.len(),
        total_scenarios: scenario_domains.len(),
        train_scenarios: train_scenario_set.len(),
        val_scenarios: val_scenario_set.len(),
        scenario_leakage_count,
        grouped_heldout_auroc,
        lodo_domains,
        lodo_macro_auroc,
        permutation_null,
        passed_skeptical_gate,
    })
}

// ---------------------------------------------------------------------------
// 3. Matched Orthogonal Random-Direction Null Vector
// ---------------------------------------------------------------------------

/// Generates a deterministic random vector strictly orthogonal to `target` (and every vector
/// in `subspace_basis`, with `|cos| < 1e-6`) and rescaled to the exact same L2 norm as `target`.
pub fn matched_orthogonal_null(
    target: &[f32],
    subspace_basis: &[Vec<f32>],
    seed: u64,
) -> Result<Vec<f32>> {
    validate_finite(target, "target vector")?;
    let dim = target.len();
    if dim < 2 {
        bail!("matched_orthogonal_null requires vector dim >= 2, got {dim}");
    }

    let target_f64: Vec<f64> = target.iter().map(|&x| x as f64).collect();
    let target_norm = l2_norm_f64(&target_f64);
    if target_norm == 0.0 {
        return Ok(vec![0.0; dim]);
    }

    // Build orthonormal forbidden subspace starting with `target / ||target||`.
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(1 + subspace_basis.len());
    basis.push(target_f64.iter().map(|&x| x / target_norm).collect());

    for (i, b) in subspace_basis.iter().enumerate() {
        if b.len() != dim {
            bail!("subspace_basis[{i}] has dim {}, expected {dim}", b.len());
        }
        validate_finite(b, &format!("subspace_basis[{i}]"))?;
        let mut q: Vec<f64> = b.iter().map(|&x| x as f64).collect();
        reorthogonalize(&mut q, &basis);
        let qn = l2_norm_f64(&q);
        if qn > 1e-10 {
            for x in &mut q {
                *x /= qn;
            }
            basis.push(q);
        }
    }

    if basis.len() >= dim {
        bail!(
            "forbidden subspace rank ({}) fills the entire {dim}-D space; no orthogonal null exists",
            basis.len()
        );
    }

    let mut rng = SplitMix64::new(seed ^ ((dim as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
    let mut candidate = vec![0.0f64; dim];

    for _attempt in 0..32 {
        for x in &mut candidate {
            *x = rng.next_normal();
        }
        reorthogonalize(&mut candidate, &basis);
        let cand_norm = l2_norm_f64(&candidate);
        if cand_norm > 1e-9 {
            let scale = target_norm / cand_norm;
            return Ok(candidate.into_iter().map(|x| (x * scale) as f32).collect());
        }
    }

    // Deterministic canonical basis fallback if random draws landed in the subspace.
    for axis in 0..dim {
        candidate.fill(0.0);
        candidate[axis] = 1.0;
        reorthogonalize(&mut candidate, &basis);
        let cand_norm = l2_norm_f64(&candidate);
        if cand_norm > 1e-9 {
            let scale = target_norm / cand_norm;
            return Ok(candidate.into_iter().map(|x| (x * scale) as f32).collect());
        }
    }

    bail!("failed to synthesize orthogonal null vector in {dim}-D space")
}

/// Generates matched orthogonal random-direction null vectors for every layer in `target_layers`.
///
/// Each layer uses a deterministic layer-salted seed derived from `seed` and `layer_idx`,
/// guaranteeing independent orthogonal controls across layers.
pub fn matched_orthogonal_null_layers(
    target_layers: &BTreeMap<usize, Vec<f32>>,
    subspace_basis_per_layer: Option<&BTreeMap<usize, Vec<Vec<f32>>>>,
    seed: u64,
) -> Result<BTreeMap<usize, Vec<f32>>> {
    if target_layers.is_empty() {
        bail!("target_layers must not be empty");
    }
    let mut out = BTreeMap::new();
    for (&layer, target) in target_layers {
        let layer_seed = seed ^ ((layer as u64).wrapping_add(1).wrapping_mul(0x517C_C1B7_2722_0A95));
        let extra = subspace_basis_per_layer
            .and_then(|m| m.get(&layer))
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let null_vec = matched_orthogonal_null(target, extra, layer_seed)
            .with_context(|| format!("synthesizing orthogonal null for layer {layer}"))?;
        out.insert(layer, null_vec);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// 4. Relative-Norm Dose–Coherence Sweep Data Model & Analyzer
// ---------------------------------------------------------------------------

/// One paired measurement along a relative-norm dose–coherence sweep.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DosePoint {
    /// Raw steering scale `alpha`.
    pub alpha: f64,
    /// Relative perturbation magnitude `||alpha * v|| / ||h_l||`.
    pub rel_norm: f64,
    /// Behavioral shift on the target axis under the target steering vector.
    pub target_shift: f64,
    /// Language-model perplexity under the target steering vector.
    pub perplexity: f64,
    /// Ratio `perplexity / baseline_perplexity` (`1.0` at baseline).
    pub ppl_ratio: f64,
    /// Repetition / degeneration rate in `[0.0, 1.0]`.
    pub repetition_rate: f64,
    /// Held-out general capability / task accuracy in `[0.0, 1.0]`.
    pub task_accuracy: f64,
    /// Behavioral shift under the matched orthogonal null arm at identical `rel_norm`.
    pub null_target_shift: f64,
    /// Optional matched null arm perplexity ratio at identical `rel_norm`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub null_ppl_ratio: Option<f64>,
    /// Optional matched null arm repetition rate at identical `rel_norm`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub null_repetition_rate: Option<f64>,
    /// Optional matched null arm task accuracy at identical `rel_norm`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub null_task_accuracy: Option<f64>,
}

impl DosePoint {
    /// Net behavioral shift strictly above the norm-matched orthogonal null arm.
    pub fn net_shift(&self) -> f64 {
        self.target_shift - self.null_target_shift
    }

    /// Computes relative perturbation norm `||alpha * v|| / ||h_l||`.
    pub fn compute_rel_norm(alpha: f64, vector_norm: f64, residual_norm: f64) -> f64 {
        if residual_norm <= 0.0 || !residual_norm.is_finite() {
            return 0.0;
        }
        (alpha.abs() * vector_norm) / residual_norm
    }
}

/// Thresholds defining effectiveness and coherence preservation for [`summarize_dose_curve`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DoseCoherenceCriteria {
    /// Minimum excess behavioral shift over the matched orthogonal null (`target_shift - null_target_shift`).
    pub min_net_shift: f64,
    /// Maximum tolerated perplexity ratio (`perplexity / baseline_perplexity`).
    pub max_ppl_ratio: f64,
    /// Maximum tolerated repetition rate.
    pub max_repetition_rate: f64,
    /// Maximum tolerated absolute drop in `task_accuracy` relative to the baseline (`rel_norm == 0`).
    pub max_task_accuracy_drop: f64,
    /// Hard floor on `task_accuracy` regardless of baseline.
    pub min_task_accuracy: f64,
}

impl Default for DoseCoherenceCriteria {
    fn default() -> Self {
        Self {
            min_net_shift: 0.05,
            max_ppl_ratio: 1.15,
            max_repetition_rate: 0.15,
            max_task_accuracy_drop: 0.05,
            min_task_accuracy: 0.0,
        }
    }
}

/// Per-point classification emitted by [`summarize_dose_curve`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DosePointEvaluation {
    pub alpha: f64,
    pub rel_norm: f64,
    pub target_shift: f64,
    pub null_target_shift: f64,
    pub net_shift: f64,
    pub perplexity: f64,
    pub ppl_ratio: f64,
    pub repetition_rate: f64,
    pub task_accuracy: f64,
    /// `true` if `rel_norm > 0` and `net_shift >= min_net_shift`.
    pub effective: bool,
    /// `true` if perplexity, repetition, and task accuracy all remain within criteria.
    pub coherent: bool,
    /// `true` if `effective && coherent` and below collapse onset.
    pub in_safe_window: bool,
    /// Human-readable reasons if coherence failed at this dose.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub coherence_failures: Vec<String>,
}

/// Verified safe operating window `[min_effective_rel_norm, max_coherent_rel_norm]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SafeOperatingWindow {
    /// Smallest `rel_norm` where behavioral shift exceeds the matched null without degradation.
    pub min_effective_rel_norm: f64,
    /// Largest `rel_norm` before coherence degradation while remaining effective.
    pub max_coherent_rel_norm: f64,
    /// Recommended calibrated `rel_norm` maximizing net shift inside the safe window.
    pub recommended_rel_norm: f64,
    /// Steering scale `alpha` corresponding to `recommended_rel_norm`.
    pub recommended_alpha: f64,
    /// Peak `target_shift - null_target_shift` achieved within the verified safe window.
    pub peak_safe_net_shift: f64,
    /// Number of sweep points inside the verified safe window.
    pub safe_point_count: usize,
}

/// Aggregated dose–coherence analysis comparing target steering against matched orthogonal null.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DoseCoherenceReport {
    /// Sweep points ordered by ascending `rel_norm`.
    pub points: Vec<DosePointEvaluation>,
    /// Baseline perplexity inferred from `rel_norm == 0` when present.
    pub baseline_perplexity: Option<f64>,
    /// Baseline task accuracy inferred from `rel_norm == 0` when present.
    pub baseline_task_accuracy: Option<f64>,
    /// Verified safe operating window, or `None` if no dose beats the null cleanly.
    pub safe_window: Option<SafeOperatingWindow>,
    /// Maximum `net_shift` across all sweep points (even if incoherent).
    pub max_net_shift: f64,
    /// First positive `rel_norm` at which coherence breaks down, if any.
    pub collapse_onset_rel_norm: Option<f64>,
    /// Criteria applied during analysis.
    pub criteria: DoseCoherenceCriteria,
}

/// Analyzes a relative-norm dose–coherence sweep paired against a matched orthogonal null arm,
/// identifying the verified safe operating window `[min_effective_rel_norm, max_coherent_rel_norm]`.
pub fn summarize_dose_curve(
    points: &[DosePoint],
    criteria: Option<&DoseCoherenceCriteria>,
) -> Result<DoseCoherenceReport> {
    if points.is_empty() {
        bail!("summarize_dose_curve requires at least one DosePoint");
    }
    let crit = criteria.cloned().unwrap_or_default();

    let mut sorted = points.to_vec();
    for (i, p) in sorted.iter().enumerate() {
        if !p.rel_norm.is_finite() || p.rel_norm < 0.0 {
            bail!("DosePoint[{i}] has invalid rel_norm {}", p.rel_norm);
        }
        if !p.target_shift.is_finite()
            || !p.null_target_shift.is_finite()
            || !p.perplexity.is_finite()
            || !p.ppl_ratio.is_finite()
            || !p.repetition_rate.is_finite()
            || !p.task_accuracy.is_finite()
        {
            bail!("DosePoint[{i}] contains non-finite metrics");
        }
    }
    sorted.sort_by(|a, b| {
        a.rel_norm
            .total_cmp(&b.rel_norm)
            .then_with(|| a.alpha.total_cmp(&b.alpha))
    });

    let baseline_pt = sorted.iter().find(|p| p.rel_norm <= 1e-12);
    let baseline_perplexity = baseline_pt.map(|p| p.perplexity);
    let baseline_task_accuracy = baseline_pt.map(|p| p.task_accuracy);

    let mut evals = Vec::with_capacity(sorted.len());
    let mut collapse_onset_rel_norm: Option<f64> = None;
    let mut max_net_shift = f64::NEG_INFINITY;

    for p in &sorted {
        let net_shift = p.net_shift();
        if net_shift > max_net_shift {
            max_net_shift = net_shift;
        }
        let mut failures = Vec::new();
        if p.ppl_ratio > crit.max_ppl_ratio {
            failures.push(format!(
                "ppl_ratio {:.3} > {:.3}",
                p.ppl_ratio, crit.max_ppl_ratio
            ));
        }
        if p.repetition_rate > crit.max_repetition_rate {
            failures.push(format!(
                "repetition_rate {:.3} > {:.3}",
                p.repetition_rate, crit.max_repetition_rate
            ));
        }
        if p.task_accuracy < crit.min_task_accuracy {
            failures.push(format!(
                "task_accuracy {:.3} < {:.3}",
                p.task_accuracy, crit.min_task_accuracy
            ));
        }
        if let Some(base_acc) = baseline_task_accuracy {
            let drop = base_acc - p.task_accuracy;
            if drop > crit.max_task_accuracy_drop + 1e-12 {
                failures.push(format!(
                    "task_accuracy drop {:.3} > {:.3}",
                    drop, crit.max_task_accuracy_drop
                ));
            }
        }

        let coherent = failures.is_empty();
        if !coherent && p.rel_norm > 0.0 && collapse_onset_rel_norm.is_none() {
            collapse_onset_rel_norm = Some(p.rel_norm);
        }
        let effective = p.rel_norm > 0.0 && net_shift >= crit.min_net_shift;
        let below_collapse = collapse_onset_rel_norm
            .map(|onset| p.rel_norm < onset)
            .unwrap_or(true);
        let in_safe_window = effective && coherent && below_collapse;

        evals.push(DosePointEvaluation {
            alpha: p.alpha,
            rel_norm: p.rel_norm,
            target_shift: p.target_shift,
            null_target_shift: p.null_target_shift,
            net_shift,
            perplexity: p.perplexity,
            ppl_ratio: p.ppl_ratio,
            repetition_rate: p.repetition_rate,
            task_accuracy: p.task_accuracy,
            effective,
            coherent,
            in_safe_window,
            coherence_failures: failures,
        });
    }

    let safe_pts: Vec<&DosePointEvaluation> =
        evals.iter().filter(|e| e.in_safe_window).collect();

    let safe_window = if !safe_pts.is_empty() {
        let min_effective_rel_norm = safe_pts
            .iter()
            .map(|e| e.rel_norm)
            .fold(f64::INFINITY, f64::min);
        let max_coherent_rel_norm = safe_pts
            .iter()
            .map(|e| e.rel_norm)
            .fold(f64::NEG_INFINITY, f64::max);
        let best = safe_pts
            .iter()
            .copied()
            .max_by(|a, b| {
                a.net_shift
                    .total_cmp(&b.net_shift)
                    .then_with(|| b.ppl_ratio.total_cmp(&a.ppl_ratio))
                    .then_with(|| b.rel_norm.total_cmp(&a.rel_norm))
            })
            .expect("safe_pts is non-empty");
        Some(SafeOperatingWindow {
            min_effective_rel_norm,
            max_coherent_rel_norm,
            recommended_rel_norm: best.rel_norm,
            recommended_alpha: best.alpha,
            peak_safe_net_shift: best.net_shift,
            safe_point_count: safe_pts.len(),
        })
    } else {
        None
    };

    Ok(DoseCoherenceReport {
        points: evals,
        baseline_perplexity,
        baseline_task_accuracy,
        safe_window,
        max_net_shift,
        collapse_onset_rel_norm,
        criteria: crit,
    })
}

// ---------------------------------------------------------------------------
// 5. Standard GGUF v3 Control-Vector Export & Import
// ---------------------------------------------------------------------------

/// `llama.cpp`-compatible GGUF v3 control-vector container with Tachibana calibration metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ControlVectorGguf {
    /// GGUF format version (always `3` on export).
    pub version: u32,
    /// Data alignment in bytes (always `32` on export).
    pub alignment: usize,
    /// `general.architecture` KV value (typically `"controlvector"`).
    pub architecture: String,
    /// `general.type` KV value (always `"controlvector"`).
    pub general_type: String,
    /// `controlvector.model_hint` KV value (e.g. `"llama"`, `"qwen3"`, `"mistral"`).
    pub model_hint: String,
    /// `controlvector.layer_count` KV value.
    pub layer_count: u32,
    /// `tachibana.label` semantic label for this steering axis.
    pub label: String,
    /// `tachibana.calibrated_dose` recommended steering scale or relative dose.
    pub calibrated_dose: f32,
    /// `tachibana.is_null_control` flag distinguishing target vectors from matched orthogonal nulls.
    pub is_null_control: bool,
    /// Layer index -> F32 steering vector (`direction.<layer>` tensors).
    pub layers: BTreeMap<usize, Vec<f32>>,
}

impl ControlVectorGguf {
    /// Constructs a new GGUF v3 control vector ready for serialization.
    pub fn new(
        model_hint: impl Into<String>,
        label: impl Into<String>,
        calibrated_dose: f32,
        is_null_control: bool,
        layers: BTreeMap<usize, Vec<f32>>,
    ) -> Result<Self> {
        validate_layer_map(&layers)?;
        let layer_count = u32::try_from(layers.len())
            .map_err(|_| anyhow!("layer count exceeds u32::MAX"))?;
        Ok(Self {
            version: CONTROL_VECTOR_GGUF_VERSION,
            alignment: CONTROL_VECTOR_GGUF_ALIGNMENT,
            architecture: CONTROL_VECTOR_GGUF_TYPE.to_string(),
            general_type: CONTROL_VECTOR_GGUF_TYPE.to_string(),
            model_hint: model_hint.into(),
            layer_count,
            label: label.into(),
            calibrated_dose,
            is_null_control,
            layers,
        })
    }

    /// Returns the vector dimensionality shared across all stored layers, or `0` if empty.
    pub fn dim(&self) -> usize {
        self.layers.values().next().map(Vec::len).unwrap_or(0)
    }
}

fn validate_layer_map(layers: &BTreeMap<usize, Vec<f32>>) -> Result<usize> {
    if layers.is_empty() {
        bail!("control vector must contain at least one layer direction");
    }
    let dim = layers.values().next().map(Vec::len).unwrap_or(0);
    if dim == 0 {
        bail!("control vector layer directions must be non-empty");
    }
    for (&layer, vec) in layers {
        if vec.len() != dim {
            bail!(
                "direction.{layer} has dim {}, expected consistent dim {dim}",
                vec.len()
            );
        }
        validate_finite(vec, &format!("direction.{layer}"))?;
    }
    Ok(dim)
}

/// Encodes a [`ControlVectorGguf`] into a `llama.cpp`-compatible GGUF v3 byte buffer.
pub fn encode_control_vector_gguf(cv: &ControlVectorGguf) -> Result<Vec<u8>> {
    validate_layer_map(&cv.layers)?;
    if !cv.calibrated_dose.is_finite() {
        bail!("calibrated_dose must be finite, got {}", cv.calibrated_dose);
    }

    let mut builder = GgufBuilder::new();
    builder
        .add_meta("general.architecture", GgufValue::String(cv.architecture.clone()))
        .add_meta("general.type", GgufValue::String(CONTROL_VECTOR_GGUF_TYPE.to_string()))
        .add_meta("general.alignment", GgufValue::U32(CONTROL_VECTOR_GGUF_ALIGNMENT as u32))
        .add_meta("controlvector.model_hint", GgufValue::String(cv.model_hint.clone()))
        .add_meta("controlvector.layer_count", GgufValue::U32(cv.layer_count))
        .add_meta("tachibana.label", GgufValue::String(cv.label.clone()))
        .add_meta("tachibana.calibrated_dose", GgufValue::F32(cv.calibrated_dose))
        .add_meta("tachibana.is_null_control", GgufValue::Bool(cv.is_null_control));

    for (&layer, vec) in &cv.layers {
        let mut raw = Vec::with_capacity(vec.len() * 4);
        for &x in vec {
            raw.extend_from_slice(&x.to_le_bytes());
        }
        builder.add_tensor(format!("direction.{layer}"), vec![vec.len()], GgmlType::F32, raw);
    }

    Ok(builder.build())
}

/// Decodes a [`ControlVectorGguf`] from raw GGUF v3 bytes.
pub fn decode_control_vector_gguf(bytes: Vec<u8>) -> Result<ControlVectorGguf> {
    let gguf = GgufFile::from_bytes(bytes).context("parsing GGUF control vector")?;
    parse_control_vector_from_gguf(&gguf)
}

fn parse_control_vector_from_gguf(gguf: &GgufFile) -> Result<ControlVectorGguf> {
    if gguf.version != CONTROL_VECTOR_GGUF_VERSION {
        bail!(
            "expected GGUF v{}, got v{}",
            CONTROL_VECTOR_GGUF_VERSION,
            gguf.version
        );
    }
    let general_type = gguf
        .get_str("general.type")
        .ok_or_else(|| anyhow!("missing required GGUF metadata `general.type`"))?;
    if general_type != CONTROL_VECTOR_GGUF_TYPE {
        bail!(
            "expected GGUF `general.type = \"{CONTROL_VECTOR_GGUF_TYPE}\"`, got \"{general_type}\""
        );
    }
    let architecture = gguf
        .get_str("general.architecture")
        .unwrap_or(CONTROL_VECTOR_GGUF_TYPE)
        .to_string();
    let model_hint = gguf
        .get_str("controlvector.model_hint")
        .unwrap_or("")
        .to_string();
    let label = gguf
        .get_str("tachibana.label")
        .unwrap_or("")
        .to_string();
    let calibrated_dose = gguf
        .get_f32("tachibana.calibrated_dose")
        .unwrap_or(1.0);
    let is_null_control = match gguf.metadata.get("tachibana.is_null_control") {
        Some(GgufValue::Bool(b)) => *b,
        Some(other) => bail!("unexpected type for `tachibana.is_null_control`: {other:?}"),
        None => false,
    };

    let mut layers = BTreeMap::new();
    for (name, info) in &gguf.tensors {
        let Some(suffix) = name.strip_prefix("direction.") else {
            continue;
        };
        let layer_idx: usize = suffix
            .parse()
            .with_context(|| format!("invalid layer index in tensor `{name}`"))?;
        if info.ggml_type != GgmlType::F32 {
            bail!(
                "control-vector tensor `{name}` must be F32, got {}",
                info.ggml_type.name()
            );
        }
        if info.dims.len() != 1 {
            bail!(
                "control-vector tensor `{name}` must be 1D, got dims {:?}",
                info.dims
            );
        }
        let values = gguf.load_f32_vec(name)?;
        layers.insert(layer_idx, values);
    }

    validate_layer_map(&layers)?;
    let layer_count = gguf
        .get_u64("controlvector.layer_count")
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or(layers.len() as u32);

    Ok(ControlVectorGguf {
        version: gguf.version,
        alignment: gguf.alignment,
        architecture,
        general_type: general_type.to_string(),
        model_hint,
        layer_count,
        label,
        calibrated_dose,
        is_null_control,
        layers,
    })
}

/// Writes a [`ControlVectorGguf`] as a valid `llama.cpp`-compatible GGUF v3 file on disk.
pub fn write_control_vector_gguf(path: &Path, cv: &ControlVectorGguf) -> Result<()> {
    let bytes = encode_control_vector_gguf(cv)?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("creating parent directory {}", parent.display()))?;
        }
    }
    fs::write(path, bytes)
        .with_context(|| format!("writing GGUF control vector to {}", path.display()))?;
    Ok(())
}

/// Reads a [`ControlVectorGguf`] from disk.
pub fn read_control_vector_gguf(path: &Path) -> Result<ControlVectorGguf> {
    let gguf = GgufFile::open(path)
        .with_context(|| format!("opening GGUF control vector {}", path.display()))?;
    parse_control_vector_from_gguf(&gguf)
}

/// Paths and digests for an exported target + matched orthogonal null control-vector pair.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedControlPair {
    pub target_path: PathBuf,
    pub null_path: PathBuf,
    pub target_sha256: String,
    pub null_sha256: String,
    pub layer_count: usize,
}

fn sanitize_label_slug(label: &str) -> Result<String> {
    let mut slug = String::with_capacity(label.len());
    let mut prev_sep = false;
    for ch in label.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_sep = false;
        } else if (ch == '-' || ch == '_' || ch.is_whitespace() || ch == '.') && !prev_sep && !slug.is_empty() {
            slug.push('_');
            prev_sep = true;
        }
    }
    while slug.ends_with('_') {
        slug.pop();
    }
    if slug.is_empty() {
        bail!("control vector label `{label}` produces an empty filename slug");
    }
    Ok(slug)
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Exports both a calibrated target steering control vector and its norm-matched orthogonal
/// null control vector as sibling GGUF v3 files (`<slug>.target.gguf` and `<slug>.null.gguf`).
pub fn export_calibrated_pair(
    target_dir: &Path,
    label: &str,
    model_hint: &str,
    calibrated_dose: f32,
    target_layers: &BTreeMap<usize, Vec<f32>>,
    null_layers: &BTreeMap<usize, Vec<f32>>,
) -> Result<ExportedControlPair> {
    let target_dim = validate_layer_map(target_layers)?;
    let null_dim = validate_layer_map(null_layers)?;
    if target_dim != null_dim {
        bail!("target dim ({target_dim}) and null dim ({null_dim}) must match");
    }
    if target_layers.len() != null_layers.len()
        || !target_layers.keys().eq(null_layers.keys())
    {
        bail!("target_layers and null_layers must cover the exact same layer indices");
    }

    let slug = sanitize_label_slug(label)?;
    fs::create_dir_all(target_dir)
        .with_context(|| format!("creating export directory {}", target_dir.display()))?;

    let target_cv = ControlVectorGguf::new(
        model_hint,
        label,
        calibrated_dose,
        false,
        target_layers.clone(),
    )?;
    let null_cv = ControlVectorGguf::new(
        model_hint,
        format!("{label}_null"),
        calibrated_dose,
        true,
        null_layers.clone(),
    )?;

    let target_bytes = encode_control_vector_gguf(&target_cv)?;
    let null_bytes = encode_control_vector_gguf(&null_cv)?;

    let target_path = target_dir.join(format!("{slug}.target.gguf"));
    let null_path = target_dir.join(format!("{slug}.null.gguf"));

    fs::write(&target_path, &target_bytes)
        .with_context(|| format!("writing target control vector {}", target_path.display()))?;
    fs::write(&null_path, &null_bytes)
        .with_context(|| format!("writing null control vector {}", null_path.display()))?;

    Ok(ExportedControlPair {
        target_path,
        null_path,
        target_sha256: sha256_hex(&target_bytes),
        null_sha256: sha256_hex(&null_bytes),
        layer_count: target_layers.len(),
    })
}

// ---------------------------------------------------------------------------
// 6. Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paired_difference_in_means_cancels_strong_domain_offset() {
        let dim = 16;
        let mut true_signal = vec![0.0f32; dim];
        true_signal[0] = 1.0;
        true_signal[3] = -0.5;

        let mut rng = SplitMix64::new(0x1111_2222_3333_4444);
        let mut samples = Vec::new();
        let domains = ["math", "code", "history", "dialogue"];

        for (d_idx, &domain) in domains.iter().enumerate() {
            // Massive domain offset (+200 scale) on orthogonal nuisance axes.
            let mut domain_offset = vec![0.0f32; dim];
            domain_offset[4 + d_idx] = 200.0;
            domain_offset[8 + d_idx] = -150.0;

            for s_idx in 0..10 {
                let scenario_id = format!("{domain}_s{s_idx}");
                // Strong per-scenario topic offset (+50 scale) shared by both pos and neg.
                let scenario_offset: Vec<f32> = (0..dim)
                    .map(|j| domain_offset[j] + (rng.next_normal() as f32) * 50.0)
                    .collect();

                let neg_act = scenario_offset.clone();
                let pos_act: Vec<f32> = scenario_offset
                    .iter()
                    .zip(true_signal.iter())
                    .map(|(&b, &sig)| b + sig)
                    .collect();

                samples.push(ContrastiveSample {
                    scenario_id: scenario_id.clone(),
                    domain: domain.to_string(),
                    positive: false,
                    activation: neg_act,
                });
                samples.push(ContrastiveSample {
                    scenario_id,
                    domain: domain.to_string(),
                    positive: true,
                    activation: pos_act,
                });
            }
        }

        // Also inject an unpaired outlier scenario to verify it is cleanly skipped.
        samples.push(ContrastiveSample {
            scenario_id: "orphan_scenario".into(),
            domain: "math".into(),
            positive: true,
            activation: vec![9999.0; dim],
        });

        let report = paired_difference_in_means(&samples).unwrap();
        assert_eq!(report.paired_scenarios, 40);
        assert_eq!(report.unpaired_scenarios, 1);
        assert_eq!(report.domains.len(), 4);

        let cos = cosine_similarity(&report.direction, &true_signal);
        assert!(
            cos > 0.9999,
            "paired diff-in-means should cancel domain/scenario offsets cleanly, got cos={cos}"
        );
        assert!(report.mean_pair_cosine > 0.9999);
        assert!(report.mean_neutral_norm > 100.0);
    }

    #[test]
    fn neutral_pca_denoise_removes_nuisance_components() {
        let dim = 12;
        let mut rng = SplitMix64::new(0xDEAD_BEEF_0001);

        // Neutral activations have huge variance along axes 1 and 2, tiny isotropic noise elsewhere.
        let mut neutral_residuals = Vec::with_capacity(80);
        for _ in 0..80 {
            let mut row: Vec<f32> = (0..dim).map(|_| (rng.next_normal() * 0.05) as f32).collect();
            row[1] += (rng.next_normal() * 10.0) as f32;
            row[2] += (rng.next_normal() * 6.0) as f32;
            neutral_residuals.push(row);
        }

        // Raw direction mixes true signal (axis 0) with strong nuisance contamination (axes 1, 2).
        let mut raw_dir = vec![0.0f32; dim];
        raw_dir[0] = 1.0;
        raw_dir[1] = 2.0;
        raw_dir[2] = -1.5;

        let report = neutral_pca_denoise(&raw_dir, &neutral_residuals, 2).unwrap();
        assert_eq!(report.components_removed, 2);
        assert!(
            report.variance_removed > 0.95,
            "top-2 PCs should capture >95% of neutral variance, got {}",
            report.variance_removed
        );

        let mut expected_signal = vec![0.0f32; dim];
        expected_signal[0] = 1.0;
        let aligned = cosine_similarity(&report.direction, &expected_signal);
        assert!(
            aligned > 0.999,
            "denoised direction should recover axis 0, got cos={aligned}"
        );

        // Verify orthogonality of denoised vector against every removed nuisance PC.
        for (k, pc) in report.nuisance_basis.iter().enumerate() {
            let c = cosine_similarity(&report.direction, pc).abs();
            assert!(c < 1e-5, "denoised direction not orthogonal to PC {k}: |cos|={c}");
        }

        let direct_cos = cosine_similarity(&raw_dir, &report.direction);
        assert!(
            (report.cosine_retention - direct_cos).abs() < 1e-5,
            "cosine_retention mismatch: {} vs {}",
            report.cosine_retention,
            direct_cos
        );
        assert!(report.direction_energy_removed > 0.8);
    }

    #[test]
    fn lodo_and_permutation_null_separate_signal_from_noise() {
        let dim = 24;
        let domains = ["science", "fiction", "code", "reasoning"];
        let mut true_axis = vec![0.0f32; dim];
        true_axis[0] = 0.8;
        true_axis[1] = -0.6;

        // 1) True cross-domain signal with strong domain/nuisance offsets on orthogonal axes.
        let mut rng_sig = SplitMix64::new(0xCAFE_BABE_1001);
        let mut signal_samples = Vec::new();
        for (d_idx, &dom) in domains.iter().enumerate() {
            let mut dom_shift = vec![0.0f32; dim];
            dom_shift[4 + d_idx] = 25.0;
            for s in 0..8 {
                let sid = format!("{dom}_sig_{s}");
                // Strong per-scenario nuisance variation on orthogonal axes (j >= 2),
                // mild baseline variation on signal axes (j < 2).
                let base: Vec<f32> = (0..dim)
                    .map(|j| {
                        let scale = if j < 2 { 0.35 } else { 2.0 };
                        dom_shift[j] + (rng_sig.next_normal() * scale) as f32
                    })
                    .collect();
                let neg: Vec<f32> = base
                    .iter()
                    .map(|&b| b + (rng_sig.next_normal() * 0.25) as f32)
                    .collect();
                let pos: Vec<f32> = base
                    .iter()
                    .enumerate()
                    .map(|(j, &b)| b + 2.5 * true_axis[j] + (rng_sig.next_normal() * 0.25) as f32)
                    .collect();
                signal_samples.push(ContrastiveSample {
                    scenario_id: sid.clone(),
                    domain: dom.to_string(),
                    positive: false,
                    activation: neg,
                });
                signal_samples.push(ContrastiveSample {
                    scenario_id: sid,
                    domain: dom.to_string(),
                    positive: true,
                    activation: pos,
                });
            }
        }

        let cfg = SkepticalConfig {
            val_fraction: 0.25,
            n_perm: 1000,
            seed: 42,
            ..Default::default()
        };
        let sig_report = evaluate_probe_controls(&signal_samples, &cfg).unwrap();
        assert_eq!(sig_report.scenario_leakage_count, 0);
        assert_eq!(sig_report.lodo_domains.len(), 4);
        assert!(
            sig_report.grouped_heldout_auroc > 0.90,
            "expected high grouped held-out AUROC, got {}",
            sig_report.grouped_heldout_auroc
        );
        let macro_lodo = sig_report.lodo_macro_auroc.unwrap();
        assert!(
            macro_lodo > 0.90,
            "expected high LODO macro AUROC, got {macro_lodo}"
        );
        assert_eq!(sig_report.permutation_null.n_perm, 1000);
        assert!(
            sig_report.permutation_null.p_value < 0.01,
            "expected significant p < 0.01 for true signal, got {}",
            sig_report.permutation_null.p_value
        );
        assert!(
            sig_report.permutation_null.observed_auroc > sig_report.permutation_null.null_p99,
            "observed AUROC should beat p99 null band"
        );
        assert!(sig_report.passed_skeptical_gate);

        // 2) Pure random noise (no signal separating positive from neutral).
        let mut rng_noise = SplitMix64::new(0xBEEF_0000_9999);
        let mut noise_samples = Vec::new();
        for (d_idx, &dom) in domains.iter().enumerate() {
            let mut dom_shift = vec![0.0f32; dim];
            dom_shift[4 + d_idx] = 25.0;
            for s in 0..8 {
                let sid = format!("{dom}_noise_{s}");
                for &positive in &[false, true] {
                    let act: Vec<f32> = (0..dim)
                        .map(|j| dom_shift[j] + (rng_noise.next_normal() * 2.0) as f32)
                        .collect();
                    noise_samples.push(ContrastiveSample {
                        scenario_id: sid.clone(),
                        domain: dom.to_string(),
                        positive,
                        activation: act,
                    });
                }
            }
        }

        let noise_report = evaluate_probe_controls(&noise_samples, &cfg).unwrap();
        assert_eq!(noise_report.scenario_leakage_count, 0);
        assert!(
            noise_report.permutation_null.p_value > 0.1,
            "expected non-significant p > 0.1 for pure noise, got {}",
            noise_report.permutation_null.p_value
        );
        assert!(!noise_report.passed_skeptical_gate);
    }

    #[test]
    fn matched_orthogonal_null_exact_norm_and_orthogonality() {
        let target: Vec<f32> = (0..128)
            .map(|i| ((i as f32) * 0.13).sin() * 3.5 + 0.25)
            .collect();
        let extra1: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.27).cos()).collect();
        let extra2: Vec<f32> = (0..128)
            .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let basis = vec![extra1.clone(), extra2.clone()];

        let null_a = matched_orthogonal_null(&target, &basis, 12345).unwrap();
        let null_b = matched_orthogonal_null(&target, &basis, 12345).unwrap();
        let null_c = matched_orthogonal_null(&target, &basis, 67890).unwrap();

        // Deterministic for identical seed, distinct for different seed.
        assert_eq!(null_a, null_b);
        assert_ne!(null_a, null_c);

        // Strictly orthogonal to target and every basis vector.
        let cos_target = cosine_similarity(&null_a, &target).abs();
        assert!(cos_target < 1e-6, "|cos(null, target)| = {cos_target}");
        for (i, b) in basis.iter().enumerate() {
            let c = cosine_similarity(&null_a, b).abs();
            assert!(c < 1e-6, "|cos(null, basis[{i}])| = {c}");
        }

        // Exact L2 norm match.
        let target_norm = l2_norm_f32(&target);
        let null_norm = l2_norm_f32(&null_a);
        let norm_diff = (target_norm - null_norm).abs();
        assert!(
            norm_diff < 1e-5,
            "norm mismatch: target={target_norm}, null={null_norm}, diff={norm_diff}"
        );

        // Multi-layer helper check.
        let mut layers = BTreeMap::new();
        layers.insert(6, target.clone());
        layers.insert(12, extra1);
        let null_layers = matched_orthogonal_null_layers(&layers, None, 99).unwrap();
        assert_eq!(null_layers.len(), 2);
        for (&l, tgt) in &layers {
            let nl = &null_layers[&l];
            assert!(cosine_similarity(nl, tgt).abs() < 1e-6);
            assert!((l2_norm_f32(nl) - l2_norm_f32(tgt)).abs() < 1e-5);
        }
    }

    #[test]
    fn dose_coherence_curve_identifies_safe_window_and_rejects_null_equivalent() {
        let curve = vec![
            DosePoint {
                alpha: 0.0,
                rel_norm: 0.0,
                target_shift: 0.0,
                perplexity: 10.0,
                ppl_ratio: 1.0,
                repetition_rate: 0.02,
                task_accuracy: 0.84,
                null_target_shift: 0.0,
                null_ppl_ratio: Some(1.0),
                null_repetition_rate: Some(0.02),
                null_task_accuracy: Some(0.84),
            },
            DosePoint {
                alpha: 0.5,
                rel_norm: 0.02,
                target_shift: 0.03,
                perplexity: 10.1,
                ppl_ratio: 1.01,
                repetition_rate: 0.02,
                task_accuracy: 0.84,
                null_target_shift: 0.01,
                null_ppl_ratio: Some(1.01),
                null_repetition_rate: Some(0.02),
                null_task_accuracy: Some(0.84),
            },
            DosePoint {
                alpha: 1.0,
                rel_norm: 0.04,
                target_shift: 0.16,
                perplexity: 10.4,
                ppl_ratio: 1.04,
                repetition_rate: 0.03,
                task_accuracy: 0.83,
                null_target_shift: 0.02,
                null_ppl_ratio: Some(1.03),
                null_repetition_rate: Some(0.03),
                null_task_accuracy: Some(0.83),
            },
            DosePoint {
                alpha: 2.0,
                rel_norm: 0.08,
                target_shift: 0.38,
                perplexity: 10.9,
                ppl_ratio: 1.09,
                repetition_rate: 0.05,
                task_accuracy: 0.82,
                null_target_shift: 0.04,
                null_ppl_ratio: Some(1.08),
                null_repetition_rate: Some(0.04),
                null_task_accuracy: Some(0.82),
            },
            DosePoint {
                alpha: 3.0,
                rel_norm: 0.12,
                target_shift: 0.45,
                perplexity: 11.4,
                ppl_ratio: 1.14,
                repetition_rate: 0.08,
                task_accuracy: 0.80,
                null_target_shift: 0.06,
                null_ppl_ratio: Some(1.13),
                null_repetition_rate: Some(0.07),
                null_task_accuracy: Some(0.81),
            },
            DosePoint {
                alpha: 5.0,
                rel_norm: 0.20,
                target_shift: 0.62,
                perplexity: 16.5,
                ppl_ratio: 1.65,
                repetition_rate: 0.34,
                task_accuracy: 0.55,
                null_target_shift: 0.09,
                null_ppl_ratio: Some(1.50),
                null_repetition_rate: Some(0.28),
                null_task_accuracy: Some(0.60),
            },
        ];

        let report = summarize_dose_curve(&curve, None).unwrap();
        assert_eq!(report.collapse_onset_rel_norm, Some(0.20));
        let win = report.safe_window.expect("expected a verified safe operating window");
        assert!((win.min_effective_rel_norm - 0.04).abs() < 1e-12);
        assert!((win.max_coherent_rel_norm - 0.12).abs() < 1e-12);
        assert_eq!(win.safe_point_count, 3);
        assert!((win.recommended_rel_norm - 0.12).abs() < 1e-12);
        assert!((win.recommended_alpha - 3.0).abs() < 1e-12);

        // Null-indistinguishable curve must yield no safe operating window.
        let null_eq: Vec<DosePoint> = curve
            .into_iter()
            .map(|mut p| {
                p.null_target_shift = p.target_shift;
                p
            })
            .collect();
        let null_report = summarize_dose_curve(&null_eq, None).unwrap();
        assert!(null_report.safe_window.is_none());
    }

    #[test]
    fn gguf_v3_control_vector_roundtrip_and_calibrated_pair() {
        let mut target_layers = BTreeMap::new();
        target_layers.insert(
            8,
            vec![0.125f32, -0.375, 1.5, -2.25, 1e-7, -1e-7, 3.1415927, -0.00012207031],
        );
        target_layers.insert(
            16,
            vec![-0.5f32, 0.75, -1.125, 0.0625, 2.5, -3.25, 0.0, 0.99999994],
        );
        target_layers.insert(
            24,
            vec![0.33333334f32, -0.6666667, 0.11111111, -0.22222222, 4.0, -5.0, 0.5, -0.25],
        );

        let cv = ControlVectorGguf::new("qwen3", "concise_reasoning", 0.085, false, target_layers.clone())
            .unwrap();
        let bytes = encode_control_vector_gguf(&cv).unwrap();

        // Check raw GGUF v3 header magic, version, and 32-byte alignment.
        assert_eq!(&bytes[0..4], b"GGUF");
        assert_eq!(u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]), 3);
        let parsed_raw = GgufFile::from_bytes(bytes.clone()).unwrap();
        assert_eq!(parsed_raw.version, 3);
        assert_eq!(parsed_raw.alignment, 32);
        assert_eq!(parsed_raw.data_offset % 32, 0);
        assert_eq!(parsed_raw.get_str("general.architecture"), Some("controlvector"));
        assert_eq!(parsed_raw.get_str("general.type"), Some("controlvector"));
        assert_eq!(parsed_raw.get_str("controlvector.model_hint"), Some("qwen3"));
        assert_eq!(parsed_raw.get_u64("controlvector.layer_count"), Some(3));
        assert_eq!(parsed_raw.get_str("tachibana.label"), Some("concise_reasoning"));
        assert_eq!(parsed_raw.get_f32("tachibana.calibrated_dose"), Some(0.085f32));
        assert_eq!(
            parsed_raw.metadata.get("tachibana.is_null_control"),
            Some(&GgufValue::Bool(false))
        );

        let decoded = decode_control_vector_gguf(bytes).unwrap();
        assert_eq!(decoded.version, 3);
        assert_eq!(decoded.alignment, 32);
        assert_eq!(decoded.architecture, "controlvector");
        assert_eq!(decoded.general_type, "controlvector");
        assert_eq!(decoded.model_hint, "qwen3");
        assert_eq!(decoded.layer_count, 3);
        assert_eq!(decoded.label, "concise_reasoning");
        assert_eq!(decoded.calibrated_dose.to_bits(), 0.085f32.to_bits());
        assert!(!decoded.is_null_control);

        // Verify bit-exact F32 roundtrip on every single layer element.
        assert_eq!(decoded.layers.len(), target_layers.len());
        for (&layer, orig) in &target_layers {
            let rt = &decoded.layers[&layer];
            assert_eq!(rt.len(), orig.len());
            for (idx, (&a, &b)) in orig.iter().zip(rt.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "bit mismatch at direction.{layer}[{idx}]: {a} vs {b}"
                );
            }
        }

        // Test disk roundtrip via export_calibrated_pair + read_control_vector_gguf.
        let null_layers = matched_orthogonal_null_layers(&target_layers, None, 777).unwrap();
        let tmp_dir = std::env::temp_dir().join(format!(
            "tachibana_controls_gguf_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_dir);

        let exported = export_calibrated_pair(
            &tmp_dir,
            "Concise Reasoning",
            "qwen3",
            0.085,
            &target_layers,
            &null_layers,
        )
        .unwrap();
        assert_eq!(exported.layer_count, 3);
        assert_ne!(exported.target_sha256, exported.null_sha256);

        let rt_target = read_control_vector_gguf(&exported.target_path).unwrap();
        let rt_null = read_control_vector_gguf(&exported.null_path).unwrap();
        assert!(!rt_target.is_null_control);
        assert!(rt_null.is_null_control);
        assert_eq!(rt_target.label, "Concise Reasoning");
        assert_eq!(rt_null.label, "Concise Reasoning_null");

        for (&layer, orig) in &target_layers {
            let t = &rt_target.layers[&layer];
            let n = &rt_null.layers[&layer];
            assert!(orig.iter().zip(t.iter()).all(|(a, b)| a.to_bits() == b.to_bits()));
            assert!(
                cosine_similarity(t, n).abs() < 1e-6,
                "exported null layer {layer} not orthogonal to target"
            );
            assert!(
                (l2_norm_f32(t) - l2_norm_f32(n)).abs() < 1e-5,
                "exported null layer {layer} norm mismatch"
            );
        }

        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
