//! 0-GPU local-seek static whole-brain weight X-Ray (`safetensors`, `GGUF`, and loaded `Model`).
//!
//! Projects static model weights directly onto unembedding-derived (or explicit) unit concept
//! axes without running a forward pass, allocating a GPU context, or loading full checkpoints
//! into RAM:
//! - Unembedding rows are fetched row-selectively via file seek (`output.weight` /
//!   `lm_head.weight` / tied embeddings).
//! - Shared/dense FFN down-projections (`w2` / `down_proj` / `ffn_down_shexp`), MoE router
//!   gates (`router_w` / `router.weight` / `gate.weight` / `ffn_gate_inp`), and optional
//!   routed MoE expert down-projections (`experts.*.w2` / `ffn_down_exps`) are streamed
//!   row-by-row with `O(hidden * n_axes)` scratch memory.
//! - A calibrated empirical null ensemble (`n_null_axes`, default 32) drawn as matched random
//!   token-set contrasts from the unembedding matrix (or mutually orthogonalized random
//!   directions for explicit vector axes) is evaluated identically across every scanned unit
//!   class to report per-axis empirical null means, one-sided p-values, and Laplace-smoothed
//!   enrichment ratios.

use super::site_name;
use crate::gguf::{GgmlType, GgufFile};
use crate::model::{Ffn, Lin, Mixer, Model, QuantMode, Site, FP32};
use crate::quant_kernels::dequantize_raw_row;
use crate::tensor::WeightDtype;
use anyhow::{anyhow, bail, Context, Result};
use safetensors::{Dtype as StDtype, SafeTensors};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufReader, Cursor, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

/// Canonical report schema identifier.
pub const SCHEMA: &str = "tachibana/static-xray/v1";

/// Hard upper bound on concept axes per X-Ray request.
pub const MAX_XRAY_AXES: usize = 256;
/// Hard upper bound on `top_k` retained hits per unit class.
pub const MAX_XRAY_TOP_K: usize = 4_096;
/// Hard upper bound on calibrated null axes per concept signature.
pub const MAX_XRAY_NULL_AXES: usize = 64;
/// Hard upper bound on layer counts / layer indices (`layer < MAX_XRAY_LAYERS`).
pub const MAX_XRAY_LAYERS: usize = 4_096;
/// Hard upper bound on model residual dimension `d_model`.
pub const MAX_XRAY_D_MODEL: usize = 65_536;
/// Hard upper bound on units per scanned weight tensor.
pub const MAX_XRAY_UNITS_PER_TENSOR: usize = 4_194_304;

const MAX_XRAY_SCORE_ELEMENTS: usize = 64_000_000;
const CANCEL_CHECK_MASK: usize = 63;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const GGUF_DEFAULT_ALIGNMENT: usize = 32;
const IO_BUF_CAPACITY: usize = 256 * 1024;
const MAX_ST_HEADER_BYTES: usize = 128 << 20;
const MAX_GGUF_TENSORS: usize = 131_072;
const MAX_GGUF_KV: usize = 65_536;
const MAX_GGUF_ARRAY_LEN: u64 = 16_777_216;
const MAX_GGUF_STRING_LEN: usize = 16_777_216;

// ---- Public spec & report types ---------------------------------------------------------

/// One concept axis to project model weights onto.
///
/// Provide either an explicit residual-stream `direction` (`[d_model]`) or token IDs
/// (`positive_tokens` / `negative_tokens`) whose unembedding rows form a unit contrast vector.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConceptAxis {
    pub name: String,
    #[serde(default)]
    pub positive_tokens: Vec<u32>,
    #[serde(default)]
    pub negative_tokens: Vec<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub direction: Option<Vec<f32>>,
}

impl ConceptAxis {
    /// Builds a concept axis defined by positive and/or negative unembedding token IDs.
    pub fn from_tokens(name: impl Into<String>, positive_tokens: Vec<u32>, negative_tokens: Vec<u32>) -> Self {
        Self { name: name.into(), positive_tokens, negative_tokens, direction: None }
    }

    /// Builds a concept axis from an explicit residual-stream direction vector.
    pub fn from_direction(name: impl Into<String>, direction: Vec<f32>) -> Self {
        Self { name: name.into(), positive_tokens: Vec::new(), negative_tokens: Vec::new(), direction: Some(direction) }
    }

    fn has_explicit_direction(&self) -> bool {
        self.direction.as_ref().map(|d| !d.is_empty()).unwrap_or(false)
    }
}

/// Configuration for a static whole-brain weight X-Ray scan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct XraySpec {
    /// Concept axes to score (at least one is required).
    pub axes: Vec<ConceptAxis>,
    /// Absolute cosine similarity threshold (`|cos| >= threshold`) for hit counts and histograms.
    #[serde(default = "default_threshold")]
    pub threshold: f32,
    /// Maximum top hits retained per unit class (`top_shared`, `top_routers`, `top_routed`).
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    /// Deterministic PRNG seed for the calibrated null ensemble.
    #[serde(default = "default_seed")]
    pub seed: u64,
    /// Number of calibrated null axes evaluated per concept axis signature (default `32`).
    #[serde(default = "default_n_null_axes")]
    pub n_null_axes: usize,
    /// Also stream routed MoE expert FFN down-projections (`experts.*.w2` / `ffn_down_exps`).
    #[serde(default)]
    pub include_routed_experts: bool,
    /// Optional layer subset filter (`None` scans all layers).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layers: Option<Vec<usize>>,
}

fn default_threshold() -> f32 {
    0.15
}

fn default_top_k() -> usize {
    32
}

fn default_seed() -> u64 {
    20261220
}

fn default_n_null_axes() -> usize {
    32
}

impl Default for XraySpec {
    fn default() -> Self {
        Self {
            axes: Vec::new(),
            threshold: default_threshold(),
            top_k: default_top_k(),
            seed: default_seed(),
            n_null_axes: default_n_null_axes(),
            include_routed_experts: false,
            layers: None,
        }
    }
}

/// Checkpoint source scanned by an X-Ray pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum XrayFormat {
    Safetensors,
    Gguf,
    Model,
}

/// One top-ranked weight unit discovered during a static X-Ray scan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct XrayUnitHit {
    pub layer: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expert: Option<usize>,
    pub unit: usize,
    pub axis: String,
    pub score: f32,
    pub abs_score: f32,
    /// Tachibana `AnySite` label (`ffn_hidden.L`, `anchor_hidden.L`, `router.L`, `expert_hidden.L.E`).
    pub site: String,
}

/// Per-axis aggregate hit counts, calibrated empirical null ensemble statistics, and layer distribution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct XrayAxisSummary {
    pub name: String,
    pub threshold: f32,
    pub shared_hits: usize,
    pub router_hits: usize,
    pub routed_hits: usize,
    pub null_shared_hits: usize,
    pub null_router_hits: usize,
    pub null_routed_hits: usize,
    /// Mean shared FFN hits across the calibrated null ensemble for this axis.
    #[serde(default)]
    pub null_shared_mean: f64,
    /// Mean MoE router hits across the calibrated null ensemble for this axis.
    #[serde(default)]
    pub null_router_mean: f64,
    /// Mean routed MoE expert hits across the calibrated null ensemble for this axis.
    #[serde(default)]
    pub null_routed_mean: f64,
    /// One-sided empirical p-value `(1 + count(null_hits >= obs_hits)) / (n_null + 1)`.
    #[serde(default)]
    pub empirical_p_value: f64,
    /// Laplace-smoothed enrichment ratio `(obs_hits + 0.5) / (null_mean + 0.5)`.
    pub enrichment_ratio: f64,
    /// True when the empirical null ensemble used matched random unembedding token contrasts;
    /// false when explicit vector directions or fallback paths used isotropic Gaussian nulls.
    #[serde(default)]
    pub null_calibrated: bool,
    pub layer_histogram: Vec<usize>,
    pub max_abs_score: f32,
    pub null_max_abs_score: f32,
}

/// Structured output from a 0-GPU static whole-brain weight X-Ray scan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct XrayReport {
    pub schema: String,
    pub format: XrayFormat,
    pub n_layers: usize,
    pub d_model: usize,
    pub total_units_scanned: usize,
    pub elapsed_ms: u64,
    pub seed: u64,
    /// Matched unit-L2 random null direction orthogonalized against all concept axes.
    pub null_direction: Vec<f32>,
    /// Number of tensors skipped because of unsupported quantization/dtype or shape mismatch.
    #[serde(default)]
    pub skipped_tensors: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    pub axes: Vec<XrayAxisSummary>,
    pub top_shared: Vec<XrayUnitHit>,
    pub top_routers: Vec<XrayUnitHit>,
    pub top_routed: Vec<XrayUnitHit>,
}

// ---- Math helpers: unit vectors & Gram-Schmidt orthogonal null --------------------------

#[inline]
fn check_cancelled(cancel: &AtomicBool) -> Result<()> {
    if cancel.load(Ordering::Relaxed) {
        return Err(anyhow!("cancelled"));
    }
    Ok(())
}

fn validate_d_model(d_model: usize) -> Result<()> {
    if d_model == 0 || d_model > MAX_XRAY_D_MODEL {
        bail!("xray d_model {d_model} out of supported range 1..={MAX_XRAY_D_MODEL}");
    }
    Ok(())
}

fn validate_layer_count(n_layers: usize, source: &str) -> Result<()> {
    if n_layers >= MAX_XRAY_LAYERS {
        bail!("{source} layer count {n_layers} exceeds limit (< {MAX_XRAY_LAYERS})");
    }
    Ok(())
}

fn validate_layer_index(layer: usize, source: &str) -> Result<()> {
    if layer >= MAX_XRAY_LAYERS {
        bail!("{source} layer index {layer} exceeds limit (< {MAX_XRAY_LAYERS})");
    }
    Ok(())
}

fn validate_units_per_tensor(n_units: usize, name: &str) -> Result<()> {
    if n_units > MAX_XRAY_UNITS_PER_TENSOR {
        bail!(
            "tensor {name} unit count {n_units} exceeds MAX_XRAY_UNITS_PER_TENSOR ({MAX_XRAY_UNITS_PER_TENSOR})"
        );
    }
    Ok(())
}

fn validate_spec(spec: &XraySpec) -> Result<()> {
    if spec.axes.is_empty() {
        bail!("xray spec requires at least one concept axis");
    }
    if spec.axes.len() > MAX_XRAY_AXES {
        bail!("xray spec has {} axes, exceeding MAX_XRAY_AXES ({MAX_XRAY_AXES})", spec.axes.len());
    }
    if spec.top_k > MAX_XRAY_TOP_K {
        bail!("xray top_k {} exceeds MAX_XRAY_TOP_K ({MAX_XRAY_TOP_K})", spec.top_k);
    }
    if !spec.threshold.is_finite() || spec.threshold < 0.0 {
        bail!("xray threshold must be finite and >= 0, got {}", spec.threshold);
    }
    if spec.n_null_axes == 0 || spec.n_null_axes > MAX_XRAY_NULL_AXES {
        bail!(
            "xray n_null_axes {} must be in 1..={MAX_XRAY_NULL_AXES}",
            spec.n_null_axes
        );
    }
    for (idx, axis) in spec.axes.iter().enumerate() {
        if axis.name.trim().is_empty() {
            bail!("concept axis {idx} has an empty name");
        }
        if let Some(dir) = &axis.direction {
            if dir.len() > MAX_XRAY_D_MODEL {
                bail!(
                    "concept axis {:?} direction length {} exceeds MAX_XRAY_D_MODEL ({MAX_XRAY_D_MODEL})",
                    axis.name,
                    dir.len()
                );
            }
        }
        if !axis.has_explicit_direction() && axis.positive_tokens.is_empty() && axis.negative_tokens.is_empty() {
            bail!("concept axis {:?} must provide either a direction or positive/negative tokens", axis.name);
        }
    }
    Ok(())
}

fn normalize_f64_to_f32(v: &[f64], label: &str) -> Result<Vec<f32>> {
    let norm_sq: f64 = v.iter().map(|&x| x * x).sum();
    if !norm_sq.is_finite() || norm_sq <= 1e-24 {
        bail!("{label} has zero or non-finite L2 norm");
    }
    let inv = 1.0 / norm_sq.sqrt();
    Ok(v.iter().map(|&x| (x * inv) as f32).collect())
}

fn unit_add_scaled(acc: &mut [f64], row: &[f32], scale: f64) -> Result<()> {
    let norm_sq: f64 = row.iter().map(|&x| (x as f64) * (x as f64)).sum();
    if !norm_sq.is_finite() || norm_sq <= 1e-24 {
        bail!("unembedding row has zero or non-finite L2 norm");
    }
    let factor = scale / norm_sq.sqrt();
    for (a, &x) in acc.iter_mut().zip(row.iter()) {
        *a += (x as f64) * factor;
    }
    Ok(())
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform `(0, 1]` using 53 bits of mantissa so `ln(u1)` is always finite.
    fn next_f64_open01(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 1.0) * (1.0 / ((1u64 << 53) as f64))
    }

    fn next_gaussian(&mut self) -> (f64, f64) {
        let u1 = self.next_f64_open01();
        let u2 = self.next_f64_open01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        (r * theta.cos(), r * theta.sin())
    }
}

/// Generates a deterministic unit-L2 random vector orthogonalized (two-pass modified
/// Gram-Schmidt in `f64`) against every axis in `axes`.
pub fn make_orthogonal_null(axes: &[Vec<f32>], seed: u64) -> Result<Vec<f32>> {
    let d_model = axes.first().map(Vec::len).unwrap_or(0);
    if d_model == 0 {
        bail!("cannot build orthogonal null axis with d_model == 0");
    }
    for (i, a) in axes.iter().enumerate() {
        if a.len() != d_model {
            bail!("concept axis {i} has dimension {}, expected {d_model}", a.len());
        }
    }

    // Build orthonormal basis spanning `axes` via modified Gram-Schmidt.
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(axes.len());
    for axis in axes {
        let mut v: Vec<f64> = axis.iter().map(|&x| x as f64).collect();
        for _ in 0..2 {
            for q in &basis {
                let dot: f64 = v.iter().zip(q.iter()).map(|(&a, &b)| a * b).sum();
                for (vi, &qi) in v.iter_mut().zip(q.iter()) {
                    *vi -= dot * qi;
                }
            }
        }
        let norm_sq: f64 = v.iter().map(|&x| x * x).sum();
        if norm_sq > 1e-20 {
            let inv = 1.0 / norm_sq.sqrt();
            for vi in &mut v {
                *vi *= inv;
            }
            basis.push(v);
        }
    }

    if basis.len() >= d_model {
        bail!(
            "concept axes span all {d_model} residual dimensions; no orthogonal null direction exists"
        );
    }

    let mut rng = SplitMix64::new(seed);
    let mut r = vec![0.0f64; d_model];
    for _attempt in 0..8 {
        let mut i = 0;
        while i < d_model {
            let (g0, g1) = rng.next_gaussian();
            r[i] = g0;
            if i + 1 < d_model {
                r[i + 1] = g1;
            }
            i += 2;
        }
        // Two-pass re-orthogonalization against the concept basis.
        for _ in 0..2 {
            for q in &basis {
                let dot: f64 = r.iter().zip(q.iter()).map(|(&a, &b)| a * b).sum();
                for (ri, &qi) in r.iter_mut().zip(q.iter()) {
                    *ri -= dot * qi;
                }
            }
        }
        let norm_sq: f64 = r.iter().map(|&x| x * x).sum();
        if norm_sq.is_finite() && norm_sq > 1e-16 {
            let inv = 1.0 / norm_sq.sqrt();
            return Ok(r.iter().map(|&x| (x * inv) as f32).collect());
        }
    }

    bail!("failed to sample a non-degenerate orthogonal null vector after 8 attempts")
}

fn valid_final_norm(norm: &[f32], d_model: usize) -> Option<&[f32]> {
    if norm.len() == d_model && norm.iter().all(|x| x.is_finite()) && norm.iter().any(|&x| x != 0.0) {
        Some(norm)
    } else {
        None
    }
}

fn apply_final_norm(row: &mut [f32], final_norm: Option<&[f32]>) {
    if let Some(norm) = final_norm {
        if norm.len() == row.len() {
            for (x, &g) in row.iter_mut().zip(norm.iter()) {
                *x *= g;
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum NullSignature {
    TokenContrast { n_pos: usize, n_neg: usize },
    OrthogonalRandom,
}

struct ResolvedAxesAndNulls {
    concept_dirs: Vec<Vec<f32>>,
    null_dirs: Vec<Vec<f32>>,
    axis_null_ranges: Vec<(usize, usize)>,
    axis_null_calibrated: Vec<bool>,
    warnings: Vec<String>,
}

fn sample_distinct_tokens(
    rng: &mut SplitMix64,
    vocab_size: usize,
    excluded: &BTreeSet<u32>,
    use_excl: bool,
    count: usize,
) -> Vec<u32> {
    let avail = if use_excl { vocab_size.saturating_sub(excluded.len()) } else { vocab_size };
    if count * 4 <= avail {
        let mut chosen = Vec::with_capacity(count);
        while chosen.len() < count {
            let tid = (rng.next_u64() % (vocab_size as u64)) as u32;
            if use_excl && excluded.contains(&tid) {
                continue;
            }
            if !chosen.contains(&tid) {
                chosen.push(tid);
            }
        }
        chosen
    } else {
        let mut pool: Vec<u32> = (0..vocab_size as u32)
            .filter(|t| !use_excl || !excluded.contains(t))
            .collect();
        for i in 0..count {
            let j = i + (rng.next_u64() as usize % (pool.len() - i));
            pool.swap(i, j);
        }
        pool.truncate(count);
        pool
    }
}

fn build_token_contrast_from_cache<F>(
    pos_tokens: &[u32],
    neg_tokens: &[u32],
    d_model: usize,
    final_norm: Option<&[f32]>,
    cache: &mut BTreeMap<u32, Vec<f32>>,
    fetch_raw_row: &mut F,
    label: &str,
) -> Result<Vec<f32>>
where
    F: FnMut(u32) -> Result<Vec<f32>>,
{
    let mut acc = vec![0.0f64; d_model];
    if !pos_tokens.is_empty() {
        let scale = 1.0 / (pos_tokens.len() as f64);
        for &tid in pos_tokens {
            if !cache.contains_key(&tid) {
                let mut row = fetch_raw_row(tid)?;
                if row.len() != d_model {
                    bail!("unembedding row for token {tid} has len {}, expected {d_model}", row.len());
                }
                apply_final_norm(&mut row, final_norm);
                cache.insert(tid, row);
            }
            unit_add_scaled(&mut acc, &cache[&tid], scale)?;
        }
    }
    if !neg_tokens.is_empty() {
        let scale = -1.0 / (neg_tokens.len() as f64);
        for &tid in neg_tokens {
            if !cache.contains_key(&tid) {
                let mut row = fetch_raw_row(tid)?;
                if row.len() != d_model {
                    bail!("unembedding row for token {tid} has len {}, expected {d_model}", row.len());
                }
                apply_final_norm(&mut row, final_norm);
                cache.insert(tid, row);
            }
            unit_add_scaled(&mut acc, &cache[&tid], scale)?;
        }
    }
    normalize_f64_to_f32(&acc, label)
}

/// Resolves all `ConceptAxis` specs into unit-L2 `[d_model]` vectors (multiplying unembedding
/// rows by `final_norm` when present) and builds a calibrated empirical null ensemble of size
/// `spec.n_null_axes` per distinct axis signature.
fn resolve_axes_and_nulls<F>(
    spec: &XraySpec,
    d_model: usize,
    vocab_size: Option<usize>,
    final_norm: Option<&[f32]>,
    cancel: &AtomicBool,
    mut fetch_raw_row: F,
) -> Result<ResolvedAxesAndNulls>
where
    F: FnMut(u32) -> Result<Vec<f32>>,
{
    check_cancelled(cancel)?;
    validate_d_model(d_model)?;
    let norm = final_norm.and_then(|n| valid_final_norm(n, d_model));
    let mut cache: BTreeMap<u32, Vec<f32>> = BTreeMap::new();
    let mut concept_dirs = Vec::with_capacity(spec.axes.len());

    for axis in &spec.axes {
        check_cancelled(cancel)?;
        if let Some(dir) = &axis.direction {
            if !dir.is_empty() {
                if dir.len() != d_model {
                    bail!("concept axis {:?} direction length {} != d_model {d_model}", axis.name, dir.len());
                }
                let dir64: Vec<f64> = dir.iter().map(|&x| x as f64).collect();
                concept_dirs.push(normalize_f64_to_f32(&dir64, &format!("concept axis {:?}", axis.name))?);
                continue;
            }
        }
        concept_dirs.push(build_token_contrast_from_cache(
            &axis.positive_tokens,
            &axis.negative_tokens,
            d_model,
            norm,
            &mut cache,
            &mut fetch_raw_row,
            &format!("concept axis {:?}", axis.name),
        )?);
    }

    let mut excluded = BTreeSet::new();
    for axis in &spec.axes {
        if !axis.has_explicit_direction() {
            excluded.extend(axis.positive_tokens.iter().copied());
            excluded.extend(axis.negative_tokens.iter().copied());
        }
    }

    let n_null = spec.n_null_axes;
    let mut null_dirs: Vec<Vec<f32>> = Vec::new();
    let mut sig_ranges: BTreeMap<NullSignature, (usize, usize, bool)> = BTreeMap::new();
    let mut axis_null_ranges = Vec::with_capacity(spec.axes.len());
    let mut axis_null_calibrated = Vec::with_capacity(spec.axes.len());
    let mut warnings = Vec::new();

    for axis in &spec.axes {
        check_cancelled(cancel)?;
        let sig = if !axis.has_explicit_direction() {
            if let Some(v) = vocab_size {
                let n_pos = axis.positive_tokens.len();
                let n_neg = axis.negative_tokens.len();
                if n_pos.checked_add(n_neg).is_some_and(|tot| tot > 0 && tot <= v) {
                    NullSignature::TokenContrast { n_pos, n_neg }
                } else {
                    NullSignature::OrthogonalRandom
                }
            } else {
                NullSignature::OrthogonalRandom
            }
        } else {
            NullSignature::OrthogonalRandom
        };

        if let Some(&(start, len, calibrated)) = sig_ranges.get(&sig) {
            axis_null_ranges.push((start, len));
            axis_null_calibrated.push(calibrated);
            if !calibrated {
                if axis.has_explicit_direction() {
                    warnings.push(format!(
                        "axis {:?}: explicit vector direction uses uncalibrated isotropic Gaussian orthogonal nulls (null_calibrated=false), which may not match anisotropic weight geometry",
                        axis.name
                    ));
                } else {
                    warnings.push(format!(
                        "axis {:?}: fell back to uncalibrated isotropic Gaussian orthogonal nulls (null_calibrated=false)",
                        axis.name
                    ));
                }
            }
            continue;
        }

        let start = null_dirs.len();
        let calibrated = match sig {
            NullSignature::TokenContrast { n_pos, n_neg } => {
                let v = vocab_size.unwrap();
                let total_needed = n_pos + n_neg;
                let use_excl = v.saturating_sub(excluded.len()) >= total_needed;
                let sig_seed = spec
                    .seed
                    ^ (n_pos as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ (n_neg as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
                    ^ 0x517C_C1B7_2722_0A95;
                let mut rng = SplitMix64::new(sig_seed);
                let mut all_token_contrasts = true;
                for k in 0..n_null {
                    check_cancelled(cancel)?;
                    let mut built: Option<Vec<f32>> = None;
                    for _attempt in 0..16 {
                        let chosen = sample_distinct_tokens(&mut rng, v, &excluded, use_excl, total_needed);
                        let (pos, neg) = chosen.split_at(n_pos);
                        match build_token_contrast_from_cache(
                            pos,
                            neg,
                            d_model,
                            norm,
                            &mut cache,
                            &mut fetch_raw_row,
                            &format!("calibrated null contrast {k}"),
                        ) {
                            Ok(vec) => {
                                built = Some(vec);
                                break;
                            }
                            Err(_) => continue,
                        }
                    }
                    let dir = match built {
                        Some(v) => v,
                        None => {
                            if spec.axes.len() >= d_model {
                                bail!(
                                    "cannot build orthogonal fallback null: {} concept axes >= d_model ({d_model})",
                                    spec.axes.len()
                                );
                            }
                            all_token_contrasts = false;
                            make_orthogonal_null(&concept_dirs, rng.next_u64())?
                        }
                    };
                    null_dirs.push(dir);
                }
                all_token_contrasts
            }
            NullSignature::OrthogonalRandom => {
                if spec.axes.len() >= d_model {
                    bail!(
                        "cannot build orthogonal null directions: {} concept axes >= d_model ({d_model})",
                        spec.axes.len()
                    );
                }
                let mut rng = SplitMix64::new(spec.seed ^ 0xA076_1D64_78BD_642F);
                let mut ortho_basis = concept_dirs.clone();
                for k in 0..n_null {
                    check_cancelled(cancel)?;
                    let s = if k == 0 { spec.seed } else { rng.next_u64() };
                    let dir = if ortho_basis.len() < d_model {
                        match make_orthogonal_null(&ortho_basis, s) {
                            Ok(v) => {
                                ortho_basis.push(v.clone());
                                v
                            }
                            Err(_) => make_orthogonal_null(&concept_dirs, s)?,
                        }
                    } else {
                        make_orthogonal_null(&concept_dirs, s)?
                    };
                    null_dirs.push(dir);
                }
                false
            }
        };
        if !calibrated {
            if axis.has_explicit_direction() {
                warnings.push(format!(
                    "axis {:?}: explicit vector direction uses uncalibrated isotropic Gaussian orthogonal nulls (null_calibrated=false), which may not match anisotropic weight geometry",
                    axis.name
                ));
            } else {
                warnings.push(format!(
                    "axis {:?}: fell back to uncalibrated isotropic Gaussian orthogonal nulls (null_calibrated=false)",
                    axis.name
                ));
            }
        }
        sig_ranges.insert(sig, (start, n_null, calibrated));
        axis_null_ranges.push((start, n_null));
        axis_null_calibrated.push(calibrated);
    }

    Ok(ResolvedAxesAndNulls {
        concept_dirs,
        null_dirs,
        axis_null_ranges,
        axis_null_calibrated,
        warnings,
    })
}

// ---- Streaming accumulator & deterministic top-K ----------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UnitClass {
    Shared,
    Router,
    Routed,
}

fn cmp_hit(a: &XrayUnitHit, b: &XrayUnitHit) -> std::cmp::Ordering {
    b.abs_score
        .total_cmp(&a.abs_score)
        .then_with(|| a.layer.cmp(&b.layer))
        .then_with(|| a.expert.cmp(&b.expert))
        .then_with(|| a.unit.cmp(&b.unit))
        .then_with(|| a.axis.cmp(&b.axis))
}

struct TopK {
    limit: usize,
    items: Vec<XrayUnitHit>,
    min_abs: f32,
}

impl TopK {
    fn new(limit: usize) -> Self {
        Self { limit, items: Vec::with_capacity(limit.min(256)), min_abs: 0.0 }
    }

    #[inline]
    fn accepts(&self, abs_score: f32) -> bool {
        if self.limit == 0 || !abs_score.is_finite() {
            return false;
        }
        self.items.len() < self.limit || abs_score >= self.min_abs
    }

    fn push(&mut self, hit: XrayUnitHit) {
        if self.limit == 0 || !hit.abs_score.is_finite() {
            return;
        }
        self.items.push(hit);
        if self.items.len() >= self.limit.saturating_mul(2).max(self.limit + 16) {
            self.compact();
        } else if self.items.len() == self.limit {
            self.compact();
        }
    }

    fn compact(&mut self) {
        self.items.sort_by(cmp_hit);
        self.items.truncate(self.limit);
        self.min_abs = self.items.last().map(|h| h.abs_score).unwrap_or(0.0);
    }

    fn finish(mut self) -> Vec<XrayUnitHit> {
        self.compact();
        self.items
    }
}

struct XrayAccumulator {
    n_layers: usize,
    d_model: usize,
    threshold: f32,
    seed: u64,
    axis_names: Vec<String>,
    /// Concept direction vectors (`[0..n_axes]`).
    concept_dirs: Vec<Vec<f32>>,
    /// Calibrated empirical null direction vectors (`[0..n_total_nulls]`).
    null_dirs: Vec<Vec<f32>>,
    /// Per-concept-axis `(start, len)` slice into `null_dirs`.
    axis_null_ranges: Vec<(usize, usize)>,
    /// Per-concept-axis calibration flag (`true` iff matched random unembedding contrasts).
    axis_null_calibrated: Vec<bool>,
    shared_hits: Vec<usize>,
    router_hits: Vec<usize>,
    routed_hits: Vec<usize>,
    layer_histograms: Vec<Vec<usize>>,
    max_abs_scores: Vec<f32>,
    null_shared_hits: Vec<usize>,
    null_router_hits: Vec<usize>,
    null_routed_hits: Vec<usize>,
    null_max_abs_scores: Vec<f32>,
    /// Reusable per-unit score scratch buffers (zero heap allocations in hot row loops).
    scratch_scores: Vec<f32>,
    scratch_null_scores: Vec<f32>,
    total_units_scanned: usize,
    top_shared: TopK,
    top_routers: TopK,
    top_routed: TopK,
    skipped_tensors: usize,
    warnings: Vec<String>,
}

impl XrayAccumulator {
    fn new(
        n_layers: usize,
        d_model: usize,
        spec: &XraySpec,
        resolved: ResolvedAxesAndNulls,
    ) -> Result<Self> {
        validate_layer_count(n_layers, "xray accumulator")?;
        validate_d_model(d_model)?;
        let n_axes = resolved.concept_dirs.len();
        let n_nulls = resolved.null_dirs.len();
        let axis_names = spec.axes.iter().map(|a| a.name.clone()).collect();
        Ok(Self {
            n_layers,
            d_model,
            threshold: spec.threshold,
            seed: spec.seed,
            axis_names,
            concept_dirs: resolved.concept_dirs,
            null_dirs: resolved.null_dirs,
            axis_null_ranges: resolved.axis_null_ranges,
            axis_null_calibrated: resolved.axis_null_calibrated,
            shared_hits: vec![0; n_axes],
            router_hits: vec![0; n_axes],
            routed_hits: vec![0; n_axes],
            layer_histograms: vec![vec![0; n_layers]; n_axes],
            max_abs_scores: vec![0.0; n_axes],
            null_shared_hits: vec![0; n_nulls],
            null_router_hits: vec![0; n_nulls],
            null_routed_hits: vec![0; n_nulls],
            null_max_abs_scores: vec![0.0; n_nulls],
            scratch_scores: vec![0.0; n_axes],
            scratch_null_scores: vec![0.0; n_nulls],
            total_units_scanned: 0,
            top_shared: TopK::new(spec.top_k),
            top_routers: TopK::new(spec.top_k),
            top_routed: TopK::new(spec.top_k),
            skipped_tensors: 0,
            warnings: resolved.warnings,
        })
    }

    fn warn_skip(&mut self, msg: String) {
        self.skipped_tensors += 1;
        self.warnings.push(msg);
    }

    fn ensure_layer_capacity(&mut self, layer: usize) -> Result<()> {
        validate_layer_index(layer, "xray accumulator")?;
        if layer >= self.n_layers {
            self.n_layers = layer + 1;
            for h in &mut self.layer_histograms {
                h.resize(self.n_layers, 0);
            }
        }
        Ok(())
    }

    #[inline]
    fn record_unit_from_scratch(&mut self, class: UnitClass, layer: usize, expert: Option<usize>, unit: usize, site: &str) {
        self.total_units_scanned += 1;
        for (n_idx, &null_score) in self.scratch_null_scores.iter().enumerate() {
            let null_abs = null_score.abs();
            if null_abs.is_finite() {
                if null_abs > self.null_max_abs_scores[n_idx] {
                    self.null_max_abs_scores[n_idx] = null_abs;
                }
                if null_abs >= self.threshold {
                    match class {
                        UnitClass::Shared => self.null_shared_hits[n_idx] += 1,
                        UnitClass::Router => self.null_router_hits[n_idx] += 1,
                        UnitClass::Routed => self.null_routed_hits[n_idx] += 1,
                    }
                }
            }
        }

        let topk = match class {
            UnitClass::Shared => &mut self.top_shared,
            UnitClass::Router => &mut self.top_routers,
            UnitClass::Routed => &mut self.top_routed,
        };

        for (a, &score) in self.scratch_scores.iter().enumerate() {
            let abs_score = score.abs();
            if !abs_score.is_finite() {
                continue;
            }
            if abs_score > self.max_abs_scores[a] {
                self.max_abs_scores[a] = abs_score;
            }
            if abs_score >= self.threshold {
                match class {
                    UnitClass::Shared => self.shared_hits[a] += 1,
                    UnitClass::Router => self.router_hits[a] += 1,
                    UnitClass::Routed => self.routed_hits[a] += 1,
                }
                self.layer_histograms[a][layer] += 1;
            }
            if topk.accepts(abs_score) {
                topk.push(XrayUnitHit {
                    layer,
                    expert,
                    unit,
                    axis: self.axis_names[a].clone(),
                    score,
                    abs_score,
                    site: site.to_string(),
                });
            }
        }
    }

    /// Scores one `[d_model]` unit vector (e.g. a router row or transposed FFN row)
    /// using pre-allocated scratch buffers with zero per-neuron heap allocations.
    fn score_row_unit(
        &mut self,
        class: UnitClass,
        layer: usize,
        expert: Option<usize>,
        unit: usize,
        site: &str,
        row: &[f32],
    ) -> Result<()> {
        self.ensure_layer_capacity(layer)?;
        let norm_sq: f64 = row.iter().map(|&x| (x as f64) * (x as f64)).sum();
        if !norm_sq.is_finite() || norm_sq <= 1e-24 {
            self.scratch_scores.fill(0.0);
            self.scratch_null_scores.fill(0.0);
            self.record_unit_from_scratch(class, layer, expert, unit, site);
            return Ok(());
        }
        let inv_norm = 1.0 / norm_sq.sqrt();
        for (dir, slot) in self.concept_dirs.iter().zip(self.scratch_scores.iter_mut()) {
            let dot: f64 = row.iter().zip(dir.iter()).map(|(&x, &p)| (x as f64) * (p as f64)).sum();
            *slot = (dot * inv_norm) as f32;
        }
        for (dir, slot) in self.null_dirs.iter().zip(self.scratch_null_scores.iter_mut()) {
            let dot: f64 = row.iter().zip(dir.iter()).map(|(&x, &p)| (x as f64) * (p as f64)).sum();
            *slot = (dot * inv_norm) as f32;
        }
        self.record_unit_from_scratch(class, layer, expert, unit, site);
        Ok(())
    }

    /// Streams a `[rows = d_model, cols = n_units]` weight matrix row-by-row, scoring every
    /// column without ever materializing the full 2D matrix in memory.
    ///
    /// `col_signs`, when provided, scales each column's dot product by `-1.0`, `0.0`, or `+1.0`
    /// (preserving sign/zero effects of `scale_in` or `expert_gain` without altering unit norms).
    fn score_columns_streaming<F>(
        &mut self,
        class: UnitClass,
        layer: usize,
        expert: Option<usize>,
        site: &str,
        n_units: usize,
        col_signs: Option<&[f32]>,
        cancel: &AtomicBool,
        mut fill_row: F,
    ) -> Result<()>
    where
        F: FnMut(usize, &mut [f32]) -> Result<()>,
    {
        check_cancelled(cancel)?;
        self.ensure_layer_capacity(layer)?;
        validate_units_per_tensor(n_units, site)?;
        let n_axes = self.concept_dirs.len();
        let n_nulls = self.null_dirs.len();
        let n_dirs = n_axes
            .checked_add(n_nulls)
            .ok_or_else(|| anyhow!("xray direction count overflow"))?;
        let dots_elems = n_dirs
            .checked_mul(n_units)
            .ok_or_else(|| anyhow!("xray score accumulator overflow ({n_dirs} * {n_units})"))?;
        if dots_elems > MAX_XRAY_SCORE_ELEMENTS {
            bail!(
                "xray score accumulator size {dots_elems} ({n_dirs} dirs x {n_units} units) exceeds limit ({MAX_XRAY_SCORE_ELEMENTS})"
            );
        }
        let mut row_buf = vec![0.0f32; n_units];
        let mut col_norm_sq = vec![0.0f64; n_units];
        let mut dots = vec![0.0f64; dots_elems];

        for r in 0..self.d_model {
            if (r & CANCEL_CHECK_MASK) == 0 {
                check_cancelled(cancel)?;
            }
            fill_row(r, &mut row_buf)?;
            for u in 0..n_units {
                let v = row_buf[u] as f64;
                col_norm_sq[u] += v * v;
            }
            for a in 0..n_axes {
                let p = self.concept_dirs[a][r] as f64;
                if p != 0.0 {
                    let row_dots = &mut dots[a * n_units..(a + 1) * n_units];
                    for u in 0..n_units {
                        row_dots[u] += p * (row_buf[u] as f64);
                    }
                }
            }
            for k in 0..n_nulls {
                let p = self.null_dirs[k][r] as f64;
                if p != 0.0 {
                    let base = (n_axes + k) * n_units;
                    let row_dots = &mut dots[base..base + n_units];
                    for u in 0..n_units {
                        row_dots[u] += p * (row_buf[u] as f64);
                    }
                }
            }
        }

        for u in 0..n_units {
            if (u & CANCEL_CHECK_MASK) == 0 {
                check_cancelled(cancel)?;
            }
            let sign = col_signs.map(|s| s[u]).unwrap_or(1.0);
            let norm_sq = col_norm_sq[u];
            let hit_expert = match class {
                UnitClass::Router => Some(u),
                _ => expert,
            };
            if sign == 0.0 || !norm_sq.is_finite() || norm_sq <= 1e-24 {
                self.scratch_scores.fill(0.0);
                self.scratch_null_scores.fill(0.0);
                self.record_unit_from_scratch(class, layer, hit_expert, u, site);
                continue;
            }
            let inv_norm = (sign as f64) / norm_sq.sqrt();
            for (a, slot) in self.scratch_scores.iter_mut().enumerate() {
                *slot = (dots[a * n_units + u] * inv_norm) as f32;
            }
            for (k, slot) in self.scratch_null_scores.iter_mut().enumerate() {
                *slot = (dots[(n_axes + k) * n_units + u] * inv_norm) as f32;
            }
            self.record_unit_from_scratch(class, layer, hit_expert, u, site);
        }
        Ok(())
    }

    fn finish(self, format: XrayFormat, started: Instant) -> Result<XrayReport> {
        if self.total_units_scanned == 0 {
            if self.warnings.is_empty() {
                bail!(
                    "static xray scanned 0 units (no compatible FFN/router weight tensors matched d_model={})",
                    self.d_model
                );
            } else {
                bail!(
                    "static xray scanned 0 units (d_model={}, skipped_tensors={}, first warning: {})",
                    self.d_model,
                    self.skipped_tensors,
                    self.warnings[0]
                );
            }
        }

        let n_axes = self.axis_names.len();
        let null_direction = self.null_dirs.first().cloned().unwrap_or_default();

        let mut axes = Vec::with_capacity(n_axes);
        for a in 0..n_axes {
            let obs_hits = self.shared_hits[a] + self.router_hits[a] + self.routed_hits[a];
            let (null_start, null_len) = self.axis_null_ranges[a];
            let n_null_f = null_len.max(1) as f64;
            let mut sum_sh = 0usize;
            let mut sum_rt = 0usize;
            let mut sum_ro = 0usize;
            let mut ge_count = 0usize;
            let mut null_max_abs = 0.0f32;
            for k in null_start..(null_start + null_len) {
                let sh = self.null_shared_hits[k];
                let rt = self.null_router_hits[k];
                let ro = self.null_routed_hits[k];
                sum_sh += sh;
                sum_rt += rt;
                sum_ro += ro;
                if sh + rt + ro >= obs_hits {
                    ge_count += 1;
                }
                if self.null_max_abs_scores[k] > null_max_abs {
                    null_max_abs = self.null_max_abs_scores[k];
                }
            }
            let null_shared_mean = (sum_sh as f64) / n_null_f;
            let null_router_mean = (sum_rt as f64) / n_null_f;
            let null_routed_mean = (sum_ro as f64) / n_null_f;
            let null_mean = null_shared_mean + null_router_mean + null_routed_mean;
            let enrichment_ratio = (obs_hits as f64 + 0.5) / (null_mean + 0.5);
            let empirical_p_value = (1 + ge_count) as f64 / (null_len + 1) as f64;

            axes.push(XrayAxisSummary {
                name: self.axis_names[a].clone(),
                threshold: self.threshold,
                shared_hits: self.shared_hits[a],
                router_hits: self.router_hits[a],
                routed_hits: self.routed_hits[a],
                null_shared_hits: null_shared_mean.round() as usize,
                null_router_hits: null_router_mean.round() as usize,
                null_routed_hits: null_routed_mean.round() as usize,
                null_shared_mean,
                null_router_mean,
                null_routed_mean,
                empirical_p_value,
                enrichment_ratio,
                null_calibrated: self.axis_null_calibrated[a],
                layer_histogram: self.layer_histograms[a].clone(),
                max_abs_score: self.max_abs_scores[a],
                null_max_abs_score: null_max_abs,
            });
        }

        Ok(XrayReport {
            schema: SCHEMA.to_string(),
            format,
            n_layers: self.n_layers,
            d_model: self.d_model,
            total_units_scanned: self.total_units_scanned,
            elapsed_ms: started.elapsed().as_millis() as u64,
            seed: self.seed,
            null_direction,
            skipped_tensors: self.skipped_tensors,
            warnings: self.warnings,
            axes,
            top_shared: self.top_shared.finish(),
            top_routers: self.top_routers.finish(),
            top_routed: self.top_routed.finish(),
        })
    }
}

// ---- Tensor name classification (GGUF + SafeTensors) ------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TensorRole {
    SharedDown,
    AnchorDown,
    Router,
    RoutedExpertDown(usize),
    FusedRoutedExpertsDown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ClassifiedTensor {
    layer: usize,
    role: TensorRole,
}

const UNEMBED_CANDIDATES: &[&str] = &[
    "output.weight",
    "lm_head.weight",
    "wcls.weight",
    "model.embed_tokens.weight",
    "tok_emb.weight",
    "tok_embeddings.weight",
    "token_embd.weight",
    "transformer.wte.weight",
    "embed_tokens.weight",
];

const FINAL_NORM_CANDIDATES: &[&str] = &[
    "output_norm.weight",
    "final_norm.weight",
    "model.norm.weight",
    "language_model.model.norm.weight",
    "norm.weight",
    "model.final_norm.weight",
    "model.final_norm",
    "transformer.ln_f.weight",
];

fn parse_layer_prefix(name: &str) -> Option<(usize, &str)> {
    const PREFIXES: &[&str] = &[
        "language_model.model.layers.",
        "model.layers.",
        "layers.",
        "blk.",
        "transformer.h.",
        "h.",
    ];
    for prefix in PREFIXES {
        if let Some(after) = name.strip_prefix(prefix) {
            let dot = after.find('.')?;
            let layer: usize = after[..dot].parse().ok()?;
            return Some((layer, &after[dot + 1..]));
        }
    }
    None
}

fn classify_tensor_name(name: &str) -> Option<ClassifiedTensor> {
    let (layer, rest) = parse_layer_prefix(name)?;

    let role = match rest {
        // Shared / dense FFN down-projection
        "ffn.w2.weight"
        | "moe.shared.w2.weight"
        | "mlp.down_proj.weight"
        | "mlp.shared_expert.down_proj.weight"
        | "mlp.shared_experts.down_proj.weight"
        | "mlp.shared_expert.w2.weight"
        | "block_sparse_moe.shared_expert.w2.weight"
        | "feed_forward.w2.weight"
        | "feed_forward.shared_expert.w2.weight"
        | "mlp.c_proj.weight"
        | "ffn_down.weight"
        | "ffn_down_shexp.weight" => TensorRole::SharedDown,

        // Dense anchor spine down-projection
        "ffn.anchor_w2.weight" => TensorRole::AnchorDown,

        // MoE router gates
        "moe.router_w"
        | "moe.router.weight"
        | "mlp.gate.weight"
        | "mlp.router.weight"
        | "block_sparse_moe.gate.weight"
        | "feed_forward.gate.weight"
        | "feed_forward.router.weight"
        | "router.weight"
        | "gate.weight"
        | "ffn_gate_inp.weight" => TensorRole::Router,

        // Fused 3D routed MoE expert down-projections
        "ffn_down_exps.weight"
        | "mlp.experts.down_proj"
        | "mlp.experts.down_proj.weight"
        | "mlp.experts.w2"
        | "mlp.experts.w2.weight"
        | "moe.experts.w2.weight"
        | "block_sparse_moe.experts.w2.weight" => TensorRole::FusedRoutedExpertsDown,

        _ => {
            // Per-expert GGUF naming: `ffn_down.{E}.weight` or `ffn_down_exp.{E}.weight`
            if let Some(mid) = rest
                .strip_prefix("ffn_down.")
                .or_else(|| rest.strip_prefix("ffn_down_exp."))
                .and_then(|s| s.strip_suffix(".weight"))
            {
                if let Ok(e) = mid.parse::<usize>() {
                    return Some(ClassifiedTensor { layer, role: TensorRole::RoutedExpertDown(e) });
                }
            }
            // Per-expert PyTorch / SafeTensors naming: `...experts.{E}.(w2|down_proj)(.weight)?`
            if let Some(pos) = rest.find("experts.") {
                let after = &rest[pos + "experts.".len()..];
                if let Some((e_str, tail)) = after.split_once('.') {
                    if let Ok(e) = e_str.parse::<usize>() {
                        if matches!(tail, "w2.weight" | "down_proj.weight" | "w2" | "down_proj") {
                            return Some(ClassifiedTensor { layer, role: TensorRole::RoutedExpertDown(e) });
                        }
                    }
                }
            }
            return None;
        }
    };

    Some(ClassifiedTensor { layer, role })
}

fn layer_allowed(spec: &XraySpec, layer: usize) -> bool {
    match &spec.layers {
        None => true,
        Some(allowed) => allowed.contains(&layer),
    }
}

// ---- Generic streaming matrix scorers over Read+Seek ------------------------------------

fn score_2d_from_reader<R: Read + Seek>(
    reader: &mut R,
    abs_offset: u64,
    stream_end: u64,
    rows: usize,
    cols: usize,
    dtype: WeightDtype,
    role: TensorRole,
    layer: usize,
    name: &str,
    acc: &mut XrayAccumulator,
    cancel: &AtomicBool,
) -> Result<()> {
    check_cancelled(cancel)?;
    validate_layer_index(layer, name)?;
    validate_units_per_tensor(rows, name)?;
    validate_units_per_tensor(cols, name)?;

    let d_model = acc.d_model;
    let row_bytes = dtype
        .row_bytes(cols)
        .with_context(|| format!("invalid row stride for {name}"))?;
    let total_bytes = (rows as u64)
        .checked_mul(row_bytes as u64)
        .ok_or_else(|| anyhow!("tensor {name} byte size overflow ({rows} * {row_bytes})"))?;
    let end_offset = abs_offset
        .checked_add(total_bytes)
        .ok_or_else(|| anyhow!("tensor {name} end offset overflow"))?;
    if end_offset > stream_end {
        bail!("tensor {name} extends past available bounds ({end_offset} > {stream_end})");
    }

    match role {
        TensorRole::Router => {
            let site = site_name(Site::Router(layer));
            if cols == d_model {
                // Canonical `[n_experts, d_model]`: each row is an expert router vector.
                reader.seek(SeekFrom::Start(abs_offset))?;
                let mut raw = vec![0u8; row_bytes];
                let mut row = vec![0.0f32; cols];
                for e in 0..rows {
                    if (e & CANCEL_CHECK_MASK) == 0 {
                        check_cancelled(cancel)?;
                    }
                    reader.read_exact(&mut raw)?;
                    dequantize_raw_row(dtype, &raw, &mut row);
                    acc.score_row_unit(UnitClass::Router, layer, Some(e), e, &site, &row)?;
                }
            } else if rows == d_model {
                // Transposed `[d_model, n_experts]`: each column is an expert router vector.
                reader.seek(SeekFrom::Start(abs_offset))?;
                let mut raw = vec![0u8; row_bytes];
                acc.score_columns_streaming(UnitClass::Router, layer, None, &site, cols, None, cancel, |_r, out| {
                    reader.read_exact(&mut raw)?;
                    dequantize_raw_row(dtype, &raw, out);
                    Ok(())
                })?;
            } else {
                acc.warn_skip(format!(
                    "skipping router {name}: shape [{rows}, {cols}] incompatible with d_model={d_model}"
                ));
            }
        }
        TensorRole::SharedDown | TensorRole::AnchorDown | TensorRole::RoutedExpertDown(_) => {
            let (class, expert, site) = match role {
                TensorRole::SharedDown => (UnitClass::Shared, None, site_name(Site::FfnHidden(layer))),
                TensorRole::AnchorDown => (UnitClass::Shared, None, site_name(Site::AnchorHidden(layer))),
                TensorRole::RoutedExpertDown(e) => (UnitClass::Routed, Some(e), site_name(Site::ExpertHidden(layer, e))),
                _ => unreachable!(),
            };
            if rows == d_model {
                // Canonical `[d_model, n_hidden]`: stream rows, score columns.
                reader.seek(SeekFrom::Start(abs_offset))?;
                let mut raw = vec![0u8; row_bytes];
                acc.score_columns_streaming(class, layer, expert, &site, cols, None, cancel, |_r, out| {
                    reader.read_exact(&mut raw)?;
                    dequantize_raw_row(dtype, &raw, out);
                    Ok(())
                })?;
            } else if cols == d_model {
                // Transposed `[n_hidden, d_model]`: each row is a neuron's output vector.
                reader.seek(SeekFrom::Start(abs_offset))?;
                let mut raw = vec![0u8; row_bytes];
                let mut row = vec![0.0f32; cols];
                for u in 0..rows {
                    if (u & CANCEL_CHECK_MASK) == 0 {
                        check_cancelled(cancel)?;
                    }
                    reader.read_exact(&mut raw)?;
                    dequantize_raw_row(dtype, &raw, &mut row);
                    acc.score_row_unit(class, layer, expert, u, &site, &row)?;
                }
            } else {
                acc.warn_skip(format!(
                    "skipping FFN down-proj {name}: shape [{rows}, {cols}] incompatible with d_model={d_model}"
                ));
            }
        }
        TensorRole::FusedRoutedExpertsDown => {
            acc.warn_skip(format!("skipping {name}: expected 3D tensor for fused routed experts"));
        }
    }
    Ok(())
}

fn score_3d_experts_from_reader<R: Read + Seek>(
    reader: &mut R,
    abs_offset: u64,
    stream_end: u64,
    n_experts: usize,
    rows: usize,
    cols: usize,
    dtype: WeightDtype,
    layer: usize,
    name: &str,
    acc: &mut XrayAccumulator,
    cancel: &AtomicBool,
) -> Result<()> {
    check_cancelled(cancel)?;
    validate_layer_index(layer, name)?;
    validate_units_per_tensor(n_experts, name)?;
    validate_units_per_tensor(rows, name)?;
    validate_units_per_tensor(cols, name)?;

    let d_model = acc.d_model;
    let row_bytes = dtype
        .row_bytes(cols)
        .with_context(|| format!("invalid row stride for {name}"))?;
    let slice_bytes = (row_bytes as u64)
        .checked_mul(rows as u64)
        .ok_or_else(|| anyhow!("tensor {name} slice byte size overflow"))?;
    let total_bytes = (n_experts as u64)
        .checked_mul(slice_bytes)
        .ok_or_else(|| anyhow!("tensor {name} total byte size overflow"))?;
    let end_offset = abs_offset
        .checked_add(total_bytes)
        .ok_or_else(|| anyhow!("tensor {name} end offset overflow"))?;
    if end_offset > stream_end {
        bail!("tensor {name} extends past available bounds ({end_offset} > {stream_end})");
    }

    if rows == d_model {
        // Canonical per-expert `[d_model, n_hidden]` laid out contiguously per expert.
        reader.seek(SeekFrom::Start(abs_offset))?;
        let mut raw = vec![0u8; row_bytes];
        for e in 0..n_experts {
            check_cancelled(cancel)?;
            let site = site_name(Site::ExpertHidden(layer, e));
            acc.score_columns_streaming(UnitClass::Routed, layer, Some(e), &site, cols, None, cancel, |_r, out| {
                reader.read_exact(&mut raw)?;
                dequantize_raw_row(dtype, &raw, out);
                Ok(())
            })?;
        }
    } else if cols == d_model {
        // Transposed per-expert `[n_hidden, d_model]`.
        let mut raw = vec![0u8; row_bytes];
        let mut row = vec![0.0f32; cols];
        for e in 0..n_experts {
            check_cancelled(cancel)?;
            let site = site_name(Site::ExpertHidden(layer, e));
            let expert_off = (e as u64)
                .checked_mul(slice_bytes)
                .and_then(|o| abs_offset.checked_add(o))
                .ok_or_else(|| anyhow!("3D expert offset overflow for {name} (expert {e})"))?;
            reader.seek(SeekFrom::Start(expert_off))?;
            for u in 0..rows {
                if (u & CANCEL_CHECK_MASK) == 0 {
                    check_cancelled(cancel)?;
                }
                reader.read_exact(&mut raw)?;
                dequantize_raw_row(dtype, &raw, &mut row);
                acc.score_row_unit(UnitClass::Routed, layer, Some(e), u, &site, &row)?;
            }
        }
    } else {
        acc.warn_skip(format!(
            "skipping fused experts {name}: per-expert shape [{rows}, {cols}] incompatible with d_model={d_model}"
        ));
    }
    Ok(())
}

// ---- 1. Loaded in-memory Model scanner --------------------------------------------------

fn score_model_lin_down(
    acc: &mut XrayAccumulator,
    class: UnitClass,
    layer: usize,
    expert: Option<usize>,
    site: &str,
    w2: &Lin,
    gain: Option<&[f32]>,
    cancel: &AtomicBool,
) -> Result<()> {
    let w = w2.weights(FP32);
    let cols = w2.cols;
    let scale_out = w2.scale_out.as_deref();
    let col_signs: Option<Vec<f32>> = match (w2.scale_in.as_deref(), gain) {
        (None, None) => None,
        (si, g) => Some(
            (0..cols)
                .map(|u| {
                    let s = si.map(|v| v[u]).unwrap_or(1.0) * g.map(|v| v[u]).unwrap_or(1.0);
                    if s > 0.0 {
                        1.0
                    } else if s < 0.0 {
                        -1.0
                    } else {
                        0.0
                    }
                })
                .collect(),
        ),
    };
    acc.score_columns_streaming(class, layer, expert, site, cols, col_signs.as_deref(), cancel, |r, out| {
        let src = &w[r * cols..(r + 1) * cols];
        if let Some(so) = scale_out {
            let sr = so[r];
            for (o, &x) in out.iter_mut().zip(src.iter()) {
                *o = x * sr;
            }
        } else {
            out.copy_from_slice(src);
        }
        Ok(())
    })
}

fn score_model_ffn(
    acc: &mut XrayAccumulator,
    class: UnitClass,
    layer: usize,
    expert: Option<usize>,
    site: &str,
    ffn: &Ffn,
    cancel: &AtomicBool,
) -> Result<()> {
    match ffn {
        Ffn::Relu2(r) => {
            score_model_lin_down(acc, class, layer, expert, site, &r.w2, r.gain.as_deref(), cancel)?;
            if expert.is_none() {
                if let Some((_, a2)) = &r.anchor {
                    let anchor_site = site_name(Site::AnchorHidden(layer));
                    score_model_lin_down(acc, UnitClass::Shared, layer, None, &anchor_site, a2, None, cancel)?;
                }
            }
        }
        Ffn::Swiglu(s) => {
            score_model_lin_down(acc, class, layer, expert, site, &s.w2, None, cancel)?;
        }
    }
    Ok(())
}

/// Runs a 0-GPU static weight X-Ray directly over an already-loaded [`Model`] in FP32.
pub fn scan_model_xray(model: &Model, spec: &XraySpec) -> Result<XrayReport> {
    let never_cancel = AtomicBool::new(false);
    scan_model_xray_with_cancel(model, spec, &never_cancel)
}

/// Runs a 0-GPU static weight X-Ray over an already-loaded [`Model`] with cooperative
/// cancellation via `cancel`.
pub fn scan_model_xray_with_cancel(model: &Model, spec: &XraySpec, cancel: &AtomicBool) -> Result<XrayReport> {
    check_cancelled(cancel)?;
    validate_spec(spec)?;
    let started = Instant::now();
    let d_model = model.cfg.dim;
    let n_layers = model.cfg.n_layers;
    let vocab_size = model.cfg.vocab_size;
    validate_d_model(d_model)?;
    validate_layer_count(n_layers, "model")?;
    let final_norm = valid_final_norm(model.final_norm(), d_model);

    let resolved = resolve_axes_and_nulls(spec, d_model, Some(vocab_size), final_norm, cancel, |tid| {
        if tid as usize >= vocab_size {
            bail!("token id {tid} out of range (vocab_size={vocab_size})");
        }
        Ok(model.classifier_row(QuantMode::FP32, tid))
    })?;
    let mut acc = XrayAccumulator::new(n_layers, d_model, spec, resolved)?;

    for (layer, l) in model.layers.iter().enumerate() {
        check_cancelled(cancel)?;
        if !layer_allowed(spec, layer) {
            continue;
        }
        match &l.mixer {
            Mixer::Dense(ffn) => {
                let site = site_name(Site::FfnHidden(layer));
                score_model_ffn(&mut acc, UnitClass::Shared, layer, None, &site, ffn, cancel)?;
            }
            Mixer::Moe(moe) => {
                // Router gate rows (`[n_experts, d_model]`)
                let router_site = site_name(Site::Router(layer));
                let rw = moe.router.weights(FP32);
                let cols = moe.router.cols;
                let si = moe.router.scale_in.as_deref();
                let so = moe.router.scale_out.as_deref();
                let mut row_buf = vec![0.0f32; cols];
                for e in 0..moe.router.rows {
                    if (e & CANCEL_CHECK_MASK) == 0 {
                        check_cancelled(cancel)?;
                    }
                    let src = &rw[e * cols..(e + 1) * cols];
                    if si.is_some() || so.is_some() {
                        let out_s = so.map(|v| v[e]).unwrap_or(1.0);
                        for (j, (&x, dst)) in src.iter().zip(row_buf.iter_mut()).enumerate() {
                            let in_s = si.map(|v| v[j]).unwrap_or(1.0);
                            *dst = x * in_s * out_s;
                        }
                        acc.score_row_unit(UnitClass::Router, layer, Some(e), e, &router_site, &row_buf)?;
                    } else {
                        acc.score_row_unit(UnitClass::Router, layer, Some(e), e, &router_site, src)?;
                    }
                }
                // Shared expert
                if let Some(shared) = &moe.shared {
                    let site = site_name(Site::FfnHidden(layer));
                    score_model_ffn(&mut acc, UnitClass::Shared, layer, None, &site, shared, cancel)?;
                }
                // Optional routed experts
                if spec.include_routed_experts {
                    for (e, exp) in moe.experts.iter().enumerate() {
                        check_cancelled(cancel)?;
                        let site = site_name(Site::ExpertHidden(layer, e));
                        score_model_ffn(&mut acc, UnitClass::Routed, layer, Some(e), &site, exp, cancel)?;
                    }
                }
            }
        }
    }

    acc.finish(XrayFormat::Model, started)
}

// ---- 2. SafeTensors local-seek scanner --------------------------------------------------

#[derive(Debug, Clone)]
struct StTensorLoc {
    name: String,
    dtype_str: String,
    dtype: Option<WeightDtype>,
    shape: Vec<usize>,
    shard_idx: usize,
    abs_offset: u64,
    byte_len: usize,
    file_len: u64,
}

#[derive(Deserialize)]
struct StShardedIndex {
    weight_map: BTreeMap<String, String>,
}

fn parse_st_dtype_str(s: &str) -> Option<WeightDtype> {
    match s {
        "F32" => Some(WeightDtype::F32),
        "F16" => Some(WeightDtype::F16),
        "BF16" => Some(WeightDtype::BF16),
        "F8_E4M3" => Some(WeightDtype::Fp8E4M3),
        _ => None,
    }
}

fn parse_st_dtype(dt: StDtype) -> Option<WeightDtype> {
    match dt {
        StDtype::F32 => Some(WeightDtype::F32),
        StDtype::F16 => Some(WeightDtype::F16),
        StDtype::BF16 => Some(WeightDtype::BF16),
        StDtype::F8_E4M3 => Some(WeightDtype::Fp8E4M3),
        _ => None,
    }
}

fn resolve_safetensors_shards(path: &Path) -> Result<Vec<PathBuf>> {
    if path.is_file() {
        if path
            .file_name()
            .and_then(|n| n.to_str())
            .map(|n| n.ends_with(".index.json"))
            .unwrap_or(false)
        {
            return resolve_sharded_index(path);
        }
        return Ok(vec![path.to_path_buf()]);
    }
    let index = path.join("model.safetensors.index.json");
    if index.is_file() {
        return resolve_sharded_index(&index);
    }
    let single = path.join("model.safetensors");
    if single.is_file() {
        return Ok(vec![single]);
    }
    bail!("no model.safetensors or model.safetensors.index.json found at {}", path.display())
}

fn resolve_sharded_index(index_path: &Path) -> Result<Vec<PathBuf>> {
    let dir = match index_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let canon_dir = std::fs::canonicalize(dir)
        .with_context(|| format!("canonicalizing sharded index directory {}", dir.display()))?;
    let raw = std::fs::read_to_string(index_path).with_context(|| format!("reading {}", index_path.display()))?;
    let idx: StShardedIndex = serde_json::from_str(&raw).with_context(|| format!("parsing {}", index_path.display()))?;
    let mut files = Vec::new();
    for rel in idx.weight_map.values() {
        let rel_path = Path::new(rel);
        if rel.is_empty() || rel_path.is_absolute() {
            bail!("invalid shard path {rel:?} in {}", index_path.display());
        }
        for comp in rel_path.components() {
            match comp {
                std::path::Component::Normal(_) | std::path::Component::CurDir => {}
                std::path::Component::ParentDir
                | std::path::Component::RootDir
                | std::path::Component::Prefix(_) => {
                    bail!("shard path {rel:?} escapes index directory in {}", index_path.display());
                }
            }
        }
        let joined = dir.join(rel_path);
        let canon = std::fs::canonicalize(&joined)
            .with_context(|| format!("resolving shard {} from {}", joined.display(), index_path.display()))?;
        if !canon.starts_with(&canon_dir) {
            bail!("shard path {rel:?} escapes index directory {}", dir.display());
        }
        files.push(canon);
    }
    files.sort();
    files.dedup();
    if files.is_empty() {
        bail!("sharded index {} has empty weight_map", index_path.display());
    }
    Ok(files)
}

fn read_st_header_from_file(
    path: &Path,
    shard_idx: usize,
    out: &mut BTreeMap<String, StTensorLoc>,
    cancel: &AtomicBool,
) -> Result<()> {
    check_cancelled(cancel)?;
    let mut f = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let file_len = f.metadata()?.len();
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)?;
    let header_len_u64 = u64::from_le_bytes(len_buf);
    if header_len_u64 > MAX_ST_HEADER_BYTES as u64 {
        bail!("safetensors header too large ({header_len_u64} bytes) in {}", path.display());
    }
    let data_base = 8u64
        .checked_add(header_len_u64)
        .ok_or_else(|| anyhow!("header offset overflow"))?;
    if data_base > file_len {
        bail!(
            "safetensors header extends past EOF ({data_base} > {file_len}) in {}",
            path.display()
        );
    }
    let header_len = header_len_u64 as usize;
    let mut header_bytes = vec![0u8; header_len];
    f.read_exact(&mut header_bytes)?;
    let v: serde_json::Value = serde_json::from_slice(&header_bytes)
        .with_context(|| format!("parsing safetensors JSON header in {}", path.display()))?;
    let obj = v.as_object().ok_or_else(|| anyhow!("invalid safetensors header in {}", path.display()))?;
    for (idx, (name, entry)) in obj.iter().enumerate() {
        if (idx & CANCEL_CHECK_MASK) == 0 {
            check_cancelled(cancel)?;
        }
        if name == "__metadata__" {
            continue;
        }
        if let Some((layer, _)) = parse_layer_prefix(name) {
            validate_layer_index(layer, name)?;
        }
        let dtype_str = entry["dtype"].as_str().unwrap_or("?").to_string();
        let dtype = parse_st_dtype_str(&dtype_str);
        let shape: Vec<usize> = entry["shape"]
            .as_array()
            .ok_or_else(|| anyhow!("tensor {name} missing shape in {}", path.display()))?
            .iter()
            .map(|x| {
                x.as_u64()
                    .and_then(|v| usize::try_from(v).ok())
                    .ok_or_else(|| anyhow!("bad shape dim for {name}"))
            })
            .collect::<Result<_>>()?;
        let offsets = entry["data_offsets"]
            .as_array()
            .filter(|a| a.len() == 2)
            .ok_or_else(|| anyhow!("tensor {name} missing data_offsets in {}", path.display()))?;
        let start = offsets[0].as_u64().ok_or_else(|| anyhow!("bad start offset for {name}"))?;
        let end = offsets[1].as_u64().ok_or_else(|| anyhow!("bad end offset for {name}"))?;
        if end < start {
            bail!("tensor {name} has inverted data_offsets [{start}, {end}]");
        }
        let abs_offset = data_base.checked_add(start).ok_or_else(|| anyhow!("offset overflow for {name}"))?;
        let abs_end = data_base.checked_add(end).ok_or_else(|| anyhow!("end offset overflow for {name}"))?;
        if abs_end > file_len {
            bail!("tensor {name} extends past EOF ({abs_end} > {file_len}) in {}", path.display());
        }
        let byte_len = usize::try_from(end - start).map_err(|_| anyhow!("byte_len overflow for {name}"))?;
        out.insert(
            name.clone(),
            StTensorLoc {
                name: name.clone(),
                dtype_str,
                dtype,
                shape,
                shard_idx,
                abs_offset,
                byte_len,
                file_len,
            },
        );
    }
    Ok(())
}

fn find_unembed_st(tensors: &BTreeMap<String, StTensorLoc>) -> Option<&StTensorLoc> {
    for &cand in UNEMBED_CANDIDATES {
        if let Some(t) = tensors.get(cand) {
            if t.shape.len() == 2 {
                return Some(t);
            }
        }
    }
    None
}

fn find_final_norm_st(tensors: &BTreeMap<String, StTensorLoc>, expected_d: Option<usize>) -> Option<&StTensorLoc> {
    for &cand in FINAL_NORM_CANDIDATES {
        if let Some(t) = tensors.get(cand) {
            if t.shape.len() == 1 && expected_d.map_or(true, |d| t.shape[0] == d) {
                return Some(t);
            }
        }
    }
    None
}

fn infer_st_d_model(
    tensors: &BTreeMap<String, StTensorLoc>,
    spec: &XraySpec,
    unembed: Option<&StTensorLoc>,
    final_norm: Option<&StTensorLoc>,
) -> Result<usize> {
    if let Some(u) = unembed {
        // Factorized tied embedding (`tok_emb.weight` [V, emb_d] + `emb_proj.weight` [d_model, emb_d])
        if u.name == "tok_emb.weight" {
            if let Some(ep) = tensors.get("emb_proj.weight") {
                if ep.shape.len() == 2 && ep.shape[1] == u.shape[1] {
                    return Ok(ep.shape[0]);
                }
            }
        }
        return Ok(u.shape[1]);
    }
    if let Some(norm) = final_norm {
        return Ok(norm.shape[0]);
    }
    if let Some(explicit) = spec.axes.iter().find_map(|a| a.direction.as_deref().filter(|d| !d.is_empty())) {
        return Ok(explicit.len());
    }
    bail!("cannot infer d_model: no unembedding/final_norm tensor and no explicit axis direction found")
}

fn load_st_final_norm_from_pool(
    pool: &mut ShardFilePool,
    loc: &StTensorLoc,
    d_model: usize,
) -> Result<Option<Vec<f32>>> {
    validate_d_model(d_model)?;
    if loc.shape != [d_model] {
        return Ok(None);
    }
    let Some(dtype) = loc.dtype else {
        return Ok(None);
    };
    let rb = dtype.row_bytes(d_model)?;
    let end_off = loc
        .abs_offset
        .checked_add(rb as u64)
        .ok_or_else(|| anyhow!("final_norm offset overflow"))?;
    if loc.byte_len < rb || end_off > loc.file_len {
        return Ok(None);
    }
    let rdr = pool.reader(loc.shard_idx)?;
    rdr.seek(SeekFrom::Start(loc.abs_offset))?;
    let mut raw = vec![0u8; rb];
    rdr.read_exact(&mut raw)?;
    let mut norm = vec![0.0f32; d_model];
    dequantize_raw_row(dtype, &raw, &mut norm);
    Ok(valid_final_norm(&norm, d_model).map(|n| n.to_vec()))
}

struct ShardFilePool {
    paths: Vec<PathBuf>,
    open: Option<(usize, BufReader<File>)>,
}

impl ShardFilePool {
    fn new(paths: Vec<PathBuf>) -> Self {
        Self { paths, open: None }
    }

    fn reader(&mut self, shard_idx: usize) -> Result<&mut BufReader<File>> {
        let reopen = match &self.open {
            Some((idx, _)) => *idx != shard_idx,
            None => true,
        };
        if reopen {
            let f = File::open(&self.paths[shard_idx])
                .with_context(|| format!("opening shard {}", self.paths[shard_idx].display()))?;
            self.open = Some((shard_idx, BufReader::with_capacity(IO_BUF_CAPACITY, f)));
        }
        Ok(&mut self.open.as_mut().unwrap().1)
    }
}

struct StUnembedContext {
    name: String,
    shard_idx: usize,
    abs_offset: u64,
    byte_len: usize,
    file_len: u64,
    dtype: WeightDtype,
    vocab_size: usize,
    emb_d: usize,
    row_bytes: usize,
    emb_proj: Option<(usize, Vec<f32>)>,
}

impl StUnembedContext {
    fn open(
        pool: &mut ShardFilePool,
        tensors: &BTreeMap<String, StTensorLoc>,
        unembed: &StTensorLoc,
    ) -> Result<Self> {
        let dtype = unembed.dtype.ok_or_else(|| {
            anyhow!("unembedding tensor {} has unsupported dtype {}", unembed.name, unembed.dtype_str)
        })?;
        let vocab_size = unembed.shape[0];
        let emb_d = unembed.shape[1];
        validate_d_model(emb_d)?;
        let row_bytes = dtype.row_bytes(emb_d)?;
        let need_bytes = (vocab_size as u64)
            .checked_mul(row_bytes as u64)
            .ok_or_else(|| anyhow!("unembedding tensor {} byte size overflow", unembed.name))?;
        let end_offset = unembed
            .abs_offset
            .checked_add(need_bytes)
            .ok_or_else(|| anyhow!("unembedding tensor {} end offset overflow", unembed.name))?;
        if (unembed.byte_len as u64) < need_bytes || end_offset > unembed.file_len {
            bail!(
                "unembedding tensor {} truncated (byte_len={}, expected={need_bytes}, file_len={})",
                unembed.name,
                unembed.byte_len,
                unembed.file_len
            );
        }

        let emb_proj = if unembed.name == "tok_emb.weight" {
            if let Some(ep) = tensors.get("emb_proj.weight") {
                if ep.shape.len() == 2 && ep.shape[1] == emb_d {
                    validate_d_model(ep.shape[0])?;
                    let ep_dt = ep.dtype.ok_or_else(|| {
                        anyhow!("emb_proj.weight has unsupported dtype {}", ep.dtype_str)
                    })?;
                    let ep_rb = ep_dt.row_bytes(ep.shape[1])?;
                    let ep_need = (ep.shape[0] as u64)
                        .checked_mul(ep_rb as u64)
                        .ok_or_else(|| anyhow!("emb_proj.weight byte size overflow"))?;
                    let ep_end = ep
                        .abs_offset
                        .checked_add(ep_need)
                        .ok_or_else(|| anyhow!("emb_proj.weight end offset overflow"))?;
                    if (ep.byte_len as u64) < ep_need || ep_end > ep.file_len {
                        bail!(
                            "emb_proj.weight truncated (byte_len={}, expected={ep_need}, file_len={})",
                            ep.byte_len,
                            ep.file_len
                        );
                    }
                    let mat_len = ep
                        .shape[0]
                        .checked_mul(ep.shape[1])
                        .ok_or_else(|| anyhow!("emb_proj.weight element count overflow"))?;
                    let rdr = pool.reader(ep.shard_idx)?;
                    rdr.seek(SeekFrom::Start(ep.abs_offset))?;
                    let mut raw = vec![0u8; ep_rb];
                    let mut mat = vec![0.0f32; mat_len];
                    for r in 0..ep.shape[0] {
                        rdr.read_exact(&mut raw)?;
                        dequantize_raw_row(ep_dt, &raw, &mut mat[r * emb_d..(r + 1) * emb_d]);
                    }
                    Some((ep.shape[0], mat))
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        Ok(Self {
            name: unembed.name.clone(),
            shard_idx: unembed.shard_idx,
            abs_offset: unembed.abs_offset,
            byte_len: unembed.byte_len,
            file_len: unembed.file_len,
            dtype,
            vocab_size,
            emb_d,
            row_bytes,
            emb_proj,
        })
    }

    fn read_row(&self, pool: &mut ShardFilePool, tid: u32) -> Result<Vec<f32>> {
        if tid as usize >= self.vocab_size {
            bail!("token id {tid} out of range for {} (vocab_size={})", self.name, self.vocab_size);
        }
        let rel_off = (tid as u64)
            .checked_mul(self.row_bytes as u64)
            .ok_or_else(|| anyhow!("unembedding row offset overflow"))?;
        let rel_end = rel_off
            .checked_add(self.row_bytes as u64)
            .ok_or_else(|| anyhow!("unembedding row end offset overflow"))?;
        if rel_end > self.byte_len as u64 {
            bail!("unembedding tensor {} truncated at token {tid}", self.name);
        }
        let off = self
            .abs_offset
            .checked_add(rel_off)
            .ok_or_else(|| anyhow!("unembedding row absolute offset overflow"))?;
        let abs_end = off
            .checked_add(self.row_bytes as u64)
            .ok_or_else(|| anyhow!("unembedding row absolute end overflow"))?;
        if abs_end > self.file_len {
            bail!("unembedding tensor {} extends past EOF at token {tid}", self.name);
        }
        let rdr = pool.reader(self.shard_idx)?;
        rdr.seek(SeekFrom::Start(off))?;
        let mut raw = vec![0u8; self.row_bytes];
        rdr.read_exact(&mut raw)?;
        let mut row = vec![0.0f32; self.emb_d];
        dequantize_raw_row(self.dtype, &raw, &mut row);
        if let Some((d_model, ref ep)) = self.emb_proj {
            let mut proj = vec![0.0f32; d_model];
            for r in 0..d_model {
                let ep_row = &ep[r * self.emb_d..(r + 1) * self.emb_d];
                proj[r] = ep_row.iter().zip(row.iter()).map(|(&a, &b)| a * b).sum();
            }
            Ok(proj)
        } else {
            Ok(row)
        }
    }
}

/// Runs a 0-GPU local-seek static weight X-Ray on a single `.safetensors` file, a sharded
/// `.safetensors.index.json`, or a model directory containing either.
///
/// Only the JSON header(s), requested unembedding rows, optional final RMSNorm gain vector,
/// and one target layer tensor row at a time are read from disk via `File` + `Seek`.
pub fn scan_safetensors_xray(path: &Path, spec: &XraySpec) -> Result<XrayReport> {
    let never_cancel = AtomicBool::new(false);
    scan_safetensors_xray_with_cancel(path, spec, &never_cancel)
}

/// Runs a 0-GPU local-seek static weight X-Ray on SafeTensors with cooperative cancellation.
pub fn scan_safetensors_xray_with_cancel(
    path: &Path,
    spec: &XraySpec,
    cancel: &AtomicBool,
) -> Result<XrayReport> {
    check_cancelled(cancel)?;
    validate_spec(spec)?;
    let started = Instant::now();
    let shards = resolve_safetensors_shards(path)?;
    let mut tensors = BTreeMap::new();
    for (idx, shard_path) in shards.iter().enumerate() {
        check_cancelled(cancel)?;
        read_st_header_from_file(shard_path, idx, &mut tensors, cancel)?;
    }

    let unembed = find_unembed_st(&tensors).cloned();
    let final_norm_loc = find_final_norm_st(&tensors, None).cloned();
    let d_model = infer_st_d_model(&tensors, spec, unembed.as_ref(), final_norm_loc.as_ref())?;
    validate_d_model(d_model)?;
    let mut pool = ShardFilePool::new(shards);

    let needs_tokens = spec.axes.iter().any(|a| !a.has_explicit_direction());
    let unembed_ctx = if needs_tokens {
        let u = unembed
            .as_ref()
            .ok_or_else(|| anyhow!("token-based concept axis requested, but no unembedding tensor found in safetensors"))?;
        Some(StUnembedContext::open(&mut pool, &tensors, u)?)
    } else {
        None
    };
    let final_norm = if needs_tokens {
        match find_final_norm_st(&tensors, Some(d_model)) {
            Some(loc) => load_st_final_norm_from_pool(&mut pool, loc, d_model)?,
            None => None,
        }
    } else {
        None
    };
    let vocab_size = unembed_ctx.as_ref().map(|c| c.vocab_size);

    let resolved = resolve_axes_and_nulls(spec, d_model, vocab_size, final_norm.as_deref(), cancel, |tid| {
        let ctx = unembed_ctx
            .as_ref()
            .ok_or_else(|| anyhow!("token-based concept axis requested, but no unembedding tensor found in safetensors"))?;
        ctx.read_row(&mut pool, tid)
    })?;

    // Group target tensors by layer so we stream layer-by-layer in deterministic order.
    let mut by_layer: BTreeMap<usize, Vec<(TensorRole, StTensorLoc)>> = BTreeMap::new();
    let mut max_layer: Option<usize> = None;
    for loc in tensors.values() {
        if let Some(c) = classify_tensor_name(&loc.name) {
            validate_layer_index(c.layer, &loc.name)?;
            max_layer = Some(max_layer.map_or(c.layer, |m| m.max(c.layer)));
            if !spec.include_routed_experts
                && matches!(c.role, TensorRole::RoutedExpertDown(_) | TensorRole::FusedRoutedExpertsDown)
            {
                continue;
            }
            if layer_allowed(spec, c.layer) {
                by_layer.entry(c.layer).or_default().push((c.role, loc.clone()));
            }
        }
    }
    let n_layers = max_layer.map(|m| m + 1).unwrap_or(0);
    validate_layer_count(n_layers, "safetensors")?;
    let mut acc = XrayAccumulator::new(n_layers, d_model, spec, resolved)?;

    for (layer, items) in by_layer {
        check_cancelled(cancel)?;
        for (role, loc) in items {
            check_cancelled(cancel)?;
            let Some(dtype) = loc.dtype else {
                acc.warn_skip(format!("skipping {}: unsupported safetensors dtype {}", loc.name, loc.dtype_str));
                continue;
            };
            let tensor_end = loc
                .abs_offset
                .checked_add(loc.byte_len as u64)
                .ok_or_else(|| anyhow!("tensor {} end offset overflow", loc.name))?
                .min(loc.file_len);
            let rdr = pool.reader(loc.shard_idx)?;
            match (role, loc.shape.as_slice()) {
                (TensorRole::FusedRoutedExpertsDown, &[n_exp, r, c]) => {
                    score_3d_experts_from_reader(
                        rdr,
                        loc.abs_offset,
                        tensor_end,
                        n_exp,
                        r,
                        c,
                        dtype,
                        layer,
                        &loc.name,
                        &mut acc,
                        cancel,
                    )?;
                }
                (_, &[r, c]) => {
                    score_2d_from_reader(
                        rdr,
                        loc.abs_offset,
                        tensor_end,
                        r,
                        c,
                        dtype,
                        role,
                        layer,
                        &loc.name,
                        &mut acc,
                        cancel,
                    )?;
                }
                _ => {
                    acc.warn_skip(format!("skipping {}: unexpected shape {:?} for {:?}", loc.name, loc.shape, role));
                }
            }
        }
    }

    acc.finish(XrayFormat::Safetensors, started)
}

/// Runs a static weight X-Ray over an in-memory SafeTensors buffer using `safetensors::SafeTensors`
/// zero-copy tensor views (useful for tests or memory-mapped buffers).
pub fn scan_safetensors_bytes(bytes: &[u8], spec: &XraySpec) -> Result<XrayReport> {
    let never_cancel = AtomicBool::new(false);
    scan_safetensors_bytes_with_cancel(bytes, spec, &never_cancel)
}

/// Runs a static weight X-Ray over an in-memory SafeTensors buffer with cooperative cancellation.
pub fn scan_safetensors_bytes_with_cancel(
    bytes: &[u8],
    spec: &XraySpec,
    cancel: &AtomicBool,
) -> Result<XrayReport> {
    check_cancelled(cancel)?;
    validate_spec(spec)?;
    let started = Instant::now();
    let st = SafeTensors::deserialize(bytes).map_err(|e| anyhow!("invalid safetensors buffer: {e}"))?;

    let mut meta: BTreeMap<String, (Option<WeightDtype>, String, Vec<usize>)> = BTreeMap::new();
    for (idx, (name, view)) in st.tensors().into_iter().enumerate() {
        if (idx & CANCEL_CHECK_MASK) == 0 {
            check_cancelled(cancel)?;
        }
        if let Some((layer, _)) = parse_layer_prefix(&name) {
            validate_layer_index(layer, &name)?;
        }
        meta.insert(name, (parse_st_dtype(view.dtype()), format!("{:?}", view.dtype()), view.shape().to_vec()));
    }

    let unembed_name = UNEMBED_CANDIDATES
        .iter()
        .copied()
        .find(|&cand| meta.get(cand).map(|(_, _, s)| s.len() == 2).unwrap_or(false));
    let final_norm_any = FINAL_NORM_CANDIDATES
        .iter()
        .copied()
        .find(|&cand| meta.get(cand).map(|(_, _, s)| s.len() == 1).unwrap_or(false));

    let d_model = if let Some(uname) = unembed_name {
        let (_, _, shape) = &meta[uname];
        if uname == "tok_emb.weight" {
            if let Some((_, _, ep_s)) = meta.get("emb_proj.weight") {
                if ep_s.len() == 2 && ep_s[1] == shape[1] {
                    ep_s[0]
                } else {
                    shape[1]
                }
            } else {
                shape[1]
            }
        } else {
            shape[1]
        }
    } else if let Some(nname) = final_norm_any {
        meta[nname].2[0]
    } else if let Some(explicit) = spec.axes.iter().find_map(|a| a.direction.as_deref().filter(|d| !d.is_empty())) {
        explicit.len()
    } else {
        bail!("cannot infer d_model: no unembedding/final_norm tensor and no explicit axis direction found")
    };
    validate_d_model(d_model)?;

    let needs_tokens = spec.axes.iter().any(|a| !a.has_explicit_direction());
    let final_norm = if needs_tokens {
        let mut loaded = None;
        for &cand in FINAL_NORM_CANDIDATES {
            if let Some((Some(dt), _, shape)) = meta.get(cand) {
                if shape.as_slice() == [d_model] {
                    if let (Ok(rb), Ok(view)) = (dt.row_bytes(d_model), st.tensor(cand)) {
                        if view.data().len() >= rb {
                            let mut norm = vec![0.0f32; d_model];
                            dequantize_raw_row(*dt, &view.data()[..rb], &mut norm);
                            if valid_final_norm(&norm, d_model).is_some() {
                                loaded = Some(norm);
                                break;
                            }
                        }
                    }
                }
            }
        }
        loaded
    } else {
        None
    };

    let (vocab_size, emb_d, unembed_dt, unembed_rb, unembed_data, emb_proj) = if needs_tokens {
        let uname = unembed_name
            .ok_or_else(|| anyhow!("token-based concept axis requested, but no unembedding tensor found"))?;
        let view = st.tensor(uname).map_err(|e| anyhow!("tensor {uname}: {e}"))?;
        let dtype = parse_st_dtype(view.dtype())
            .ok_or_else(|| anyhow!("unembedding tensor {uname} has unsupported dtype {:?}", view.dtype()))?;
        let vocab_size = view.shape()[0];
        let emb_d = view.shape()[1];
        validate_d_model(emb_d)?;
        let rb = dtype.row_bytes(emb_d)?;
        let data = view.data();
        let need_bytes = vocab_size
            .checked_mul(rb)
            .ok_or_else(|| anyhow!("unembedding tensor {uname} byte size overflow"))?;
        if data.len() < need_bytes {
            bail!("unembedding tensor {uname} truncated ({} < {need_bytes})", data.len());
        }

        let emb_proj = if uname == "tok_emb.weight" {
            if let Ok(ep_view) = st.tensor("emb_proj.weight") {
                if ep_view.shape().len() == 2 && ep_view.shape()[1] == emb_d {
                    let ep_d = ep_view.shape()[0];
                    validate_d_model(ep_d)?;
                    let ep_dt = parse_st_dtype(ep_view.dtype())
                        .ok_or_else(|| anyhow!("emb_proj.weight has unsupported dtype {:?}", ep_view.dtype()))?;
                    let ep_rb = ep_dt.row_bytes(emb_d)?;
                    let ep_need = ep_d
                        .checked_mul(ep_rb)
                        .ok_or_else(|| anyhow!("emb_proj.weight byte size overflow"))?;
                    if ep_view.data().len() < ep_need {
                        bail!("emb_proj.weight truncated ({} < {ep_need})", ep_view.data().len());
                    }
                    let mat_len = ep_d
                        .checked_mul(emb_d)
                        .ok_or_else(|| anyhow!("emb_proj.weight element count overflow"))?;
                    let mut mat = vec![0.0f32; mat_len];
                    for r in 0..ep_d {
                        let start = r
                            .checked_mul(ep_rb)
                            .ok_or_else(|| anyhow!("emb_proj.weight offset overflow"))?;
                        let end = start
                            .checked_add(ep_rb)
                            .ok_or_else(|| anyhow!("emb_proj.weight end offset overflow"))?;
                        let raw = ep_view
                            .data()
                            .get(start..end)
                            .ok_or_else(|| anyhow!("emb_proj.weight truncated at row {r}"))?;
                        dequantize_raw_row(ep_dt, raw, &mut mat[r * emb_d..(r + 1) * emb_d]);
                    }
                    Some((ep_d, mat))
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        (Some(vocab_size), emb_d, Some(dtype), rb, data, emb_proj)
    } else {
        (None, 0, None, 0, &[][..], None)
    };

    let resolved = resolve_axes_and_nulls(spec, d_model, vocab_size, final_norm.as_deref(), cancel, |tid| {
        let v = vocab_size.ok_or_else(|| anyhow!("token-based concept axis requested, but no unembedding tensor found"))?;
        let dtype = unembed_dt.ok_or_else(|| anyhow!("missing unembedding dtype"))?;
        if tid as usize >= v {
            bail!("token id {tid} out of range (vocab_size={v})");
        }
        let start = (tid as usize)
            .checked_mul(unembed_rb)
            .ok_or_else(|| anyhow!("unembedding row offset overflow"))?;
        let end = start
            .checked_add(unembed_rb)
            .ok_or_else(|| anyhow!("unembedding row end offset overflow"))?;
        let raw = unembed_data
            .get(start..end)
            .ok_or_else(|| anyhow!("unembedding tensor truncated at token {tid}"))?;
        let mut row = vec![0.0f32; emb_d];
        dequantize_raw_row(dtype, raw, &mut row);
        if let Some((dm, ref ep)) = emb_proj {
            let mut proj = vec![0.0f32; dm];
            for r in 0..dm {
                proj[r] = ep[r * emb_d..(r + 1) * emb_d].iter().zip(row.iter()).map(|(&a, &b)| a * b).sum();
            }
            Ok(proj)
        } else {
            Ok(row)
        }
    })?;

    let mut by_layer: BTreeMap<usize, Vec<(TensorRole, String)>> = BTreeMap::new();
    let mut max_layer: Option<usize> = None;
    for name in meta.keys() {
        if let Some(c) = classify_tensor_name(name) {
            validate_layer_index(c.layer, name)?;
            max_layer = Some(max_layer.map_or(c.layer, |m| m.max(c.layer)));
            if !spec.include_routed_experts
                && matches!(c.role, TensorRole::RoutedExpertDown(_) | TensorRole::FusedRoutedExpertsDown)
            {
                continue;
            }
            if layer_allowed(spec, c.layer) {
                by_layer.entry(c.layer).or_default().push((c.role, name.clone()));
            }
        }
    }
    let n_layers = max_layer.map(|m| m + 1).unwrap_or(0);
    validate_layer_count(n_layers, "safetensors")?;
    let mut acc = XrayAccumulator::new(n_layers, d_model, spec, resolved)?;

    for (layer, items) in by_layer {
        check_cancelled(cancel)?;
        for (role, name) in items {
            check_cancelled(cancel)?;
            let (dtype_opt, dtype_str, shape) = &meta[&name];
            let Some(dtype) = *dtype_opt else {
                acc.warn_skip(format!("skipping {name}: unsupported safetensors dtype {dtype_str}"));
                continue;
            };
            let view = st.tensor(&name).map_err(|e| anyhow!("tensor {name}: {e}"))?;
            let view_len = view.data().len() as u64;
            let mut cur = Cursor::new(view.data());
            match (role, shape.as_slice()) {
                (TensorRole::FusedRoutedExpertsDown, &[n_exp, r, c]) => {
                    score_3d_experts_from_reader(
                        &mut cur, 0, view_len, n_exp, r, c, dtype, layer, &name, &mut acc, cancel,
                    )?;
                }
                (_, &[r, c]) => {
                    score_2d_from_reader(&mut cur, 0, view_len, r, c, dtype, role, layer, &name, &mut acc, cancel)?;
                }
                _ => {
                    acc.warn_skip(format!("skipping {name}: unexpected shape {shape:?} for {role:?}"));
                }
            }
        }
    }

    acc.finish(XrayFormat::Safetensors, started)
}

// ---- 3. GGUF local-seek streaming scanner -----------------------------------------------

#[derive(Debug, Clone)]
struct GgufHeaderTensor {
    name: String,
    /// GGML dimension order `[ne0, ne1, ...]` where `ne0` is contiguous (`cols`).
    dims: Vec<usize>,
    ggml_type: GgmlType,
    abs_offset: u64,
}

struct GgufHeaderIndex {
    file_len: u64,
    architecture: Option<String>,
    block_count: Option<usize>,
    embedding_length: Option<usize>,
    tensors: BTreeMap<String, GgufHeaderTensor>,
}

fn read_u8<R: Read>(r: &mut R) -> Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn read_u16<R: Read>(r: &mut R) -> Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_gguf_string<R: Read + Seek>(r: &mut R, file_len: u64) -> Result<String> {
    let len_u64 = read_u64(r)?;
    let len = usize::try_from(len_u64).map_err(|_| anyhow!("GGUF string length overflow"))?;
    if len > MAX_GGUF_STRING_LEN {
        bail!("GGUF header string too large ({len} bytes > max {MAX_GGUF_STRING_LEN})");
    }
    let pos = r.stream_position()?;
    let end = pos
        .checked_add(len_u64)
        .ok_or_else(|| anyhow!("GGUF string offset overflow"))?;
    if end > file_len {
        bail!("GGUF header string extends past EOF ({end} > {file_len})");
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn seek_forward_checked<R: Seek>(r: &mut R, delta: u64, file_len: u64, label: &str) -> Result<()> {
    let pos = r.stream_position()?;
    let end = pos
        .checked_add(delta)
        .ok_or_else(|| anyhow!("{label} offset overflow"))?;
    if end > file_len {
        bail!("{label} extends past EOF ({end} > {file_len})");
    }
    let rel = i64::try_from(delta).map_err(|_| anyhow!("{label} skip overflow"))?;
    r.seek_relative(rel)?;
    Ok(())
}

fn skip_gguf_value<R: Read + Seek>(r: &mut R, ty: u32, depth: usize, file_len: u64) -> Result<()> {
    const MAX_DEPTH: usize = 16;
    if depth > MAX_DEPTH {
        bail!("GGUF metadata nesting exceeds limit ({MAX_DEPTH})");
    }
    match ty {
        0 | 1 | 7 => {
            seek_forward_checked(r, 1, file_len, "GGUF scalar")?;
        }
        2 | 3 => {
            seek_forward_checked(r, 2, file_len, "GGUF scalar")?;
        }
        4 | 5 | 6 => {
            seek_forward_checked(r, 4, file_len, "GGUF scalar")?;
        }
        10 | 11 | 12 => {
            seek_forward_checked(r, 8, file_len, "GGUF scalar")?;
        }
        8 => {
            let len = read_u64(r)?;
            if len > MAX_GGUF_STRING_LEN as u64 {
                bail!("GGUF metadata string length {len} exceeds limit ({MAX_GGUF_STRING_LEN})");
            }
            seek_forward_checked(r, len, file_len, "GGUF string")?;
        }
        9 => {
            let elem_ty = read_u32(r)?;
            let count = read_u64(r)?;
            if count > MAX_GGUF_ARRAY_LEN {
                bail!("GGUF metadata array length {count} exceeds limit ({MAX_GGUF_ARRAY_LEN})");
            }
            let fixed_elem_bytes: Option<u64> = match elem_ty {
                0 | 1 | 7 => Some(1),
                2 | 3 => Some(2),
                4 | 5 | 6 => Some(4),
                10 | 11 | 12 => Some(8),
                _ => None,
            };
            if let Some(sz) = fixed_elem_bytes {
                let total = count
                    .checked_mul(sz)
                    .ok_or_else(|| anyhow!("GGUF array skip overflow"))?;
                seek_forward_checked(r, total, file_len, "GGUF array")?;
            } else {
                for _ in 0..count {
                    skip_gguf_value(r, elem_ty, depth + 1, file_len)?;
                }
            }
        }
        other => bail!("unknown GGUF metadata type {other}"),
    }
    Ok(())
}

fn read_gguf_u64_scalar<R: Read + Seek>(r: &mut R, ty: u32, file_len: u64) -> Result<Option<u64>> {
    Ok(match ty {
        0 => Some(read_u8(r)? as u64),
        2 => Some(read_u16(r)? as u64),
        4 => Some(read_u32(r)? as u64),
        5 => {
            let v = read_u32(r)? as i32;
            (v >= 0).then_some(v as u64)
        }
        10 => Some(read_u64(r)?),
        11 => {
            let v = read_u64(r)? as i64;
            (v >= 0).then_some(v as u64)
        }
        _ => {
            skip_gguf_value(r, ty, 0, file_len)?;
            None
        }
    })
}

/// Parses ONLY the GGUF v2/v3 header and tensor table via `Read + Seek`, skipping large
/// metadata arrays (`tokenizer.ggml.tokens`, etc.) without allocating them.
fn parse_gguf_header_index<R: Read + Seek>(r: &mut R, cancel: &AtomicBool) -> Result<GgufHeaderIndex> {
    check_cancelled(cancel)?;
    let file_len = r.seek(SeekFrom::End(0))?;
    r.seek(SeekFrom::Start(0))?;

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != GGUF_MAGIC {
        bail!("not a GGUF file (bad magic)");
    }
    let version = read_u32(r)?;
    if !(2..=3).contains(&version) {
        bail!("unsupported GGUF version {version} (supported: 2, 3)");
    }
    let n_tensors = usize::try_from(read_u64(r)?).map_err(|_| anyhow!("GGUF tensor count overflow"))?;
    if n_tensors > MAX_GGUF_TENSORS {
        bail!("GGUF tensor count {n_tensors} exceeds limit ({MAX_GGUF_TENSORS})");
    }
    let n_kv = usize::try_from(read_u64(r)?).map_err(|_| anyhow!("GGUF kv count overflow"))?;
    if n_kv > MAX_GGUF_KV {
        bail!("GGUF kv count {n_kv} exceeds limit ({MAX_GGUF_KV})");
    }

    let mut alignment = GGUF_DEFAULT_ALIGNMENT as u64;
    let mut architecture: Option<String> = None;
    let mut scalar_u64: BTreeMap<String, u64> = BTreeMap::new();

    for i in 0..n_kv {
        if (i & CANCEL_CHECK_MASK) == 0 {
            check_cancelled(cancel)?;
        }
        let key = read_gguf_string(r, file_len)?;
        let ty = read_u32(r)?;
        if key == "general.architecture" && ty == 8 {
            architecture = Some(read_gguf_string(r, file_len)?);
        } else if key == "general.alignment" {
            if let Some(a) = read_gguf_u64_scalar(r, ty, file_len)? {
                alignment = a.max(1);
            }
        } else if key.ends_with(".block_count") || key.ends_with(".embedding_length") {
            if let Some(v) = read_gguf_u64_scalar(r, ty, file_len)? {
                scalar_u64.insert(key, v);
            }
        } else {
            skip_gguf_value(r, ty, 0, file_len)?;
        }
    }

    let block_count_u64 = architecture
        .as_deref()
        .and_then(|a| scalar_u64.get(&format!("{a}.block_count")).copied())
        .or_else(|| scalar_u64.iter().find(|(k, _)| k.ends_with(".block_count")).map(|(_, &v)| v));
    if let Some(bc) = block_count_u64 {
        if bc >= MAX_XRAY_LAYERS as u64 {
            bail!("GGUF block_count {bc} exceeds limit (< {MAX_XRAY_LAYERS})");
        }
    }
    let embedding_length_u64 = architecture
        .as_deref()
        .and_then(|a| scalar_u64.get(&format!("{a}.embedding_length")).copied())
        .or_else(|| scalar_u64.iter().find(|(k, _)| k.ends_with(".embedding_length")).map(|(_, &v)| v));
    if let Some(el) = embedding_length_u64 {
        if el == 0 || el > MAX_XRAY_D_MODEL as u64 {
            bail!("GGUF embedding_length {el} out of supported range 1..={MAX_XRAY_D_MODEL}");
        }
    }

    let pos_before_tensors = r.stream_position()?;
    let min_tensor_bytes = (n_tensors as u64).saturating_mul(24);
    if pos_before_tensors.saturating_add(min_tensor_bytes) > file_len {
        bail!(
            "GGUF tensor table ({n_tensors} entries) extends past EOF (file_len={file_len})"
        );
    }
    let mut raw_tensors = Vec::with_capacity(n_tensors);
    for i in 0..n_tensors {
        if (i & CANCEL_CHECK_MASK) == 0 {
            check_cancelled(cancel)?;
        }
        let name = read_gguf_string(r, file_len)?;
        if let Some((layer, _)) = parse_layer_prefix(&name) {
            validate_layer_index(layer, &name)?;
        }
        let n_dims = read_u32(r)? as usize;
        if n_dims > 8 {
            bail!("GGUF tensor {name} has unsupported rank {n_dims}");
        }
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            dims.push(usize::try_from(read_u64(r)?).map_err(|_| anyhow!("GGUF dim overflow for {name}"))?);
        }
        let ggml_type = GgmlType::from_u32_lossy(read_u32(r)?);
        let rel_offset = read_u64(r)?;
        raw_tensors.push((name, dims, ggml_type, rel_offset));
    }

    let header_end = r.stream_position()?;
    let rem = header_end % alignment;
    let data_offset = if rem == 0 {
        header_end
    } else {
        header_end.checked_add(alignment - rem).ok_or_else(|| anyhow!("GGUF data offset overflow"))?
    };
    if data_offset > file_len {
        bail!("GGUF data section starts past EOF ({data_offset} > {file_len})");
    }

    let mut tensors = BTreeMap::new();
    for (name, dims, ggml_type, rel_offset) in raw_tensors {
        let abs_offset = data_offset
            .checked_add(rel_offset)
            .ok_or_else(|| anyhow!("GGUF tensor offset overflow for {name}"))?;
        if abs_offset > file_len {
            bail!("GGUF tensor {name} starts past EOF ({abs_offset} > {file_len})");
        }
        tensors.insert(name.clone(), GgufHeaderTensor { name, dims, ggml_type, abs_offset });
    }

    let block_count = block_count_u64.map(|v| v as usize);
    let embedding_length = embedding_length_u64.map(|v| v as usize);

    Ok(GgufHeaderIndex {
        file_len,
        architecture,
        block_count,
        embedding_length,
        tensors,
    })
}

fn find_unembed_gguf(tensors: &BTreeMap<String, GgufHeaderTensor>) -> Option<&GgufHeaderTensor> {
    for &cand in UNEMBED_CANDIDATES {
        if let Some(t) = tensors.get(cand) {
            if t.dims.len() == 2 {
                return Some(t);
            }
        }
    }
    None
}

fn find_final_norm_gguf(
    tensors: &BTreeMap<String, GgufHeaderTensor>,
    expected_d: Option<usize>,
) -> Option<&GgufHeaderTensor> {
    for &cand in FINAL_NORM_CANDIDATES {
        if let Some(t) = tensors.get(cand) {
            if t.dims.len() == 1 && expected_d.map_or(true, |d| t.dims[0] == d) {
                return Some(t);
            }
        }
    }
    None
}

fn load_gguf_final_norm_from_reader<R: Read + Seek>(
    r: &mut R,
    t: &GgufHeaderTensor,
    d_model: usize,
    file_len: u64,
) -> Result<Option<Vec<f32>>> {
    validate_d_model(d_model)?;
    if t.dims != [d_model] {
        return Ok(None);
    }
    let Some(dtype) = t.ggml_type.to_weight_dtype_opt() else {
        return Ok(None);
    };
    let rb = dtype.row_bytes(d_model)?;
    let end = t
        .abs_offset
        .checked_add(rb as u64)
        .ok_or_else(|| anyhow!("GGUF final_norm offset overflow"))?;
    if end > file_len {
        bail!("GGUF final_norm {} extends past EOF ({end} > {file_len})", t.name);
    }
    r.seek(SeekFrom::Start(t.abs_offset))?;
    let mut raw = vec![0u8; rb];
    r.read_exact(&mut raw)?;
    let mut norm = vec![0.0f32; d_model];
    dequantize_raw_row(dtype, &raw, &mut norm);
    Ok(valid_final_norm(&norm, d_model).map(|n| n.to_vec()))
}

fn scan_gguf_reader<R: Read + Seek>(r: &mut R, spec: &XraySpec, cancel: &AtomicBool) -> Result<XrayReport> {
    check_cancelled(cancel)?;
    validate_spec(spec)?;
    let started = Instant::now();
    let idx = parse_gguf_header_index(r, cancel)?;
    let _arch = idx.architecture.as_deref();
    let unembed = find_unembed_gguf(&idx.tensors).cloned();
    let final_norm_any = find_final_norm_gguf(&idx.tensors, None).cloned();

    let d_model = match (idx.embedding_length, unembed.as_ref()) {
        (Some(emb), Some(u)) => {
            if u.dims[0] != emb {
                bail!(
                    "GGUF unembedding tensor {} width {} != embedding_length {emb}",
                    u.name,
                    u.dims[0]
                );
            }
            emb
        }
        (Some(emb), None) => emb,
        (None, Some(u)) => u.dims[0],
        (None, None) => {
            if let Some(norm) = &final_norm_any {
                norm.dims[0]
            } else if let Some(explicit) =
                spec.axes.iter().find_map(|a| a.direction.as_deref().filter(|d| !d.is_empty()))
            {
                explicit.len()
            } else {
                bail!("cannot infer d_model from GGUF header or explicit axis direction")
            }
        }
    };
    validate_d_model(d_model)?;

    let needs_tokens = spec.axes.iter().any(|a| !a.has_explicit_direction());
    let final_norm = if needs_tokens {
        match find_final_norm_gguf(&idx.tensors, Some(d_model)) {
            Some(norm_t) => load_gguf_final_norm_from_reader(r, norm_t, d_model, idx.file_len)?,
            None => None,
        }
    } else {
        None
    };

    let unembed_meta = if needs_tokens {
        let u = unembed
            .as_ref()
            .ok_or_else(|| anyhow!("token-based concept axis requested, but no output/token_embd tensor found in GGUF"))?;
        let dtype = u.ggml_type.to_weight_dtype_opt().ok_or_else(|| {
            anyhow!(
                "GGUF unembedding tensor {} uses unsupported GGML type {}",
                u.name,
                u.ggml_type.name()
            )
        })?;
        let cols = u.dims[0];
        let vocab_size = u.dims[1];
        if cols != d_model {
            bail!("GGUF unembedding tensor {} width {cols} != d_model {d_model}", u.name);
        }
        let rb = dtype.row_bytes(cols)?;
        let need_bytes = (vocab_size as u64)
            .checked_mul(rb as u64)
            .ok_or_else(|| anyhow!("GGUF unembedding tensor {} byte size overflow", u.name))?;
        let end_offset = u
            .abs_offset
            .checked_add(need_bytes)
            .ok_or_else(|| anyhow!("GGUF unembedding tensor {} end offset overflow", u.name))?;
        if end_offset > idx.file_len {
            bail!(
                "GGUF unembedding tensor {} extends past EOF ({end_offset} > {})",
                u.name,
                idx.file_len
            );
        }
        Some((u.name.clone(), u.abs_offset, dtype, cols, vocab_size, rb))
    } else {
        None
    };
    let vocab_size = unembed_meta.as_ref().map(|m| m.4);

    let file_len = idx.file_len;
    let resolved = resolve_axes_and_nulls(spec, d_model, vocab_size, final_norm.as_deref(), cancel, |tid| {
        let (ref name, abs_offset, dtype, cols, vocab_size, rb) = *unembed_meta
            .as_ref()
            .ok_or_else(|| anyhow!("token-based concept axis requested, but no output/token_embd tensor found in GGUF"))?;
        if tid as usize >= vocab_size {
            bail!("token id {tid} out of range for {name} (vocab_size={vocab_size})");
        }
        let off = (tid as u64)
            .checked_mul(rb as u64)
            .and_then(|o| abs_offset.checked_add(o))
            .ok_or_else(|| anyhow!("GGUF unembedding row offset overflow"))?;
        let end = off
            .checked_add(rb as u64)
            .ok_or_else(|| anyhow!("GGUF unembedding row end overflow"))?;
        if end > file_len {
            bail!("GGUF unembedding tensor {name} extends past EOF at token {tid} ({end} > {file_len})");
        }
        r.seek(SeekFrom::Start(off))?;
        let mut raw = vec![0u8; rb];
        r.read_exact(&mut raw)?;
        let mut row = vec![0.0f32; cols];
        dequantize_raw_row(dtype, &raw, &mut row);
        Ok(row)
    })?;

    let mut by_layer: BTreeMap<usize, Vec<(TensorRole, GgufHeaderTensor)>> = BTreeMap::new();
    let mut max_layer: Option<usize> = None;
    for t in idx.tensors.values() {
        if let Some(c) = classify_tensor_name(&t.name) {
            validate_layer_index(c.layer, &t.name)?;
            max_layer = Some(max_layer.map_or(c.layer, |m| m.max(c.layer)));
            if !spec.include_routed_experts
                && matches!(c.role, TensorRole::RoutedExpertDown(_) | TensorRole::FusedRoutedExpertsDown)
            {
                continue;
            }
            if layer_allowed(spec, c.layer) {
                by_layer.entry(c.layer).or_default().push((c.role, t.clone()));
            }
        }
    }

    let n_layers = idx.block_count.unwrap_or(0).max(max_layer.map(|m| m + 1).unwrap_or(0));
    validate_layer_count(n_layers, "GGUF")?;
    let mut acc = XrayAccumulator::new(n_layers, d_model, spec, resolved)?;

    for (layer, items) in by_layer {
        check_cancelled(cancel)?;
        for (role, t) in items {
            check_cancelled(cancel)?;
            let Some(dtype) = t.ggml_type.to_weight_dtype_opt() else {
                acc.warn_skip(format!(
                    "skipping {}: unsupported GGML quant type {}",
                    t.name,
                    t.ggml_type.name()
                ));
                continue;
            };
            match (role, t.dims.as_slice()) {
                (TensorRole::FusedRoutedExpertsDown, &[ne0, ne1, ne2]) => {
                    // GGML `[cols=ne0, rows=ne1, n_experts=ne2]`
                    score_3d_experts_from_reader(
                        r,
                        t.abs_offset,
                        idx.file_len,
                        ne2,
                        ne1,
                        ne0,
                        dtype,
                        layer,
                        &t.name,
                        &mut acc,
                        cancel,
                    )?;
                }
                (_, &[ne0, ne1]) => {
                    // GGML `[cols=ne0, rows=ne1]`
                    score_2d_from_reader(
                        r,
                        t.abs_offset,
                        idx.file_len,
                        ne1,
                        ne0,
                        dtype,
                        role,
                        layer,
                        &t.name,
                        &mut acc,
                        cancel,
                    )?;
                }
                _ => {
                    acc.warn_skip(format!(
                        "skipping {}: unexpected GGUF dims {:?} for {:?}",
                        t.name, t.dims, role
                    ));
                }
            }
        }
    }

    acc.finish(XrayFormat::Gguf, started)
}

/// Runs a 0-GPU local-seek static weight X-Ray on a GGUF v2/v3 file on disk.
///
/// Reads ONLY the header, the requested unembedding token rows, optional final RMSNorm gain
/// weights, and one target tensor row at a time via `BufReader<File>` + `Seek`. Unsupported
/// GGML quant types are skipped cleanly with a warning count instead of panicking.
pub fn scan_gguf_xray(path: &Path, spec: &XraySpec) -> Result<XrayReport> {
    let never_cancel = AtomicBool::new(false);
    scan_gguf_xray_with_cancel(path, spec, &never_cancel)
}

/// Runs a 0-GPU local-seek static weight X-Ray on a GGUF v2/v3 file with cooperative cancellation.
pub fn scan_gguf_xray_with_cancel(
    path: &Path,
    spec: &XraySpec,
    cancel: &AtomicBool,
) -> Result<XrayReport> {
    check_cancelled(cancel)?;
    let f = File::open(path).with_context(|| format!("opening GGUF {}", path.display()))?;
    let mut reader = BufReader::with_capacity(IO_BUF_CAPACITY, f);
    scan_gguf_reader(&mut reader, spec, cancel)
}

/// Runs a static weight X-Ray over an in-memory GGUF v2/v3 byte slice.
pub fn scan_gguf_bytes(bytes: &[u8], spec: &XraySpec) -> Result<XrayReport> {
    let never_cancel = AtomicBool::new(false);
    scan_gguf_bytes_with_cancel(bytes, spec, &never_cancel)
}

/// Runs a static weight X-Ray over an in-memory GGUF v2/v3 byte slice with cooperative cancellation.
pub fn scan_gguf_bytes_with_cancel(
    bytes: &[u8],
    spec: &XraySpec,
    cancel: &AtomicBool,
) -> Result<XrayReport> {
    check_cancelled(cancel)?;
    let mut cur = Cursor::new(bytes);
    scan_gguf_reader(&mut cur, spec, cancel)
}

/// Runs a static weight X-Ray directly over an already-opened [`GgufFile`] without reparsing.
pub fn scan_gguf_file(gguf: &GgufFile, spec: &XraySpec) -> Result<XrayReport> {
    let never_cancel = AtomicBool::new(false);
    scan_gguf_file_with_cancel(gguf, spec, &never_cancel)
}

/// Runs a static weight X-Ray over an already-opened [`GgufFile`] with cooperative cancellation.
pub fn scan_gguf_file_with_cancel(
    gguf: &GgufFile,
    spec: &XraySpec,
    cancel: &AtomicBool,
) -> Result<XrayReport> {
    check_cancelled(cancel)?;
    validate_spec(spec)?;
    let started = Instant::now();

    for name in gguf.tensors.keys() {
        if let Some((layer, _)) = parse_layer_prefix(name) {
            validate_layer_index(layer, name)?;
        }
    }

    let unembed_name = UNEMBED_CANDIDATES
        .iter()
        .copied()
        .find(|&cand| gguf.tensors.get(cand).map(|t| t.dims.len() == 2).unwrap_or(false));
    let final_norm_any = FINAL_NORM_CANDIDATES
        .iter()
        .copied()
        .find(|&cand| gguf.tensors.get(cand).map(|t| t.dims.len() == 1).unwrap_or(false));

    let arch = gguf.arch();
    let emb_len_u64 = arch.and_then(|a| gguf.get_u64(&format!("{a}.embedding_length")));
    if let Some(el) = emb_len_u64 {
        if el == 0 || el > MAX_XRAY_D_MODEL as u64 {
            bail!("GGUF embedding_length {el} out of supported range 1..={MAX_XRAY_D_MODEL}");
        }
    }
    let emb_len = emb_len_u64.map(|v| v as usize);
    let d_model = match (emb_len, unembed_name) {
        (Some(emb), Some(uname)) => {
            let w = gguf.tensors[uname].dims[0];
            if w != emb {
                bail!("GGUF unembedding tensor {uname} width {w} != embedding_length {emb}");
            }
            emb
        }
        (Some(emb), None) => emb,
        (None, Some(uname)) => gguf.tensors[uname].dims[0],
        (None, None) => {
            if let Some(nname) = final_norm_any {
                gguf.tensors[nname].dims[0]
            } else if let Some(explicit) =
                spec.axes.iter().find_map(|a| a.direction.as_deref().filter(|d| !d.is_empty()))
            {
                explicit.len()
            } else {
                bail!("cannot infer d_model from GgufFile or explicit axis direction")
            }
        }
    };
    validate_d_model(d_model)?;

    let needs_tokens = spec.axes.iter().any(|a| !a.has_explicit_direction());
    let final_norm = if needs_tokens {
        let mut loaded = None;
        for &cand in FINAL_NORM_CANDIDATES {
            if let Some(info) = gguf.tensors.get(cand) {
                if info.dims.as_slice() == [d_model] {
                    if let Ok(norm) = gguf.load_f32_vec(cand) {
                        if valid_final_norm(&norm, d_model).is_some() {
                            loaded = Some(norm);
                            break;
                        }
                    }
                }
            }
        }
        loaded
    } else {
        None
    };

    let unembed_wt = if needs_tokens {
        let uname = unembed_name
            .ok_or_else(|| anyhow!("token-based concept axis requested, but no output/token_embd tensor found in GGUF"))?;
        let wt = gguf.load_weight_2d(uname)?;
        if wt.cols != d_model {
            bail!("GGUF unembedding tensor {uname} width {} != d_model {d_model}", wt.cols);
        }
        Some((uname, wt))
    } else {
        None
    };
    let vocab_size = unembed_wt.as_ref().map(|(_, wt)| wt.rows);

    let resolved = resolve_axes_and_nulls(spec, d_model, vocab_size, final_norm.as_deref(), cancel, |tid| {
        let (uname, ref wt) = *unembed_wt
            .as_ref()
            .ok_or_else(|| anyhow!("token-based concept axis requested, but no output/token_embd tensor found in GGUF"))?;
        if tid as usize >= wt.rows {
            bail!("token id {tid} out of range for {uname} (vocab_size={})", wt.rows);
        }
        let mut row = vec![0.0f32; wt.cols];
        wt.dequantize_row(tid as usize, &mut row);
        Ok(row)
    })?;

    let mut by_layer: BTreeMap<usize, Vec<(TensorRole, String)>> = BTreeMap::new();
    let mut max_layer: Option<usize> = None;
    for name in gguf.tensors.keys() {
        if let Some(c) = classify_tensor_name(name) {
            validate_layer_index(c.layer, name)?;
            max_layer = Some(max_layer.map_or(c.layer, |m| m.max(c.layer)));
            if !spec.include_routed_experts
                && matches!(c.role, TensorRole::RoutedExpertDown(_) | TensorRole::FusedRoutedExpertsDown)
            {
                continue;
            }
            if layer_allowed(spec, c.layer) {
                by_layer.entry(c.layer).or_default().push((c.role, name.clone()));
            }
        }
    }

    let block_count_u64 = arch.and_then(|a| gguf.get_u64(&format!("{a}.block_count")));
    if let Some(bc) = block_count_u64 {
        if bc >= MAX_XRAY_LAYERS as u64 {
            bail!("GGUF block_count {bc} exceeds limit (< {MAX_XRAY_LAYERS})");
        }
    }
    let block_count = block_count_u64.map(|v| v as usize);
    let n_layers = block_count.unwrap_or(0).max(max_layer.map(|m| m + 1).unwrap_or(0));
    validate_layer_count(n_layers, "GGUF")?;
    let mut acc = XrayAccumulator::new(n_layers, d_model, spec, resolved)?;

    for (layer, items) in by_layer {
        check_cancelled(cancel)?;
        for (role, name) in items {
            check_cancelled(cancel)?;
            let info = &gguf.tensors[&name];
            let Some(dtype) = info.ggml_type.to_weight_dtype_opt() else {
                acc.warn_skip(format!(
                    "skipping {name}: unsupported GGML quant type {}",
                    info.ggml_type.name()
                ));
                continue;
            };
            match (role, info.dims.as_slice()) {
                (TensorRole::FusedRoutedExpertsDown, &[ne0, ne1, _ne2]) => {
                    let slices = gguf.load_weight_3d_slices(&name)?;
                    for (e, wt) in slices.iter().enumerate() {
                        check_cancelled(cancel)?;
                        let bytes = wt.storage.as_bytes();
                        let mut cur = Cursor::new(bytes);
                        score_2d_from_reader(
                            &mut cur,
                            0,
                            bytes.len() as u64,
                            ne1,
                            ne0,
                            dtype,
                            TensorRole::RoutedExpertDown(e),
                            layer,
                            &name,
                            &mut acc,
                            cancel,
                        )?;
                    }
                }
                (_, &[ne0, ne1]) => {
                    let wt = gguf.load_weight_2d(&name)?;
                    let bytes = wt.storage.as_bytes();
                    let mut cur = Cursor::new(bytes);
                    score_2d_from_reader(
                        &mut cur,
                        0,
                        bytes.len() as u64,
                        ne1,
                        ne0,
                        dtype,
                        role,
                        layer,
                        &name,
                        &mut acc,
                        cancel,
                    )?;
                }
                _ => {
                    acc.warn_skip(format!(
                        "skipping {name}: unexpected GGUF dims {:?} for {:?}",
                        info.dims, role
                    ));
                }
            }
        }
    }

    acc.finish(XrayFormat::Gguf, started)
}

// ---- Unit tests -------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{GgufBuilder, GgufValue};
    use crate::steer::parse_site;
    use crate::tensor::{f32_to_bf16, f32_to_f16};
    use safetensors::tensor::TensorView;

    fn unit_vec(v: &[f32]) -> Vec<f32> {
        let n = v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt() as f32;
        v.iter().map(|&x| x / n).collect()
    }

    fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
    }

    /// Generates a deterministic vector strictly orthogonal to `avoid`, with unit norm.
    fn ortho_noise(d: usize, seed: u64, avoid: &[Vec<f32>]) -> Vec<f32> {
        make_orthogonal_null(avoid, seed).unwrap_or_else(|_| {
            let mut rng = SplitMix64::new(seed);
            let mut v = vec![0.0f32; d];
            for slot in &mut v {
                *slot = rng.next_gaussian().0 as f32;
            }
            unit_vec(&v)
        })
    }

    fn f32_to_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn f32_to_f16_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|&x| f32_to_f16(x).to_le_bytes()).collect()
    }

    fn f32_to_bf16_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|&x| f32_to_bf16(x).to_le_bytes()).collect()
    }

    /// Encodes a row of length multiple-of-32 into GGML Q8_0 blocks (2-byte f16 scale + 32 i8).
    fn encode_q8_0(vals: &[f32]) -> Vec<u8> {
        assert_eq!(vals.len() % 32, 0);
        let mut out = Vec::with_capacity((vals.len() / 32) * 34);
        for chunk in vals.chunks_exact(32) {
            let amax = chunk.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
            let d = if amax == 0.0 { 0.0 } else { amax / 127.0 };
            let id = if d == 0.0 { 0.0 } else { 1.0 / d };
            out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
            for &x in chunk {
                let q = (x * id).round().clamp(-127.0, 127.0) as i8;
                out.push(q as u8);
            }
        }
        out
    }

    fn temp_path(tag: &str, ext: &str) -> PathBuf {
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        std::env::temp_dir().join(format!("tachibana_xray_{tag}_{}_{n}.{ext}", std::process::id()))
    }

    #[test]
    fn orthogonal_null_gram_schmidt_properties() {
        let d = 64;
        let a1 = unit_vec(&(0..d).map(|i| ((i as f32) * 0.13).sin()).collect::<Vec<_>>());
        let a2 = unit_vec(&(0..d).map(|i| ((i as f32) * 0.27 + 0.5).cos()).collect::<Vec<_>>());
        let n1 = make_orthogonal_null(&[a1.clone(), a2.clone()], 12345).unwrap();
        let n2 = make_orthogonal_null(&[a1.clone(), a2.clone()], 12345).unwrap();
        let n3 = make_orthogonal_null(&[a1.clone(), a2.clone()], 99999).unwrap();

        assert_eq!(n1, n2, "orthogonal null must be deterministic for a fixed seed");
        assert_ne!(n1, n3, "distinct seeds must yield distinct null directions");
        let norm = dot_f32(&n1, &n1).sqrt();
        assert!((norm - 1.0).abs() < 1e-5, "null norm={norm}");
        assert!(dot_f32(&n1, &a1).abs() < 1e-5, "not orthogonal to a1: {}", dot_f32(&n1, &a1));
        assert!(dot_f32(&n1, &a2).abs() < 1e-5, "not orthogonal to a2: {}", dot_f32(&n1, &a2));
    }

    #[test]
    fn safetensors_recovers_planted_ffn_and_router_with_zero_null_fp() {
        let d = 64usize;
        let vocab = 32usize;
        let n_shared = 16usize;
        let n_experts = 4usize;
        let n_routed = 12usize;
        let seed = 20261220u64;

        // Build target concept axis from positive token 3 and negative token 7.
        let mut target = vec![0.0f32; d];
        for i in 0..d {
            target[i] = if i % 2 == 0 { 1.0 } else { -0.5 };
        }
        let target = unit_vec(&target);
        let null_dir = make_orthogonal_null(&[target.clone()], seed).unwrap();
        let avoid = vec![target.clone(), null_dir.clone()];

        // Unembedding matrix [vocab, d]
        let mut output_w = vec![0.0f32; vocab * d];
        for t in 0..vocab {
            let v = if t == 3 {
                target.clone()
            } else if t == 7 {
                target.iter().map(|&x| -x).collect()
            } else {
                ortho_noise(d, 100 + t as u64, &avoid)
            };
            output_w[t * d..(t + 1) * d].copy_from_slice(&v);
        }

        // Layer 0 & 1 shared FFN w2 [d, n_shared]; plant (layer=1, unit=5) aligned with +target.
        let make_w2 = |layer: usize, hidden: usize, planted: Option<(usize, f32)>| -> Vec<f32> {
            let mut mat = vec![0.0f32; d * hidden];
            for u in 0..hidden {
                let col = match planted {
                    Some((pu, sgn)) if pu == u => target.iter().map(|&x| x * sgn * 2.5).collect(),
                    _ => ortho_noise(d, 1000 + (layer as u64) * 97 + u as u64, &avoid),
                };
                for r in 0..d {
                    mat[r * hidden + u] = col[r];
                }
            }
            mat
        };

        // Layer 0 & 1 router [n_experts, d]; plant (layer=0, expert=2) aligned with -target.
        let make_router = |layer: usize, planted: Option<(usize, f32)>| -> Vec<f32> {
            let mut mat = vec![0.0f32; n_experts * d];
            for e in 0..n_experts {
                let row = match planted {
                    Some((pe, sgn)) if pe == e => target.iter().map(|&x| x * sgn * 1.7).collect(),
                    _ => ortho_noise(d, 3000 + (layer as u64) * 53 + e as u64, &avoid),
                };
                mat[e * d..(e + 1) * d].copy_from_slice(&row);
            }
            mat
        };

        let sh0 = f32_to_bytes(&make_w2(0, n_shared, None));
        let sh1 = f32_to_bytes(&make_w2(1, n_shared, Some((5, 1.0))));
        let rt0 = f32_to_bytes(&make_router(0, Some((2, -1.0))));
        let rt1 = f32_to_bytes(&make_router(1, None));
        let out_bytes = f32_to_bytes(&output_w);

        let mut expert_bufs: Vec<(String, Vec<u8>)> = Vec::new();
        for layer in 0..2 {
            for e in 0..n_experts {
                let planted = if layer == 1 && e == 3 { Some((4, 1.0)) } else { None };
                let data = f32_to_bytes(&make_w2(layer * 10 + e + 2, n_routed, planted));
                expert_bufs.push((format!("layers.{layer}.moe.experts.{e}.w2.weight"), data));
            }
        }

        let mut views: Vec<(String, TensorView<'_>)> = vec![
            ("lm_head.weight".into(), TensorView::new(StDtype::F32, vec![vocab, d], &out_bytes).unwrap()),
            ("layers.0.moe.shared.w2.weight".into(), TensorView::new(StDtype::F32, vec![d, n_shared], &sh0).unwrap()),
            ("layers.1.moe.shared.w2.weight".into(), TensorView::new(StDtype::F32, vec![d, n_shared], &sh1).unwrap()),
            ("layers.0.moe.router_w".into(), TensorView::new(StDtype::F32, vec![n_experts, d], &rt0).unwrap()),
            ("layers.1.moe.router_w".into(), TensorView::new(StDtype::F32, vec![n_experts, d], &rt1).unwrap()),
        ];
        for (name, buf) in &expert_bufs {
            views.push((name.clone(), TensorView::new(StDtype::F32, vec![d, n_routed], buf).unwrap()));
        }

        let st_bytes = safetensors::serialize(views, &None).unwrap();
        let path = temp_path("planted", "safetensors");
        std::fs::write(&path, &st_bytes).unwrap();

        let spec = XraySpec {
            axes: vec![ConceptAxis::from_tokens("concept_a", vec![3], vec![7])],
            threshold: 0.5,
            top_k: 8,
            seed,
            n_null_axes: 8,
            include_routed_experts: true,
            layers: None,
        };

        let report = scan_safetensors_xray(&path, &spec).unwrap();
        let report_bytes = scan_safetensors_bytes(&st_bytes, &spec).unwrap();
        let _ = std::fs::remove_file(&path);

        assert_eq!(report.schema, SCHEMA);
        assert_eq!(report.format, XrayFormat::Safetensors);
        assert_eq!(report.n_layers, 2);
        assert_eq!(report.d_model, d);
        assert_eq!(report.total_units_scanned, 2 * n_shared + 2 * n_experts + 2 * n_experts * n_routed);
        assert_eq!(report.skipped_tensors, 0);

        // Planted shared FFN neuron recovered at rank #1.
        let top_sh = &report.top_shared[0];
        assert_eq!((top_sh.layer, top_sh.expert, top_sh.unit, top_sh.site.as_str()), (1, None, 5, "ffn_hidden.1"));
        assert!(top_sh.score > 0.999, "shared score={}", top_sh.score);

        // Planted router gate recovered at rank #1.
        let top_rt = &report.top_routers[0];
        assert_eq!((top_rt.layer, top_rt.expert, top_rt.unit, top_rt.site.as_str()), (0, Some(2), 2, "router.0"));
        assert!(top_rt.score < -0.999, "router score={}", top_rt.score);

        // Planted routed expert neuron recovered at rank #1.
        let top_ro = &report.top_routed[0];
        assert_eq!((top_ro.layer, top_ro.expert, top_ro.unit, top_ro.site.as_str()), (1, Some(3), 4, "expert_hidden.1.3"));
        assert!(top_ro.score > 0.999, "routed score={}", top_ro.score);

        // Every site label must round-trip through Tachibana's `AnySite` parser.
        for h in report.top_shared.iter().chain(&report.top_routers).chain(&report.top_routed) {
            assert!(parse_site(&h.site).is_some(), "invalid AnySite label: {}", h.site);
        }

        // Calibrated unembedding-contrast null has 0 false positives across all unit classes.
        let ax = &report.axes[0];
        assert_eq!(ax.name, "concept_a");
        assert_eq!((ax.shared_hits, ax.router_hits, ax.routed_hits), (1, 1, 1));
        assert_eq!((ax.null_shared_hits, ax.null_router_hits, ax.null_routed_hits), (0, 0, 0));
        assert_eq!((ax.null_shared_mean, ax.null_router_mean, ax.null_routed_mean), (0.0, 0.0, 0.0));
        assert_eq!(ax.layer_histogram, vec![1, 2]);
        // Laplace-smoothed enrichment: (3 + 0.5) / (0 + 0.5) = 7.0 (never degenerates to raw hit count 3.0)
        assert!((ax.enrichment_ratio - 7.0).abs() < 1e-9, "enrichment={}", ax.enrichment_ratio);
        // One-sided empirical p-value: (1 + 0) / (8 + 1) = 1/9
        assert!((ax.empirical_p_value - (1.0 / 9.0)).abs() < 1e-9, "p={}", ax.empirical_p_value);
        assert!(dot_f32(&report.null_direction, &target).abs() < 1e-5);

        // Byte-slice scanner matches local-seek file scanner identically.
        assert_eq!(report.axes, report_bytes.axes);
        assert_eq!(report.top_shared, report_bytes.top_shared);
        assert_eq!(report.top_routers, report_bytes.top_routers);
        assert_eq!(report.top_routed, report_bytes.top_routed);
    }

    #[test]
    fn gguf_v3_local_seek_recovers_planted_units_and_skips_unsupported_quant() {
        let d = 64usize;
        let vocab = 16usize;
        let n_shared = 32usize;
        let n_experts = 4usize;
        let n_routed = 32usize;
        let seed = 777u64;

        let target = unit_vec(&(0..d).map(|i| if i < 16 { 1.0 } else { -0.25 }).collect::<Vec<_>>());
        let null_dir = make_orthogonal_null(&[target.clone()], seed).unwrap();
        let avoid = vec![target.clone(), null_dir.clone()];

        // Q8_0 quantized output.weight [cols=d, rows=vocab]
        let mut out_q8 = Vec::new();
        for t in 0..vocab {
            let row = if t == 2 {
                target.clone()
            } else if t == 5 {
                target.iter().map(|&x| -x).collect()
            } else {
                ortho_noise(d, 500 + t as u64, &avoid)
            };
            out_q8.extend_from_slice(&encode_q8_0(&row));
        }

        let make_col_mat = |base_seed: u64, cols: usize, planted: Option<(usize, f32)>| -> Vec<f32> {
            let mut m = vec![0.0f32; d * cols];
            for u in 0..cols {
                let col = match planted {
                    Some((pu, s)) if pu == u => target.iter().map(|&x| x * s * 2.0).collect(),
                    _ => ortho_noise(d, base_seed + u as u64, &avoid),
                };
                for r in 0..d {
                    m[r * cols + u] = col[r];
                }
            }
            m
        };

        let mut router0 = vec![0.0f32; n_experts * d];
        for e in 0..n_experts {
            let row = if e == 1 {
                target.clone()
            } else {
                ortho_noise(d, 900 + e as u64, &avoid)
            };
            router0[e * d..(e + 1) * d].copy_from_slice(&row);
        }

        // Stacked 3D experts for layer 1: GGML dims [n_routed, d, n_experts]
        let mut exps1 = Vec::new();
        for e in 0..n_experts {
            let planted = if e == 2 { Some((11, 1.0)) } else { None };
            exps1.extend_from_slice(&f32_to_bytes(&make_col_mat(2000 + (e as u64) * 64, n_routed, planted)));
        }

        let mut b = GgufBuilder::new();
        b.add_meta("general.architecture", GgufValue::String("qwen3".into()))
            .add_meta("qwen3.block_count", GgufValue::U32(2))
            .add_meta("qwen3.embedding_length", GgufValue::U32(d as u32))
            .add_meta(
                "tokenizer.ggml.tokens",
                GgufValue::Array((0..vocab).map(|i| GgufValue::String(format!("tok_{i}"))).collect()),
            );

        // Mix Q8_0, F16, BF16, F32, plus one unsupported Q2_K (type id 10) tensor!
        b.add_tensor("output.weight", vec![d, vocab], GgmlType::Q8_0, out_q8)
            .add_tensor(
                "blk.0.ffn_down_shexp.weight",
                vec![n_shared, d],
                GgmlType::F16,
                f32_to_f16_bytes(&make_col_mat(1100, n_shared, None)),
            )
            .add_tensor(
                "blk.1.ffn_down_shexp.weight",
                vec![n_shared, d],
                GgmlType::F32,
                f32_to_bytes(&make_col_mat(1200, n_shared, Some((9, 1.0)))),
            )
            .add_tensor(
                "blk.0.ffn_gate_inp.weight",
                vec![d, n_experts],
                GgmlType::BF16,
                f32_to_bf16_bytes(&router0),
            )
            .add_tensor(
                "blk.1.ffn_down_exps.weight",
                vec![n_routed, d, n_experts],
                GgmlType::F32,
                exps1,
            )
            // Unsupported GGML Q2_K (id=10, 256 elems -> 84 bytes per block; dims [256, d])
            .add_tensor("blk.0.ffn_down.weight", vec![256, d], GgmlType::Other(10), vec![0u8; d * 84]);

        let bytes = b.build();
        let path = temp_path("planted", "gguf");
        std::fs::write(&path, &bytes).unwrap();

        let spec = XraySpec {
            axes: vec![ConceptAxis::from_tokens("axis_q8", vec![2], vec![5])],
            threshold: 0.5,
            top_k: 8,
            seed,
            n_null_axes: 8,
            include_routed_experts: true,
            layers: None,
        };

        let report = scan_gguf_xray(&path, &spec).unwrap();
        let gguf_file = GgufFile::from_bytes(bytes.clone()).unwrap();
        let report_file = scan_gguf_file(&gguf_file, &spec).unwrap();
        let report_bytes = scan_gguf_bytes(&bytes, &spec).unwrap();
        let _ = std::fs::remove_file(&path);

        assert_eq!(report.schema, SCHEMA);
        assert_eq!(report.format, XrayFormat::Gguf);
        assert_eq!(report.n_layers, 2);
        assert_eq!(report.d_model, d);
        assert_eq!(report.skipped_tensors, 1, "Q2_K tensor should be skipped cleanly");
        assert_eq!(report.warnings.len(), 1);
        assert!(report.warnings[0].contains("Q2_K"));

        let top_sh = &report.top_shared[0];
        assert_eq!((top_sh.layer, top_sh.expert, top_sh.unit, top_sh.site.as_str()), (1, None, 9, "ffn_hidden.1"));
        assert!(top_sh.score > 0.99, "shared score={}", top_sh.score);

        let top_rt = &report.top_routers[0];
        assert_eq!((top_rt.layer, top_rt.expert, top_rt.unit, top_rt.site.as_str()), (0, Some(1), 1, "router.0"));
        assert!(top_rt.score > 0.98, "router score={}", top_rt.score);

        let top_ro = &report.top_routed[0];
        assert_eq!((top_ro.layer, top_ro.expert, top_ro.unit, top_ro.site.as_str()), (1, Some(2), 11, "expert_hidden.1.2"));
        assert!(top_ro.score > 0.99, "routed score={}", top_ro.score);

        let ax = &report.axes[0];
        assert_eq!((ax.shared_hits, ax.router_hits, ax.routed_hits), (1, 1, 1));
        assert_eq!((ax.null_shared_hits, ax.null_router_hits, ax.null_routed_hits), (0, 0, 0));

        // All three GGUF entry points match identically.
        assert_eq!(report.axes, report_file.axes);
        assert_eq!(report.top_shared, report_file.top_shared);
        assert_eq!(report.top_routers, report_file.top_routers);
        assert_eq!(report.top_routed, report_file.top_routed);
        assert_eq!(report.axes, report_bytes.axes);
    }

    #[test]
    fn model_xray_on_root_tiny_fixtures_is_deterministic_and_matches_safetensors() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/root_tiny/models");
        let moe_dir = root.join("tiny-moe");
        let dense_dir = root.join("tiny-dense");

        let moe = Model::load(&moe_dir).unwrap();
        let spec = XraySpec {
            axes: vec![
                ConceptAxis::from_tokens("alpha", vec![1, 2], vec![3, 4]),
                ConceptAxis::from_tokens("beta", vec![10], vec![20]),
            ],
            threshold: 0.15,
            top_k: 12,
            seed: 42,
            n_null_axes: 8,
            include_routed_experts: true,
            layers: None,
        };

        let r1 = scan_model_xray(&moe, &spec).unwrap();
        let r2 = scan_model_xray(&moe, &spec).unwrap();
        let r_st = scan_safetensors_xray(&moe_dir.join("model.safetensors"), &spec).unwrap();

        assert_eq!(r1.schema, SCHEMA);
        assert_eq!(r1.format, XrayFormat::Model);
        assert_eq!(r1.n_layers, moe.cfg.n_layers);
        assert_eq!(r1.d_model, moe.cfg.dim);
        // tiny-moe: 2 layers * (64 shared + 4 router + 4*64 routed) = 2 * 324 = 648 units
        let expected_units = moe.cfg.n_layers
            * (moe.cfg.shared_hidden_dim + moe.cfg.n_experts + moe.cfg.n_experts * moe.cfg.moe_hidden_dim);
        assert_eq!(r1.total_units_scanned, expected_units);

        // Determinism
        assert_eq!(r1.axes, r2.axes);
        assert_eq!(r1.top_shared, r2.top_shared);
        assert_eq!(r1.top_routers, r2.top_routers);
        assert_eq!(r1.top_routed, r2.top_routed);
        assert_eq!(r1.null_direction, r2.null_direction);

        // Model scanner & SafeTensors local-seek scanner must agree on the same checkpoint!
        assert_eq!(r1.total_units_scanned, r_st.total_units_scanned);
        assert_eq!(r1.n_layers, r_st.n_layers);
        assert_eq!(r1.d_model, r_st.d_model);
        assert_eq!(r1.axes, r_st.axes);
        assert_eq!(r1.top_shared, r_st.top_shared);
        assert_eq!(r1.top_routers, r_st.top_routers);
        assert_eq!(r1.top_routed, r_st.top_routed);

        // JSON round-trip check
        let json = serde_json::to_string(&r1).unwrap();
        let decoded: XrayReport = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, r1);

        // Dense fixture check (no routers, no routed experts)
        let dense = Model::load(&dense_dir).unwrap();
        let rd = scan_model_xray(&dense, &spec).unwrap();
        assert_eq!(rd.n_layers, dense.cfg.n_layers);
        assert_eq!(rd.total_units_scanned, dense.cfg.n_layers * dense.cfg.hidden_dim);
        assert!(rd.top_routers.is_empty());
        assert!(rd.top_routed.is_empty());
        assert_eq!(rd.top_shared.len(), spec.top_k);
        for h in &rd.top_shared {
            assert!(parse_site(&h.site).is_some(), "invalid AnySite label: {}", h.site);
        }
    }

    #[test]
    fn calibrated_null_ensemble_prevents_false_enrichment_on_anisotropic_unembedding() {
        // Construct an anisotropic unembedding matrix + FFN down-projection concentrated in a
        // low-rank 8D subspace of R^64 (mimicking real LLM unembedding cone geometry).
        // A naive isotropic Gaussian null would rarely align with the 8D subspace and falsely
        // inflate enrichment; the calibrated matched-contrast null must yield ~1.0 enrichment
        // and non-extreme empirical p-value for a meaningless random token contrast.
        let d = 64usize;
        let sub_d = 8usize;
        let vocab = 64usize;
        let n_hidden = 128usize;

        let mut rng = SplitMix64::new(98765);
        let mut make_subspace_vec = || -> Vec<f32> {
            let mut v = vec![0.0f32; d];
            for i in 0..sub_d {
                v[i] = rng.next_gaussian().0 as f32;
            }
            for i in sub_d..d {
                v[i] = (rng.next_gaussian().0 as f32) * 0.02;
            }
            unit_vec(&v)
        };

        let mut unembed = vec![0.0f32; vocab * d];
        for t in 0..vocab {
            let v = make_subspace_vec();
            unembed[t * d..(t + 1) * d].copy_from_slice(&v);
        }

        let mut w2 = vec![0.0f32; d * n_hidden];
        for u in 0..n_hidden {
            let col = make_subspace_vec();
            for r in 0..d {
                w2[r * n_hidden + u] = col[r];
            }
        }

        let out_bytes = f32_to_bytes(&unembed);
        let w2_bytes = f32_to_bytes(&w2);
        let views = vec![
            ("lm_head.weight".to_string(), TensorView::new(StDtype::F32, vec![vocab, d], &out_bytes).unwrap()),
            ("layers.0.ffn.w2.weight".to_string(), TensorView::new(StDtype::F32, vec![d, n_hidden], &w2_bytes).unwrap()),
        ];
        let st_bytes = safetensors::serialize(views, &None).unwrap();

        let spec = XraySpec {
            axes: vec![ConceptAxis::from_tokens("random_contrast", vec![1, 2], vec![3, 4])],
            threshold: 0.35,
            top_k: 8,
            seed: 1337,
            n_null_axes: 16,
            include_routed_experts: false,
            layers: None,
        };
        let report = scan_safetensors_bytes(&st_bytes, &spec).unwrap();
        let ax = &report.axes[0];
        assert!(ax.null_shared_mean > 1.0, "expected calibrated null to see subspace hits, got {}", ax.null_shared_mean);
        assert!(
            ax.enrichment_ratio < 2.0,
            "random contrast must not appear falsely enriched on anisotropic cone: enrichment={}, obs={}, null_mean={}",
            ax.enrichment_ratio,
            ax.shared_hits,
            ax.null_shared_mean
        );
        assert!(
            ax.empirical_p_value > 0.1,
            "random contrast must not have an extreme empirical p-value: p={}",
            ax.empirical_p_value
        );

        // Zero hits + zero null hits must Laplace-smooth to 1.0 (not 0.0 or raw hit count).
        let high_thresh_spec = XraySpec { threshold: 0.9999, ..spec };
        let zero_report = scan_safetensors_bytes(&st_bytes, &high_thresh_spec).unwrap();
        let zax = &zero_report.axes[0];
        assert_eq!(zax.shared_hits, 0);
        assert_eq!(zax.null_shared_mean, 0.0);
        assert!((zax.enrichment_ratio - 1.0).abs() < 1e-9, "zero/zero enrichment={}", zax.enrichment_ratio);
        assert!((zax.empirical_p_value - 1.0).abs() < 1e-9, "zero/zero p={}", zax.empirical_p_value);
    }

    #[test]
    fn explicit_direction_width_mismatch_and_zero_scanned_units_return_err() {
        let d = 32usize;
        let vocab = 16usize;
        let n_hidden = 8usize;

        let unembed = f32_to_bytes(&vec![1.0f32; vocab * d]);
        let w2 = f32_to_bytes(&vec![1.0f32; d * n_hidden]);

        // SafeTensors: explicit direction length 16 != d_model 32 must error immediately.
        let st_bytes = safetensors::serialize(
            vec![
                ("lm_head.weight".to_string(), TensorView::new(StDtype::F32, vec![vocab, d], &unembed).unwrap()),
                ("layers.0.ffn.w2.weight".to_string(), TensorView::new(StDtype::F32, vec![d, n_hidden], &w2).unwrap()),
            ],
            &None,
        )
        .unwrap();

        let bad_dir_spec = XraySpec {
            axes: vec![ConceptAxis::from_direction("wrong_dim", vec![1.0f32; 16])],
            ..Default::default()
        };
        let err = scan_safetensors_bytes(&st_bytes, &bad_dir_spec).unwrap_err();
        assert!(err.to_string().contains("direction length 16 != d_model 32"), "unexpected err: {err:#}");

        // SafeTensors: filtering to a non-existent layer yields 0 scanned units -> must error!
        let empty_layer_spec = XraySpec {
            axes: vec![ConceptAxis::from_direction("ok_dim", vec![1.0f32; d])],
            layers: Some(vec![99]),
            ..Default::default()
        };
        let err_zero = scan_safetensors_bytes(&st_bytes, &empty_layer_spec).unwrap_err();
        assert!(err_zero.to_string().contains("scanned 0 units"), "unexpected err: {err_zero:#}");

        // GGUF: explicit direction length 16 != d_model 32 must error immediately (both bytes & GgufFile).
        let mut b = GgufBuilder::new();
        b.add_meta("general.architecture", GgufValue::String("llama".into()))
            .add_meta("llama.block_count", GgufValue::U32(1))
            .add_meta("llama.embedding_length", GgufValue::U32(d as u32))
            .add_tensor("output.weight", vec![d, vocab], GgmlType::F32, unembed.clone())
            .add_tensor("blk.0.ffn_down.weight", vec![n_hidden, d], GgmlType::F32, w2.clone());
        let gguf_bytes = b.build();

        let gguf_err = scan_gguf_bytes(&gguf_bytes, &bad_dir_spec).unwrap_err();
        assert!(gguf_err.to_string().contains("direction length 16 != d_model 32"), "unexpected gguf err: {gguf_err:#}");

        let gf = GgufFile::from_bytes(gguf_bytes.clone()).unwrap();
        let gf_err = scan_gguf_file(&gf, &bad_dir_spec).unwrap_err();
        assert!(gf_err.to_string().contains("direction length 16 != d_model 32"), "unexpected gf err: {gf_err:#}");

        let gguf_zero_err = scan_gguf_bytes(&gguf_bytes, &empty_layer_spec).unwrap_err();
        assert!(gguf_zero_err.to_string().contains("scanned 0 units"), "unexpected gguf zero err: {gguf_zero_err:#}");
    }

    #[test]
    fn hostile_oversized_gguf_headers_return_clean_err() {
        let spec = XraySpec {
            axes: vec![ConceptAxis::from_direction("probe", vec![1.0f32; 8])],
            ..Default::default()
        };

        // 1. Oversized n_tensors (e.g. u64::MAX / > MAX_GGUF_TENSORS)
        let mut bad_tensors = Vec::new();
        bad_tensors.extend_from_slice(GGUF_MAGIC);
        bad_tensors.extend_from_slice(&3u32.to_le_bytes());
        bad_tensors.extend_from_slice(&((MAX_GGUF_TENSORS as u64) + 1).to_le_bytes());
        bad_tensors.extend_from_slice(&0u64.to_le_bytes());
        let err = scan_gguf_bytes(&bad_tensors, &spec).unwrap_err();
        assert!(err.to_string().contains("tensor count"), "unexpected err: {err:#}");

        // 2. Oversized n_kv (> MAX_GGUF_KV)
        let mut bad_kv = Vec::new();
        bad_kv.extend_from_slice(GGUF_MAGIC);
        bad_kv.extend_from_slice(&3u32.to_le_bytes());
        bad_kv.extend_from_slice(&0u64.to_le_bytes());
        bad_kv.extend_from_slice(&((MAX_GGUF_KV as u64) + 1).to_le_bytes());
        let err = scan_gguf_bytes(&bad_kv, &spec).unwrap_err();
        assert!(err.to_string().contains("kv count"), "unexpected err: {err:#}");

        // 3. Oversized array length (> MAX_GGUF_ARRAY_LEN) inside a KV entry
        let mut bad_arr = Vec::new();
        bad_arr.extend_from_slice(GGUF_MAGIC);
        bad_arr.extend_from_slice(&3u32.to_le_bytes());
        bad_arr.extend_from_slice(&0u64.to_le_bytes()); // n_tensors = 0
        bad_arr.extend_from_slice(&1u64.to_le_bytes()); // n_kv = 1
        let key = b"evil.array";
        bad_arr.extend_from_slice(&(key.len() as u64).to_le_bytes());
        bad_arr.extend_from_slice(key);
        bad_arr.extend_from_slice(&9u32.to_le_bytes()); // ty = ARRAY
        bad_arr.extend_from_slice(&8u32.to_le_bytes()); // elem_ty = STRING (non-fixed)
        bad_arr.extend_from_slice(&(MAX_GGUF_ARRAY_LEN + 1).to_le_bytes());
        let err = scan_gguf_bytes(&bad_arr, &spec).unwrap_err();
        assert!(err.to_string().contains("array length"), "unexpected err: {err:#}");

        // 4. Oversized string length (> MAX_GGUF_STRING_LEN) inside a KV key
        let mut bad_str = Vec::new();
        bad_str.extend_from_slice(GGUF_MAGIC);
        bad_str.extend_from_slice(&3u32.to_le_bytes());
        bad_str.extend_from_slice(&0u64.to_le_bytes());
        bad_str.extend_from_slice(&1u64.to_le_bytes());
        bad_str.extend_from_slice(&((MAX_GGUF_STRING_LEN as u64) + 1).to_le_bytes());
        let err = scan_gguf_bytes(&bad_str, &spec).unwrap_err();
        assert!(err.to_string().contains("string too large"), "unexpected err: {err:#}");
    }

    #[test]
    fn final_rmsnorm_gain_weights_scale_unembedding_axes_in_safetensors_and_gguf() {
        // Unembedding rows for tokens 0 and 1 have equal weight in halves A (0..16) and B (16..32):
        //   u_0 = [ +1..+1, +1..+1 ],  u_1 = [ -1..-1, -1..-1 ]
        // Final RMSNorm gain amplifies half A by 10.0 and zeroes half B (0.0):
        //   effective pre-norm axis = unit([ +1..+1, 0..0 ])!
        // Plant neuron 0 along half A ([+1, 0]) and neuron 1 along half B ([0, +1]).
        // With final RMSNorm applied, neuron 0 must score ~1.0 and neuron 1 must score ~0.0!
        let d = 32usize;
        let vocab = 16usize;
        let n_hidden = 4usize;

        let mut unembed = vec![0.0f32; vocab * d];
        for i in 0..d {
            unembed[0 * d + i] = 1.0;
            unembed[1 * d + i] = -1.0;
        }
        let mut rng = SplitMix64::new(555);
        for t in 2..vocab {
            for i in 0..d {
                unembed[t * d + i] = rng.next_gaussian().0 as f32;
            }
        }

        let mut final_norm = vec![0.0f32; d];
        for i in 0..(d / 2) {
            final_norm[i] = 10.0;
        }

        let half_a = unit_vec(&(0..d).map(|i| if i < d / 2 { 1.0 } else { 0.0 }).collect::<Vec<_>>());
        let half_b = unit_vec(&(0..d).map(|i| if i >= d / 2 { 1.0 } else { 0.0 }).collect::<Vec<_>>());
        let mut w2 = vec![0.0f32; d * n_hidden];
        for r in 0..d {
            w2[r * n_hidden + 0] = half_a[r];
            w2[r * n_hidden + 1] = half_b[r];
            w2[r * n_hidden + 2] = half_b[r] * -1.0;
            w2[r * n_hidden + 3] = half_b[r] * 0.5;
        }

        let out_bytes = f32_to_bytes(&unembed);
        let norm_bytes = f32_to_bytes(&final_norm);
        let w2_bytes = f32_to_bytes(&w2);

        let spec = XraySpec {
            axes: vec![ConceptAxis::from_tokens("norm_scaled", vec![0], vec![1])],
            threshold: 0.9,
            top_k: 4,
            seed: 42,
            n_null_axes: 4,
            include_routed_experts: false,
            layers: None,
        };

        // SafeTensors (`final_norm.weight`)
        let st_bytes = safetensors::serialize(
            vec![
                ("lm_head.weight".to_string(), TensorView::new(StDtype::F32, vec![vocab, d], &out_bytes).unwrap()),
                ("final_norm.weight".to_string(), TensorView::new(StDtype::F32, vec![d], &norm_bytes).unwrap()),
                ("layers.0.ffn.w2.weight".to_string(), TensorView::new(StDtype::F32, vec![d, n_hidden], &w2_bytes).unwrap()),
            ],
            &None,
        )
        .unwrap();
        let st_rep = scan_safetensors_bytes(&st_bytes, &spec).unwrap();
        assert_eq!(st_rep.top_shared[0].unit, 0, "half-A neuron should rank #1 after final_norm scaling");
        assert!(st_rep.top_shared[0].score > 0.999, "score={}", st_rep.top_shared[0].score);
        assert_eq!(st_rep.axes[0].shared_hits, 1, "only neuron 0 should pass 0.9 threshold");

        // GGUF (`output_norm.weight`, tested via both scan_gguf_bytes and scan_gguf_file)
        let mut b = GgufBuilder::new();
        b.add_meta("general.architecture", GgufValue::String("qwen3".into()))
            .add_meta("qwen3.block_count", GgufValue::U32(1))
            .add_meta("qwen3.embedding_length", GgufValue::U32(d as u32))
            .add_tensor("output.weight", vec![d, vocab], GgmlType::F32, out_bytes)
            .add_tensor("output_norm.weight", vec![d], GgmlType::F32, norm_bytes)
            .add_tensor("blk.0.ffn_down.weight", vec![n_hidden, d], GgmlType::F32, w2_bytes);
        let gguf_bytes = b.build();

        let g_rep = scan_gguf_bytes(&gguf_bytes, &spec).unwrap();
        let gf = GgufFile::from_bytes(gguf_bytes).unwrap();
        let gf_rep = scan_gguf_file(&gf, &spec).unwrap();
        assert_eq!(g_rep.top_shared[0].unit, 0);
        assert!(g_rep.top_shared[0].score > 0.999, "gguf score={}", g_rep.top_shared[0].score);
        assert_eq!(g_rep.axes[0].shared_hits, 1);
        assert_eq!(g_rep.axes, gf_rep.axes);
        assert_eq!(g_rep.top_shared, gf_rep.top_shared);
    }

    #[test]
    fn spec_caps_and_default_null_calibration_behave_as_required() {
        assert_eq!(XraySpec::default().n_null_axes, 32);

        let d = 16usize;
        let vocab = 16usize;
        let n_hidden = 4usize;
        let mut unembed = vec![0.0f32; vocab * d];
        let mut rng = SplitMix64::new(123);
        for v in &mut unembed {
            *v = rng.next_gaussian().0 as f32;
        }
        let mut w2 = vec![0.0f32; d * n_hidden];
        for v in &mut w2 {
            *v = rng.next_gaussian().0 as f32;
        }
        let out_bytes = f32_to_bytes(&unembed);
        let w2_bytes = f32_to_bytes(&w2);
        let st_bytes = safetensors::serialize(
            vec![
                ("lm_head.weight".to_string(), TensorView::new(StDtype::F32, vec![vocab, d], &out_bytes).unwrap()),
                ("layers.0.ffn.w2.weight".to_string(), TensorView::new(StDtype::F32, vec![d, n_hidden], &w2_bytes).unwrap()),
            ],
            &None,
        )
        .unwrap();

        // 1. axes.len() > MAX_XRAY_AXES (256) returns Err
        let too_many_axes = XraySpec {
            axes: (0..=MAX_XRAY_AXES)
                .map(|i| ConceptAxis::from_direction(format!("ax_{i}"), vec![1.0f32; d]))
                .collect(),
            ..Default::default()
        };
        let err = scan_safetensors_bytes(&st_bytes, &too_many_axes).unwrap_err();
        assert!(err.to_string().contains("MAX_XRAY_AXES"), "unexpected err: {err:#}");

        // 2. top_k > MAX_XRAY_TOP_K (4096) returns Err
        let too_large_topk = XraySpec {
            axes: vec![ConceptAxis::from_tokens("a", vec![0], vec![1])],
            top_k: MAX_XRAY_TOP_K + 1,
            ..Default::default()
        };
        let err = scan_safetensors_bytes(&st_bytes, &too_large_topk).unwrap_err();
        assert!(err.to_string().contains("MAX_XRAY_TOP_K"), "unexpected err: {err:#}");

        // 3. n_null_axes == 0 or > MAX_XRAY_NULL_AXES (64) returns Err
        let zero_nulls = XraySpec {
            axes: vec![ConceptAxis::from_tokens("a", vec![0], vec![1])],
            n_null_axes: 0,
            ..Default::default()
        };
        assert!(scan_safetensors_bytes(&st_bytes, &zero_nulls).is_err());

        let too_many_nulls = XraySpec {
            axes: vec![ConceptAxis::from_tokens("a", vec![0], vec![1])],
            n_null_axes: MAX_XRAY_NULL_AXES + 1,
            ..Default::default()
        };
        let err = scan_safetensors_bytes(&st_bytes, &too_many_nulls).unwrap_err();
        assert!(err.to_string().contains("n_null_axes"), "unexpected err: {err:#}");

        // 4. spec.axes.len() >= d_model when orthogonalizing explicit directions returns Err
        let full_rank_spec = XraySpec {
            axes: (0..d)
                .map(|i| {
                    let mut v = vec![0.0f32; d];
                    v[i] = 1.0;
                    ConceptAxis::from_direction(format!("basis_{i}"), v)
                })
                .collect(),
            n_null_axes: 4,
            ..Default::default()
        };
        let err = scan_safetensors_bytes(&st_bytes, &full_rank_spec).unwrap_err();
        assert!(err.to_string().contains("concept axes >= d_model"), "unexpected err: {err:#}");

        // 5. null_calibrated=true for token contrasts, false + warning for explicit direction
        let mixed_spec = XraySpec {
            axes: vec![
                ConceptAxis::from_tokens("tok_axis", vec![0], vec![1]),
                ConceptAxis::from_direction("vec_axis", vec![1.0f32; d]),
            ],
            n_null_axes: 4,
            ..Default::default()
        };
        let rep = scan_safetensors_bytes(&st_bytes, &mixed_spec).unwrap();
        assert!(rep.axes[0].null_calibrated, "token contrast axis must be calibrated");
        assert!(!rep.axes[1].null_calibrated, "explicit vector direction axis must report null_calibrated=false");
        assert!(
            rep.warnings.iter().any(|w| w.contains("vec_axis") && w.contains("null_calibrated=false")),
            "expected calibration warning for explicit vector axis, got: {:?}",
            rep.warnings
        );
        assert_eq!(rep.skipped_tensors, 0);
    }

    #[test]
    fn hostile_tiny_gguf_huge_block_count_layer_and_dims_return_err_without_abort() {
        let spec = XraySpec {
            axes: vec![ConceptAxis::from_direction("probe", vec![1.0f32; 8])],
            n_null_axes: 2,
            ..Default::default()
        };

        // Helper to write a GGUF string
        let push_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };

        // 1. <=256-byte GGUF claiming block_count = u32::MAX
        let mut huge_bc = Vec::new();
        huge_bc.extend_from_slice(GGUF_MAGIC);
        huge_bc.extend_from_slice(&3u32.to_le_bytes());
        huge_bc.extend_from_slice(&0u64.to_le_bytes()); // n_tensors = 0
        huge_bc.extend_from_slice(&2u64.to_le_bytes()); // n_kv = 2
        push_str(&mut huge_bc, "general.architecture");
        huge_bc.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut huge_bc, "llama");
        push_str(&mut huge_bc, "llama.block_count");
        huge_bc.extend_from_slice(&4u32.to_le_bytes()); // U32
        huge_bc.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(huge_bc.len() <= 256, "len={}", huge_bc.len());
        let err = scan_gguf_bytes(&huge_bc, &spec).unwrap_err();
        assert!(err.to_string().contains("block_count"), "unexpected err: {err:#}");

        // 2. <=256-byte GGUF with huge layer number `blk.999999999.ffn_down_shexp.weight`
        let mut huge_layer = Vec::new();
        huge_layer.extend_from_slice(GGUF_MAGIC);
        huge_layer.extend_from_slice(&3u32.to_le_bytes());
        huge_layer.extend_from_slice(&1u64.to_le_bytes()); // n_tensors = 1
        huge_layer.extend_from_slice(&0u64.to_le_bytes()); // n_kv = 0
        push_str(&mut huge_layer, "blk.999999999.ffn_down_shexp.weight");
        huge_layer.extend_from_slice(&2u32.to_le_bytes()); // n_dims = 2
        huge_layer.extend_from_slice(&8u64.to_le_bytes());
        huge_layer.extend_from_slice(&8u64.to_le_bytes());
        huge_layer.extend_from_slice(&0u32.to_le_bytes()); // F32
        huge_layer.extend_from_slice(&0u64.to_le_bytes()); // rel_offset = 0
        assert!(huge_layer.len() <= 256, "len={}", huge_layer.len());
        let err = scan_gguf_bytes(&huge_layer, &spec).unwrap_err();
        assert!(err.to_string().contains("layer index"), "unexpected err: {err:#}");

        // 3. <=256-byte GGUF with tensor claiming huge width/bytes past EOF
        let mut huge_dims = Vec::new();
        huge_dims.extend_from_slice(GGUF_MAGIC);
        huge_dims.extend_from_slice(&3u32.to_le_bytes());
        huge_dims.extend_from_slice(&1u64.to_le_bytes()); // n_tensors = 1
        huge_dims.extend_from_slice(&0u64.to_le_bytes()); // n_kv = 0
        push_str(&mut huge_dims, "blk.0.ffn_down_shexp.weight");
        huge_dims.extend_from_slice(&2u32.to_le_bytes()); // n_dims = 2
        huge_dims.extend_from_slice(&100_000_000u64.to_le_bytes()); // ne0 = 100M
        huge_dims.extend_from_slice(&8u64.to_le_bytes()); // ne1 = d_model
        huge_dims.extend_from_slice(&0u32.to_le_bytes()); // F32
        huge_dims.extend_from_slice(&0u64.to_le_bytes()); // rel_offset = 0
        // Pad to alignment boundary so data_offset <= file_len
        while huge_dims.len() % 32 != 0 {
            huge_dims.push(0);
        }
        assert!(huge_dims.len() <= 256, "len={}", huge_dims.len());
        let err = scan_gguf_bytes(&huge_dims, &spec).unwrap_err();
        assert!(
            err.to_string().contains("MAX_XRAY_UNITS_PER_TENSOR") || err.to_string().contains("bounds"),
            "unexpected err: {err:#}"
        );

        // 4. <=256-byte GGUF with moderate dims [1024, 8] whose byte_len still exceeds file_len
        let mut trunc_dims = Vec::new();
        trunc_dims.extend_from_slice(GGUF_MAGIC);
        trunc_dims.extend_from_slice(&3u32.to_le_bytes());
        trunc_dims.extend_from_slice(&1u64.to_le_bytes());
        trunc_dims.extend_from_slice(&0u64.to_le_bytes());
        push_str(&mut trunc_dims, "blk.0.ffn_down_shexp.weight");
        trunc_dims.extend_from_slice(&2u32.to_le_bytes());
        trunc_dims.extend_from_slice(&1024u64.to_le_bytes());
        trunc_dims.extend_from_slice(&8u64.to_le_bytes());
        trunc_dims.extend_from_slice(&0u32.to_le_bytes());
        trunc_dims.extend_from_slice(&0u64.to_le_bytes());
        while trunc_dims.len() % 32 != 0 {
            trunc_dims.push(0);
        }
        assert!(trunc_dims.len() <= 256, "len={}", trunc_dims.len());
        let err = scan_gguf_bytes(&trunc_dims, &spec).unwrap_err();
        assert!(err.to_string().contains("bounds"), "unexpected err: {err:#}");
    }

    #[test]
    fn hostile_safetensors_huge_d_model_and_layer_index_return_err_without_abort() {
        let make_raw_st = |header_json: &str, payload: &[u8]| -> Vec<u8> {
            let hb = header_json.as_bytes();
            let mut out = Vec::with_capacity(8 + hb.len() + payload.len());
            out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
            out.extend_from_slice(hb);
            out.extend_from_slice(payload);
            out
        };

        let tok_spec = XraySpec {
            axes: vec![ConceptAxis::from_tokens("tok", vec![0], vec![1])],
            n_null_axes: 2,
            ..Default::default()
        };
        let dir_spec = XraySpec {
            axes: vec![ConceptAxis::from_direction("dir", vec![1.0f32; 8])],
            n_null_axes: 2,
            ..Default::default()
        };

        // 1. Huge d_model in SafeTensors header (file scanner)
        let huge_d_header = format!(
            r#"{{"lm_head.weight":{{"dtype":"F32","shape":[2,{}],"data_offsets":[0,0]}}}}"#,
            MAX_XRAY_D_MODEL + 1
        );
        let p1 = temp_path("hostile_d_model", "safetensors");
        std::fs::write(&p1, make_raw_st(&huge_d_header, &[])).unwrap();
        let err = scan_safetensors_xray(&p1, &tok_spec).unwrap_err();
        let _ = std::fs::remove_file(&p1);
        assert!(err.to_string().contains("d_model"), "unexpected err: {err:#}");

        // 2. Huge layer index in SafeTensors header (both file and bytes scanners)
        let huge_layer_header =
            r#"{"layers.999999999.ffn.w2.weight":{"dtype":"F32","shape":[8,1],"data_offsets":[0,32]}}"#;
        let st_huge_layer = make_raw_st(huge_layer_header, &[0u8; 32]);
        let p2 = temp_path("hostile_layer", "safetensors");
        std::fs::write(&p2, &st_huge_layer).unwrap();
        let err_file = scan_safetensors_xray(&p2, &dir_spec).unwrap_err();
        let err_bytes = scan_safetensors_bytes(&st_huge_layer, &dir_spec).unwrap_err();
        let _ = std::fs::remove_file(&p2);
        assert!(err_file.to_string().contains("layer index"), "unexpected file err: {err_file:#}");
        assert!(err_bytes.to_string().contains("layer index"), "unexpected bytes err: {err_bytes:#}");

        // 3. Tiny SafeTensors file claiming 64 MiB header_len (must reject before allocating!)
        let mut fake_hdr = Vec::new();
        fake_hdr.extend_from_slice(&(64u64 << 20).to_le_bytes());
        fake_hdr.extend_from_slice(b"{}");
        let p3 = temp_path("hostile_hdr_len", "safetensors");
        std::fs::write(&p3, &fake_hdr).unwrap();
        let err_hdr = scan_safetensors_xray(&p3, &dir_spec).unwrap_err();
        let _ = std::fs::remove_file(&p3);
        assert!(err_hdr.to_string().contains("past EOF"), "unexpected hdr err: {err_hdr:#}");
    }

    #[test]
    fn cancel_flag_aborts_all_xray_scanners_cleanly() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/root_tiny/models");
        let moe_dir = root.join("tiny-moe");
        let moe = Model::load(&moe_dir).unwrap();

        let spec = XraySpec {
            axes: vec![ConceptAxis::from_tokens("alpha", vec![1], vec![2])],
            n_null_axes: 4,
            include_routed_experts: true,
            ..Default::default()
        };

        let cancel = AtomicBool::new(true);

        let err_model = scan_model_xray_with_cancel(&moe, &spec, &cancel).unwrap_err();
        assert!(err_model.to_string().contains("cancelled"), "unexpected model err: {err_model:#}");

        let st_path = moe_dir.join("model.safetensors");
        let err_st = scan_safetensors_xray_with_cancel(&st_path, &spec, &cancel).unwrap_err();
        assert!(err_st.to_string().contains("cancelled"), "unexpected st err: {err_st:#}");

        let st_raw = std::fs::read(&st_path).unwrap();
        let err_st_bytes = scan_safetensors_bytes_with_cancel(&st_raw, &spec, &cancel).unwrap_err();
        assert!(err_st_bytes.to_string().contains("cancelled"), "unexpected st bytes err: {err_st_bytes:#}");

        // Minimal GGUF file for testing GGUF cancellation paths
        let d = 16usize;
        let vocab = 8usize;
        let mut b = GgufBuilder::new();
        b.add_meta("general.architecture", GgufValue::String("llama".into()))
            .add_meta("llama.block_count", GgufValue::U32(1))
            .add_meta("llama.embedding_length", GgufValue::U32(d as u32))
            .add_tensor("output.weight", vec![d, vocab], GgmlType::F32, f32_to_bytes(&vec![1.0f32; d * vocab]))
            .add_tensor("blk.0.ffn_down.weight", vec![4, d], GgmlType::F32, f32_to_bytes(&vec![1.0f32; 4 * d]));
        let gguf_bytes = b.build();
        let gguf_path = temp_path("cancel", "gguf");
        std::fs::write(&gguf_path, &gguf_bytes).unwrap();

        let err_gguf = scan_gguf_xray_with_cancel(&gguf_path, &spec, &cancel).unwrap_err();
        let err_gguf_bytes = scan_gguf_bytes_with_cancel(&gguf_bytes, &spec, &cancel).unwrap_err();
        let gf = GgufFile::from_bytes(gguf_bytes).unwrap();
        let err_gguf_file = scan_gguf_file_with_cancel(&gf, &spec, &cancel).unwrap_err();
        let _ = std::fs::remove_file(&gguf_path);

        assert!(err_gguf.to_string().contains("cancelled"), "unexpected gguf err: {err_gguf:#}");
        assert!(err_gguf_bytes.to_string().contains("cancelled"), "unexpected gguf bytes err: {err_gguf_bytes:#}");
        assert!(err_gguf_file.to_string().contains("cancelled"), "unexpected gguf file err: {err_gguf_file:#}");
    }
}
