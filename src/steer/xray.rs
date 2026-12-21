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
//! - A deterministic Gram-Schmidt orthogonalized random null axis (`null_direction`) is
//!   evaluated identically across every scanned unit class to report empirical false-positive
//!   rates and enrichment ratios.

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
use std::time::Instant;

/// Canonical report schema identifier.
pub const SCHEMA: &str = "tachibana/static-xray/v1";

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const GGUF_DEFAULT_ALIGNMENT: usize = 32;
const IO_BUF_CAPACITY: usize = 256 * 1024;
const MAX_ST_HEADER_BYTES: usize = 128 << 20;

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
    /// Deterministic PRNG seed for the matched orthogonal random null axis.
    #[serde(default = "default_seed")]
    pub seed: u64,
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

impl Default for XraySpec {
    fn default() -> Self {
        Self {
            axes: Vec::new(),
            threshold: default_threshold(),
            top_k: default_top_k(),
            seed: default_seed(),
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

/// Per-axis aggregate hit counts, matched orthogonal null counts, and layer distribution.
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
    /// `total_hits / null_total_hits` when `null_total_hits > 0`, or `total_hits as f64`
    /// when `null_total_hits == 0` (always finite for JSON portability).
    pub enrichment_ratio: f64,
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

fn validate_spec(spec: &XraySpec) -> Result<()> {
    if spec.axes.is_empty() {
        bail!("xray spec requires at least one concept axis");
    }
    if !spec.threshold.is_finite() || spec.threshold < 0.0 {
        bail!("xray threshold must be finite and >= 0, got {}", spec.threshold);
    }
    for (idx, axis) in spec.axes.iter().enumerate() {
        if axis.name.trim().is_empty() {
            bail!("concept axis {idx} has an empty name");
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

/// Resolves all `ConceptAxis` specs into unit-L2 `[d_model]` vectors using `fetch_row` only for
/// token-defined axes.
fn resolve_axes<F>(axes: &[ConceptAxis], d_model: usize, mut fetch_row: F) -> Result<Vec<Vec<f32>>>
where
    F: FnMut(u32) -> Result<Vec<f32>>,
{
    if d_model == 0 {
        bail!("cannot resolve concept axes with d_model == 0");
    }
    let mut cache: BTreeMap<u32, Vec<f32>> = BTreeMap::new();
    let mut resolved = Vec::with_capacity(axes.len());

    for axis in axes {
        if let Some(dir) = &axis.direction {
            if !dir.is_empty() {
                if dir.len() != d_model {
                    bail!("concept axis {:?} direction length {} != d_model {d_model}", axis.name, dir.len());
                }
                let dir64: Vec<f64> = dir.iter().map(|&x| x as f64).collect();
                resolved.push(normalize_f64_to_f32(&dir64, &format!("concept axis {:?}", axis.name))?);
                continue;
            }
        }

        let mut acc = vec![0.0f64; d_model];
        if !axis.positive_tokens.is_empty() {
            let scale = 1.0 / (axis.positive_tokens.len() as f64);
            for &tid in &axis.positive_tokens {
                if !cache.contains_key(&tid) {
                    let row = fetch_row(tid)?;
                    if row.len() != d_model {
                        bail!("unembedding row for token {tid} has len {}, expected {d_model}", row.len());
                    }
                    cache.insert(tid, row);
                }
                unit_add_scaled(&mut acc, &cache[&tid], scale)?;
            }
        }
        if !axis.negative_tokens.is_empty() {
            let scale = -1.0 / (axis.negative_tokens.len() as f64);
            for &tid in &axis.negative_tokens {
                if !cache.contains_key(&tid) {
                    let row = fetch_row(tid)?;
                    if row.len() != d_model {
                        bail!("unembedding row for token {tid} has len {}, expected {d_model}", row.len());
                    }
                    cache.insert(tid, row);
                }
                unit_add_scaled(&mut acc, &cache[&tid], scale)?;
            }
        }
        resolved.push(normalize_f64_to_f32(&acc, &format!("concept axis {:?}", axis.name))?);
    }

    Ok(resolved)
}

fn needed_token_ids(axes: &[ConceptAxis]) -> Vec<u32> {
    let mut ids = BTreeSet::new();
    for axis in axes {
        if !axis.has_explicit_direction() {
            ids.extend(axis.positive_tokens.iter().copied());
            ids.extend(axis.negative_tokens.iter().copied());
        }
    }
    ids.into_iter().collect()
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
    /// `[0..n_axes]` = concept directions, `[n_axes]` = orthogonal null direction.
    dirs: Vec<Vec<f32>>,
    shared_hits: Vec<usize>,
    router_hits: Vec<usize>,
    routed_hits: Vec<usize>,
    layer_histograms: Vec<Vec<usize>>,
    max_abs_scores: Vec<f32>,
    null_shared_hits: usize,
    null_router_hits: usize,
    null_routed_hits: usize,
    null_max_abs_score: f32,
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
        concept_dirs: Vec<Vec<f32>>,
        null_dir: Vec<f32>,
    ) -> Self {
        let n_axes = concept_dirs.len();
        let axis_names = spec.axes.iter().map(|a| a.name.clone()).collect();
        let mut dirs = Vec::with_capacity(n_axes + 1);
        dirs.extend(concept_dirs);
        dirs.push(null_dir);
        Self {
            n_layers,
            d_model,
            threshold: spec.threshold,
            seed: spec.seed,
            axis_names,
            dirs,
            shared_hits: vec![0; n_axes],
            router_hits: vec![0; n_axes],
            routed_hits: vec![0; n_axes],
            layer_histograms: vec![vec![0; n_layers]; n_axes],
            max_abs_scores: vec![0.0; n_axes],
            null_shared_hits: 0,
            null_router_hits: 0,
            null_routed_hits: 0,
            null_max_abs_score: 0.0,
            total_units_scanned: 0,
            top_shared: TopK::new(spec.top_k),
            top_routers: TopK::new(spec.top_k),
            top_routed: TopK::new(spec.top_k),
            skipped_tensors: 0,
            warnings: Vec::new(),
        }
    }

    fn warn_skip(&mut self, msg: String) {
        self.skipped_tensors += 1;
        self.warnings.push(msg);
    }

    fn ensure_layer_capacity(&mut self, layer: usize) {
        if layer >= self.n_layers {
            self.n_layers = layer + 1;
            for h in &mut self.layer_histograms {
                h.resize(self.n_layers, 0);
            }
        }
    }

    #[inline]
    fn record_unit(&mut self, class: UnitClass, layer: usize, expert: Option<usize>, unit: usize, site: &str, scores: &[f32], null_score: f32) {
        self.total_units_scanned += 1;
        let null_abs = null_score.abs();
        if null_abs.is_finite() {
            if null_abs > self.null_max_abs_score {
                self.null_max_abs_score = null_abs;
            }
            if null_abs >= self.threshold {
                match class {
                    UnitClass::Shared => self.null_shared_hits += 1,
                    UnitClass::Router => self.null_router_hits += 1,
                    UnitClass::Routed => self.null_routed_hits += 1,
                }
            }
        }

        let topk = match class {
            UnitClass::Shared => &mut self.top_shared,
            UnitClass::Router => &mut self.top_routers,
            UnitClass::Routed => &mut self.top_routed,
        };

        for (a, &score) in scores.iter().enumerate() {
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

    /// Scores one `[d_model]` unit vector (e.g. a router row or transposed FFN row).
    fn score_row_unit(&mut self, class: UnitClass, layer: usize, expert: Option<usize>, unit: usize, site: &str, row: &[f32]) {
        self.ensure_layer_capacity(layer);
        let n_axes = self.axis_names.len();
        let norm_sq: f64 = row.iter().map(|&x| (x as f64) * (x as f64)).sum();
        if !norm_sq.is_finite() || norm_sq <= 1e-24 {
            let zeros = vec![0.0f32; n_axes];
            self.record_unit(class, layer, expert, unit, site, &zeros, 0.0);
            return;
        }
        let inv_norm = 1.0 / norm_sq.sqrt();
        let mut scores = vec![0.0f32; n_axes];
        for (a, slot) in scores.iter_mut().enumerate() {
            let dot: f64 = row.iter().zip(self.dirs[a].iter()).map(|(&x, &p)| (x as f64) * (p as f64)).sum();
            *slot = (dot * inv_norm) as f32;
        }
        let null_dot: f64 = row.iter().zip(self.dirs[n_axes].iter()).map(|(&x, &p)| (x as f64) * (p as f64)).sum();
        let null_score = (null_dot * inv_norm) as f32;
        self.record_unit(class, layer, expert, unit, site, &scores, null_score);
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
        mut fill_row: F,
    ) -> Result<()>
    where
        F: FnMut(usize, &mut [f32]) -> Result<()>,
    {
        self.ensure_layer_capacity(layer);
        let n_axes = self.axis_names.len();
        let n_dirs = n_axes + 1;
        let mut row_buf = vec![0.0f32; n_units];
        let mut col_norm_sq = vec![0.0f64; n_units];
        let mut dots = vec![0.0f64; n_dirs * n_units];

        for r in 0..self.d_model {
            fill_row(r, &mut row_buf)?;
            for u in 0..n_units {
                let v = row_buf[u] as f64;
                col_norm_sq[u] += v * v;
            }
            for a in 0..n_dirs {
                let p = self.dirs[a][r] as f64;
                if p != 0.0 {
                    let row_dots = &mut dots[a * n_units..(a + 1) * n_units];
                    for u in 0..n_units {
                        row_dots[u] += p * (row_buf[u] as f64);
                    }
                }
            }
        }

        let mut scores = vec![0.0f32; n_axes];
        for u in 0..n_units {
            let sign = col_signs.map(|s| s[u]).unwrap_or(1.0);
            let norm_sq = col_norm_sq[u];
            if sign == 0.0 || !norm_sq.is_finite() || norm_sq <= 1e-24 {
                scores.fill(0.0);
                self.record_unit(class, layer, expert, u, site, &scores, 0.0);
                continue;
            }
            let inv_norm = (sign as f64) / norm_sq.sqrt();
            for (a, slot) in scores.iter_mut().enumerate() {
                *slot = (dots[a * n_units + u] * inv_norm) as f32;
            }
            let null_score = (dots[n_axes * n_units + u] * inv_norm) as f32;
            let hit_expert = match class {
                UnitClass::Router => Some(u),
                _ => expert,
            };
            self.record_unit(class, layer, hit_expert, u, site, &scores, null_score);
        }
        Ok(())
    }

    fn finish(self, format: XrayFormat, started: Instant) -> XrayReport {
        let n_axes = self.axis_names.len();
        let null_total = self.null_shared_hits + self.null_router_hits + self.null_routed_hits;
        let null_direction = self.dirs[n_axes].clone();

        let mut axes = Vec::with_capacity(n_axes);
        for a in 0..n_axes {
            let total_hits = self.shared_hits[a] + self.router_hits[a] + self.routed_hits[a];
            let enrichment_ratio = if null_total > 0 {
                (total_hits as f64) / (null_total as f64)
            } else {
                total_hits as f64
            };
            axes.push(XrayAxisSummary {
                name: self.axis_names[a].clone(),
                threshold: self.threshold,
                shared_hits: self.shared_hits[a],
                router_hits: self.router_hits[a],
                routed_hits: self.routed_hits[a],
                null_shared_hits: self.null_shared_hits,
                null_router_hits: self.null_router_hits,
                null_routed_hits: self.null_routed_hits,
                enrichment_ratio,
                layer_histogram: self.layer_histograms[a].clone(),
                max_abs_score: self.max_abs_scores[a],
                null_max_abs_score: self.null_max_abs_score,
            });
        }

        XrayReport {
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
        }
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
    rows: usize,
    cols: usize,
    dtype: WeightDtype,
    role: TensorRole,
    layer: usize,
    name: &str,
    acc: &mut XrayAccumulator,
) -> Result<()> {
    let d_model = acc.d_model;
    let row_bytes = match dtype.row_bytes(cols) {
        Ok(rb) => rb,
        Err(err) => {
            acc.warn_skip(format!("skipping {name}: {err}"));
            return Ok(());
        }
    };

    match role {
        TensorRole::Router => {
            let site = site_name(Site::Router(layer));
            if cols == d_model {
                // Canonical `[n_experts, d_model]`: each row is an expert router vector.
                reader.seek(SeekFrom::Start(abs_offset))?;
                let mut raw = vec![0u8; row_bytes];
                let mut row = vec![0.0f32; cols];
                for e in 0..rows {
                    reader.read_exact(&mut raw)?;
                    dequantize_raw_row(dtype, &raw, &mut row);
                    acc.score_row_unit(UnitClass::Router, layer, Some(e), e, &site, &row);
                }
            } else if rows == d_model {
                // Transposed `[d_model, n_experts]`: each column is an expert router vector.
                reader.seek(SeekFrom::Start(abs_offset))?;
                let mut raw = vec![0u8; row_bytes];
                acc.score_columns_streaming(UnitClass::Router, layer, None, &site, cols, None, |_r, out| {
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
                acc.score_columns_streaming(class, layer, expert, &site, cols, None, |_r, out| {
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
                    reader.read_exact(&mut raw)?;
                    dequantize_raw_row(dtype, &raw, &mut row);
                    acc.score_row_unit(class, layer, expert, u, &site, &row);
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
    n_experts: usize,
    rows: usize,
    cols: usize,
    dtype: WeightDtype,
    layer: usize,
    name: &str,
    acc: &mut XrayAccumulator,
) -> Result<()> {
    let d_model = acc.d_model;
    let row_bytes = match dtype.row_bytes(cols) {
        Ok(rb) => rb,
        Err(err) => {
            acc.warn_skip(format!("skipping {name}: {err}"));
            return Ok(());
        }
    };
    let slice_bytes = match (row_bytes as u64).checked_mul(rows as u64) {
        Some(sb) => sb,
        None => {
            acc.warn_skip(format!("skipping {name}: slice byte size overflow"));
            return Ok(());
        }
    };

    if rows == d_model {
        // Canonical per-expert `[d_model, n_hidden]` laid out contiguously per expert.
        reader.seek(SeekFrom::Start(abs_offset))?;
        let mut raw = vec![0u8; row_bytes];
        for e in 0..n_experts {
            let site = site_name(Site::ExpertHidden(layer, e));
            acc.score_columns_streaming(UnitClass::Routed, layer, Some(e), &site, cols, None, |_r, out| {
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
            let site = site_name(Site::ExpertHidden(layer, e));
            reader.seek(SeekFrom::Start(abs_offset + (e as u64) * slice_bytes))?;
            for u in 0..rows {
                reader.read_exact(&mut raw)?;
                dequantize_raw_row(dtype, &raw, &mut row);
                acc.score_row_unit(UnitClass::Routed, layer, Some(e), u, &site, &row);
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
    acc.score_columns_streaming(class, layer, expert, site, cols, col_signs.as_deref(), |r, out| {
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

fn score_model_ffn(acc: &mut XrayAccumulator, class: UnitClass, layer: usize, expert: Option<usize>, site: &str, ffn: &Ffn) -> Result<()> {
    match ffn {
        Ffn::Relu2(r) => {
            score_model_lin_down(acc, class, layer, expert, site, &r.w2, r.gain.as_deref())?;
            if expert.is_none() {
                if let Some((_, a2)) = &r.anchor {
                    let anchor_site = site_name(Site::AnchorHidden(layer));
                    score_model_lin_down(acc, UnitClass::Shared, layer, None, &anchor_site, a2, None)?;
                }
            }
        }
        Ffn::Swiglu(s) => {
            score_model_lin_down(acc, class, layer, expert, site, &s.w2, None)?;
        }
    }
    Ok(())
}

/// Runs a 0-GPU static weight X-Ray directly over an already-loaded [`Model`] in FP32.
pub fn scan_model_xray(model: &Model, spec: &XraySpec) -> Result<XrayReport> {
    validate_spec(spec)?;
    let started = Instant::now();
    let d_model = model.cfg.dim;
    let n_layers = model.cfg.n_layers;
    let vocab_size = model.cfg.vocab_size;

    let concept_dirs = resolve_axes(&spec.axes, d_model, |tid| {
        if tid as usize >= vocab_size {
            bail!("token id {tid} out of range (vocab_size={vocab_size})");
        }
        Ok(model.classifier_row(QuantMode::FP32, tid))
    })?;
    let null_dir = make_orthogonal_null(&concept_dirs, spec.seed)?;
    let mut acc = XrayAccumulator::new(n_layers, d_model, spec, concept_dirs, null_dir);

    for (layer, l) in model.layers.iter().enumerate() {
        if !layer_allowed(spec, layer) {
            continue;
        }
        match &l.mixer {
            Mixer::Dense(ffn) => {
                let site = site_name(Site::FfnHidden(layer));
                score_model_ffn(&mut acc, UnitClass::Shared, layer, None, &site, ffn)?;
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
                    let src = &rw[e * cols..(e + 1) * cols];
                    if si.is_some() || so.is_some() {
                        let out_s = so.map(|v| v[e]).unwrap_or(1.0);
                        for (j, (&x, dst)) in src.iter().zip(row_buf.iter_mut()).enumerate() {
                            let in_s = si.map(|v| v[j]).unwrap_or(1.0);
                            *dst = x * in_s * out_s;
                        }
                        acc.score_row_unit(UnitClass::Router, layer, Some(e), e, &router_site, &row_buf);
                    } else {
                        acc.score_row_unit(UnitClass::Router, layer, Some(e), e, &router_site, src);
                    }
                }
                // Shared expert
                if let Some(shared) = &moe.shared {
                    let site = site_name(Site::FfnHidden(layer));
                    score_model_ffn(&mut acc, UnitClass::Shared, layer, None, &site, shared)?;
                }
                // Optional routed experts
                if spec.include_routed_experts {
                    for (e, exp) in moe.experts.iter().enumerate() {
                        let site = site_name(Site::ExpertHidden(layer, e));
                        score_model_ffn(&mut acc, UnitClass::Routed, layer, Some(e), &site, exp)?;
                    }
                }
            }
        }
    }

    Ok(acc.finish(XrayFormat::Model, started))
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

fn read_st_header_from_file(path: &Path, shard_idx: usize, out: &mut BTreeMap<String, StTensorLoc>) -> Result<()> {
    let mut f = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let file_len = f.metadata()?.len();
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf) as usize;
    if header_len > MAX_ST_HEADER_BYTES {
        bail!("safetensors header too large ({header_len} bytes) in {}", path.display());
    }
    let mut header_bytes = vec![0u8; header_len];
    f.read_exact(&mut header_bytes)?;
    let data_base = 8u64.checked_add(header_len as u64).ok_or_else(|| anyhow!("header offset overflow"))?;
    let v: serde_json::Value = serde_json::from_slice(&header_bytes)
        .with_context(|| format!("parsing safetensors JSON header in {}", path.display()))?;
    let obj = v.as_object().ok_or_else(|| anyhow!("invalid safetensors header in {}", path.display()))?;
    for (name, entry) in obj {
        if name == "__metadata__" {
            continue;
        }
        let dtype_str = entry["dtype"].as_str().unwrap_or("?").to_string();
        let dtype = parse_st_dtype_str(&dtype_str);
        let shape: Vec<usize> = entry["shape"]
            .as_array()
            .ok_or_else(|| anyhow!("tensor {name} missing shape in {}", path.display()))?
            .iter()
            .map(|x| x.as_u64().map(|v| v as usize).ok_or_else(|| anyhow!("bad shape dim for {name}")))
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
        out.insert(
            name.clone(),
            StTensorLoc {
                name: name.clone(),
                dtype_str,
                dtype,
                shape,
                shard_idx,
                abs_offset,
                byte_len: (end - start) as usize,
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

fn infer_st_d_model(
    tensors: &BTreeMap<String, StTensorLoc>,
    spec: &XraySpec,
    unembed: Option<&StTensorLoc>,
) -> Result<usize> {
    if let Some(explicit) = spec.axes.iter().find_map(|a| a.direction.as_deref().filter(|d| !d.is_empty())) {
        return Ok(explicit.len());
    }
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
    bail!("cannot infer d_model: no explicit axis direction and no unembedding tensor found")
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

fn read_st_unembed_rows_from_pool(
    pool: &mut ShardFilePool,
    tensors: &BTreeMap<String, StTensorLoc>,
    unembed: &StTensorLoc,
    token_ids: &[u32],
) -> Result<BTreeMap<u32, Vec<f32>>> {
    let dtype = unembed.dtype.ok_or_else(|| {
        anyhow!("unembedding tensor {} has unsupported dtype {}", unembed.name, unembed.dtype_str)
    })?;
    let vocab_size = unembed.shape[0];
    let emb_d = unembed.shape[1];
    let row_bytes = dtype.row_bytes(emb_d)?;

    // Optional factorized embedding projection (`emb_proj.weight`: `[d_model, emb_d]`).
    let emb_proj = if unembed.name == "tok_emb.weight" {
        if let Some(ep) = tensors.get("emb_proj.weight") {
            if ep.shape.len() == 2 && ep.shape[1] == emb_d {
                let ep_dt = ep.dtype.ok_or_else(|| {
                    anyhow!("emb_proj.weight has unsupported dtype {}", ep.dtype_str)
                })?;
                let ep_rb = ep_dt.row_bytes(ep.shape[1])?;
                let rdr = pool.reader(ep.shard_idx)?;
                rdr.seek(SeekFrom::Start(ep.abs_offset))?;
                let mut raw = vec![0u8; ep_rb];
                let mut mat = vec![0.0f32; ep.shape[0] * ep.shape[1]];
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

    let rdr = pool.reader(unembed.shard_idx)?;
    let mut raw = vec![0u8; row_bytes];
    let mut row = vec![0.0f32; emb_d];
    let mut out = BTreeMap::new();

    for &tid in token_ids {
        if tid as usize >= vocab_size {
            bail!("token id {tid} out of range for {} (vocab_size={vocab_size})", unembed.name);
        }
        let off = unembed
            .abs_offset
            .checked_add((tid as u64) * (row_bytes as u64))
            .ok_or_else(|| anyhow!("unembedding row offset overflow"))?;
        rdr.seek(SeekFrom::Start(off))?;
        rdr.read_exact(&mut raw)?;
        dequantize_raw_row(dtype, &raw, &mut row);
        if let Some((d_model, ref ep)) = emb_proj {
            let mut proj = vec![0.0f32; d_model];
            for r in 0..d_model {
                let ep_row = &ep[r * emb_d..(r + 1) * emb_d];
                proj[r] = ep_row.iter().zip(row.iter()).map(|(&a, &b)| a * b).sum();
            }
            out.insert(tid, proj);
        } else {
            out.insert(tid, row.clone());
        }
    }
    Ok(out)
}

/// Runs a 0-GPU local-seek static weight X-Ray on a single `.safetensors` file, a sharded
/// `.safetensors.index.json`, or a model directory containing either.
///
/// Only the JSON header(s), requested unembedding rows, and one target layer tensor row at a
/// time are read from disk via `File` + `Seek`.
pub fn scan_safetensors_xray(path: &Path, spec: &XraySpec) -> Result<XrayReport> {
    validate_spec(spec)?;
    let started = Instant::now();
    let shards = resolve_safetensors_shards(path)?;
    let mut tensors = BTreeMap::new();
    for (idx, shard_path) in shards.iter().enumerate() {
        read_st_header_from_file(shard_path, idx, &mut tensors)?;
    }

    let unembed = find_unembed_st(&tensors).cloned();
    let d_model = infer_st_d_model(&tensors, spec, unembed.as_ref())?;
    let mut pool = ShardFilePool::new(shards);

    let tok_ids = needed_token_ids(&spec.axes);
    let token_rows = if !tok_ids.is_empty() {
        let u = unembed
            .as_ref()
            .ok_or_else(|| anyhow!("token-based concept axis requested, but no unembedding tensor found in safetensors"))?;
        read_st_unembed_rows_from_pool(&mut pool, &tensors, u, &tok_ids)?
    } else {
        BTreeMap::new()
    };

    let concept_dirs = resolve_axes(&spec.axes, d_model, |tid| {
        token_rows.get(&tid).cloned().ok_or_else(|| anyhow!("missing decoded unembedding row for token {tid}"))
    })?;
    let null_dir = make_orthogonal_null(&concept_dirs, spec.seed)?;

    // Group target tensors by layer so we stream layer-by-layer in deterministic order.
    let mut by_layer: BTreeMap<usize, Vec<(TensorRole, StTensorLoc)>> = BTreeMap::new();
    let mut max_layer: Option<usize> = None;
    for loc in tensors.values() {
        if let Some(c) = classify_tensor_name(&loc.name) {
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
    let mut acc = XrayAccumulator::new(n_layers, d_model, spec, concept_dirs, null_dir);

    for (layer, items) in by_layer {
        for (role, loc) in items {
            let Some(dtype) = loc.dtype else {
                acc.warn_skip(format!("skipping {}: unsupported safetensors dtype {}", loc.name, loc.dtype_str));
                continue;
            };
            let rdr = pool.reader(loc.shard_idx)?;
            match (role, loc.shape.as_slice()) {
                (TensorRole::FusedRoutedExpertsDown, &[n_exp, r, c]) => {
                    if let Ok(rb) = dtype.row_bytes(c) {
                        let need = n_exp.saturating_mul(r).saturating_mul(rb);
                        if loc.byte_len < need {
                            acc.warn_skip(format!("skipping {}: truncated byte length {} < {need}", loc.name, loc.byte_len));
                            continue;
                        }
                    }
                    score_3d_experts_from_reader(rdr, loc.abs_offset, n_exp, r, c, dtype, layer, &loc.name, &mut acc)?;
                }
                (_, &[r, c]) => {
                    if let Ok(rb) = dtype.row_bytes(c) {
                        let need = r.saturating_mul(rb);
                        if loc.byte_len < need {
                            acc.warn_skip(format!("skipping {}: truncated byte length {} < {need}", loc.name, loc.byte_len));
                            continue;
                        }
                    }
                    score_2d_from_reader(rdr, loc.abs_offset, r, c, dtype, role, layer, &loc.name, &mut acc)?;
                }
                _ => {
                    acc.warn_skip(format!("skipping {}: unexpected shape {:?} for {:?}", loc.name, loc.shape, role));
                }
            }
        }
    }

    Ok(acc.finish(XrayFormat::Safetensors, started))
}

/// Runs a static weight X-Ray over an in-memory SafeTensors buffer using `safetensors::SafeTensors`
/// zero-copy tensor views (useful for tests or memory-mapped buffers).
pub fn scan_safetensors_bytes(bytes: &[u8], spec: &XraySpec) -> Result<XrayReport> {
    validate_spec(spec)?;
    let started = Instant::now();
    let st = SafeTensors::deserialize(bytes).map_err(|e| anyhow!("invalid safetensors buffer: {e}"))?;

    let mut meta: BTreeMap<String, (Option<WeightDtype>, String, Vec<usize>)> = BTreeMap::new();
    for (name, view) in st.tensors() {
        meta.insert(name, (parse_st_dtype(view.dtype()), format!("{:?}", view.dtype()), view.shape().to_vec()));
    }

    let unembed_name = UNEMBED_CANDIDATES
        .iter()
        .copied()
        .find(|&cand| meta.get(cand).map(|(_, _, s)| s.len() == 2).unwrap_or(false));

    let d_model = if let Some(explicit) = spec.axes.iter().find_map(|a| a.direction.as_deref().filter(|d| !d.is_empty())) {
        explicit.len()
    } else if let Some(uname) = unembed_name {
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
    } else {
        bail!("cannot infer d_model: no explicit axis direction and no unembedding tensor found")
    };

    let tok_ids = needed_token_ids(&spec.axes);
    let mut token_rows = BTreeMap::new();
    if !tok_ids.is_empty() {
        let uname = unembed_name
            .ok_or_else(|| anyhow!("token-based concept axis requested, but no unembedding tensor found"))?;
        let view = st.tensor(uname).map_err(|e| anyhow!("tensor {uname}: {e}"))?;
        let dtype = parse_st_dtype(view.dtype())
            .ok_or_else(|| anyhow!("unembedding tensor {uname} has unsupported dtype {:?}", view.dtype()))?;
        let vocab_size = view.shape()[0];
        let emb_d = view.shape()[1];
        let rb = dtype.row_bytes(emb_d)?;
        let data = view.data();

        let emb_proj = if uname == "tok_emb.weight" {
            if let Ok(ep_view) = st.tensor("emb_proj.weight") {
                if ep_view.shape().len() == 2 && ep_view.shape()[1] == emb_d {
                    let ep_dt = parse_st_dtype(ep_view.dtype())
                        .ok_or_else(|| anyhow!("emb_proj.weight has unsupported dtype {:?}", ep_view.dtype()))?;
                    let ep_rb = ep_dt.row_bytes(emb_d)?;
                    let ep_d = ep_view.shape()[0];
                    let mut mat = vec![0.0f32; ep_d * emb_d];
                    for r in 0..ep_d {
                        dequantize_raw_row(ep_dt, &ep_view.data()[r * ep_rb..(r + 1) * ep_rb], &mut mat[r * emb_d..(r + 1) * emb_d]);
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

        let mut row = vec![0.0f32; emb_d];
        for tid in tok_ids {
            if tid as usize >= vocab_size {
                bail!("token id {tid} out of range for {uname} (vocab_size={vocab_size})");
            }
            let raw = &data[tid as usize * rb..(tid as usize + 1) * rb];
            dequantize_raw_row(dtype, raw, &mut row);
            if let Some((dm, ref ep)) = emb_proj {
                let mut proj = vec![0.0f32; dm];
                for r in 0..dm {
                    proj[r] = ep[r * emb_d..(r + 1) * emb_d].iter().zip(row.iter()).map(|(&a, &b)| a * b).sum();
                }
                token_rows.insert(tid, proj);
            } else {
                token_rows.insert(tid, row.clone());
            }
        }
    }

    let concept_dirs = resolve_axes(&spec.axes, d_model, |tid| {
        token_rows.get(&tid).cloned().ok_or_else(|| anyhow!("missing unembedding row for token {tid}"))
    })?;
    let null_dir = make_orthogonal_null(&concept_dirs, spec.seed)?;

    let mut by_layer: BTreeMap<usize, Vec<(TensorRole, String)>> = BTreeMap::new();
    let mut max_layer: Option<usize> = None;
    for name in meta.keys() {
        if let Some(c) = classify_tensor_name(name) {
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
    let mut acc = XrayAccumulator::new(n_layers, d_model, spec, concept_dirs, null_dir);

    for (layer, items) in by_layer {
        for (role, name) in items {
            let (dtype_opt, dtype_str, shape) = &meta[&name];
            let Some(dtype) = *dtype_opt else {
                acc.warn_skip(format!("skipping {name}: unsupported safetensors dtype {dtype_str}"));
                continue;
            };
            let view = st.tensor(&name).map_err(|e| anyhow!("tensor {name}: {e}"))?;
            let mut cur = Cursor::new(view.data());
            match (role, shape.as_slice()) {
                (TensorRole::FusedRoutedExpertsDown, &[n_exp, r, c]) => {
                    score_3d_experts_from_reader(&mut cur, 0, n_exp, r, c, dtype, layer, &name, &mut acc)?;
                }
                (_, &[r, c]) => {
                    score_2d_from_reader(&mut cur, 0, r, c, dtype, role, layer, &name, &mut acc)?;
                }
                _ => {
                    acc.warn_skip(format!("skipping {name}: unexpected shape {shape:?} for {role:?}"));
                }
            }
        }
    }

    Ok(acc.finish(XrayFormat::Safetensors, started))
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

fn read_gguf_string<R: Read>(r: &mut R) -> Result<String> {
    let len = usize::try_from(read_u64(r)?).map_err(|_| anyhow!("GGUF string length overflow"))?;
    if len > 16 << 20 {
        bail!("GGUF header string too large ({len} bytes)");
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn skip_gguf_value<R: Read + Seek>(r: &mut R, ty: u32, depth: usize) -> Result<()> {
    const MAX_DEPTH: usize = 16;
    if depth > MAX_DEPTH {
        bail!("GGUF metadata nesting exceeds limit ({MAX_DEPTH})");
    }
    match ty {
        0 | 1 | 7 => {
            r.seek_relative(1)?;
        }
        2 | 3 => {
            r.seek_relative(2)?;
        }
        4 | 5 | 6 => {
            r.seek_relative(4)?;
        }
        10 | 11 | 12 => {
            r.seek_relative(8)?;
        }
        8 => {
            let len = i64::try_from(read_u64(r)?).map_err(|_| anyhow!("GGUF string skip overflow"))?;
            r.seek_relative(len)?;
        }
        9 => {
            let elem_ty = read_u32(r)?;
            let count = read_u64(r)?;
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
                    .and_then(|v| i64::try_from(v).ok())
                    .ok_or_else(|| anyhow!("GGUF array skip overflow"))?;
                r.seek_relative(total)?;
            } else {
                for _ in 0..count {
                    skip_gguf_value(r, elem_ty, depth + 1)?;
                }
            }
        }
        other => bail!("unknown GGUF metadata type {other}"),
    }
    Ok(())
}

fn read_gguf_u64_scalar<R: Read + Seek>(r: &mut R, ty: u32) -> Result<Option<u64>> {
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
            skip_gguf_value(r, ty, 0)?;
            None
        }
    })
}

/// Parses ONLY the GGUF v2/v3 header and tensor table via `Read + Seek`, skipping large
/// metadata arrays (`tokenizer.ggml.tokens`, etc.) without allocating them.
fn parse_gguf_header_index<R: Read + Seek>(r: &mut R) -> Result<GgufHeaderIndex> {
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
    let n_kv = usize::try_from(read_u64(r)?).map_err(|_| anyhow!("GGUF kv count overflow"))?;

    let mut alignment = GGUF_DEFAULT_ALIGNMENT as u64;
    let mut architecture: Option<String> = None;
    let mut scalar_u64: BTreeMap<String, u64> = BTreeMap::new();

    for _ in 0..n_kv {
        let key = read_gguf_string(r)?;
        let ty = read_u32(r)?;
        if key == "general.architecture" && ty == 8 {
            architecture = Some(read_gguf_string(r)?);
        } else if key == "general.alignment" {
            if let Some(a) = read_gguf_u64_scalar(r, ty)? {
                alignment = a.max(1);
            }
        } else if key.ends_with(".block_count") || key.ends_with(".embedding_length") {
            if let Some(v) = read_gguf_u64_scalar(r, ty)? {
                scalar_u64.insert(key, v);
            }
        } else {
            skip_gguf_value(r, ty, 0)?;
        }
    }

    let mut raw_tensors = Vec::with_capacity(n_tensors);
    for _ in 0..n_tensors {
        let name = read_gguf_string(r)?;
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

    let block_count = architecture
        .as_deref()
        .and_then(|a| scalar_u64.get(&format!("{a}.block_count")).copied())
        .or_else(|| scalar_u64.iter().find(|(k, _)| k.ends_with(".block_count")).map(|(_, &v)| v))
        .map(|v| v as usize);
    let embedding_length = architecture
        .as_deref()
        .and_then(|a| scalar_u64.get(&format!("{a}.embedding_length")).copied())
        .or_else(|| scalar_u64.iter().find(|(k, _)| k.ends_with(".embedding_length")).map(|(_, &v)| v))
        .map(|v| v as usize);

    Ok(GgufHeaderIndex { architecture, block_count, embedding_length, tensors })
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

fn scan_gguf_reader<R: Read + Seek>(r: &mut R, spec: &XraySpec) -> Result<XrayReport> {
    validate_spec(spec)?;
    let started = Instant::now();
    let idx = parse_gguf_header_index(r)?;
    let _arch = idx.architecture.as_deref();
    let unembed = find_unembed_gguf(&idx.tensors).cloned();

    let d_model = if let Some(explicit) = spec.axes.iter().find_map(|a| a.direction.as_deref().filter(|d| !d.is_empty())) {
        explicit.len()
    } else if let Some(u) = &unembed {
        // GGML 2D dims: `[ne0 = d_model, ne1 = vocab_size]`.
        u.dims[0]
    } else if let Some(emb) = idx.embedding_length {
        emb
    } else {
        bail!("cannot infer d_model from GGUF header or explicit axis direction")
    };

    let tok_ids = needed_token_ids(&spec.axes);
    let mut token_rows = BTreeMap::new();
    if !tok_ids.is_empty() {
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
        let mut raw = vec![0u8; rb];
        for tid in tok_ids {
            if tid as usize >= vocab_size {
                bail!("token id {tid} out of range for {} (vocab_size={vocab_size})", u.name);
            }
            let off = u
                .abs_offset
                .checked_add((tid as u64) * (rb as u64))
                .ok_or_else(|| anyhow!("GGUF unembedding row offset overflow"))?;
            r.seek(SeekFrom::Start(off))?;
            r.read_exact(&mut raw)?;
            let mut row = vec![0.0f32; cols];
            dequantize_raw_row(dtype, &raw, &mut row);
            token_rows.insert(tid, row);
        }
    }

    let concept_dirs = resolve_axes(&spec.axes, d_model, |tid| {
        token_rows.get(&tid).cloned().ok_or_else(|| anyhow!("missing decoded GGUF unembedding row for token {tid}"))
    })?;
    let null_dir = make_orthogonal_null(&concept_dirs, spec.seed)?;

    let mut by_layer: BTreeMap<usize, Vec<(TensorRole, GgufHeaderTensor)>> = BTreeMap::new();
    let mut max_layer: Option<usize> = None;
    for t in idx.tensors.values() {
        if let Some(c) = classify_tensor_name(&t.name) {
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
    let mut acc = XrayAccumulator::new(n_layers, d_model, spec, concept_dirs, null_dir);

    for (layer, items) in by_layer {
        for (role, t) in items {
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
                    score_3d_experts_from_reader(r, t.abs_offset, ne2, ne1, ne0, dtype, layer, &t.name, &mut acc)?;
                }
                (_, &[ne0, ne1]) => {
                    // GGML `[cols=ne0, rows=ne1]`
                    score_2d_from_reader(r, t.abs_offset, ne1, ne0, dtype, role, layer, &t.name, &mut acc)?;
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

    Ok(acc.finish(XrayFormat::Gguf, started))
}

/// Runs a 0-GPU local-seek static weight X-Ray on a GGUF v2/v3 file on disk.
///
/// Reads ONLY the header, the requested unembedding token rows, and one target tensor row at
/// a time via `BufReader<File>` + `Seek`. Unsupported GGML quant types are skipped cleanly
/// with a warning count instead of panicking.
pub fn scan_gguf_xray(path: &Path, spec: &XraySpec) -> Result<XrayReport> {
    let f = File::open(path).with_context(|| format!("opening GGUF {}", path.display()))?;
    let mut reader = BufReader::with_capacity(IO_BUF_CAPACITY, f);
    scan_gguf_reader(&mut reader, spec)
}

/// Runs a static weight X-Ray over an in-memory GGUF v2/v3 byte slice.
pub fn scan_gguf_bytes(bytes: &[u8], spec: &XraySpec) -> Result<XrayReport> {
    let mut cur = Cursor::new(bytes);
    scan_gguf_reader(&mut cur, spec)
}

/// Runs a static weight X-Ray directly over an already-opened [`GgufFile`] without reparsing.
pub fn scan_gguf_file(gguf: &GgufFile, spec: &XraySpec) -> Result<XrayReport> {
    validate_spec(spec)?;
    let started = Instant::now();

    let unembed_name = UNEMBED_CANDIDATES
        .iter()
        .copied()
        .find(|&cand| gguf.tensors.get(cand).map(|t| t.dims.len() == 2).unwrap_or(false));

    let arch = gguf.arch();
    let d_model = if let Some(explicit) = spec.axes.iter().find_map(|a| a.direction.as_deref().filter(|d| !d.is_empty())) {
        explicit.len()
    } else if let Some(uname) = unembed_name {
        gguf.tensors[uname].dims[0]
    } else if let Some(emb) = arch.and_then(|a| gguf.get_u64(&format!("{a}.embedding_length"))) {
        emb as usize
    } else {
        bail!("cannot infer d_model from GgufFile or explicit axis direction")
    };

    let tok_ids = needed_token_ids(&spec.axes);
    let mut token_rows = BTreeMap::new();
    if !tok_ids.is_empty() {
        let uname = unembed_name
            .ok_or_else(|| anyhow!("token-based concept axis requested, but no output/token_embd tensor found in GGUF"))?;
        let wt = gguf.load_weight_2d(uname)?;
        if wt.cols != d_model {
            bail!("GGUF unembedding tensor {uname} width {} != d_model {d_model}", wt.cols);
        }
        for tid in tok_ids {
            if tid as usize >= wt.rows {
                bail!("token id {tid} out of range for {uname} (vocab_size={})", wt.rows);
            }
            let mut row = vec![0.0f32; wt.cols];
            wt.dequantize_row(tid as usize, &mut row);
            token_rows.insert(tid, row);
        }
    }

    let concept_dirs = resolve_axes(&spec.axes, d_model, |tid| {
        token_rows.get(&tid).cloned().ok_or_else(|| anyhow!("missing unembedding row for token {tid}"))
    })?;
    let null_dir = make_orthogonal_null(&concept_dirs, spec.seed)?;

    let mut by_layer: BTreeMap<usize, Vec<(TensorRole, String)>> = BTreeMap::new();
    let mut max_layer: Option<usize> = None;
    for name in gguf.tensors.keys() {
        if let Some(c) = classify_tensor_name(name) {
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

    let block_count = arch.and_then(|a| gguf.get_u64(&format!("{a}.block_count"))).map(|v| v as usize);
    let n_layers = block_count.unwrap_or(0).max(max_layer.map(|m| m + 1).unwrap_or(0));
    let mut acc = XrayAccumulator::new(n_layers, d_model, spec, concept_dirs, null_dir);

    for (layer, items) in by_layer {
        for (role, name) in items {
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
                        let mut cur = Cursor::new(wt.storage.as_bytes());
                        score_2d_from_reader(&mut cur, 0, ne1, ne0, dtype, TensorRole::RoutedExpertDown(e), layer, &name, &mut acc)?;
                    }
                }
                (_, &[ne0, ne1]) => {
                    let wt = gguf.load_weight_2d(&name)?;
                    let mut cur = Cursor::new(wt.storage.as_bytes());
                    score_2d_from_reader(&mut cur, 0, ne1, ne0, dtype, role, layer, &name, &mut acc)?;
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

    Ok(acc.finish(XrayFormat::Gguf, started))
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

        // Matched orthogonal null has 0 false positives across all unit classes.
        let ax = &report.axes[0];
        assert_eq!(ax.name, "concept_a");
        assert_eq!((ax.shared_hits, ax.router_hits, ax.routed_hits), (1, 1, 1));
        assert_eq!((ax.null_shared_hits, ax.null_router_hits, ax.null_routed_hits), (0, 0, 0));
        assert_eq!(ax.layer_histogram, vec![1, 2]);
        assert!((ax.enrichment_ratio - 3.0).abs() < 1e-9);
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
}
