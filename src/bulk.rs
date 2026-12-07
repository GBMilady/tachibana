//! Multi-model generation at two scales, and distillation dumps.
//!
//! * [`matrix`]: a **prompt matrix** for interactive use. Prompts x models x variants
//!   (quant, MoE top-k) x seeds x sampling settings, every side stepped in lockstep on the
//!   same prompt and seed, with pairwise token agreement.
//! * [`runner`]: the **bulk runner** for corpus-scale work. The same grid over a prompt
//!   file of any size, any number of worker threads, resumable JSONL shards with a
//!   manifest. Also the vehicle for *teacher rollouts*: with `format: "corpus"` every line
//!   is a record the training tools read as is.
//! * [`soft`]: **teacher-forced soft targets** over a corpus. Per position the top-k token
//!   IDs and log-probabilities and the entropy, one aligned file per teacher.
//! * [`prompts`]: the three prompt templates (raw text, `messages`, chat records rendered
//!   with the agent-memory system card).
//!
//! Nothing here limits how many models run at once: a model is an `Arc<Model>`, every
//! worker owns its own `Session`s, and the worker count is the caller's number. Whether
//! that many fit in memory is the caller's question to ask before loading them.
//!
//! Determinism. A cell's seed is derived from the spec's seed and the cell's key (prompt
//! ID, side, sampling setting, seed index), never from scheduling, and shards hold no
//! timings. One worker and sixteen write byte-identical files.
//!
//! No function here prints; progress goes through a callback.

pub mod matrix;
pub mod prompts;
pub mod runner;
pub mod soft;

pub use crate::chat::session::VariantSpec;

use crate::model::{Model, QuantMode};
use crate::sample::SampleParams;
use crate::tok;
use anyhow::{anyhow, bail, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// A loaded model as the caller hands it over.
#[derive(Clone)]
pub struct BulkModel {
    /// The ID used in specs, keys and manifests.
    pub id: String,
    pub model: Arc<Model>,
    /// `model.safetensors`, when known: hashed for the manifest's provenance.
    pub weights_path: Option<PathBuf>,
}

impl BulkModel {
    pub fn new(id: impl Into<String>, model: Arc<Model>) -> Self {
        Self { id: id.into(), model, weights_path: None }
    }
}

/// One model under one variant.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SideSpec {
    pub model: String,
    #[serde(default)]
    pub variant: VariantSpec,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Sampling {
    /// `<= 0` is greedy.
    #[serde(default = "d_temperature")]
    pub temperature: f32,
    #[serde(default = "d_top_p")]
    pub top_p: f32,
}

fn d_temperature() -> f32 {
    0.7
}
fn d_top_p() -> f32 {
    0.9
}
fn d_seeds() -> Vec<u64> {
    vec![0]
}
fn d_sampling() -> Vec<Sampling> {
    vec![Sampling::default()]
}
fn d_variants() -> Vec<VariantSpec> {
    vec![VariantSpec::default()]
}
fn d_max_tokens() -> usize {
    64
}
fn d_stop() -> String {
    "eos+end".into()
}

impl Default for Sampling {
    fn default() -> Self {
        Self { temperature: d_temperature(), top_p: d_top_p() }
    }
}

impl Sampling {
    pub fn params(&self) -> SampleParams {
        SampleParams { temperature: self.temperature, top_p: self.top_p }
    }
    pub fn label(&self) -> String {
        format!("t{}p{}", self.temperature, self.top_p)
    }
}

/// The grid every tool here runs over: sides x sampling settings x seeds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Grid {
    /// Model IDs to cross with `variants`. Empty (and no `sides`): every model handed in.
    #[serde(default)]
    pub models: Vec<String>,
    /// A variant with `top_k` is skipped for a model that is not a MoE.
    #[serde(default = "d_variants")]
    pub variants: Vec<VariantSpec>,
    /// Extra explicit sides, kept as written (the same side twice is allowed).
    #[serde(default)]
    pub sides: Vec<SideSpec>,
    /// Seed indices. In the matrix they are the seeds themselves (one seed for every side,
    /// as the arena); in the bulk runner each cell's seed is derived from them and its key.
    #[serde(default = "d_seeds")]
    pub seeds: Vec<u64>,
    #[serde(default = "d_sampling")]
    pub sampling: Vec<Sampling>,
    #[serde(default = "d_max_tokens")]
    pub max_tokens: usize,
    /// `eos+end` (the reference `generate()`), `eos`, `eos+end+roles` or `none`.
    #[serde(default = "d_stop")]
    pub stop: String,
}

impl Default for Grid {
    fn default() -> Self {
        Self { models: Vec::new(), variants: d_variants(), sides: Vec::new(), seeds: d_seeds(), sampling: d_sampling(), max_tokens: d_max_tokens(), stop: d_stop() }
    }
}

/// A side resolved against the loaded models.
#[derive(Clone)]
pub struct Side {
    pub spec: SideSpec,
    /// Unique within the run: `model@variant`, with `#n` when the same side is listed again.
    pub label: String,
    pub model_index: usize,
    pub model: Arc<Model>,
    pub quant: QuantMode,
    pub top_k: Option<usize>,
}

pub fn parse_stop(s: &str) -> Result<Vec<u32>> {
    Ok(match s {
        "eos+end" => vec![tok::EOS, tok::END],
        "eos" => vec![tok::EOS],
        "eos+end+roles" => vec![tok::EOS, tok::END, tok::SYS, tok::USER, tok::LAIN],
        "none" => Vec::new(),
        other => bail!("stop {other:?}: expected eos+end, eos, eos+end+roles or none"),
    })
}

fn resolve_one(models: &[BulkModel], spec: &SideSpec) -> Result<(usize, QuantMode, Option<usize>)> {
    let idx = models.iter().position(|m| m.id == spec.model).ok_or_else(|| anyhow!("side refers to model {:?}, which was not loaded", spec.model))?;
    let quant = spec.variant.quant_mode().map_err(|e| anyhow!(e))?;
    let cfg = &models[idx].model.cfg;
    if let Some(k) = spec.variant.top_k {
        if !cfg.is_moe() {
            bail!("{}: top_k given for a model that is not a MoE", spec.model);
        }
        if k == 0 || k > cfg.n_experts {
            bail!("{}: top_k {k} outside 1..={}", spec.model, cfg.n_experts);
        }
    }
    Ok((idx, quant, spec.variant.top_k))
}

/// Expands `models` x `variants` and appends the explicit `sides`.
pub fn resolve_sides(models: &[BulkModel], grid: &Grid) -> Result<Vec<Side>> {
    if models.is_empty() {
        bail!("no models loaded");
    }
    let mut specs: Vec<SideSpec> = Vec::new();
    let ids: Vec<String> = if grid.models.is_empty() && grid.sides.is_empty() { models.iter().map(|m| m.id.clone()).collect() } else { grid.models.clone() };
    for id in &ids {
        let m = models.iter().find(|m| &m.id == id).ok_or_else(|| anyhow!("model {id:?} was not loaded"))?;
        for v in &grid.variants {
            if v.top_k.is_some() && !m.model.cfg.is_moe() {
                continue;
            }
            let s = SideSpec { model: id.clone(), variant: v.clone() };
            if !specs.contains(&s) {
                specs.push(s);
            }
        }
    }
    specs.extend(grid.sides.iter().cloned());
    if specs.is_empty() {
        bail!("the grid has no sides (models x variants is empty and no explicit sides)");
    }
    let mut out: Vec<Side> = Vec::with_capacity(specs.len());
    for spec in specs {
        let (model_index, quant, top_k) = resolve_one(models, &spec)?;
        let base = format!("{}@{}", spec.model, spec.variant.label());
        let n = out.iter().filter(|s| s.spec == spec).count();
        let label = if n == 0 { base } else { format!("{base}#{}", n + 1) };
        out.push(Side { label, model_index, model: models[model_index].model.clone(), quant, top_k, spec });
    }
    Ok(out)
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// The seed of one cell: a function of the run's seed and the cell's key only. 53 bits, so
/// it survives a round trip through any JSON reader.
pub fn cell_seed(base: u64, key: &str) -> u64 {
    let mut z = fnv1a64(key.as_bytes()) ^ base.wrapping_mul(0x9E3779B97F4A7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    (z ^ (z >> 31)) & ((1u64 << 53) - 1)
}

pub use crate::hash::sha256_hex;

/// SHA-256 and size of a file, streamed.
pub fn sha256_file(path: &Path) -> Result<(String, u64)> {
    let h = crate::hash::hash_file(path).map_err(|e| anyhow!("{}: {e}", path.display()))?;
    Ok((h.sha256, h.bytes))
}

/// Provenance of one loaded model for a manifest.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelProvenance {
    pub id: String,
    pub params: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights_bytes: Option<u64>,
}

pub fn provenance(models: &[BulkModel], used: &[Side]) -> Vec<ModelProvenance> {
    let mut out = Vec::new();
    for (i, m) in models.iter().enumerate() {
        if !used.iter().any(|s| s.model_index == i) {
            continue;
        }
        let hash = m.weights_path.as_deref().and_then(|p| sha256_file(p).ok());
        out.push(ModelProvenance { id: m.id.clone(), params: m.model.n_params, weights_sha256: hash.as_ref().map(|h| h.0.clone()), weights_bytes: hash.map(|h| h.1) });
    }
    out
}

/// Writes a file through a sibling temporary name and a rename.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let tmp = path.with_extension(format!("{}.tmp", path.extension().map(|e| e.to_string_lossy().into_owned()).unwrap_or_default()));
    std::fs::write(&tmp, bytes).map_err(|e| anyhow!("writing {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| anyhow!("renaming to {}: {e}", path.display()))?;
    Ok(())
}

/// Worker threads to use for a request of `n` (0 = one per available core).
pub fn worker_count(n: usize) -> usize {
    if n == 0 {
        std::thread::available_parallelism().map(|c| c.get()).unwrap_or(4)
    } else {
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cell_seed_depends_on_key_and_base_only() {
        let a = cell_seed(7, "p1|m@n64|t0.7p0.9|0");
        assert_eq!(a, cell_seed(7, "p1|m@n64|t0.7p0.9|0"));
        assert_ne!(a, cell_seed(8, "p1|m@n64|t0.7p0.9|0"));
        assert_ne!(a, cell_seed(7, "p1|m@n64|t0.7p0.9|1"));
        assert!(a < (1u64 << 53));
    }

    #[test]
    fn stop_sets() {
        assert_eq!(parse_stop("eos+end").unwrap(), vec![1, 5]);
        assert_eq!(parse_stop("none").unwrap(), Vec::<u32>::new());
        assert!(parse_stop("whenever").is_err());
    }
}
