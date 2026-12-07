//! Model diff between two exports (wave 3, X1): "what changed between these two
//! checkpoints".
//!
//! For a base export and any number of others, pairwise against the base:
//!
//! * **config**: every `model_config` field that differs, and the metadata beside it;
//! * **structure**: tensors only one side has, tensors whose shape changed;
//! * **weights**: per tensor present in both with one shape, statistics of each side and
//!   of the delta (L2, relative L2, cosine, largest change), on the FP32 file contents;
//! * **N64 weight set**: the same statistics on the dequantized weights the engine runs in
//!   N64-QAT mode, plus what moved on the quantization grid: the share of each level, how
//!   many weights changed level, and how many group scales moved;
//! * **roll-ups** per layer and a ranked "what changed most" list;
//! * **behaviour** on a token-id probe set: per-position KL and top-1 agreement of the two
//!   models' next-token distributions, and how far their residual streams are apart layer
//!   by layer (engine probes), so the report names the layer where they start to disagree.
//!
//! Models with different configs are compared where they are comparable; what is not is
//! reported as structure, never guessed. A model the engine cannot load still gets the
//! config, structure and FP32 parts.

use crate::model::{Ffn, Lin, Mixer, Model, Probe, Session, Site, QAT};
use crate::quant::WeightQuant;
use anyhow::{anyhow, bail, Context, Result};
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

pub const SCHEMA: &str = "lain-eval/modeldiff/v1";

fn d_true() -> bool {
    true
}
fn d_top() -> usize {
    20
}
fn d_quant() -> String {
    "n64".into()
}
fn d_threshold() -> f64 {
    0.01
}
fn d_worst() -> usize {
    8
}
fn d_max_tokens() -> usize {
    256
}

/// One document of the behavioural probe set, as token IDs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProbeDoc {
    pub id: String,
    pub tokens: Vec<u32>,
}

/// How the two models are run for the behavioural diff.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BehaviourSpec {
    /// Token-id documents. The caller tokenizes; `ProbeDoc`s can be built from an
    /// `eval::data::Dataset` with `probe_docs_from`.
    pub docs: Vec<ProbeDoc>,
    /// `n64` (default) or `fp32`.
    #[serde(default = "d_quant")]
    pub quant: String,
    /// MoE experts per token for both sides; left out, each model uses its own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<usize>,
    /// Longest prefix of a document that is run (also capped by both models' `seq_len`).
    #[serde(default = "d_max_tokens")]
    pub max_tokens: usize,
    /// The first layer whose mean relative residual distance exceeds this is reported as
    /// where the two models start to disagree.
    #[serde(default = "d_threshold")]
    pub diverge_threshold: f64,
    /// How many of the most divergent documents to list.
    #[serde(default = "d_worst")]
    pub worst_docs: usize,
}

impl BehaviourSpec {
    pub fn new(docs: Vec<ProbeDoc>) -> Self {
        Self { docs, quant: d_quant(), top_k: None, max_tokens: d_max_tokens(), diverge_threshold: d_threshold(), worst_docs: d_worst() }
    }
}

/// Probe documents from a loaded dataset.
pub fn probe_docs_from(ds: &crate::eval::data::Dataset) -> Vec<ProbeDoc> {
    ds.docs.iter().map(|d| ProbeDoc { id: d.id.clone(), tokens: d.tokens.clone() }).collect()
}

/// Deterministic pseudo-random documents for when no real text is at hand. They are far
/// off the training distribution: use them to see *whether* two models differ, not to
/// rank them.
pub fn synthetic_probe(vocab: usize, docs: usize, len: usize, seed: u64) -> Vec<ProbeDoc> {
    let mut rng = crate::sample::Rng::new(seed);
    (0..docs)
        .map(|d| ProbeDoc { id: format!("synthetic:{d}"), tokens: (0..len).map(|_| (rng.next_u64() % vocab.max(1) as u64) as u32).collect() })
        .collect()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiffSpec {
    /// The base export: a directory with `config.json` and `model.safetensors`.
    pub base: String,
    /// Exports compared against the base, one pair each.
    pub others: Vec<String>,
    /// Per-tensor FP32 statistics (reads both weight files).
    #[serde(default = "d_true")]
    pub weights: bool,
    /// Statistics on the N64 weight set and the quantization grid (loads both models).
    #[serde(default = "d_true")]
    pub quant: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub behaviour: Option<BehaviourSpec>,
    /// Length of the ranked "what changed most" list.
    #[serde(default = "d_top")]
    pub top: usize,
}

impl DiffSpec {
    pub fn new(base: impl Into<String>, others: Vec<String>) -> Self {
        Self { base: base.into(), others, weights: true, quant: true, behaviour: None, top: d_top() }
    }

    /// Whether `run` loads the exports as models (its own copies, beside any the caller
    /// has): for the N64 weight set (`quant`, on by default) and for `behaviour`.
    pub fn loads_models(&self) -> bool {
        self.quant || self.behaviour.is_some()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiffProgress {
    /// `load`, `weights`, `quant` or `behaviour`.
    pub stage: String,
    pub pair: usize,
    pub pairs: usize,
    pub done: usize,
    pub total: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelRef {
    pub id: String,
    pub dir: String,
    pub weights_bytes: u64,
    pub tensors: usize,
    pub params: u64,
    /// Why the engine could not load it (config, structure and FP32 parts still run).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub load_error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldChange {
    pub field: String,
    pub a: Value,
    pub b: Value,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TensorShape {
    pub name: String,
    pub shape: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShapeChange {
    pub name: String,
    pub a: Vec<usize>,
    pub b: Vec<usize>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Structure {
    pub only_in_a: Vec<TensorShape>,
    pub only_in_b: Vec<TensorShape>,
    pub shape_changed: Vec<ShapeChange>,
    /// Tensors present in both with the same shape.
    pub comparable: usize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct WeightStats {
    pub n: u64,
    pub mean: f64,
    pub std: f64,
    pub min: f64,
    pub max: f64,
    pub l2: f64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct DeltaStats {
    /// `‖b − a‖`.
    pub l2: f64,
    /// `‖b − a‖ / ‖a‖`; 0 when both are zero, 1 when only the base is.
    pub rel_l2: f64,
    /// 1 when the two are identical, including two all-zero tensors.
    pub cosine: f64,
    pub max_abs: f64,
    pub mean_abs: f64,
    /// Elements whose bits differ.
    pub changed: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LevelShare {
    pub level: i32,
    pub share: f64,
}

/// One tensor on the N64 grid.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantDiff {
    /// Quantizer of each side (`Q4-g64`, `T3-row`, …). Levels and scales are compared only
    /// when both sides use the same one.
    pub quant_a: String,
    pub quant_b: String,
    /// Statistics of the dequantized weights.
    pub a: WeightStats,
    pub b: WeightStats,
    pub delta: DeltaStats,
    pub levels_a: Vec<LevelShare>,
    pub levels_b: Vec<LevelShare>,
    /// Weights whose quantized level differs between the two exports.
    pub levels_changed: Option<u64>,
    pub levels_changed_pct: Option<f64>,
    /// Scale groups, and how many of their scales moved by more than 1e-6 relative.
    pub groups: Option<u64>,
    pub scales_moved: Option<u64>,
    pub scale_rel_change_mean: Option<f64>,
    pub scale_rel_change_max: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TensorDiff {
    pub name: String,
    pub shape: Vec<usize>,
    /// `embedding`, `layers.N`, `head`, `final_norm` or `global`.
    pub group: String,
    pub a: WeightStats,
    pub b: WeightStats,
    pub delta: DeltaStats,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n64: Option<QuantDiff>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroupRollup {
    pub group: String,
    pub tensors: usize,
    pub params: u64,
    /// `sqrt(Σ‖Δ‖²) / sqrt(Σ‖a‖²)` over the group's tensors.
    pub rel_l2: f64,
    pub cosine: f64,
    pub quant_weights: u64,
    pub levels_changed: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Ranked {
    pub name: String,
    pub rel_l2: f64,
    pub cosine: f64,
    pub max_abs: f64,
    pub levels_changed_pct: Option<f64>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct QuantRollup {
    pub tensors: usize,
    pub weights: u64,
    pub levels_changed: u64,
    pub levels_changed_pct: f64,
    pub groups: u64,
    pub scales_moved: u64,
    /// Tensors whose two sides use different quantizers (levels not compared).
    pub quantizer_mismatch: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DocDivergence {
    pub id: String,
    pub positions: usize,
    pub kl_mean: f64,
    pub kl_max: f64,
    pub top1_agree_pct: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerDivergence {
    /// `embed`, `resid_post.L` or `final_norm`.
    pub site: String,
    /// Mean over positions of `‖b − a‖ / ‖a‖`.
    pub rel_l2: f64,
    pub cosine: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResidualDivergence {
    pub layers: Vec<LayerDivergence>,
    pub threshold: f64,
    /// The first site (in stream order) past the threshold; `None` when none is.
    pub first_divergent: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Behaviour {
    pub quant: String,
    pub top_k_a: Option<usize>,
    pub top_k_b: Option<usize>,
    pub docs: usize,
    pub positions: usize,
    /// Mean over positions of KL(A ‖ B) and KL(B ‖ A) of the next-token distributions, nats.
    pub kl_ab: f64,
    pub kl_ba: f64,
    pub kl_max: f64,
    /// Positions where both models have the same argmax.
    pub top1_agree_pct: f64,
    /// Mean KL(A ‖ B) at each position of a document (index = position).
    pub kl_by_position: Vec<f64>,
    pub worst_docs: Vec<DocDivergence>,
    /// `None` when the two models' residual streams have different widths.
    pub residual: Option<ResidualDivergence>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairDiff {
    pub a: ModelRef,
    pub b: ModelRef,
    /// Same config, same tensors, every weight bit-identical.
    pub identical: bool,
    pub config: Vec<FieldChange>,
    /// Differences in `config.json` outside `model_config` (`val_ce`, `n64_tps`, …).
    pub meta: Vec<FieldChange>,
    pub structure: Structure,
    pub tensors: Vec<TensorDiff>,
    pub groups: Vec<GroupRollup>,
    /// Comparable tensors by relative L2 change, largest first.
    pub ranked: Vec<Ranked>,
    /// `sqrt(Σ‖Δ‖²) / sqrt(Σ‖a‖²)` over every comparable tensor.
    pub total_rel_l2: f64,
    pub quant: QuantRollup,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub behaviour: Option<Behaviour>,
    /// What was skipped and why.
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiffReport {
    pub schema: String,
    pub tool: String,
    pub generated_utc: String,
    pub spec: DiffSpec,
    pub pairs: Vec<PairDiff>,
    pub seconds: f64,
}

// ---- reading an export -------------------------------------------------------------------

struct RawTensor {
    shape: Vec<usize>,
    dtype: String,
    /// Where an F32 tensor's data lies in `Export::bytes` (start, length in bytes), when
    /// the export was opened with its data.
    span: Option<(usize, usize)>,
}

/// One export on disk: config, raw tensors, and the loaded model when the engine takes it.
///
/// What it keeps in memory is what `cost` reserves: the weight file as read when the
/// tensor data is wanted (a tensor is decoded to `f32` only while it is being compared),
/// and the loaded model when one is asked for.
pub struct Export {
    pub dir: PathBuf,
    pub id: String,
    config: Value,
    weights_bytes: u64,
    /// The weight file, kept only when the export was opened with its data.
    bytes: Vec<u8>,
    raw: BTreeMap<String, RawTensor>,
    pub model: Option<Arc<Model>>,
    load_error: Option<String>,
}

impl Export {
    /// Reads `dir/config.json` and `dir/model.safetensors` (tensor data only when
    /// `with_data`), and loads the model when `load` is set.
    pub fn open(dir: &Path, with_data: bool, load: bool) -> Result<Self> {
        Self::open_with(dir, with_data, load, None)
    }

    /// As `open`. A caller that already holds the export's loaded model hands it in as
    /// `loaded`, so that it is not loaded a second time (it must be the model of the files
    /// in `dir`).
    pub fn open_with(dir: &Path, with_data: bool, load: bool, loaded: Option<Arc<Model>>) -> Result<Self> {
        let cfg_path = dir.join("config.json");
        let config: Value = serde_json::from_str(&std::fs::read_to_string(&cfg_path).with_context(|| format!("reading {}", cfg_path.display()))?)
            .with_context(|| format!("parsing {}", cfg_path.display()))?;
        let st_path = dir.join("model.safetensors");
        let mut bytes = std::fs::read(&st_path).with_context(|| format!("reading {}", st_path.display()))?;
        let weights_bytes = bytes.len() as u64;
        let mut raw = BTreeMap::new();
        {
            let st = SafeTensors::deserialize(&bytes).map_err(|e| anyhow!("{}: {e}", st_path.display()))?;
            let origin = bytes.as_ptr() as usize;
            for (name, t) in st.tensors() {
                let span = (with_data && t.dtype() == Dtype::F32).then(|| (t.data().as_ptr() as usize - origin, t.data().len() / 4 * 4));
                raw.insert(name, RawTensor { shape: t.shape().to_vec(), dtype: format!("{:?}", t.dtype()), span });
            }
        }
        if !with_data {
            // only the header was wanted: the file goes before a model is loaded
            bytes = Vec::new();
        }
        let dir_name = dir.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let id = config.get("id").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).map(str::to_string).unwrap_or(dir_name);
        let (model, load_error) = match (load, loaded) {
            (false, _) => (None, None),
            (true, Some(m)) => (Some(m), None),
            (true, None) => match Model::load(dir) {
                Ok(m) => (Some(Arc::new(m)), None),
                Err(e) => (None, Some(format!("{e:#}"))),
            },
        };
        Ok(Self { dir: dir.to_path_buf(), id, config, weights_bytes, bytes, raw, model, load_error })
    }

    /// Decodes an F32 tensor's data from the file as read into `out` (replacing what was
    /// there). `false` for another dtype, and when the export was opened without its data.
    fn data_into(&self, t: &RawTensor, out: &mut Vec<f32>) -> bool {
        out.clear();
        let Some((start, len)) = t.span else { return false };
        out.extend(self.bytes[start..start + len].chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])));
        true
    }

    fn reference(&self) -> ModelRef {
        ModelRef {
            id: self.id.clone(),
            dir: self.dir.display().to_string(),
            weights_bytes: self.weights_bytes,
            tensors: self.raw.len(),
            params: self.raw.values().map(|t| t.shape.iter().product::<usize>() as u64).sum(),
            load_error: self.load_error.clone(),
        }
    }
}

/// Every quantizable matrix of a loaded model under its `state_dict` key.
fn lins(m: &Model) -> Vec<(String, usize, usize, WeightQuant)> {
    let mut out = vec![("tok_emb.weight".to_string(), m.cfg.vocab_size, m.embedding_dim(), m.emb_quant)];
    let mut lin = |name: String, l: &Lin| out.push((name, l.rows, l.cols, l.quant));
    if let Some(p) = &m.emb_proj {
        lin("emb_proj.weight".into(), p);
    }
    if let Some(p) = &m.wcls {
        lin("wcls.weight".into(), p);
    }
    fn ffn(prefix: String, f: &Ffn, lin: &mut dyn FnMut(String, &Lin)) {
        match f {
            Ffn::Relu2(r) => {
                lin(format!("{prefix}.w1.weight"), &r.w1);
                lin(format!("{prefix}.w2.weight"), &r.w2);
                if let Some((a1, a2)) = &r.anchor {
                    lin(format!("{prefix}.anchor_w1.weight"), a1);
                    lin(format!("{prefix}.anchor_w2.weight"), a2);
                }
            }
            Ffn::Swiglu(s) => {
                lin(format!("{prefix}.w1.weight"), &s.w1);
                lin(format!("{prefix}.w2.weight"), &s.w2);
                lin(format!("{prefix}.w3.weight"), &s.w3);
            }
        }
    }
    for (i, l) in m.layers.iter().enumerate() {
        let p = format!("layers.{i}");
        lin(format!("{p}.attn.wq.weight"), &l.wq);
        lin(format!("{p}.attn.wk.weight"), &l.wk);
        lin(format!("{p}.attn.wv.weight"), &l.wv);
        lin(format!("{p}.attn.wo.weight"), &l.wo);
        match &l.mixer {
            Mixer::Dense(f) => ffn(format!("{p}.ffn"), f, &mut lin),
            Mixer::Moe(mo) => {
                lin(format!("{p}.moe.router_w"), &mo.router);
                if let Some(s) = &mo.shared {
                    ffn(format!("{p}.moe.shared"), s, &mut lin);
                }
                for (e, x) in mo.experts.iter().enumerate() {
                    ffn(format!("{p}.moe.experts.{e}"), x, &mut lin);
                }
            }
        }
    }
    out
}

// ---- statistics --------------------------------------------------------------------------

fn wstats(x: &[f32]) -> WeightStats {
    if x.is_empty() {
        return WeightStats::default();
    }
    let n = x.len() as f64;
    let (mut sum, mut sq, mut min, mut max) = (0f64, 0f64, f64::INFINITY, f64::NEG_INFINITY);
    for &v in x {
        let v = v as f64;
        sum += v;
        sq += v * v;
        min = min.min(v);
        max = max.max(v);
    }
    let mean = sum / n;
    WeightStats { n: x.len() as u64, mean, std: (sq / n - mean * mean).max(0.0).sqrt(), min, max, l2: sq.sqrt() }
}

/// Sums behind a `DeltaStats`, kept so groups can be rolled up exactly.
#[derive(Default, Clone, Copy)]
struct DeltaSums {
    aa: f64,
    bb: f64,
    ab: f64,
    dd: f64,
    abs: f64,
    max: f64,
    changed: u64,
    n: u64,
}

impl DeltaSums {
    fn of(a: &[f32], b: &[f32]) -> Self {
        let mut s = DeltaSums { n: a.len() as u64, ..Default::default() };
        for (&x, &y) in a.iter().zip(b) {
            let (xf, yf) = (x as f64, y as f64);
            let d = yf - xf;
            s.aa += xf * xf;
            s.bb += yf * yf;
            s.ab += xf * yf;
            s.dd += d * d;
            s.abs += d.abs();
            s.max = s.max.max(d.abs());
            s.changed += (x.to_bits() != y.to_bits()) as u64;
        }
        s
    }
    fn add(&mut self, o: &DeltaSums) {
        self.aa += o.aa;
        self.bb += o.bb;
        self.ab += o.ab;
        self.dd += o.dd;
        self.abs += o.abs;
        self.max = self.max.max(o.max);
        self.changed += o.changed;
        self.n += o.n;
    }
    fn rel_l2(&self) -> f64 {
        if self.aa > 0.0 {
            (self.dd / self.aa).sqrt()
        } else if self.dd > 0.0 {
            // an all-zero base: everything is new. Kept finite so reports stay valid JSON.
            1.0
        } else {
            0.0
        }
    }
    fn cosine(&self) -> f64 {
        if self.dd == 0.0 {
            1.0
        } else if self.aa > 0.0 && self.bb > 0.0 {
            (self.ab / (self.aa.sqrt() * self.bb.sqrt())).clamp(-1.0, 1.0)
        } else {
            0.0
        }
    }
    fn stats(&self) -> DeltaStats {
        DeltaStats { l2: self.dd.sqrt(), rel_l2: self.rel_l2(), cosine: self.cosine(), max_abs: self.max, mean_abs: if self.n > 0 { self.abs / self.n as f64 } else { 0.0 }, changed: self.changed }
    }
}

/// The integer level of every weight on its quantization grid and the scale of every
/// group, recovered from the FP32 weights and the dequantized set the engine built.
/// `None` for an unquantized tensor or a shape the quantizer would have refused.
pub fn quant_levels(fp: &[f32], deq: &[f32], rows: usize, cols: usize, q: WeightQuant) -> Option<(Vec<i8>, Vec<f32>)> {
    if fp.len() != rows * cols || deq.len() != fp.len() || fp.is_empty() {
        return None;
    }
    let max_abs = |x: &mut dyn Iterator<Item = f32>| x.fold(0f32, |m, v| m.max(v.abs()));
    // index sets of the scale groups, as (start, len, stride)
    let groups: Vec<(usize, usize, usize)> = match q {
        WeightQuant::None => return None,
        WeightQuant::Q4(g) | WeightQuant::Pareto4(g) | WeightQuant::TernaryGroup(g) => {
            if g == 0 || cols % g != 0 {
                return None;
            }
            (0..fp.len() / g).map(|i| (i * g, g, 1)).collect()
        }
        WeightQuant::TernaryRow => (0..rows).map(|r| (r * cols, cols, 1)).collect(),
        WeightQuant::TernaryCol => (0..cols).map(|c| (c, rows, cols)).collect(),
        WeightQuant::TernaryHead(hd) => {
            if hd == 0 || rows % hd != 0 {
                return None;
            }
            (0..rows / hd).map(|h| (h * hd * cols, hd * cols, 1)).collect()
        }
    };
    let mut levels = vec![0i8; fp.len()];
    let mut scales = Vec::with_capacity(groups.len());
    for (start, len, stride) in groups {
        let idx = move |i: usize| start + i * stride;
        let scale = match q {
            WeightQuant::Q4(_) => max_abs(&mut (0..len).map(|i| fp[idx(i)])) / 7.0,
            WeightQuant::Pareto4(_) => max_abs(&mut (0..len).map(|i| fp[idx(i)])) / 3.0,
            // ternary: every non-zero dequantized weight is ±scale
            _ => {
                let s = max_abs(&mut (0..len).map(|i| deq[idx(i)]));
                if s > 0.0 {
                    s
                } else {
                    ((0..len).map(|i| fp[idx(i)].abs() as f64).sum::<f64>() / len as f64).max(1e-6) as f32
                }
            }
        };
        scales.push(scale);
        if scale > 0.0 {
            let (lo, hi) = match q {
                WeightQuant::Q4(_) => (-8.0, 7.0),
                WeightQuant::Pareto4(_) => (-3.0, 3.0),
                _ => (-1.0, 1.0),
            };
            for i in 0..len {
                levels[idx(i)] = (deq[idx(i)] / scale).round().clamp(lo, hi) as i8;
            }
        }
    }
    Some((levels, scales))
}

fn level_shares(levels: &[i8]) -> Vec<LevelShare> {
    let mut counts: BTreeMap<i8, u64> = BTreeMap::new();
    for &l in levels {
        *counts.entry(l).or_insert(0) += 1;
    }
    let n = levels.len().max(1) as f64;
    counts.into_iter().map(|(level, c)| LevelShare { level: level as i32, share: c as f64 / n }).collect()
}

fn group_of(name: &str) -> String {
    if let Some(rest) = name.strip_prefix("layers.") {
        if let Some(n) = rest.split('.').next() {
            return format!("layers.{n}");
        }
    }
    match name {
        "tok_emb.weight" | "emb_proj.weight" => "embedding".into(),
        "wcls.weight" => "head".into(),
        "final_norm.weight" => "final_norm".into(),
        _ => "global".into(),
    }
}

fn layer_order(group: &str) -> (u8, usize) {
    match group {
        "embedding" => (0, 0),
        "global" => (3, 0),
        "final_norm" => (4, 0),
        "head" => (5, 0),
        g => (1, g.strip_prefix("layers.").and_then(|n| n.parse().ok()).unwrap_or(usize::MAX)),
    }
}

fn field_changes(a: Option<&Value>, b: Option<&Value>, skip: &[&str]) -> Vec<FieldChange> {
    let empty = serde_json::Map::new();
    let (ao, bo) = (a.and_then(|v| v.as_object()).unwrap_or(&empty), b.and_then(|v| v.as_object()).unwrap_or(&empty));
    let mut keys: Vec<&String> = ao.keys().chain(bo.keys()).collect();
    keys.sort();
    keys.dedup();
    keys.into_iter()
        .filter(|k| !skip.contains(&k.as_str()))
        .filter_map(|k| {
            let (x, y) = (ao.get(k).cloned().unwrap_or(Value::Null), bo.get(k).cloned().unwrap_or(Value::Null));
            (x != y).then(|| FieldChange { field: k.clone(), a: x, b: y })
        })
        .collect()
}

// ---- behaviour ---------------------------------------------------------------------------

fn log_softmax(logits: &[f32], out: &mut Vec<f64>) {
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let z: f64 = logits.iter().map(|&l| (l as f64 - m).exp()).sum();
    let lz = m + z.ln();
    out.clear();
    out.extend(logits.iter().map(|&l| l as f64 - lz));
}

fn argmax(x: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in x.iter().enumerate() {
        if v > x[best] {
            best = i;
        }
    }
    best
}

/// Runs both models over the probe set. `Ok(None)` when cancelled; `Err` carries the reason
/// the two models cannot be compared this way.
pub fn behaviour(a: &Arc<Model>, b: &Arc<Model>, spec: &BehaviourSpec, cancel: &AtomicBool, progress: &mut dyn FnMut(usize, usize)) -> Result<Option<Behaviour>> {
    if a.cfg.vocab_size != b.cfg.vocab_size {
        bail!("vocabularies differ ({} vs {}): next-token distributions are not comparable", a.cfg.vocab_size, b.cfg.vocab_size);
    }
    let quant = crate::variant::parse_quant(&spec.quant, crate::variant::Accept::AnyCase).map_err(|e| anyhow!(e))?;
    let cap = a.capacity().min(b.capacity()).min(spec.max_tokens.max(1));
    let same_width = a.cfg.dim == b.cfg.dim;
    // embed, the residual after each layer both models have, and the final norm
    let sites: Vec<Site> = if same_width { std::iter::once(Site::Embed).chain((0..a.cfg.n_layers.min(b.cfg.n_layers)).map(Site::ResidPost)).chain(std::iter::once(Site::FinalNorm)).collect() } else { Vec::new() };
    let n_sites = sites.len();
    let mut sa = Session::new(a.clone(), quant);
    let mut sb = Session::new(b.clone(), quant);
    if let Some(k) = spec.top_k {
        sa.set_top_k(k);
        sb.set_top_k(k);
    }
    if same_width {
        sa.set_probe(Some(Probe::capture(sites.iter().copied())));
        sb.set_probe(Some(Probe::capture(sites.iter().copied())));
    }
    let vocab = a.cfg.vocab_size as u32;
    let total: usize = spec.docs.iter().map(|d| d.tokens.len().min(cap)).sum();
    let (mut kl_ab, mut kl_ba, mut kl_max, mut agree, mut positions) = (0f64, 0f64, 0f64, 0usize, 0usize);
    let mut by_pos: Vec<(f64, usize)> = Vec::new();
    let mut site_rel = vec![0f64; n_sites];
    let mut site_cos = vec![0f64; n_sites];
    let mut docs = Vec::with_capacity(spec.docs.len());
    let (mut la, mut lb) = (Vec::new(), Vec::new());
    let mut done = 0usize;
    for doc in &spec.docs {
        if let Some(&bad) = doc.tokens.iter().find(|&&t| t >= vocab) {
            bail!("probe document {:?} has token {bad}, outside the {vocab}-token vocabulary", doc.id);
        }
        sa.reset();
        sb.reset();
        let (mut d_kl, mut d_max, mut d_agree, mut d_n) = (0f64, 0f64, 0usize, 0usize);
        for (pos, &t) in doc.tokens.iter().take(cap).enumerate() {
            if cancel.load(Ordering::Relaxed) {
                return Ok(None);
            }
            let xa = sa.step(t).to_vec();
            let xb = sb.step(t);
            log_softmax(&xa, &mut la);
            log_softmax(xb, &mut lb);
            let (mut ab, mut ba) = (0f64, 0f64);
            for (&p, &q) in la.iter().zip(&lb) {
                ab += p.exp() * (p - q);
                ba += q.exp() * (q - p);
            }
            let (ab, ba) = (ab.max(0.0), ba.max(0.0));
            let same = argmax(&xa) == argmax(xb);
            kl_ab += ab;
            kl_ba += ba;
            kl_max = kl_max.max(ab);
            agree += same as usize;
            positions += 1;
            d_kl += ab;
            d_max = d_max.max(ab);
            d_agree += same as usize;
            d_n += 1;
            if by_pos.len() <= pos {
                by_pos.resize(pos + 1, (0.0, 0));
            }
            by_pos[pos].0 += ab;
            by_pos[pos].1 += 1;
            if same_width {
                let (ta, tb) = (sa.take_trace(), sb.take_trace());
                for (i, &site) in sites.iter().enumerate() {
                    if let (Some(x), Some(y)) = (ta.get(site), tb.get(site)) {
                        let s = DeltaSums::of(x, y);
                        let r = s.rel_l2();
                        site_rel[i] += r;
                        site_cos[i] += s.cosine();
                    }
                }
            }
            done += 1;
            if done % 16 == 0 {
                progress(done, total);
            }
        }
        if d_n > 0 {
            docs.push(DocDivergence { id: doc.id.clone(), positions: d_n, kl_mean: d_kl / d_n as f64, kl_max: d_max, top1_agree_pct: 100.0 * d_agree as f64 / d_n as f64 });
        }
    }
    progress(done, total);
    let n = positions.max(1) as f64;
    let residual = same_width.then(|| {
        let layers: Vec<LayerDivergence> = sites.iter().enumerate().map(|(i, s)| LayerDivergence { site: s.label(), rel_l2: site_rel[i] / n, cosine: site_cos[i] / n }).collect();
        let first_divergent = layers.iter().find(|l| l.rel_l2 > spec.diverge_threshold).map(|l| l.site.clone());
        ResidualDivergence { layers, threshold: spec.diverge_threshold, first_divergent }
    });
    let n_docs = docs.len();
    docs.sort_by(|x, y| y.kl_mean.total_cmp(&x.kl_mean).then_with(|| x.id.cmp(&y.id)));
    docs.truncate(spec.worst_docs);
    Ok(Some(Behaviour {
        quant: spec.quant.clone(),
        top_k_a: a.cfg.is_moe().then(|| sa.top_k()),
        top_k_b: b.cfg.is_moe().then(|| sb.top_k()),
        docs: n_docs,
        positions,
        kl_ab: kl_ab / n,
        kl_ba: kl_ba / n,
        kl_max,
        top1_agree_pct: 100.0 * agree as f64 / n,
        kl_by_position: by_pos.into_iter().map(|(s, c)| s / c.max(1) as f64).collect(),
        worst_docs: docs,
        residual,
    }))
}

// ---- the diff ----------------------------------------------------------------------------

type QuantSide<'a> = (HashMap<String, (usize, usize, WeightQuant)>, HashMap<String, &'a [f32]>);

/// The N64 weight set of a loaded export, by `state_dict` key.
fn quant_side(e: &Export) -> Option<QuantSide<'_>> {
    let m = e.model.as_ref()?;
    Some((lins(m).into_iter().map(|(n, r, c, q)| (n, (r, c, q))).collect(), m.named_weights(QAT).into_iter().collect()))
}

/// Compares two opened exports. `Ok(None)` when cancelled.
pub fn diff_exports(a: &Export, b: &Export, spec: &DiffSpec, cancel: &AtomicBool, progress: &mut dyn FnMut(&str, usize, usize)) -> Result<Option<PairDiff>> {
    let mut notes = Vec::new();
    let config = field_changes(a.config.get("model_config"), b.config.get("model_config"), &[]);
    let meta = field_changes(Some(&a.config), Some(&b.config), &["model_config", "tensor_keys"]);

    let mut structure = Structure::default();
    let mut common: Vec<&String> = Vec::new();
    for (name, ta) in &a.raw {
        match b.raw.get(name) {
            None => structure.only_in_a.push(TensorShape { name: name.clone(), shape: ta.shape.clone() }),
            Some(tb) if tb.shape != ta.shape => structure.shape_changed.push(ShapeChange { name: name.clone(), a: ta.shape.clone(), b: tb.shape.clone() }),
            Some(_) => common.push(name),
        }
    }
    for (name, tb) in &b.raw {
        if !a.raw.contains_key(name) {
            structure.only_in_b.push(TensorShape { name: name.clone(), shape: tb.shape.clone() });
        }
    }
    structure.comparable = common.len();

    let (qa, qb) = if spec.quant { (quant_side(a), quant_side(b)) } else { (None, None) };
    if spec.quant {
        for e in [a, b] {
            if let Some(err) = &e.load_error {
                notes.push(format!("{}: the engine could not load it ({err}); N64 weight set and behaviour skipped", e.id));
            }
        }
    }

    let mut tensors = Vec::new();
    let mut sums: BTreeMap<String, (DeltaSums, usize, u64, u64, u64)> = BTreeMap::new();
    let mut total = DeltaSums::default();
    let mut quant = QuantRollup::default();
    let mut bit_identical = true;
    if spec.weights {
        // one tensor of each side at a time, decoded into the same two buffers: the exports
        // keep their files, not a second copy of every tensor
        let (mut buf_a, mut buf_b) = (Vec::new(), Vec::new());
        for (i, name) in common.iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                return Ok(None);
            }
            progress("weights", i, common.len());
            let (ta, tb) = (&a.raw[*name], &b.raw[*name]);
            if !(a.data_into(ta, &mut buf_a) && b.data_into(tb, &mut buf_b)) {
                notes.push(format!("{name}: dtype {} / {} is not F32; not compared", ta.dtype, tb.dtype));
                continue;
            }
            let (xa, xb) = (buf_a.as_slice(), buf_b.as_slice());
            let s = DeltaSums::of(xa, xb);
            bit_identical &= s.changed == 0;
            let mut n64 = None;
            if let (Some((ma, wa)), Some((mb, wb))) = (&qa, &qb) {
                if let (Some(&(ra, ca, kind_a)), Some(&(_, _, kind_b)), Some(da), Some(db)) = (ma.get(*name), mb.get(*name), wa.get(*name), wb.get(*name)) {
                    if kind_a != WeightQuant::None || kind_b != WeightQuant::None {
                        let la = quant_levels(xa, da, ra, ca, kind_a);
                        let lb = quant_levels(xb, db, ra, ca, kind_b);
                        let same_kind = kind_a == kind_b;
                        let (mut changed, mut groups, mut moved, mut rel_mean, mut rel_max) = (None, None, None, None, None);
                        if let (true, Some((va, sa)), Some((vb, sb))) = (same_kind, &la, &lb) {
                            let c = va.iter().zip(vb).filter(|(x, y)| x != y).count() as u64;
                            changed = Some(c);
                            let rels: Vec<f64> = sa.iter().zip(sb).map(|(&x, &y)| ((y - x).abs() as f64) / (x.abs().max(y.abs()).max(f32::MIN_POSITIVE) as f64)).collect();
                            groups = Some(rels.len() as u64);
                            moved = Some(rels.iter().filter(|&&r| r > 1e-6).count() as u64);
                            rel_mean = Some(rels.iter().sum::<f64>() / rels.len().max(1) as f64);
                            rel_max = Some(rels.iter().cloned().fold(0.0, f64::max));
                            quant.levels_changed += c;
                            quant.groups += rels.len() as u64;
                            quant.scales_moved += moved.unwrap_or(0);
                        }
                        if !same_kind {
                            quant.quantizer_mismatch += 1;
                        }
                        quant.tensors += 1;
                        quant.weights += xa.len() as u64;
                        n64 = Some(QuantDiff {
                            quant_a: kind_a.label(),
                            quant_b: kind_b.label(),
                            a: wstats(da),
                            b: wstats(db),
                            delta: DeltaSums::of(da, db).stats(),
                            levels_a: la.as_ref().map(|(v, _)| level_shares(v)).unwrap_or_default(),
                            levels_b: lb.as_ref().map(|(v, _)| level_shares(v)).unwrap_or_default(),
                            levels_changed: changed,
                            levels_changed_pct: changed.map(|c| 100.0 * c as f64 / xa.len().max(1) as f64),
                            groups,
                            scales_moved: moved,
                            scale_rel_change_mean: rel_mean,
                            scale_rel_change_max: rel_max,
                        });
                    }
                }
            }
            let group = group_of(name);
            let e = sums.entry(group.clone()).or_insert((DeltaSums::default(), 0, 0, 0, 0));
            e.0.add(&s);
            e.1 += 1;
            e.2 += xa.len() as u64;
            if let Some(q) = &n64 {
                e.3 += xa.len() as u64;
                e.4 += q.levels_changed.unwrap_or(0);
            }
            total.add(&s);
            tensors.push(TensorDiff { name: (*name).clone(), shape: ta.shape.clone(), group, a: wstats(xa), b: wstats(xb), delta: s.stats(), n64 });
        }
        progress("weights", common.len(), common.len());
    } else {
        notes.push("weights: skipped by the spec".into());
        bit_identical = false;
    }
    if quant.weights > 0 {
        quant.levels_changed_pct = 100.0 * quant.levels_changed as f64 / quant.weights as f64;
    }

    let mut groups: Vec<GroupRollup> =
        sums.into_iter().map(|(group, (s, n, params, qw, lc))| GroupRollup { group, tensors: n, params, rel_l2: s.rel_l2(), cosine: s.cosine(), quant_weights: qw, levels_changed: lc }).collect();
    groups.sort_by_key(|g| layer_order(&g.group));
    let mut ranked: Vec<Ranked> = tensors
        .iter()
        .map(|t| Ranked { name: t.name.clone(), rel_l2: t.delta.rel_l2, cosine: t.delta.cosine, max_abs: t.delta.max_abs, levels_changed_pct: t.n64.as_ref().and_then(|q| q.levels_changed_pct) })
        .collect();
    ranked.sort_by(|x, y| y.rel_l2.total_cmp(&x.rel_l2).then_with(|| x.name.cmp(&y.name)));
    ranked.truncate(spec.top);

    let mut behaviour_out = None;
    if let Some(bs) = &spec.behaviour {
        match (&a.model, &b.model) {
            (Some(ma), Some(mb)) => match behaviour(ma, mb, bs, cancel, &mut |d, t| progress("behaviour", d, t)) {
                Ok(Some(bh)) => {
                    if bh.residual.is_none() {
                        notes.push(format!("residual streams have different widths ({} vs {}); per-layer divergence skipped", ma.cfg.dim, mb.cfg.dim));
                    }
                    behaviour_out = Some(bh);
                }
                Ok(None) => return Ok(None),
                Err(e) => notes.push(format!("behaviour skipped: {e}")),
            },
            _ => notes.push("behaviour skipped: a model could not be loaded".into()),
        }
    }

    let identical = spec.weights && bit_identical && config.is_empty() && structure.only_in_a.is_empty() && structure.only_in_b.is_empty() && structure.shape_changed.is_empty();
    Ok(Some(PairDiff { a: a.reference(), b: b.reference(), identical, config, meta, structure, tensors, groups, ranked, total_rel_l2: total.rel_l2(), quant, behaviour: behaviour_out, notes }))
}

/// The base against every other export. `Ok(None)` when cancelled.
pub fn run(spec: &DiffSpec, cancel: &AtomicBool, progress: &mut dyn FnMut(DiffProgress)) -> Result<Option<DiffReport>> {
    run_with(spec, &[], cancel, progress)
}

/// As `run`, for a caller that already holds some of the exports loaded: `loaded` pairs an
/// export directory, as `spec` writes it, with its model, and that export is not loaded a
/// second time (the checkpoint watcher hands in the export under test).
pub fn run_with(spec: &DiffSpec, loaded: &[(PathBuf, Arc<Model>)], cancel: &AtomicBool, progress: &mut dyn FnMut(DiffProgress)) -> Result<Option<DiffReport>> {
    if spec.others.is_empty() {
        bail!("nothing to compare the base with (`others` is empty)");
    }
    let t0 = Instant::now();
    let load = spec.loads_models();
    let open = |path: &str| {
        let dir = crate::registry::expand_home(path);
        let held = loaded.iter().find(|(d, _)| *d == dir).map(|(_, m)| m.clone());
        Export::open_with(&dir, spec.weights, load, held)
    };
    let pairs_n = spec.others.len();
    progress(DiffProgress { stage: "load".into(), pair: 0, pairs: pairs_n, done: 0, total: 1 });
    let base = open(&spec.base)?;
    let mut pairs = Vec::with_capacity(pairs_n);
    for (i, other) in spec.others.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Ok(None);
        }
        progress(DiffProgress { stage: "load".into(), pair: i, pairs: pairs_n, done: 0, total: 1 });
        let b = open(other)?;
        match diff_exports(&base, &b, spec, cancel, &mut |stage, done, total| progress(DiffProgress { stage: stage.into(), pair: i, pairs: pairs_n, done, total }))? {
            Some(p) => pairs.push(p),
            None => return Ok(None),
        }
    }
    Ok(Some(DiffReport {
        schema: SCHEMA.into(),
        tool: format!("lain-eval-tui {}", env!("CARGO_PKG_VERSION")),
        generated_utc: crate::eval::utc_now().0,
        spec: spec.clone(),
        pairs,
        seconds: t0.elapsed().as_secs_f64(),
    }))
}

// ---- what a diff keeps in memory -----------------------------------------------------------

/// What `run` keeps in memory for one export. The exports are read here, not through the
/// ops layer's model cache, so these are copies of the diff's own, on top of any copy of
/// the same model a caller has loaded. Computed from `config.json`, the safetensors header
/// and the file size; no weight is read.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ExportCost {
    pub id: String,
    pub dir: String,
    /// Kept while the export is open: the weight file as read (`weights`).
    pub file_bytes: u64,
    /// Kept while the export is open: both weight sets of the model loaded for `quant` or
    /// `behaviour`. 0 when no model is loaded, or when the caller hands its own in.
    pub model_bytes: u64,
    /// Only while the export is being opened: the file as the engine's loader reads it
    /// once more, or, with `weights` off, as it is read for its header.
    pub open_bytes: u64,
    /// The session the behavioural probe runs on this export.
    pub session_bytes: u64,
    /// The activations the behavioural probe captures at each step.
    pub capture_bytes: u64,
    /// Temporaries while one tensor is compared: the tensor decoded to `f32` and its
    /// quantization levels, sized for the export's largest tensor.
    pub scratch_bytes: u64,
}

impl ExportCost {
    /// What stays in memory for as long as the export is open.
    pub fn held_bytes(&self) -> u64 {
        self.file_bytes + self.model_bytes + self.session_bytes + self.capture_bytes + self.scratch_bytes
    }
}

/// What a whole `run` keeps in memory at its peak: the base for the whole run, and one of
/// the others at a time.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DiffCost {
    pub base: Option<ExportCost>,
    /// The costliest of `others` (they are opened one after the other).
    pub other: Option<ExportCost>,
    /// The file buffers of opening the base and that other export. They are not alive at
    /// the same time, but a freed buffer stays in the process's resident set until the
    /// operating system takes the pages back, so both are counted.
    pub open_bytes: u64,
}

impl DiffCost {
    pub fn total_bytes(&self) -> u64 {
        self.base.iter().chain(&self.other).map(|e| e.held_bytes()).sum::<u64>() + self.open_bytes
    }
}

/// What `run` keeps for the export in `dir` under `spec`. `shared` says the caller hands
/// the loaded model in (`run_with`). `None` when the export's files cannot be read.
pub fn export_cost(dir: &Path, spec: &DiffSpec, shared: bool) -> Option<ExportCost> {
    let weights = dir.join("model.safetensors");
    let file = std::fs::metadata(&weights).ok()?.len();
    let header = crate::model::read_header(&weights).ok()?;
    let largest = header.values().map(|(_, shape)| shape.iter().map(|&d| d as u64).product::<u64>()).max().unwrap_or(0);
    // an export the engine cannot estimate is one it cannot load: nothing but the file
    let est = crate::resources::estimate_model(dir).ok();
    let meta: Option<crate::config::ModelMeta> = std::fs::read_to_string(dir.join("config.json")).ok().and_then(|t| serde_json::from_str(&t).ok());
    let loads = spec.loads_models() && est.is_some();
    let own_model = loads && !shared;
    let (mut session_bytes, mut capture_bytes, mut scratch_bytes) = (0, 0, 0);
    if spec.weights {
        // the tensor as f32, and (with `quant`) one level per weight and one scale per group
        scratch_bytes += 4 * largest + if spec.quant { 2 * largest } else { 0 };
    }
    if let (Some(_), true, Some(meta)) = (&spec.behaviour, loads, &meta) {
        let cfg = &meta.model_config;
        session_bytes = crate::resources::estimate_session(cfg, cfg.seq_len.max(1)).total_bytes;
        // embed, the residual after every layer and the final norm, held twice per step
        // (in the session and as the trace taken from it)
        capture_bytes = 2 * (cfg.n_layers as u64 + 2) * cfg.dim as u64 * 4;
        // a copy of the logits and the two log-probability vectors
        scratch_bytes += 12 * cfg.vocab_size as u64;
    }
    Some(ExportCost {
        id: est.as_ref().map(|e| e.id.clone()).unwrap_or_else(|| dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()),
        dir: dir.display().to_string(),
        file_bytes: if spec.weights { file } else { 0 },
        model_bytes: if own_model { est.as_ref().map(|e| e.resident_bytes).unwrap_or(0) } else { 0 },
        open_bytes: if own_model || !spec.weights { file } else { 0 },
        session_bytes,
        capture_bytes,
        scratch_bytes,
    })
}

/// What `run_with(spec, loaded, ..)` keeps in memory at its peak; `loaded` lists the export
/// directories whose models the caller hands in. An export that cannot be read is left out
/// (the run itself reports it).
pub fn cost(spec: &DiffSpec, loaded: &[PathBuf]) -> DiffCost {
    let of = |path: &str| {
        let dir = crate::registry::expand_home(path);
        export_cost(&dir, spec, loaded.contains(&dir))
    };
    let base = of(&spec.base);
    let other = spec.others.iter().filter_map(|o| of(o)).max_by_key(|e| e.held_bytes() + e.open_bytes);
    let open_bytes = base.iter().chain(&other).map(|e| e.open_bytes).sum();
    DiffCost { base, other, open_bytes }
}

/// Two directories, default settings.
pub fn diff_dirs(a: &Path, b: &Path, behaviour: Option<BehaviourSpec>) -> Result<PairDiff> {
    let mut spec = DiffSpec::new(a.display().to_string(), vec![b.display().to_string()]);
    spec.behaviour = behaviour;
    let report = run(&spec, &AtomicBool::new(false), &mut |_| {})?.ok_or_else(|| anyhow!("cancelled"))?;
    report.pairs.into_iter().next().ok_or_else(|| anyhow!("no pair"))
}

impl DiffReport {
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".into())
    }

    pub fn to_markdown(&self) -> String {
        let mut s = format!("# Model diff\n\nGenerated {} by {}.\n", self.generated_utc, self.tool);
        for p in &self.pairs {
            s.push_str(&format!("\n## {} → {}\n\n", p.a.id, p.b.id));
            if p.identical {
                s.push_str("Identical: same config, same tensors, every weight bit-identical.\n");
            }
            s.push_str(&format!(
                "{} comparable tensors, {} only in A, {} only in B, {} with a changed shape. Total relative L2 change {:.4e}.\n",
                p.structure.comparable,
                p.structure.only_in_a.len(),
                p.structure.only_in_b.len(),
                p.structure.shape_changed.len(),
                p.total_rel_l2
            ));
            if !p.config.is_empty() {
                s.push_str("\n| config field | A | B |\n|---|---|---|\n");
                for c in &p.config {
                    s.push_str(&format!("| {} | {} | {} |\n", c.field, c.a, c.b));
                }
            }
            if p.quant.tensors > 0 {
                s.push_str(&format!(
                    "\nN64 grid: {} of {} quantized weights changed level ({:.4} %), {} of {} group scales moved{}.\n",
                    p.quant.levels_changed,
                    p.quant.weights,
                    p.quant.levels_changed_pct,
                    p.quant.scales_moved,
                    p.quant.groups,
                    if p.quant.quantizer_mismatch > 0 { format!("; {} tensors use different quantizers on the two sides", p.quant.quantizer_mismatch) } else { String::new() }
                ));
            }
            if !p.ranked.is_empty() {
                s.push_str("\n| tensor | rel L2 | cosine | max abs | levels changed % |\n|---|---:|---:|---:|---:|\n");
                for r in &p.ranked {
                    s.push_str(&format!("| {} | {:.4e} | {:.6} | {:.4e} | {} |\n", r.name, r.rel_l2, r.cosine, r.max_abs, r.levels_changed_pct.map(|v| format!("{v:.4}")).unwrap_or_else(|| "—".into())));
                }
            }
            if !p.groups.is_empty() {
                s.push_str("\n| group | tensors | params | rel L2 | cosine | levels changed |\n|---|---:|---:|---:|---:|---:|\n");
                for g in &p.groups {
                    s.push_str(&format!("| {} | {} | {} | {:.4e} | {:.6} | {} |\n", g.group, g.tensors, g.params, g.rel_l2, g.cosine, g.levels_changed));
                }
            }
            if let Some(b) = &p.behaviour {
                s.push_str(&format!(
                    "\nBehaviour ({}, {} docs, {} positions): KL(A‖B) {:.5} nats (max {:.4}), KL(B‖A) {:.5}, same argmax {:.2} %.\n",
                    b.quant, b.docs, b.positions, b.kl_ab, b.kl_max, b.kl_ba, b.top1_agree_pct
                ));
                if let Some(r) = &b.residual {
                    s.push_str(&format!(
                        "Residual stream: {}.\n\n| site | rel L2 | cosine |\n|---|---:|---:|\n",
                        match &r.first_divergent {
                            Some(site) => format!("first past {:.3} relative distance at `{site}`", r.threshold),
                            None => format!("no layer past {:.3} relative distance", r.threshold),
                        }
                    ));
                    for l in &r.layers {
                        s.push_str(&format!("| {} | {:.4e} | {:.6} |\n", l.site, l.rel_l2, l.cosine));
                    }
                }
            }
            for n in &p.notes {
                s.push_str(&format!("\n- {n}\n"));
            }
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::quantize_weight;

    /// Levels times the group scale give back the dequantized weights, for every quantizer.
    #[test]
    fn levels_reconstruct_the_dequantized_weights() {
        let (rows, cols) = (8usize, 128usize);
        let mut rng = crate::sample::Rng::new(9);
        let mut fp: Vec<f32> = (0..rows * cols).map(|_| (rng.next_f64() as f32 - 0.5) * 0.08).collect();
        fp[64..128].fill(0.0); // an all-zero group
        for q in [WeightQuant::Q4(32), WeightQuant::Q4(64), WeightQuant::Pareto4(64), WeightQuant::TernaryGroup(64), WeightQuant::TernaryRow, WeightQuant::TernaryCol, WeightQuant::TernaryHead(4)] {
            let deq = quantize_weight(&fp, rows, cols, q).unwrap();
            let (levels, scales) = quant_levels(&fp, &deq, rows, cols, q).unwrap_or_else(|| panic!("{q:?}"));
            let (lo, hi) = match q {
                WeightQuant::Q4(_) => (-8, 7),
                WeightQuant::Pareto4(_) => (-3, 3),
                _ => (-1, 1),
            };
            for (i, (&l, &d)) in levels.iter().zip(&deq).enumerate() {
                let g = match q {
                    WeightQuant::Q4(g) | WeightQuant::Pareto4(g) | WeightQuant::TernaryGroup(g) => i / g,
                    WeightQuant::TernaryRow => i / cols,
                    WeightQuant::TernaryCol => i % cols,
                    WeightQuant::TernaryHead(hd) => i / (hd * cols),
                    WeightQuant::None => unreachable!(),
                };
                assert!((lo..=hi).contains(&(l as i32)), "{q:?}: level {l}");
                let recon = l as f32 * scales[g];
                assert!((recon - d).abs() <= 1e-5 * d.abs().max(1e-3), "{q:?} at {i}: level {l} x scale {} = {recon}, dequantized {d}", scales[g]);
                if matches!(q, WeightQuant::Pareto4(_)) && scales[g] > 0.0 {
                    assert!(l != 0 && l % 2 != 0, "pareto4 has no even level: {l}");
                }
            }
            assert_eq!(scales.len(), match q {
                WeightQuant::Q4(g) | WeightQuant::Pareto4(g) | WeightQuant::TernaryGroup(g) => rows * cols / g,
                WeightQuant::TernaryRow => rows,
                WeightQuant::TernaryCol => cols,
                WeightQuant::TernaryHead(hd) => rows / hd,
                WeightQuant::None => 0,
            });
        }
        assert!(quant_levels(&fp, &fp, rows, cols, WeightQuant::None).is_none());
        assert!(quant_levels(&fp, &fp, rows, cols, WeightQuant::Q4(48)).is_none());
    }

    #[test]
    fn delta_sums_handle_zero_and_identical_tensors() {
        let z = [0f32; 4];
        let a = [1f32, 2.0, -3.0, 0.5];
        assert_eq!(DeltaSums::of(&z, &z).stats(), DeltaStats { l2: 0.0, rel_l2: 0.0, cosine: 1.0, max_abs: 0.0, mean_abs: 0.0, changed: 0 });
        let s = DeltaSums::of(&a, &a).stats();
        assert!(s.rel_l2 == 0.0 && s.cosine == 1.0 && s.changed == 0);
        let b: Vec<f32> = a.iter().map(|v| v * 2.0).collect();
        let s = DeltaSums::of(&a, &b).stats();
        assert!((s.rel_l2 - 1.0).abs() < 1e-12 && (s.cosine - 1.0).abs() < 1e-12 && s.changed == 4);
        assert_eq!(DeltaSums::of(&z, &a).rel_l2(), 1.0);
    }
}
