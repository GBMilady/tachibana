//! Generalized multi-adapter `LoraAdapter` trait, HuggingFace PEFT safetensors loader
//! (`PeftAdapter`), multi-adapter `AdapterStack`, and `merge_into_weight` utility.

use crate::blas::gemv;
use crate::lora::Adapter as LnlrAdapter;
use crate::tensor::{SafeTensorsArchive, WeightTensor};
use anyhow::{anyhow, bail, Context, Result};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

/// Canonical target aliases bridging LNLR (`q,k,v,o,w1,w2,w3`) and HuggingFace PEFT
/// (`q_proj,k_proj,v_proj,o_proj,gate_proj,down_proj,up_proj`).
pub fn lnlr_target_index(target: &str) -> Option<usize> {
    match target {
        "q" | "q_proj" | "wq" => Some(0),
        "k" | "k_proj" | "wk" => Some(1),
        "v" | "v_proj" | "wv" => Some(2),
        "o" | "o_proj" | "wo" => Some(3),
        "w1" | "gate_proj" => Some(4),
        "w2" | "down_proj" => Some(5),
        "w3" | "up_proj" => Some(6),
        _ => None,
    }
}

/// Architecture-agnostic LoRA adapter contract supporting both Cart-LoRA (`LNLR`) and
/// HuggingFace PEFT (`adapter_model.safetensors`).
pub trait LoraAdapter: Send + Sync {
    fn name(&self) -> &str;
    fn rank(&self) -> usize;
    fn alpha(&self) -> f32;

    /// Computes `(alpha / rank) * scale * B (A x)` for `(layer, target)` if present.
    fn layer_delta(&self, layer: usize, target: &str, x: &[f32], out_dim: usize, scale: f32) -> Option<Vec<f32>>;

    /// Optional raw `(A [rank x in], B [out x rank], rank, in_dim, out_dim)` matrices for
    /// offline or runtime weight merging (`merge_into_weight`).
    fn layer_matrices(&self, _layer: usize, _target: &str) -> Option<(&[f32], &[f32], usize, usize, usize)> {
        None
    }

    /// Effective unscaled gain for `(layer, target)` (defaults to `alpha / rank`; overridden
    /// by `PeftAdapter` for `use_rslora` and `alpha_pattern`).
    fn layer_gain(&self, _layer: usize, _target: &str) -> f32 {
        self.alpha() / self.rank().max(1) as f32
    }

    fn resident_bytes(&self) -> usize;
}

impl LoraAdapter for LnlrAdapter {
    fn name(&self) -> &str {
        &self.name
    }
    fn rank(&self) -> usize {
        self.rank
    }
    fn alpha(&self) -> f32 {
        self.alpha
    }
    fn layer_delta(&self, layer: usize, target: &str, x: &[f32], out_dim: usize, scale: f32) -> Option<Vec<f32>> {
        let idx = lnlr_target_index(target)?;
        LnlrAdapter::delta(self, layer, idx, x, out_dim, scale)
    }
    fn layer_matrices(&self, layer: usize, target: &str) -> Option<(&[f32], &[f32], usize, usize, usize)> {
        let idx = lnlr_target_index(target)?;
        LnlrAdapter::layer_matrices_with_dims(self, layer, idx)
    }
    fn resident_bytes(&self) -> usize {
        LnlrAdapter::resident_bytes(self)
    }
}

#[derive(Debug, Clone)]
struct PeftPair {
    a: Vec<f32>, // [rank, in_dim]
    b: Vec<f32>, // [out_dim, rank]
    rank: usize,
    in_dim: usize,
    out_dim: usize,
    gain: f32,
    gain_rule: String,
}

#[derive(Debug, Deserialize)]
struct PeftConfigJson {
    #[serde(default)]
    r: usize,
    #[serde(default)]
    lora_alpha: f32,
    #[serde(default)]
    use_rslora: bool,
    #[serde(default)]
    use_dora: bool,
    #[serde(default)]
    alpha_pattern: BTreeMap<String, f32>,
    #[serde(default)]
    rank_pattern: BTreeMap<String, usize>,
}

fn pattern_lookup<T: Copy>(map: &BTreeMap<String, T>, layer: usize, target: &str) -> Option<T> {
    let scoped = format!("layers.{layer}.{target}");
    if let Some(&v) = map.get(&scoped) {
        return Some(v);
    }
    if let Some(&v) = map.get(target) {
        return Some(v);
    }
    // Suffix match for HF module keys such as `self_attn.q_proj` or `mlp.down_proj`.
    map.iter()
        .find(|(k, _)| k.ends_with(&format!(".{target}")) || k.as_str() == target)
        .map(|(_, &v)| v)
}

fn compute_peft_gain(alpha: f32, rank: usize, use_rslora: bool) -> (f32, &'static str) {
    if use_rslora {
        (alpha / (rank as f32).sqrt(), "rslora:alpha/sqrt(r)")
    } else {
        (alpha / rank as f32, "lora:alpha/r")
    }
}

/// Parses `(layer_idx, target_name, is_a)` from a PEFT / safetensors LoRA key.
/// Supports HF `base_model.model.model.layers.{L}.self_attn.{proj}.lora_A.weight`,
/// `layers.{L}.attn.{proj}.lora_A.weight`, and MoE expert keys (`experts.{E}.{proj}`).
fn parse_peft_key(key: &str) -> Option<(usize, String, bool)> {
    let is_a = if key.contains(".lora_A.") || key.ends_with(".lora_A") {
        true
    } else if key.contains(".lora_B.") || key.ends_with(".lora_B") {
        false
    } else {
        return None;
    };
    let parts: Vec<&str> = key.split('.').collect();
    let layers_pos = parts.iter().position(|&p| p == "layers" || p == "h" || p == "blocks")?;
    let layer: usize = parts.get(layers_pos + 1)?.parse().ok()?;
    let lora_pos = parts.iter().position(|&p| p == "lora_A" || p == "lora_B")?;
    if lora_pos <= layers_pos + 1 {
        return None;
    }
    // Preserve expert index if present (e.g. `experts.3.w1` or `experts.3.gate_proj`), else leaf module name.
    let target = if let Some(exp_pos) = parts[layers_pos + 2..lora_pos].iter().position(|&p| p == "experts") {
        let abs = layers_pos + 2 + exp_pos;
        parts[abs..lora_pos].join(".")
    } else {
        parts[lora_pos - 1].to_string()
    };
    Some((layer, target, is_a))
}

/// HuggingFace PEFT LoRA adapter (`adapter_config.json` + `adapter_model.safetensors`) with
/// arbitrary layer count, rank, and target names (`q_proj`, `gate_proj`, MoE experts, etc.).
#[derive(Debug, Clone)]
pub struct PeftAdapter {
    pub name: String,
    pub rank: usize,
    pub alpha: f32,
    pub use_rslora: bool,
    pairs: BTreeMap<(usize, String), PeftPair>,
}

impl PeftAdapter {
    /// Loads a PEFT adapter directory (`adapter_config.json` + `adapter_model.safetensors`)
    /// or a standalone safetensors file (with explicit `alpha`).
    ///
    /// Honors `use_rslora`, `alpha_pattern`, and `rank_pattern`, and explicitly refuses
    /// `use_dora: true` (weight-decomposed DoRA requires base-weight magnitude renormalization
    /// that factored `B·A` analysis cannot silently approximate).
    pub fn load(dir: &Path) -> Result<Self> {
        let (cfg_path, weights_path, name) = if dir.is_dir() {
            let n = dir.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "peft".into());
            (dir.join("adapter_config.json"), dir.join("adapter_model.safetensors"), n)
        } else {
            let n = dir.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "peft".into());
            let parent = dir.parent().unwrap_or_else(|| Path::new("."));
            (parent.join("adapter_config.json"), dir.to_path_buf(), n)
        };
        let (mut rank, mut alpha, use_rslora, alpha_pattern, rank_pattern) = if cfg_path.is_file() {
            let raw = std::fs::read_to_string(&cfg_path).with_context(|| format!("reading {}", cfg_path.display()))?;
            let cfg: PeftConfigJson = serde_json::from_str(&raw).with_context(|| format!("parsing {}", cfg_path.display()))?;
            if cfg.use_dora {
                bail!(
                    "PEFT adapter {:?} sets `use_dora: true` (DoRA magnitude vectors require base-weight renormalization and are not supported as plain low-rank LoRA)",
                    cfg_path.display()
                );
            }
            (cfg.r, cfg.lora_alpha, cfg.use_rslora, cfg.alpha_pattern, cfg.rank_pattern)
        } else {
            (0, 0.0, false, BTreeMap::new(), BTreeMap::new())
        };

        let archive = SafeTensorsArchive::open(&weights_path)?;
        let mut a_map: BTreeMap<(usize, String), (Vec<f32>, usize, usize)> = BTreeMap::new();
        let mut b_map: BTreeMap<(usize, String), (Vec<f32>, usize, usize)> = BTreeMap::new();
        let names: Vec<String> = archive.tensor_names().map(String::from).collect();
        for key in &names {
            if key.contains(".lora_magnitude_vector") {
                bail!("PEFT adapter contains DoRA tensor {key:?}; DoRA adapters are explicitly refused");
            }
        }
        for key in names {
            let Some((layer, target, is_a)) = parse_peft_key(&key) else { continue };
            let meta = archive.tensor_meta(&key).ok_or_else(|| anyhow!("missing {key}"))?;
            if meta.shape.len() != 2 {
                bail!("PEFT tensor {key} expected 2D, got {:?}", meta.shape);
            }
            let vals = archive.load_f32_vec(&key)?;
            if is_a {
                a_map.insert((layer, target), (vals, meta.shape[0], meta.shape[1]));
            } else {
                b_map.insert((layer, target), (vals, meta.shape[0], meta.shape[1]));
            }
        }

        let mut pairs = BTreeMap::new();
        for (k, (a, r_a, in_dim)) in a_map {
            let Some((b, out_dim, r_b)) = b_map.remove(&k) else {
                bail!("PEFT adapter missing lora_B for layer {} target {}", k.0, k.1);
            };
            if r_a != r_b || r_a == 0 {
                bail!("PEFT rank mismatch for layer {} target {}: A={r_a}, B={r_b}", k.0, k.1);
            }
            if let Some(expected_r) = pattern_lookup(&rank_pattern, k.0, &k.1) {
                if expected_r != r_a {
                    bail!(
                        "PEFT rank_pattern expected rank {expected_r} for layer {} target {}, found {r_a}",
                        k.0,
                        k.1
                    );
                }
            }
            if rank == 0 {
                rank = r_a;
            }
            if alpha == 0.0 {
                alpha = r_a as f32;
            }
            let eff_alpha = pattern_lookup(&alpha_pattern, k.0, &k.1).unwrap_or(alpha);
            let (gain, rule) = compute_peft_gain(eff_alpha, r_a, use_rslora);
            pairs.insert(
                k,
                PeftPair {
                    a,
                    b,
                    rank: r_a,
                    in_dim,
                    out_dim,
                    gain,
                    gain_rule: rule.to_string(),
                },
            );
        }
        if pairs.is_empty() {
            bail!("no LoRA A/B pairs found in {}", weights_path.display());
        }
        Ok(Self { name, rank, alpha, use_rslora, pairs })
    }

    /// Constructs a PEFT adapter directly in memory (for tests and programmatic steering/adapters).
    pub fn from_pairs(name: impl Into<String>, rank: usize, alpha: f32, entries: Vec<(usize, String, Vec<f32>, Vec<f32>, usize, usize)>) -> Result<Self> {
        Self::from_pairs_with_rslora(name, rank, alpha, false, entries)
    }

    /// Constructs a PEFT adapter directly in memory with explicit `use_rslora` scaling.
    pub fn from_pairs_with_rslora(
        name: impl Into<String>,
        rank: usize,
        alpha: f32,
        use_rslora: bool,
        entries: Vec<(usize, String, Vec<f32>, Vec<f32>, usize, usize)>,
    ) -> Result<Self> {
        if rank == 0 {
            bail!("PEFT adapter rank must be >= 1");
        }
        let mut pairs = BTreeMap::new();
        for (layer, target, a, b, in_dim, out_dim) in entries {
            if a.len() != rank * in_dim || b.len() != out_dim * rank {
                bail!("PEFT matrix shape mismatch at layer {layer} {target}");
            }
            let (gain, rule) = compute_peft_gain(alpha, rank, use_rslora);
            pairs.insert(
                (layer, target),
                PeftPair {
                    a,
                    b,
                    rank,
                    in_dim,
                    out_dim,
                    gain,
                    gain_rule: rule.to_string(),
                },
            );
        }
        Ok(Self { name: name.into(), rank, alpha, use_rslora, pairs })
    }

    /// Iterates every `(layer, target, A, B, rank, in_dim, out_dim, gain, gain_rule)` entry in canonical order.
    pub fn iter_pairs(&self) -> impl Iterator<Item = (usize, &str, &[f32], &[f32], usize, usize, usize, f32, &str)> {
        self.pairs.iter().map(|((l, t), p)| {
            (*l, t.as_str(), p.a.as_slice(), p.b.as_slice(), p.rank, p.in_dim, p.out_dim, p.gain, p.gain_rule.as_str())
        })
    }

    /// Effective unscaled gain for `(layer, target)`, honoring `use_rslora` and `alpha_pattern`.
    pub fn pair_gain(&self, layer: usize, target: &str) -> Option<(f32, &str)> {
        let p = self.find_pair(layer, target)?;
        Some((p.gain, p.gain_rule.as_str()))
    }

    fn find_pair(&self, layer: usize, target: &str) -> Option<&PeftPair> {
        if let Some(p) = self.pairs.get(&(layer, target.to_string())) {
            return Some(p);
        }
        // Fallback alias matching between LNLR (`q`/`w1`) and HF (`q_proj`/`gate_proj`).
        let aliases: &[&str] = match target {
            "q" | "q_proj" | "wq" => &["q_proj", "q", "wq"],
            "k" | "k_proj" | "wk" => &["k_proj", "k", "wk"],
            "v" | "v_proj" | "wv" => &["v_proj", "v", "wv"],
            "o" | "o_proj" | "wo" => &["o_proj", "o", "wo"],
            "w1" | "gate_proj" => &["gate_proj", "w1"],
            "w2" | "down_proj" => &["down_proj", "w2"],
            "w3" | "up_proj" => &["up_proj", "w3"],
            _ => return None,
        };
        aliases.iter().find_map(|&a| self.pairs.get(&(layer, a.to_string())))
    }
}

impl LoraAdapter for PeftAdapter {
    fn name(&self) -> &str {
        &self.name
    }
    fn rank(&self) -> usize {
        self.rank
    }
    fn alpha(&self) -> f32 {
        self.alpha
    }
    fn layer_delta(&self, layer: usize, target: &str, x: &[f32], out_dim: usize, scale: f32) -> Option<Vec<f32>> {
        if scale == 0.0 {
            return None;
        }
        let p = self.find_pair(layer, target)?;
        if x.len() != p.in_dim || out_dim != p.out_dim {
            return None;
        }
        let mut h = vec![0f32; p.rank];
        gemv(&p.a, p.rank, p.in_dim, x, &mut h);
        let mut out = vec![0f32; p.out_dim];
        gemv(&p.b, p.out_dim, p.rank, &h, &mut out);
        let gain = p.gain * scale;
        for v in &mut out {
            *v *= gain;
        }
        Some(out)
    }

    fn layer_matrices(&self, layer: usize, target: &str) -> Option<(&[f32], &[f32], usize, usize, usize)> {
        let p = self.find_pair(layer, target)?;
        Some((&p.a, &p.b, p.rank, p.in_dim, p.out_dim))
    }

    fn layer_gain(&self, layer: usize, target: &str) -> f32 {
        self.find_pair(layer, target)
            .map(|p| p.gain)
            .unwrap_or_else(|| self.alpha / self.rank.max(1) as f32)
    }

    fn resident_bytes(&self) -> usize {
        self.pairs.values().map(|p| (p.a.len() + p.b.len()) * 4).sum()
    }
}

/// Ordered stack of zero or more active LoRA adapters with independent runtime scales.
#[derive(Clone, Default)]
pub struct AdapterStack {
    entries: Vec<(Arc<dyn LoraAdapter>, f32)>,
}

impl AdapterStack {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, adapter: Arc<dyn LoraAdapter>, scale: f32) {
        self.entries.push((adapter, scale));
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn entries(&self) -> &[(Arc<dyn LoraAdapter>, f32)] {
        &self.entries
    }

    pub fn set_scale(&mut self, index: usize, scale: f32) -> bool {
        if let Some((_, s)) = self.entries.get_mut(index) {
            *s = scale;
            true
        } else {
            false
        }
    }

    /// Accumulates every active adapter's delta into `out` (`[out_dim]`).
    pub fn apply_delta(&self, layer: usize, target: &str, x: &[f32], out: &mut [f32]) {
        for (adapter, scale) in &self.entries {
            if let Some(delta) = adapter.layer_delta(layer, target, x, out.len(), *scale) {
                for (o, d) in out.iter_mut().zip(&delta) {
                    if *d != 0.0 {
                        *o += d;
                    }
                }
            }
        }
    }

    /// Merges all stack adapters targeting `(layer, target)` directly into `base` (`W + sum gain * B A`),
    /// producing a zero-runtime-overhead `F32` [`WeightTensor`].
    pub fn merge_into_weight(&self, layer: usize, target: &str, base: &WeightTensor) -> Result<WeightTensor> {
        let mut w = base.to_f32_vec();
        let (rows, cols) = (base.rows, base.cols);
        for (adapter, scale) in &self.entries {
            if *scale == 0.0 {
                continue;
            }
            if let Some((a, b, rank, in_dim, out_dim)) = adapter.layer_matrices(layer, target) {
                if in_dim != cols || out_dim != rows {
                    bail!("adapter {} shape [{out_dim}x{in_dim}] != weight [{rows}x{cols}]", adapter.name());
                }
                let gain = adapter.layer_gain(layer, target) * *scale;
                for r in 0..rows {
                    for c in 0..cols {
                        let mut acc = 0f32;
                        for k in 0..rank {
                            acc += b[r * rank + k] * a[k * cols + c];
                        }
                        w[r * cols + c] += gain * acc;
                    }
                }
            }
        }
        WeightTensor::from_f32_vec(w, rows, cols).map(|wt| wt.with_scales(base.scale_in.clone(), base.scale_out.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::default_backend;
    use crate::capabilities::ExecutionPolicy;
    use crate::quant_kernels::matvec_tensor;

    #[test]
    fn multi_adapter_stack_matches_merged_weight() {
        let (rows, cols, rank) = (6, 8, 2);
        let base_w: Vec<f32> = (0..rows * cols).map(|i| (i as f32) * 0.05 - 0.3).collect();
        let base = WeightTensor::from_f32_vec(base_w, rows, cols).unwrap();

        let a1: Vec<f32> = (0..rank * cols).map(|i| ((i + 1) as f32) * 0.1).collect();
        let b1: Vec<f32> = (0..rows * rank).map(|i| ((i + 2) as f32) * 0.05).collect();
        let a2: Vec<f32> = (0..rank * cols).map(|i| -((i + 3) as f32) * 0.07).collect();
        let b2: Vec<f32> = (0..rows * rank).map(|i| ((i + 1) as f32) * 0.08).collect();

        let p1 = Arc::new(PeftAdapter::from_pairs("a1", rank, 4.0, vec![(0, "q_proj".into(), a1, b1, cols, rows)]).unwrap());
        let p2 = Arc::new(PeftAdapter::from_pairs("a2", rank, 2.0, vec![(0, "q_proj".into(), a2, b2, cols, rows)]).unwrap());

        let mut stack = AdapterStack::new();
        stack.push(p1, 0.75);
        stack.push(p2, 1.25);

        let x: Vec<f32> = (0..cols).map(|i| (i as f32 - 3.5) * 0.25).collect();
        let backend = default_backend();
        let mut sbuf = Vec::new();

        // Runtime stacked application
        let mut y_stack = vec![0f32; rows];
        matvec_tensor(backend.as_ref(), &base, &x, &mut y_stack, ExecutionPolicy::Fast, &mut sbuf);
        stack.apply_delta(0, "q_proj", &x, &mut y_stack);

        // Merged weight application
        let merged = stack.merge_into_weight(0, "q_proj", &base).unwrap();
        let mut y_merged = vec![0f32; rows];
        matvec_tensor(backend.as_ref(), &merged, &x, &mut y_merged, ExecutionPolicy::Fast, &mut sbuf);

        for (a, b) in y_stack.iter().zip(&y_merged) {
            assert!((a - b).abs() < 1e-5, "stack {a} vs merged {b}");
        }
    }

    #[test]
    fn peft_from_pairs_rejects_zero_rank() {
        assert!(PeftAdapter::from_pairs("bad", 0, 1.0, vec![]).is_err());
    }
}
