//! MoE router analytics: per layer expert share, selection entropy, top-k margin and
//! co-selection; agreement between two top-k gears; and the health verdict with training's
//! bounds (`moe_health_report` in the reference: min share >= 0.03 and max share <= 0.30,
//! printed by the ablation as OK / COLLAPSE).

use super::{check_tokens, clip, session, Progress, Quant};
use crate::model::{Mixer, Model, Probe, Site};
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub const SCHEMA: &str = "lain-eval/moe-router/v1";
/// `healthy = lo >= 0.03 and hi <= 0.30` in the reference.
pub const MIN_SHARE: f64 = 0.03;
pub const MAX_SHARE: f64 = 0.30;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RouterSpec {
    #[serde(default = "d_quant")]
    pub quant: Quant,
    /// MoE top-k for the main pass (default: the model's own).
    #[serde(default)]
    pub top_k: Option<usize>,
    /// Two top-k gears whose selections are compared (dual-gear training alternates 2 and 4).
    #[serde(default = "d_gears")]
    pub gears: Option<[usize; 2]>,
}

fn d_quant() -> Quant {
    Quant::N64
}
fn d_gears() -> Option<[usize; 2]> {
    Some([2, 4])
}

impl Default for RouterSpec {
    fn default() -> Self {
        Self { quant: d_quant(), top_k: None, gears: d_gears() }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LayerRouter {
    pub layer: usize,
    /// Share of the selections per expert (sums to 1).
    pub share: Vec<f64>,
    /// Entropy of `share`, nats, and as a fraction of `ln(n_experts)`.
    pub selection_entropy: f64,
    pub entropy_ratio: f64,
    /// Mean gate weight per expert when selected.
    pub mean_gate: Vec<Option<f64>>,
    /// Mean gap between the k-th and (k+1)-th selection score (the scores top-k is taken
    /// over: logits + bias for a logit-bias router, probabilities + bias otherwise).
    pub topk_margin: Option<f64>,
    /// Share of positions whose margin is below 5 % of the layer's mean margin.
    pub near_tie_rate: Option<f64>,
    /// `coselection[a][b]`: share of positions at which experts a and b were both selected.
    pub coselection: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GearAgreement {
    pub k_low: usize,
    pub k_high: usize,
    /// Share of (layer, position) pairs where the low gear's experts are all among the
    /// high gear's. Each gear runs its own forward pass, so later layers see different
    /// residual streams.
    pub subset_rate: f64,
    /// Share where both gears rank the same expert first.
    pub top1_same_rate: f64,
    pub per_layer_subset_rate: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Health {
    pub min_share: f64,
    pub max_share: f64,
    pub healthy: bool,
    /// `OK` or `COLLAPSE`, as the ablation prints it.
    pub verdict: String,
    pub bounds: [f64; 2],
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RouterReport {
    pub schema: String,
    pub model_id: String,
    pub quant: String,
    pub exact: bool,
    pub sites: Vec<String>,
    pub top_k: usize,
    pub n_experts: usize,
    pub positions: u64,
    pub layers: Vec<LayerRouter>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gear_agreement: Option<GearAgreement>,
    pub health: Health,
}

/// The scores the engine takes top-k over, from the raw router logits.
fn selection_scores(model: &Model, layer: usize, raw: &[f32]) -> Vec<f32> {
    let Mixer::Moe(mo) = &model.layers[layer].mixer else { return raw.to_vec() };
    let mut sel: Vec<f32> = if mo.logit_bias {
        raw.to_vec()
    } else {
        let m = raw.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let e: Vec<f32> = raw.iter().map(|&x| (x - m).exp()).collect();
        let z: f32 = e.iter().sum();
        e.iter().map(|x| x / z).collect()
    };
    if let Some(b) = &mo.router_b {
        for (s, b) in sel.iter_mut().zip(b) {
            *s += b;
        }
    }
    sel
}

/// The selected experts (in rank order) at every (document, position, layer) for one top-k.
fn selections(model: &Arc<Model>, docs: &[Vec<u32>], quant: Quant, k: usize, cancel: &AtomicBool) -> Option<Vec<Vec<usize>>> {
    let nl = model.cfg.n_layers;
    let mut s = session(model, quant, Some(k), Some(Probe::capture((0..nl).map(Site::RouterTopK))));
    let mut out = Vec::new();
    for doc in docs {
        s.reset();
        for &t in clip(model, doc) {
            if cancel.load(Ordering::Relaxed) {
                return None;
            }
            s.step(t);
            let trace = s.take_trace();
            for l in 0..nl {
                let v = trace.get(Site::RouterTopK(l)).unwrap_or(&[]);
                out.push(v[..v.len() / 2].iter().map(|&e| e as usize).collect());
            }
        }
    }
    Some(out)
}

/// Runs the analytics over the documents. `Ok(None)` when cancelled.
pub fn run(model: &Arc<Model>, docs: &[Vec<u32>], spec: &RouterSpec, cancel: &AtomicBool, progress: &mut dyn FnMut(Progress)) -> Result<Option<RouterReport>> {
    let cfg = &model.cfg;
    if !cfg.is_moe() {
        bail!("{} is not a MoE model: it has no router", model.id);
    }
    check_tokens(model, docs, "document")?;
    let ne = cfg.n_experts;
    let k = spec.top_k.unwrap_or(model.native_top_k());
    if k == 0 || k > ne {
        bail!("top_k {k} out of range 1..={ne}");
    }
    if let Some([a, b]) = spec.gears {
        if a == 0 || b == 0 || a > ne || b > ne || a >= b {
            bail!("gears [{a}, {b}] must satisfy 1 <= low < high <= {ne}");
        }
    }
    let nl = cfg.n_layers;
    let mut capture: Vec<Site> = (0..nl).map(Site::Router).collect();
    capture.extend((0..nl).map(Site::RouterTopK));
    let mut s = session(model, spec.quant, Some(k), Some(Probe::capture(capture)));
    let total: usize = docs.iter().map(|d| clip(model, d).len()).sum();
    if total == 0 {
        bail!("no tokens to route");
    }
    let mut count = vec![vec![0u64; ne]; nl];
    let mut gate = vec![vec![0f64; ne]; nl];
    let mut co = vec![vec![vec![0u64; ne]; ne]; nl];
    let mut margins: Vec<Vec<f32>> = vec![Vec::new(); nl];
    let mut positions = 0u64;
    for doc in docs {
        s.reset();
        for &t in clip(model, doc) {
            if cancel.load(Ordering::Relaxed) {
                return Ok(None);
            }
            s.step(t);
            let trace = s.take_trace();
            positions += 1;
            for l in 0..nl {
                if let Some(v) = trace.get(Site::RouterTopK(l)) {
                    let kk = v.len() / 2;
                    let sel: Vec<usize> = v[..kk].iter().map(|&e| e as usize).collect();
                    for (j, &e) in sel.iter().enumerate() {
                        count[l][e] += 1;
                        gate[l][e] += v[kk + j] as f64;
                        for &f in &sel {
                            co[l][e][f] += 1;
                        }
                    }
                }
                if k < ne {
                    if let Some(raw) = trace.get(Site::Router(l)) {
                        let mut sc = selection_scores(model, l, raw);
                        sc.sort_by(|a, b| b.total_cmp(a));
                        margins[l].push(sc[k - 1] - sc[k]);
                    }
                }
            }
            if positions % 64 == 0 {
                progress(Progress { done: positions as usize, total, label: "routing".into() });
            }
        }
    }
    let mut layers = Vec::with_capacity(nl);
    let (mut lo, mut hi) = (f64::INFINITY, 0f64);
    for l in 0..nl {
        let tot: u64 = count[l].iter().sum();
        let share: Vec<f64> = count[l].iter().map(|&c| if tot > 0 { c as f64 / tot as f64 } else { 0.0 }).collect();
        let entropy: f64 = share.iter().filter(|&&p| p > 0.0).map(|&p| -p * p.ln()).sum();
        for &p in &share {
            lo = lo.min(p);
            hi = hi.max(p);
        }
        let mean_margin = (!margins[l].is_empty()).then(|| margins[l].iter().map(|&m| m as f64).sum::<f64>() / margins[l].len() as f64);
        layers.push(LayerRouter {
            layer: l,
            selection_entropy: entropy,
            entropy_ratio: if ne > 1 { entropy / (ne as f64).ln() } else { 0.0 },
            mean_gate: (0..ne).map(|e| (count[l][e] > 0).then(|| gate[l][e] / count[l][e] as f64)).collect(),
            topk_margin: mean_margin,
            near_tie_rate: mean_margin.map(|m| margins[l].iter().filter(|&&x| (x as f64) < 0.05 * m).count() as f64 / margins[l].len() as f64),
            coselection: co[l].iter().map(|row| row.iter().map(|&c| c as f64 / positions as f64).collect()).collect(),
            share,
        });
    }
    progress(Progress { done: total, total, label: "gears".into() });
    let gear_agreement = match spec.gears {
        Some([a, b]) => {
            let Some(low) = selections(model, docs, spec.quant, a, cancel) else { return Ok(None) };
            let Some(high) = selections(model, docs, spec.quant, b, cancel) else { return Ok(None) };
            let mut per_layer = vec![(0u64, 0u64); nl];
            let (mut subset, mut top1) = (0u64, 0u64);
            for (i, (lo_set, hi_set)) in low.iter().zip(&high).enumerate() {
                let is_subset = lo_set.iter().all(|e| hi_set.contains(e));
                subset += is_subset as u64;
                top1 += (lo_set.first() == hi_set.first()) as u64;
                per_layer[i % nl].0 += is_subset as u64;
                per_layer[i % nl].1 += 1;
            }
            let n = low.len().max(1) as f64;
            Some(GearAgreement {
                k_low: a,
                k_high: b,
                subset_rate: subset as f64 / n,
                top1_same_rate: top1 as f64 / n,
                per_layer_subset_rate: per_layer.iter().map(|&(s, t)| if t > 0 { s as f64 / t as f64 } else { 0.0 }).collect(),
            })
        }
        None => None,
    };
    let healthy = lo >= MIN_SHARE && hi <= MAX_SHARE;
    let mut sites: Vec<String> = (0..nl).map(|l| super::site_name(Site::Router(l))).collect();
    sites.extend((0..nl).map(|l| super::site_name(Site::RouterTopK(l))));
    Ok(Some(RouterReport {
        schema: SCHEMA.into(),
        model_id: model.id.clone(),
        quant: spec.quant.label().into(),
        exact: spec.quant.exact(),
        sites,
        top_k: k,
        n_experts: ne,
        positions,
        layers,
        gear_agreement,
        health: Health { min_share: lo, max_share: hi, healthy, verdict: if healthy { "OK".into() } else { "COLLAPSE".into() }, bounds: [MIN_SHARE, MAX_SHARE] },
    }))
}
