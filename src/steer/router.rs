//! MoE router analytics: per layer expert share, selection entropy, top-k margin and
//! co-selection; agreement between two top-k gears, and whether the low gear's margin says
//! where the high gear pays (`GearSignal`); and the health verdict with training's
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
    /// Whether the low gear's own margin predicts where the high gear lowers the loss.
    /// `None` when no position has a next token to score (every document is one token).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub signal: Option<GearSignal>,
}

/// Shares of the positions tried by the upshift estimate.
pub const UPSHIFT_SHARES: [f64; 4] = [0.10, 0.25, 0.50, 0.75];

/// Does the low gear's top-k margin say where the high gear is worth its cost?
///
/// Both gears run the documents teacher-forced, each as its own forward pass. `gain` at a
/// position is the low gear's next-token cross-entropy minus the high gear's (nats; positive
/// where the high gear is better). The margin is the low gear's gap between its k-th and
/// (k+1)-th selection score: what a runtime policy cruising in the low gear can read from
/// the router before any expert runs.
///
/// These are estimates from two pure-gear passes. A live shift in the middle of a sequence
/// runs on a prefix (and a KV cache) made in the other gear, and that is not measured here.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GearSignal {
    /// Positions scored: those with a next token in their document.
    pub positions: u64,
    /// Mean next-token cross-entropy of each gear over those positions, nats.
    pub ce_low: f64,
    pub ce_high: f64,
    /// Mean gain (`ce_low - ce_high`): what the high gear buys per token.
    pub mean_gain: f64,
    /// Share of the positions where the high gear is strictly better.
    pub gain_rate: f64,
    /// Per layer, the Spearman rank correlation between the low gear's margin and the gain.
    /// Negative: narrow margins are where the high gear helps, so the margin is a usable
    /// signal. Near zero: it is not. `None` when either side is constant.
    pub per_layer_rank_corr: Vec<Option<f64>>,
    /// The same for the pooled margin: the mean over layers of each layer's margin divided
    /// by that layer's mean margin.
    pub pooled_rank_corr: Option<f64>,
    /// The estimate at each share of `UPSHIFT_SHARES`, narrowest pooled margins first.
    pub upshift: Vec<UpshiftRow>,
}

/// "Run the high gear at the `share` of positions with the narrowest pooled margin."
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct UpshiftRow {
    /// Share of the scored positions shifted up (a whole number of positions).
    pub share: f64,
    /// The pooled margin of the last position shifted: at or below it, shift up. `None`
    /// when the share rounds to no position.
    pub threshold: Option<f64>,
    /// Mean cross-entropy with the high gear's loss at the shifted positions and the low
    /// gear's at the rest.
    pub ce: f64,
    /// The same with as many positions chosen at random (in expectation).
    pub random_ce: f64,
    /// The same with as many positions chosen by the gain itself: the best any signal
    /// could do. A margin policy is worth building when `ce` sits well below `random_ce`.
    pub oracle_ce: f64,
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

/// One teacher-forced pass over the documents in one top-k gear.
struct GearPass {
    /// The selected experts in rank order, at `[position * n_layers + layer]`.
    selected: Vec<Vec<usize>>,
    /// The gap between the k-th and (k+1)-th selection score, indexed the same way (empty
    /// unless asked for).
    margins: Vec<f32>,
    /// Next-token cross-entropy per position, nats; `None` at a document's last token.
    ce: Vec<Option<f64>>,
}

/// Cross-entropy of `target` under `logits`, nats.
fn cross_entropy(logits: &[f32], target: u32) -> f64 {
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let z: f64 = logits.iter().map(|&x| (x as f64 - m).exp()).sum();
    m + z.ln() - logits[target as usize] as f64
}

fn gear_pass(model: &Arc<Model>, docs: &[Vec<u32>], quant: Quant, k: usize, margins: bool, cancel: &AtomicBool) -> Option<GearPass> {
    let nl = model.cfg.n_layers;
    let margins = margins && k < model.cfg.n_experts;
    let mut capture: Vec<Site> = (0..nl).map(Site::RouterTopK).collect();
    if margins {
        capture.extend((0..nl).map(Site::Router));
    }
    let mut s = session(model, quant, Some(k), Some(Probe::capture(capture)));
    let mut out = GearPass { selected: Vec::new(), margins: Vec::new(), ce: Vec::new() };
    for doc in docs {
        s.reset();
        let toks = clip(model, doc);
        for (i, &t) in toks.iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                return None;
            }
            let logits = s.step(t);
            out.ce.push(toks.get(i + 1).map(|&next| cross_entropy(logits, next)));
            let trace = s.take_trace();
            for l in 0..nl {
                let v = trace.get(Site::RouterTopK(l)).unwrap_or(&[]);
                out.selected.push(v[..v.len() / 2].iter().map(|&e| e as usize).collect());
                if margins {
                    let mut sc = selection_scores(model, l, trace.get(Site::Router(l)).unwrap_or(&[]));
                    sc.sort_by(|a, b| b.total_cmp(a));
                    out.margins.push(if sc.len() > k { sc[k - 1] - sc[k] } else { 0.0 });
                }
            }
        }
    }
    Some(out)
}

/// Ranks of `v` (1-based), ties sharing the mean of their ranks.
fn ranks(v: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|&a, &b| v[a].total_cmp(&v[b]));
    let mut r = vec![0f64; v.len()];
    let mut i = 0;
    while i < idx.len() {
        let mut j = i;
        while j + 1 < idx.len() && v[idx[j + 1]] == v[idx[i]] {
            j += 1;
        }
        let mean = (i + j) as f64 / 2.0 + 1.0;
        for &x in &idx[i..=j] {
            r[x] = mean;
        }
        i = j + 1;
    }
    r
}

/// Spearman rank correlation; `None` when there are fewer than two points or a side is
/// constant.
fn spearman(a: &[f64], b: &[f64]) -> Option<f64> {
    let n = a.len().min(b.len());
    if n < 2 {
        return None;
    }
    let (ra, rb) = (ranks(&a[..n]), ranks(&b[..n]));
    let mean = (n as f64 + 1.0) / 2.0;
    let (mut sab, mut saa, mut sbb) = (0f64, 0f64, 0f64);
    for (x, y) in ra.iter().zip(&rb) {
        sab += (x - mean) * (y - mean);
        saa += (x - mean) * (x - mean);
        sbb += (y - mean) * (y - mean);
    }
    (saa > 0.0 && sbb > 0.0).then(|| (sab / (saa * sbb).sqrt()).clamp(-1.0, 1.0))
}

/// `GearSignal` from the two passes (`low` made with margins). `None` when no position has
/// a next token.
fn gear_signal(low: &GearPass, high: &GearPass, nl: usize) -> Option<GearSignal> {
    // the scored positions: (index into the pass, low CE, high CE)
    let scored: Vec<(usize, f64, f64)> = low.ce.iter().zip(&high.ce).enumerate().filter_map(|(p, (a, b))| Some((p, (*a)?, (*b)?))).collect();
    let n = scored.len();
    if n == 0 || low.margins.len() != low.ce.len() * nl {
        return None;
    }
    let nf = n as f64;
    let gain: Vec<f64> = scored.iter().map(|&(_, a, b)| a - b).collect();
    let sum_low: f64 = scored.iter().map(|&(_, a, _)| a).sum();
    let sum_gain: f64 = gain.iter().sum();
    let margin = |p: usize, l: usize| low.margins[p * nl + l] as f64;
    let layer_mean: Vec<f64> = (0..nl).map(|l| scored.iter().map(|&(p, _, _)| margin(p, l)).sum::<f64>() / nf).collect();
    let live: Vec<usize> = (0..nl).filter(|&l| layer_mean[l] > 0.0).collect();
    let pooled: Vec<f64> = scored.iter().map(|&(p, _, _)| if live.is_empty() { 0.0 } else { live.iter().map(|&l| margin(p, l) / layer_mean[l]).sum::<f64>() / live.len() as f64 }).collect();
    let per_layer_rank_corr = (0..nl).map(|l| spearman(&scored.iter().map(|&(p, _, _)| margin(p, l)).collect::<Vec<_>>(), &gain)).collect();
    // narrowest pooled margin first; the gain itself, largest first, for the oracle
    let mut by_margin: Vec<usize> = (0..n).collect();
    by_margin.sort_by(|&a, &b| pooled[a].total_cmp(&pooled[b]));
    let mut by_gain = gain.clone();
    by_gain.sort_by(|a, b| b.total_cmp(a));
    let upshift = UPSHIFT_SHARES
        .iter()
        .map(|&share| {
            let m = ((share * nf).round() as usize).min(n);
            let taken: f64 = by_margin[..m].iter().map(|&i| gain[i]).sum();
            let best: f64 = by_gain[..m].iter().sum();
            UpshiftRow {
                share: m as f64 / nf,
                threshold: m.checked_sub(1).map(|last| pooled[by_margin[last]]),
                ce: (sum_low - taken) / nf,
                random_ce: (sum_low - sum_gain * (m as f64 / nf)) / nf,
                oracle_ce: (sum_low - best) / nf,
            }
        })
        .collect();
    Some(GearSignal {
        positions: n as u64,
        ce_low: sum_low / nf,
        ce_high: (sum_low - sum_gain) / nf,
        mean_gain: sum_gain / nf,
        gain_rate: gain.iter().filter(|&&g| g > 0.0).count() as f64 / nf,
        per_layer_rank_corr,
        pooled_rank_corr: spearman(&pooled, &gain),
        upshift,
    })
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
            let Some(low) = gear_pass(model, docs, spec.quant, a, true, cancel) else { return Ok(None) };
            let Some(high) = gear_pass(model, docs, spec.quant, b, false, cancel) else { return Ok(None) };
            let mut per_layer = vec![(0u64, 0u64); nl];
            let (mut subset, mut top1) = (0u64, 0u64);
            for (i, (lo_set, hi_set)) in low.selected.iter().zip(&high.selected).enumerate() {
                let is_subset = lo_set.iter().all(|e| hi_set.contains(e));
                subset += is_subset as u64;
                top1 += (lo_set.first() == hi_set.first()) as u64;
                per_layer[i % nl].0 += is_subset as u64;
                per_layer[i % nl].1 += 1;
            }
            let n = low.selected.len().max(1) as f64;
            Some(GearAgreement {
                k_low: a,
                k_high: b,
                subset_rate: subset as f64 / n,
                top1_same_rate: top1 as f64 / n,
                per_layer_subset_rate: per_layer.iter().map(|&(s, t)| if t > 0 { s as f64 / t as f64 } else { 0.0 }).collect(),
                signal: gear_signal(&low, &high, nl),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spearman_ranks_and_ties() {
        assert_eq!(ranks(&[10.0, 30.0, 20.0, 30.0]), vec![1.0, 3.5, 2.0, 3.5]);
        assert_eq!(spearman(&[1.0, 2.0, 3.0, 4.0], &[10.0, 20.0, 25.0, 90.0]), Some(1.0));
        assert_eq!(spearman(&[1.0, 2.0, 3.0, 4.0], &[9.0, 7.0, 2.0, 1.0]), Some(-1.0));
        assert_eq!(spearman(&[1.0, 1.0, 1.0], &[1.0, 2.0, 3.0]), None);
        assert_eq!(spearman(&[1.0], &[2.0]), None);
    }

    #[test]
    fn cross_entropy_of_a_uniform_row_is_ln_n() {
        assert!((cross_entropy(&[0.5; 8], 3) - (8f64).ln()).abs() < 1e-9);
        assert!(cross_entropy(&[0.0, 50.0], 1) < 1e-9);
    }

    /// Two positions per layer-less toy: the margin picks exactly the positions the high
    /// gear helps, so the margin policy equals the oracle and beats random.
    #[test]
    fn gear_signal_on_a_margin_that_knows() {
        // one layer, five tokens in one document (four scored), gains 2, 0, 1, 0
        let low = GearPass { selected: Vec::new(), margins: vec![0.1, 0.9, 0.2, 0.8, 0.5], ce: vec![Some(3.0), Some(1.0), Some(2.0), Some(1.0), None] };
        let high = GearPass { selected: Vec::new(), margins: Vec::new(), ce: vec![Some(1.0), Some(1.0), Some(1.0), Some(1.0), None] };
        let g = gear_signal(&low, &high, 1).unwrap();
        assert_eq!((g.positions, g.ce_low, g.ce_high, g.mean_gain, g.gain_rate), (4, 1.75, 1.0, 0.75, 0.5));
        assert!(g.pooled_rank_corr.unwrap() < -0.8 && g.per_layer_rank_corr[0] == g.pooled_rank_corr);
        let half = &g.upshift[2];
        assert_eq!((half.share, half.ce, half.oracle_ce, half.random_ce), (0.5, 1.0, 1.0, 1.375));
        assert_eq!(g.upshift[0].threshold, None, "10 % of four positions is none");
        // no next token anywhere: nothing to score
        let lone = GearPass { selected: Vec::new(), margins: vec![0.3], ce: vec![None] };
        assert!(gear_signal(&lone, &lone, 1).is_none());
    }
}
