//! Which hidden units and MoE experts fire for a set of positions: streaming per-unit
//! statistics over every hidden site, for a selected group of positions ("in") against the
//! rest or a contrast set ("out").

use super::{block_of, check_tokens, clip, gain_of, hidden_sites, session, site_name, target_of, ClassOn, Progress, Quant, Target, TokenClass};
use crate::model::{Model, Probe, Site};
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub const SCHEMA: &str = "lain-eval/steer-find/v1";

/// Which positions form the "in" group.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Selector {
    /// Every position is "in". With a contrast set, that set is "out"; without one there is
    /// no "out" group and no selectivity.
    All,
    /// Positions whose current (or next) token is in the class are "in", the rest "out".
    Class {
        class: TokenClass,
        #[serde(default)]
        on: ClassOn,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FindSpec {
    #[serde(default = "d_quant")]
    pub quant: Quant,
    /// MoE top-k override.
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default = "d_selector")]
    pub selector: Selector,
    /// Restrict to these layers.
    #[serde(default)]
    pub layers: Option<Vec<usize>>,
    /// Units returned, ranked by |selectivity| (by mean when there is no "out" group).
    #[serde(default = "d_units")]
    pub top_units: usize,
    /// Highest-activating positions kept per unit.
    #[serde(default = "d_examples")]
    pub top_examples: usize,
}

fn d_quant() -> Quant {
    Quant::Fp32
}
fn d_selector() -> Selector {
    Selector::All
}
fn d_units() -> usize {
    32
}
fn d_examples() -> usize {
    3
}

impl Default for FindSpec {
    fn default() -> Self {
        Self { quant: d_quant(), top_k: None, selector: d_selector(), layers: None, top_units: d_units(), top_examples: d_examples() }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Example {
    /// Index into the documents; contrast documents follow the main ones.
    pub doc: usize,
    pub pos: usize,
    pub token: u32,
    pub act: f32,
    /// The position was in the "in" group.
    pub selected: bool,
}

/// Per-unit sums for one hidden site. Index 0 is the "in" group, 1 the "out" group.
#[derive(Debug, Clone)]
pub struct SiteStats {
    pub site: Site,
    /// Positions at which the site was visited (a routed expert only where it ran).
    pub n: [u64; 2],
    pub sum: Vec<[f64; 2]>,
    pub sum_sq: Vec<[f64; 2]>,
    /// Positions with activation > 0.
    pub active: Vec<[u64; 2]>,
    pub max: Vec<f32>,
    pub examples: Vec<Vec<Example>>,
    /// Block-sparse sites: positions at which each block had any unit > 0.
    pub block_alive: Vec<u64>,
    pub block: usize,
}

impl SiteStats {
    fn new(site: Site, width: usize, block: usize) -> Self {
        Self {
            site,
            n: [0; 2],
            sum: vec![[0.0; 2]; width],
            sum_sq: vec![[0.0; 2]; width],
            active: vec![[0; 2]; width],
            max: vec![f32::NEG_INFINITY; width],
            examples: vec![Vec::new(); width],
            block_alive: if block > 0 { vec![0; width / block] } else { Vec::new() },
            block,
        }
    }

    pub fn width(&self) -> usize {
        self.sum.len()
    }
    pub fn mean(&self, unit: usize, group: usize) -> Option<f64> {
        (self.n[group] > 0).then(|| self.sum[unit][group] / self.n[group] as f64)
    }
    pub fn freq(&self, unit: usize, group: usize) -> Option<f64> {
        (self.n[group] > 0).then(|| self.active[unit][group] as f64 / self.n[group] as f64)
    }
    fn var(&self, unit: usize, group: usize) -> Option<f64> {
        let n = self.n[group] as f64;
        (n > 1.0).then(|| ((self.sum_sq[unit][group] - self.sum[unit][group] * self.sum[unit][group] / n) / (n - 1.0)).max(0.0))
    }
    /// Difference of means over the pooled standard deviation.
    pub fn selectivity(&self, unit: usize) -> Option<f64> {
        let (mi, mo) = (self.mean(unit, 0)?, self.mean(unit, 1)?);
        let (vi, vo) = (self.var(unit, 0)?, self.var(unit, 1)?);
        let (ni, no) = (self.n[0] as f64, self.n[1] as f64);
        let pooled = (((ni - 1.0) * vi + (no - 1.0) * vo) / (ni + no - 2.0)).sqrt();
        Some(if pooled > 0.0 { (mi - mo) / pooled } else if mi == mo { 0.0 } else { f64::INFINITY * (mi - mo).signum() })
    }

    fn add(&mut self, act: &[f32], group: usize, ex: &Example, keep: usize) {
        self.n[group] += 1;
        for (u, &a) in act.iter().enumerate() {
            let a64 = a as f64;
            self.sum[u][group] += a64;
            self.sum_sq[u][group] += a64 * a64;
            self.active[u][group] += (a > 0.0) as u64;
            if a > self.max[u] {
                self.max[u] = a;
            }
            if keep > 0 && a > 0.0 {
                let list = &mut self.examples[u];
                if list.len() < keep || a > list[list.len() - 1].act {
                    let at = list.iter().position(|e| a > e.act).unwrap_or(list.len());
                    list.insert(at, Example { act: a, ..ex.clone() });
                    list.truncate(keep);
                }
            }
        }
        if self.block > 0 {
            for (b, blk) in act.chunks_exact(self.block).enumerate() {
                self.block_alive[b] += blk.iter().any(|&v| v > 0.0) as u64;
            }
        }
    }
}

/// Router selections of one layer, per group.
#[derive(Debug, Clone, Default)]
pub struct ExpertAcc {
    pub selections: Vec<[u64; 2]>,
    pub gate_sum: Vec<f64>,
    pub positions: [u64; 2],
    pub k: usize,
}

/// Everything `run` ranks: per-site sums and router selections.
#[derive(Debug, Clone)]
pub struct Collected {
    pub sites: Vec<SiteStats>,
    /// Per layer; empty for a dense model.
    pub experts: Vec<ExpertAcc>,
    pub positions: [u64; 2],
}

/// Steps every document and accumulates the statistics. `contrast` documents are all "out".
pub fn collect(model: &Arc<Model>, docs: &[Vec<u32>], contrast: Option<&[Vec<u32>]>, spec: &FindSpec, cancel: &AtomicBool, progress: &mut dyn FnMut(Progress)) -> Result<Option<Collected>> {
    check_tokens(model, docs, "document")?;
    if let Some(c) = contrast {
        check_tokens(model, c, "contrast document")?;
        if spec.selector != Selector::All {
            bail!("a contrast set goes with `selector: all`; a class selector splits the documents themselves");
        }
    }
    let cfg = &model.cfg;
    if let Some(ls) = &spec.layers {
        if let Some(&l) = ls.iter().find(|&&l| l >= cfg.n_layers) {
            bail!("layer {l} out of range (model has {} layers)", cfg.n_layers);
        }
    }
    let want_layer = |l: usize| spec.layers.as_ref().map(|v| v.contains(&l)).unwrap_or(true);
    let sites: Vec<Site> = hidden_sites(model).into_iter().filter(|s| want_layer(s.layer().unwrap_or(0))).collect();
    let mut stats: Vec<SiteStats> = sites.iter().map(|&s| SiteStats::new(s, model.hidden_width(s).unwrap_or(0), block_of(model, s).unwrap_or(0))).collect();
    let moe = cfg.is_moe();
    let mut experts: Vec<ExpertAcc> = if moe {
        (0..cfg.n_layers).map(|_| ExpertAcc { selections: vec![[0; 2]; cfg.n_experts], gate_sum: vec![0.0; cfg.n_experts], positions: [0; 2], k: 0 }).collect()
    } else {
        Vec::new()
    };
    let mut capture = sites.clone();
    if moe {
        capture.extend((0..cfg.n_layers).map(Site::RouterTopK));
    }
    let gains: Vec<Option<Vec<f32>>> = sites.iter().map(|&s| gain_of(model, s).map(|g| g.to_vec())).collect();
    let mut s = session(model, spec.quant, spec.top_k, Some(Probe::capture(capture)));
    let total: usize = docs.iter().chain(contrast.unwrap_or(&[]).iter()).map(|d| clip(model, d).len()).sum();
    let mut done = 0usize;
    let mut positions = [0u64; 2];
    let mut scaled = Vec::new();
    let all_docs = docs.iter().map(|d| (d, false)).chain(contrast.unwrap_or(&[]).iter().map(|d| (d, true)));
    for (di, (doc, is_contrast)) in all_docs.enumerate() {
        let toks = clip(model, doc);
        s.reset();
        for (pos, &t) in toks.iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                return Ok(None);
            }
            s.step(t);
            let trace = s.take_trace();
            let selected = match (&spec.selector, is_contrast) {
                (_, true) => false,
                (Selector::All, false) => true,
                (Selector::Class { class, on: ClassOn::Current }, false) => class.contains(t),
                (Selector::Class { class, on: ClassOn::Next }, false) => toks.get(pos + 1).map(|&n| class.contains(n)).unwrap_or(false),
            };
            let group = if selected { 0 } else { 1 };
            positions[group] += 1;
            let ex = Example { doc: di, pos, token: t, act: 0.0, selected };
            for (site, act) in &trace.sites {
                if let Site::RouterTopK(l) = *site {
                    let k = act.len() / 2;
                    let acc = &mut experts[l];
                    acc.k = k;
                    acc.positions[group] += 1;
                    for j in 0..k {
                        let e = act[j] as usize;
                        acc.selections[e][group] += 1;
                        acc.gate_sum[e] += act[k + j] as f64;
                    }
                    continue;
                }
                let Some(i) = sites.iter().position(|x| x == site) else { continue };
                // report the value multiplied into W2: the site sits before expert_gain
                let act = match &gains[i] {
                    Some(g) => {
                        scaled.clear();
                        scaled.extend(act.iter().zip(g).map(|(a, g)| a * g));
                        &scaled[..]
                    }
                    None => &act[..],
                };
                stats[i].add(act, group, &ex, spec.top_examples);
            }
            done += 1;
            if done % 64 == 0 {
                progress(Progress { done, total, label: format!("document {di}") });
            }
        }
    }
    progress(Progress { done, total, label: "done".into() });
    Ok(Some(Collected { sites: stats, experts, positions }))
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct UnitStat {
    pub site: String,
    pub layer: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expert: Option<usize>,
    pub target: Target,
    pub index: usize,
    pub mean_in: Option<f64>,
    pub mean_out: Option<f64>,
    pub freq_in: Option<f64>,
    pub freq_out: Option<f64>,
    pub selectivity: Option<f64>,
    pub max: f32,
    /// Positions the statistics were taken over, per group.
    pub n_in: u64,
    pub n_out: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub block: Option<usize>,
    /// Share of visited positions at which the unit's block had any unit > 0 after the
    /// top-K cap (a surviving block whose units are all zero counts as not surviving).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub block_survival: Option<f64>,
    pub top_examples: Vec<Example>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DeadUnits {
    pub layer: usize,
    /// Units that never fired at any visited position.
    pub count: usize,
    /// Units of the layer's hidden sites that were visited at least once.
    pub of: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ExpertStat {
    pub layer: usize,
    pub expert: usize,
    /// Share of the selections in each group (`selections / (positions * k)`).
    pub share_in: Option<f64>,
    pub share_out: Option<f64>,
    /// Mean gate weight when selected.
    pub mean_gate: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct FindReport {
    pub schema: String,
    pub model_id: String,
    pub quant: String,
    pub exact: bool,
    pub sites: Vec<String>,
    pub selector: Selector,
    pub contrast: bool,
    pub positions_in: u64,
    pub positions_out: u64,
    /// What `act`, the means and `max` are: the value multiplied into `W2`.
    pub activation: String,
    pub ranked_by: String,
    pub units: Vec<UnitStat>,
    pub dead: Vec<DeadUnits>,
    pub experts: Vec<ExpertStat>,
}

fn unit_stat(model: &Model, st: &SiteStats, u: usize) -> UnitStat {
    let (target, expert) = target_of(model, st.site);
    let visited = st.n[0] + st.n[1];
    UnitStat {
        site: site_name(st.site),
        layer: st.site.layer().unwrap_or(0),
        expert,
        target,
        index: u,
        mean_in: st.mean(u, 0),
        mean_out: st.mean(u, 1),
        freq_in: st.freq(u, 0),
        freq_out: st.freq(u, 1),
        selectivity: st.selectivity(u).filter(|s| s.is_finite()),
        max: if st.max[u].is_finite() { st.max[u] } else { 0.0 },
        n_in: st.n[0],
        n_out: st.n[1],
        block: (st.block > 0).then(|| u / st.block),
        block_survival: (st.block > 0 && visited > 0).then(|| st.block_alive[u / st.block] as f64 / visited as f64),
        top_examples: st.examples[u].clone(),
    }
}

/// Ranks what `collect` gathered.
pub fn report(model: &Model, c: &Collected, spec: &FindSpec, contrast: bool) -> FindReport {
    let has_out = c.positions[1] > 0;
    let mut scored: Vec<(f64, usize, usize)> = Vec::new();
    for (si, st) in c.sites.iter().enumerate() {
        if st.n[0] == 0 {
            continue;
        }
        for u in 0..st.width() {
            let key = if has_out {
                match st.selectivity(u) {
                    Some(s) if s.is_finite() => s.abs(),
                    _ => continue,
                }
            } else {
                st.mean(u, 0).unwrap_or(0.0)
            };
            scored.push((key, si, u));
        }
    }
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    scored.truncate(spec.top_units);
    let units = scored.iter().map(|&(_, si, u)| unit_stat(model, &c.sites[si], u)).collect();

    let mut dead = Vec::new();
    for l in 0..model.cfg.n_layers {
        let (mut count, mut of) = (0usize, 0usize);
        for st in c.sites.iter().filter(|s| s.site.layer() == Some(l) && s.n[0] + s.n[1] > 0) {
            of += st.width();
            count += (0..st.width()).filter(|&u| st.active[u][0] + st.active[u][1] == 0).count();
        }
        if of > 0 {
            dead.push(DeadUnits { layer: l, count, of });
        }
    }
    let mut experts = Vec::new();
    for (l, acc) in c.experts.iter().enumerate() {
        if acc.k == 0 {
            continue;
        }
        for e in 0..acc.selections.len() {
            let share = |g: usize| (acc.positions[g] > 0).then(|| acc.selections[e][g] as f64 / (acc.positions[g] as f64 * acc.k as f64));
            let sel = acc.selections[e][0] + acc.selections[e][1];
            experts.push(ExpertStat { layer: l, expert: e, share_in: share(0), share_out: share(1), mean_gate: (sel > 0).then(|| acc.gate_sum[e] / sel as f64) });
        }
    }
    FindReport {
        schema: SCHEMA.into(),
        model_id: model.id.clone(),
        quant: spec.quant.label().into(),
        exact: spec.quant.exact(),
        sites: c.sites.iter().map(|s| site_name(s.site)).collect(),
        selector: spec.selector.clone(),
        contrast,
        positions_in: c.positions[0],
        positions_out: c.positions[1],
        activation: "input of W2: after ReLU² (SwiGLU: the gated hidden), the block top-K mask and expert_gain".into(),
        ranked_by: if has_out { "abs(selectivity)".into() } else { "mean_in".into() },
        units,
        dead,
        experts,
    }
}

/// `collect` + `report`. `Ok(None)` when cancelled.
pub fn run(model: &Arc<Model>, docs: &[Vec<u32>], contrast: Option<&[Vec<u32>]>, spec: &FindSpec, cancel: &AtomicBool, progress: &mut dyn FnMut(Progress)) -> Result<Option<FindReport>> {
    if docs.iter().all(|d| d.is_empty()) {
        bail!("no tokens to scan");
    }
    Ok(collect(model, docs, contrast, spec, cancel, progress)?.map(|c| report(model, &c, spec, contrast.is_some())))
}
