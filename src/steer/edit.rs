//! Interventions on hidden units and on the MoE router, and what they do to CE, to the
//! logits of named tokens and to generated text. Every measurement is taken in each
//! requested quant mode, base against edited.
//!
//! Gate weights under forced experts follow the model's router mode (the engine applies
//! the reference rule over the forced set): a logit-bias router softmaxes the raw logits of
//! the forced experts; the probability-space bias router and the plain router gather the
//! un-biased probabilities of the forced experts and renormalize them.

use super::{check_tokens, clip, d_quants, gain_of, gen_pair, generate, hidden_site, kl, logprob, plans, session, site_name, GenPair, GenSpec, Progress, Quant, Target};
use crate::eval::data::{Doc, LongDocs};
use crate::eval::score::score_doc;
use crate::eval::stats::{paired_bootstrap, ratio, BootstrapSpec};
use crate::model::{Edit, Model, Probe, Site, Stats};
use crate::sample::Sampler;
use crate::trace::site::{EditBy, EditReference};
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub const SCHEMA: &str = "lain-eval/steer-edit/v1";

/// One change to the model's computation. Values refer to the input of `W2` (after ReLU²,
/// the block top-K mask and `expert_gain`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Intervention {
    /// Zero the units.
    Ablate {
        layer: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        expert: Option<usize>,
        #[serde(default)]
        target: Target,
        indices: Vec<usize>,
    },
    /// Multiply the units by `factor`.
    Boost {
        layer: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        expert: Option<usize>,
        #[serde(default)]
        target: Target,
        indices: Vec<usize>,
        factor: f32,
    },
    /// Hold the units at `value`.
    Clamp {
        layer: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        expert: Option<usize>,
        #[serde(default)]
        target: Target,
        indices: Vec<usize>,
        value: f32,
    },
    /// Route the layer to exactly these experts.
    ForceExperts { layer: usize, experts: Vec<usize> },
    /// Never select these experts in the layer.
    BanExperts { layer: usize, experts: Vec<usize> },
}

/// Maps interventions onto engine edits, with the argument errors a caller should see.
/// `top_k` is the MoE top-k the run will use.
pub fn to_edits(model: &Model, interventions: &[Intervention], top_k: usize) -> Result<(Vec<Edit>, Vec<Site>)> {
    let cfg = &model.cfg;
    let mut edits = Vec::new();
    let mut sites: Vec<Site> = Vec::new();
    let mut banned: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut forced: BTreeMap<usize, ()> = BTreeMap::new();
    let note = |s: Site, sites: &mut Vec<Site>| {
        if !sites.contains(&s) {
            sites.push(s);
        }
    };
    let unit_site = |layer: usize, expert: Option<usize>, target: Target, indices: &[usize]| -> Result<Site> {
        let site = hidden_site(model, layer, expert, target)?;
        let width = model.hidden_width(site).unwrap_or(0);
        if indices.is_empty() {
            bail!("{}: no unit indices given", site_name(site));
        }
        if let Some(&i) = indices.iter().find(|&&i| i >= width) {
            bail!("{}: unit {i} out of range (width {width})", site_name(site));
        }
        Ok(site)
    };
    for iv in interventions {
        match iv {
            Intervention::Ablate { layer, expert, target, indices } => {
                let site = unit_site(*layer, *expert, *target, indices)?;
                edits.push(Edit::zero(site, indices.clone()));
                note(site, &mut sites);
            }
            Intervention::Boost { layer, expert, target, indices, factor } => {
                let site = unit_site(*layer, *expert, *target, indices)?;
                // a scale commutes with expert_gain
                for &i in indices {
                    edits.push(Edit::scale(site, i, *factor));
                }
                note(site, &mut sites);
            }
            Intervention::Clamp { layer, expert, target, indices, value } => {
                let site = unit_site(*layer, *expert, *target, indices)?;
                let gain = gain_of(model, site);
                for &i in indices {
                    // the engine's site is before expert_gain; the clamp is on W2's input
                    let g = gain.map(|g| g[i]).unwrap_or(1.0);
                    if g == 0.0 && *value != 0.0 {
                        bail!("{}: unit {i} has expert_gain 0, so the input of W2 cannot be held at {value}", site_name(site));
                    }
                    edits.push(Edit::set(site, i, if g == 0.0 { 0.0 } else { *value / g }));
                }
                note(site, &mut sites);
            }
            Intervention::ForceExperts { layer, experts } | Intervention::BanExperts { layer, experts } => {
                if !cfg.is_moe() {
                    bail!("expert routing can only be changed on a MoE model");
                }
                if *layer >= cfg.n_layers {
                    bail!("layer {layer} out of range (model has {} layers)", cfg.n_layers);
                }
                if experts.is_empty() {
                    bail!("layer {layer}: no experts given");
                }
                if let Some(&e) = experts.iter().find(|&&e| e >= cfg.n_experts) {
                    bail!("layer {layer}: expert {e} out of range (layer has {} experts)", cfg.n_experts);
                }
                let mut seen = experts.clone();
                seen.sort_unstable();
                seen.dedup();
                if seen.len() != experts.len() {
                    bail!("layer {layer}: an expert is listed twice");
                }
                if matches!(iv, Intervention::ForceExperts { .. }) {
                    if forced.insert(*layer, ()).is_some() {
                        bail!("layer {layer}: experts are forced twice");
                    }
                    edits.push(Edit::force_experts(*layer, experts.clone()));
                } else {
                    banned.entry(*layer).or_default().extend_from_slice(experts);
                    edits.push(Edit::ban_experts(*layer, experts.clone()));
                }
                note(Site::Router(*layer), &mut sites);
            }
        }
    }
    for (layer, list) in &mut banned {
        if forced.contains_key(layer) {
            bail!("layer {layer}: experts are both forced and banned");
        }
        list.sort_unstable();
        list.dedup();
        let left = cfg.n_experts - list.len();
        if left < top_k {
            bail!("layer {layer}: banning {} of {} experts leaves {left}, fewer than top_k = {top_k}", list.len(), cfg.n_experts);
        }
    }
    Ok((edits, sites))
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EditSpec {
    pub interventions: Vec<Intervention>,
    #[serde(default = "d_quants")]
    pub quants: Vec<Quant>,
    /// MoE top-k override.
    #[serde(default)]
    pub top_k: Option<usize>,
    /// (a) Documents for CE, base against edited, with a paired bootstrap over documents.
    #[serde(default)]
    pub docs: Vec<Vec<u32>>,
    #[serde(default)]
    pub bootstrap: BootstrapSpec,
    /// (b) Prompts whose last-position distribution is compared, and (c) generated from.
    #[serde(default)]
    pub prompts: Vec<Vec<u32>>,
    /// Tokens whose logit and log-probability are reported at the last position.
    #[serde(default)]
    pub targets: Vec<u32>,
    /// (c) Generate from every prompt, base and edited from one seed.
    #[serde(default)]
    pub generate: Option<GenSpec>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CeDelta {
    pub base: f64,
    pub edited: f64,
    /// `edited - base`, nats per token.
    pub delta: f64,
    pub ci95: [f64; 2],
    pub significant: bool,
    pub docs: usize,
    pub tokens: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TargetShift {
    pub token: u32,
    pub base_logit: f32,
    pub edited_logit: f32,
    pub base_logprob: f64,
    pub edited_logprob: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LogitShift {
    pub prompt: usize,
    pub targets: Vec<TargetShift>,
    /// `KL(base || edited)` of the next-token distribution at the last position, nats.
    pub kl: f64,
    pub base_argmax: u32,
    pub edited_argmax: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ExpertShare {
    pub layer: usize,
    /// Share of the selections per expert, base and edited.
    pub base: Vec<f64>,
    pub edited: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ModeResult {
    pub quant: String,
    pub exact: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ce: Option<CeDelta>,
    pub logits: Vec<LogitShift>,
    pub generations: Vec<GenPair>,
    /// MoE: where the routing went, over everything this mode stepped.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub experts_after: Option<Vec<ExpertShare>>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct EditReport {
    pub schema: String,
    pub model_id: String,
    pub interventions: Vec<Intervention>,
    pub sites: Vec<String>,
    pub top_k: Option<usize>,
    pub modes: Vec<ModeResult>,
    pub note: String,
    /// `edits_reference_checked` and `unchecked_edits`: the edited sites at which no edit
    /// was compared with the PyTorch reference in a requested mode. Read from the engine
    /// edits, not from `sites`: forced and banned experts list `router.L` there but are a
    /// routing rule, not an edit of the router logits. That rule was compared with the
    /// reference in FP32 only, so it is listed for `n64` with that reason and not for `fp32`.
    #[serde(flatten)]
    pub reference: EditReference,
}

fn shares(stats: &Stats) -> Vec<Vec<f64>> {
    stats
        .expert_counts
        .iter()
        .map(|layer| {
            let total: u64 = layer.iter().sum();
            layer.iter().map(|&c| if total > 0 { c as f64 / total as f64 } else { 0.0 }).collect()
        })
        .collect()
}

/// Last-position logits of a prompt, with the session's statistics merged into `stats`.
fn last_logits(model: &Arc<Model>, quant: Quant, top_k: Option<usize>, probe: Option<&Probe>, prompt: &[u32], stats: &mut Stats) -> Vec<f32> {
    let mut s = session(model, quant, top_k, probe.cloned());
    let out = s.feed(clip(model, prompt)).to_vec();
    stats.merge(&s.stats);
    out
}

fn argmax(v: &[f32]) -> u32 {
    crate::sample::argmax(v)
}

/// Runs the measurements. `Ok(None)` when cancelled.
pub fn run(model: &Arc<Model>, spec: &EditSpec, cancel: &AtomicBool, progress: &mut dyn FnMut(Progress)) -> Result<Option<EditReport>> {
    let cfg = &model.cfg;
    let top_k = match spec.top_k {
        Some(k) if cfg.is_moe() => {
            if k == 0 || k > cfg.n_experts {
                bail!("top_k {k} out of range 1..={}", cfg.n_experts);
            }
            k
        }
        _ => model.native_top_k(),
    };
    let (edits, sites) = to_edits(model, &spec.interventions, top_k)?;
    if spec.quants.is_empty() {
        bail!("no quant mode requested");
    }
    check_tokens(model, &spec.docs, "document")?;
    check_tokens(model, &spec.prompts, "prompt")?;
    if let Some(&t) = spec.targets.iter().find(|&&t| t as usize >= cfg.vocab_size) {
        bail!("target token {t} is outside the {}-token vocabulary", cfg.vocab_size);
    }
    if spec.prompts.iter().any(|p| p.is_empty()) {
        bail!("an empty prompt cannot be measured");
    }
    let reference = EditReference::of(&edits, &plans(&spec.quants), EditBy::Other);
    let probe = Probe::edits(edits);
    let k_arg = cfg.is_moe().then_some(top_k);
    let docs: Vec<Doc> = spec.docs.iter().enumerate().filter(|(_, d)| d.len() >= 2).map(|(i, d)| Doc { id: format!("doc{i}"), tokens: d.clone(), token_bytes: None }).collect();
    let total = spec.quants.len() * (2 * docs.len() + 2 * spec.prompts.len() * (1 + spec.generate.is_some() as usize));
    let mut done = 0usize;
    let mut modes = Vec::new();
    for &quant in &spec.quants {
        let (mut base_stats, mut edit_stats) = (Stats::default(), Stats::default());
        // (a) CE over documents
        let ce = if docs.is_empty() {
            None
        } else {
            let mut sampler = Sampler::default();
            let mut sb = session(model, quant, k_arg, None);
            let mut se = session(model, quant, k_arg, Some(probe.clone()));
            let (mut a, mut b) = (Vec::with_capacity(docs.len()), Vec::with_capacity(docs.len()));
            let mut tokens = 0u64;
            for d in &docs {
                let Some(x) = score_doc(&mut sb, &mut sampler, d, LongDocs::Windows, 1.0, cancel) else { return Ok(None) };
                let Some(y) = score_doc(&mut se, &mut sampler, d, LongDocs::Windows, 1.0, cancel) else { return Ok(None) };
                tokens += x.tokens;
                base_stats.merge(&x.stats);
                edit_stats.merge(&y.stats);
                a.push((x.nll, x.tokens as f64));
                b.push((y.nll, y.tokens as f64));
                done += 2;
                progress(Progress { done, total, label: format!("{} CE", quant.label()) });
            }
            let pd = paired_bootstrap(&a, &b, &spec.bootstrap);
            let (base, edited) = (ratio(&a), ratio(&b));
            Some(CeDelta {
                base,
                edited,
                delta: edited - base,
                ci95: pd.map(|p| p.ci95).unwrap_or([edited - base; 2]),
                significant: pd.map(|p| p.significant).unwrap_or(false),
                docs: docs.len(),
                tokens,
            })
        };
        // (b) the next-token distribution after each prompt
        let mut logits = Vec::new();
        for (pi, prompt) in spec.prompts.iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                return Ok(None);
            }
            let lb = last_logits(model, quant, k_arg, None, prompt, &mut base_stats);
            let le = last_logits(model, quant, k_arg, Some(&probe), prompt, &mut edit_stats);
            logits.push(LogitShift {
                prompt: pi,
                targets: spec
                    .targets
                    .iter()
                    .map(|&t| TargetShift { token: t, base_logit: lb[t as usize], edited_logit: le[t as usize], base_logprob: logprob(&lb, t), edited_logprob: logprob(&le, t) })
                    .collect(),
                kl: kl(&lb, &le),
                base_argmax: argmax(&lb),
                edited_argmax: argmax(&le),
            });
            done += 2;
            progress(Progress { done, total, label: format!("{} logits", quant.label()) });
        }
        // (c) generation from one seed
        let mut generations = Vec::new();
        if let Some(g) = &spec.generate {
            for (pi, prompt) in spec.prompts.iter().enumerate() {
                if cancel.load(Ordering::Relaxed) {
                    return Ok(None);
                }
                let base = generate(model, quant, k_arg, None, 0, prompt, g);
                let edited = generate(model, quant, k_arg, Some(&probe), 0, prompt, g);
                generations.push(gen_pair(pi, g.seed, base, edited));
                done += 2;
                progress(Progress { done, total, label: format!("{} generation", quant.label()) });
            }
        }
        let experts_after = (cfg.is_moe() && base_stats.tokens > 0).then(|| {
            let (b, e) = (shares(&base_stats), shares(&edit_stats));
            b.into_iter().zip(e).enumerate().map(|(layer, (base, edited))| ExpertShare { layer, base, edited }).collect()
        });
        modes.push(ModeResult { quant: quant.label().into(), exact: quant.exact(), ce, logits, generations, experts_after });
    }
    Ok(Some(EditReport {
        schema: SCHEMA.into(),
        model_id: model.id.clone(),
        interventions: spec.interventions.clone(),
        sites: sites.into_iter().map(site_name).collect(),
        top_k: k_arg,
        modes,
        note: "Unit values refer to the input of W2. In n64 the edited activation passes the BF8 rounding of that input (per 32 values, max-abs scale) where the model trains with it, so a large clamp or boost also coarsens its 31 neighbours; an fp32 effect is not a statement about the cartridge.".into(),
        reference,
    }))
}
