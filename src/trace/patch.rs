//! Activation patching: run the corrupt prompt, replace one site at one position with its
//! value from the clean prompt, and see how much of the clean behaviour comes back.
//!
//! Mechanics. One clean and one corrupt run capture every patched site. A patch is
//! `Edit::Add { site, vector: clean - corrupt, when: At(position) }` (`Edit::Ext` with
//! `EditOp::Add` for an extended site): the edit lands before
//! anything downstream reads the site in that step, including the K/V this position writes,
//! so later positions attend to the patched state. Each worker holds a session primed with
//! the corrupt prompt and walks positions from last to first: `truncate(position)`, attach
//! the edit, re-step the suffix. Going backwards means the cached prefix is always the
//! untouched corrupt run, so nothing has to be restored between patches.
//!
//! Patchable sites are the stream (`embed`, `resid_pre.L`, `resid_mid.L`, `resid_post.L`),
//! the sublayer outputs (`attn_out.L`, `ffn_out.L`) and one head's output before `wo`
//! (`head_out.L.H`, an extended site: head patching). `patchable` names the reason for
//! every other site.

use super::site::{self, EditBy, EditReference};
use super::{capture_probe, capture_run_probe, check_tokens, check_top_k, invalid, log_softmax, need, session, site_name, Common, Header, Progress, TraceError};
use crate::model::{AnySite, Edit, EditOp, ExtSite, Model, Probe, Site, When};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::Arc;

pub const SCHEMA: &str = "lain-eval/trace-patch/v1";

fn d_top() -> usize {
    10
}

/// What is measured at the last position.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Metric {
    /// `logit[a] - logit[b]`.
    LogitDiff { a: u32, b: u32 },
    /// `ln p(token)`, nats.
    TargetLogprob { token: u32 },
}

impl Metric {
    fn eval(&self, logits: &[f32]) -> f64 {
        match *self {
            Metric::LogitDiff { a, b } => logits[a as usize] as f64 - logits[b as usize] as f64,
            Metric::TargetLogprob { token } => log_softmax(logits)[token as usize],
        }
    }
    fn tokens(&self) -> Vec<u32> {
        match *self {
            Metric::LogitDiff { a, b } => vec![a, b],
            Metric::TargetLogprob { token } => vec![token],
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PatchSpec {
    /// Clean and corrupt prompts, the same number of tokens.
    pub clean: Vec<u32>,
    pub corrupt: Vec<u32>,
    #[serde(flatten)]
    pub common: Common,
    pub metric: Metric,
    /// Sites to patch, by name. Omitted: `resid_pre.L`, `attn_out.L` and `ffn_out.L` of
    /// every layer. `resid_mid.L`, `resid_post.L`, `embed` and `head_out.L.H` are accepted
    /// too.
    #[serde(default)]
    pub sites: Option<Vec<String>>,
    /// Positions to patch (all when omitted).
    #[serde(default)]
    pub positions: Option<Vec<usize>>,
    /// Worker threads; 0 picks the available parallelism.
    #[serde(default)]
    pub threads: usize,
    /// How many of the strongest (site, position) pairs to list.
    #[serde(default = "d_top")]
    pub top: usize,
}

impl PatchSpec {
    pub fn new(clean: Vec<u32>, corrupt: Vec<u32>, metric: Metric) -> Self {
        Self { clean, corrupt, common: Common::default(), metric, sites: None, positions: None, threads: 0, top: d_top() }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PatchTop {
    pub site: String,
    pub pos: usize,
    pub effect: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PatchReport {
    #[serde(flatten)]
    pub header: Header,
    pub metric: Metric,
    /// The metric on the clean and on the corrupt prompt.
    pub clean: f32,
    pub corrupt: f32,
    /// Sites patched, in the order of the first axis of `effect`. Same as `sites`.
    pub patched: Vec<String>,
    /// Positions patched, in the order of the second axis of `effect`.
    pub positions: Vec<usize>,
    /// `[site][position]`: `(patched - corrupt) / (clean - corrupt)`. 0 = no recovery,
    /// 1 = the clean behaviour is fully restored. All zero when `degenerate`.
    pub effect: Vec<Vec<f32>>,
    /// `[site][position]`: the raw metric after the patch.
    pub patched_metric: Vec<Vec<f32>>,
    /// The strongest pairs by `|effect|`.
    pub top: Vec<PatchTop>,
    /// The clean and corrupt metrics are (almost) equal, so there is nothing to recover and
    /// the normalized effect is not defined.
    pub degenerate: bool,
    /// Forward steps the patches took (after the two baseline runs).
    pub steps: usize,
    /// `edits_reference_checked` and `unchecked_edits`: the patched sites at which no edit
    /// was ever compared with the PyTorch reference in this plan.
    #[serde(flatten)]
    pub reference: EditReference,
}

const PATCHABLE: &str = "embed, resid_pre.L, attn_out.L, ffn_out.L, resid_mid.L, resid_post.L or head_out.L.H";

/// Whether `site` can be patched on this model, with the reason when it cannot.
pub fn patchable(model: &Model, site: AnySite) -> Result<(), TraceError> {
    let n = model.cfg.n_layers;
    let name = site_name(site);
    match site {
        AnySite::Base(Site::Embed) => Ok(()),
        AnySite::Base(Site::ResidPre(l) | Site::AttnOut(l) | Site::FfnOut(l) | Site::ResidPost(l)) if l < n => Ok(()),
        AnySite::Base(Site::ResidMid(l)) if l < n => {
            if model.cfg.parallel_attn_ffn {
                invalid(format!("patch: {name} does not exist in a parallel attention+FFN block"))
            } else {
                Ok(())
            }
        }
        AnySite::Base(Site::ResidPre(_) | Site::AttnOut(_) | Site::FfnOut(_) | Site::ResidPost(_) | Site::ResidMid(_)) => invalid(format!("patch: {name} is past the last layer ({})", n - 1)),
        // one head's share of the attention output, before `wo` mixes the heads
        AnySite::Ext(ExtSite::HeadOut(..)) => match site::absent(model, site) {
            None => Ok(()),
            Some(why) => invalid(format!("patch: {why}")),
        },
        AnySite::Ext(ExtSite::LoraDelta(..)) => invalid(format!("patch: {}", site::absent(model, site).unwrap_or_else(|| format!("{name} needs a LoRA adapter")))),
        AnySite::Ext(ExtSite::ExpertGained(..)) => invalid(format!("patch: {name} cannot be patched: it exists only at the positions where the router picked the expert, so the clean and the corrupt run do not both have it (use {PATCHABLE})")),
        _ if site.capture_only() => invalid(format!("patch: {name} cannot be patched: it is capture only, the engine ignores an edit there (use {PATCHABLE})")),
        AnySite::Ext(ExtSite::FfnGained(_)) => invalid(format!("patch: {name} cannot be patched: it is a hidden activation, which this tool does not patch any more than ffn_hidden.L (use {PATCHABLE}; neuron_edit changes hidden units)")),
        _ => invalid(format!("patch: {name} cannot be patched (use {PATCHABLE})")),
    }
}

/// The default patch grid: `resid_pre.L`, `attn_out.L`, `ffn_out.L` for every layer.
pub fn default_sites(model: &Model) -> Vec<Site> {
    (0..model.cfg.n_layers).flat_map(|l| [Site::ResidPre(l), Site::AttnOut(l), Site::FfnOut(l)]).collect()
}

/// The edit of one patch: `site += delta` at position `pos`.
fn patch_edit(site: AnySite, delta: Vec<f32>, pos: usize) -> Edit {
    match site {
        AnySite::Base(s) => Edit::add(s, delta, 1.0),
        AnySite::Ext(s) => Edit::ext(s, EditOp::add(delta, 1.0)),
    }
    .when(When::At(pos))
}

pub fn run(model: &Arc<Model>, spec: &PatchSpec, cancel: &AtomicBool, progress: &mut dyn FnMut(Progress)) -> Result<PatchReport, TraceError> {
    check_tokens(model, &spec.clean, "patch: clean")?;
    check_tokens(model, &spec.corrupt, "patch: corrupt")?;
    check_top_k(model, spec.common.top_k)?;
    let t = spec.clean.len();
    if spec.corrupt.len() != t {
        return invalid(format!("patch: clean has {t} tokens and corrupt has {}; they must be the same length", spec.corrupt.len()));
    }
    if let Some(tok) = spec.metric.tokens().into_iter().find(|&tok| tok as usize >= model.cfg.vocab_size) {
        return invalid(format!("patch: metric token {tok} is outside the vocabulary"));
    }
    let sites: Vec<AnySite> = match &spec.sites {
        None => default_sites(model).into_iter().map(AnySite::Base).collect(),
        Some(names) => {
            let mut v = Vec::with_capacity(names.len());
            for n in names {
                match site::resolve(n) {
                    Ok(s) => v.push(s),
                    Err(why) => return invalid(format!("patch: {why}")),
                }
            }
            v
        }
    };
    if sites.is_empty() {
        return invalid("patch: no sites selected");
    }
    for &s in &sites {
        patchable(model, s)?;
    }
    let mut positions: Vec<usize> = match &spec.positions {
        Some(p) => p.clone(),
        None => (0..t).collect(),
    };
    positions.sort_unstable();
    positions.dedup();
    if positions.is_empty() {
        return invalid("patch: no positions selected");
    }
    if let Some(p) = positions.iter().find(|&&p| p >= t) {
        return invalid(format!("patch: position {p} is past the last token ({})", t - 1));
    }

    let plan = spec.common.quant;
    let top_k = spec.common.top_k;
    let patch_steps: usize = sites.len() * positions.iter().map(|&p| t - p).sum::<usize>();
    let total = 2 * t + patch_steps;
    let capture = capture_probe(sites.iter().copied().chain([AnySite::Base(Site::Logits)]));
    let clean = capture_run_probe(model, plan, top_k, &spec.clean, capture.clone(), cancel, |done| progress(Progress { done, total, label: "clean".into() }))?;
    let corrupt = capture_run_probe(model, plan, top_k, &spec.corrupt, capture, cancel, |done| progress(Progress { done: t + done, total, label: "corrupt".into() }))?;
    let clean_metric = spec.metric.eval(need(&clean[t - 1], Site::Logits)?);
    let corrupt_metric = spec.metric.eval(need(&corrupt[t - 1], Site::Logits)?);

    // delta[site][position] = clean - corrupt at that site
    let mut delta: Vec<Vec<Vec<f32>>> = Vec::with_capacity(sites.len());
    for &s in &sites {
        let mut per_pos = Vec::with_capacity(positions.len());
        for &p in &positions {
            let (c, k) = (need(&clean[p], s)?, need(&corrupt[p], s)?);
            per_pos.push(c.iter().zip(k).map(|(a, b)| a - b).collect::<Vec<f32>>());
        }
        delta.push(per_pos);
    }

    let workers = match spec.threads {
        0 => std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
        n => n,
    }
    .min(positions.len())
    .max(1);
    let done_steps = AtomicUsize::new(0);
    let (tx, rx) = mpsc::channel::<Option<(usize, usize, f64)>>();
    let mut patched = vec![vec![f64::NAN; positions.len()]; sites.len()];
    let metric = spec.metric;
    let (sites_ref, positions_ref, delta_ref, corrupt_tokens) = (&sites, &positions, &delta, &spec.corrupt);
    let done_ref = &done_steps;
    let mut cancelled = false;
    std::thread::scope(|scope| {
        for w in 0..workers {
            let tx = tx.clone();
            scope.spawn(move || {
                // prime with the untouched corrupt prompt, then walk positions backwards
                let mut s = session(model, plan, top_k, t);
                for &tok in corrupt_tokens.iter() {
                    if cancel.load(Ordering::Relaxed) {
                        let _ = tx.send(None);
                        return;
                    }
                    s.step(tok);
                }
                for (pi, &p) in positions_ref.iter().enumerate().rev() {
                    if pi % workers != w {
                        continue;
                    }
                    for (si, &site) in sites_ref.iter().enumerate() {
                        if cancel.load(Ordering::Relaxed) {
                            let _ = tx.send(None);
                            return;
                        }
                        s.truncate(p);
                        s.set_probe(Some(Probe::edits([patch_edit(site, delta_ref[si][pi].clone(), p)])));
                        for &tok in &corrupt_tokens[p..] {
                            s.step(tok);
                        }
                        s.set_probe(None);
                        done_ref.fetch_add(t - p, Ordering::Relaxed);
                        let _ = tx.send(Some((si, pi, metric.eval(s.logits()))));
                    }
                }
            });
        }
        drop(tx);
        for msg in rx.iter() {
            match msg {
                Some((si, pi, m)) => {
                    patched[si][pi] = m;
                    progress(Progress { done: 2 * t + done_steps.load(Ordering::Relaxed), total, label: format!("{} @ {}", site_name(sites[si]), positions[pi]) });
                }
                None => cancelled = true,
            }
        }
    });
    if cancelled || cancel.load(Ordering::Relaxed) {
        return Err(TraceError::Cancelled);
    }

    let mut distinct: Vec<AnySite> = Vec::new();
    for &s in &sites {
        if !distinct.contains(&s) {
            distinct.push(s);
        }
    }
    let gap = clean_metric - corrupt_metric;
    let degenerate = gap.abs() < 1e-6;
    let effect: Vec<Vec<f32>> = patched.iter().map(|row| row.iter().map(|&m| if degenerate { 0.0 } else { ((m - corrupt_metric) / gap) as f32 }).collect()).collect();
    let mut ranked: Vec<PatchTop> = Vec::new();
    for (si, row) in effect.iter().enumerate() {
        for (pi, &e) in row.iter().enumerate() {
            ranked.push(PatchTop { site: site_name(sites[si]), pos: positions[pi], effect: e });
        }
    }
    ranked.sort_by(|a, b| b.effect.abs().total_cmp(&a.effect.abs()).then(a.pos.cmp(&b.pos)).then(a.site.cmp(&b.site)));
    ranked.truncate(spec.top);
    Ok(PatchReport {
        header: Header::new(SCHEMA, model, plan, top_k, &sites),
        metric: spec.metric,
        clean: clean_metric as f32,
        corrupt: corrupt_metric as f32,
        patched: sites.iter().map(|s| site_name(*s)).collect(),
        positions,
        effect,
        patched_metric: patched.iter().map(|row| row.iter().map(|&m| m as f32).collect()).collect(),
        top: ranked,
        degenerate,
        steps: patch_steps,
        reference: EditReference::of_sites(&distinct, &[(plan, plan.label())], EditBy::Patch),
    })
}
