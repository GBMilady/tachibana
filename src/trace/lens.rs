//! Logit lens: the residual stream read out through the final norm and classifier at every
//! depth (`Model::unembed`), so a prediction can be watched forming layer by layer.

use super::{argmax, capture_run, check_tokens, check_top_k, invalid, log_softmax, need, site_name, Common, Header, Progress, TraceError};
use crate::model::{Model, Site};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub const SCHEMA: &str = "lain-eval/trace-lens/v1";

fn d_k() -> usize {
    5
}
fn d_true() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LensSpec {
    pub tokens: Vec<u32>,
    #[serde(flatten)]
    pub common: Common,
    /// Top tokens kept per cell.
    #[serde(default = "d_k")]
    pub k: usize,
    /// Positions to read (all when omitted).
    #[serde(default)]
    pub positions: Option<Vec<usize>>,
    /// Also read `resid_mid.L` (between attention and FFN) where the model has it.
    #[serde(default = "d_true")]
    pub include_mid: bool,
}

impl LensSpec {
    pub fn new(tokens: Vec<u32>) -> Self {
        Self { tokens, common: Common::default(), k: d_k(), positions: None, include_mid: true }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenId {
    pub id: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TopToken {
    pub id: u32,
    /// ln p, nats.
    pub logprob: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LensCell {
    pub top: Vec<TopToken>,
    /// ln p(target) at this depth, nats.
    pub target_logprob: f32,
    /// 0 = the target is this depth's top token.
    pub target_rank: u32,
    /// Entropy of this depth's distribution, nats.
    pub entropy: f32,
    /// KL(final distribution ‖ this depth's), nats; 0 at the last layer.
    pub kl_to_final: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LensSummary {
    /// Per read position: the first layer from which `resid_post.L` already has the final
    /// top token and keeps it through the last layer.
    pub first_layer_top1: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LensReport {
    #[serde(flatten)]
    pub header: Header,
    pub tokens: Vec<TokenId>,
    /// Positions read, in the order of the cell columns.
    pub positions: Vec<usize>,
    /// What each read position is scored against: the next input token, or at the last
    /// position the model's own top token.
    pub targets: Vec<u32>,
    /// The depths read, in order: `embed`, then per layer `resid_mid.L` (if read) and
    /// `resid_post.L`. Same as `sites` in the header.
    pub depth: Vec<String>,
    /// `[depth][position]`.
    pub cells: Vec<Vec<LensCell>>,
    pub summary: LensSummary,
}

/// The depths a lens reads on this model, in order.
pub fn lens_sites(model: &Model, include_mid: bool) -> Vec<Site> {
    let mut v = vec![Site::Embed];
    for l in 0..model.cfg.n_layers {
        if include_mid && !model.cfg.parallel_attn_ffn {
            v.push(Site::ResidMid(l));
        }
        v.push(Site::ResidPost(l));
    }
    v
}

pub fn run(model: &Arc<Model>, spec: &LensSpec, cancel: &AtomicBool, progress: &mut dyn FnMut(Progress)) -> Result<LensReport, TraceError> {
    check_tokens(model, &spec.tokens, "lens")?;
    check_top_k(model, spec.common.top_k)?;
    let t = spec.tokens.len();
    let positions: Vec<usize> = match &spec.positions {
        Some(p) => p.clone(),
        None => (0..t).collect(),
    };
    if positions.is_empty() {
        return invalid("lens: no positions selected");
    }
    if let Some(p) = positions.iter().find(|&&p| p >= t) {
        return invalid(format!("lens: position {p} is past the last token ({})", t - 1));
    }
    let sites = lens_sites(model, spec.include_mid);
    let plan = spec.common.quant;
    let total = t + positions.len() * sites.len();
    let mut capture = sites.clone();
    capture.push(Site::Logits);
    let traces = capture_run(model, plan, spec.common.top_k, &spec.tokens, capture, cancel, |done| progress(Progress { done, total, label: "forward".into() }))?;

    let last = Site::ResidPost(model.cfg.n_layers - 1);
    let mut cells: Vec<Vec<LensCell>> = sites.iter().map(|_| Vec::with_capacity(positions.len())).collect();
    let mut targets = Vec::with_capacity(positions.len());
    let mut first_layer_top1 = Vec::with_capacity(positions.len());
    let mut done = t;
    for &p in &positions {
        let trace = &traces[p];
        let final_logits = need(trace, Site::Logits)?;
        let final_lp = log_softmax(final_logits);
        let final_top = argmax(final_logits);
        let target = if p + 1 < t { spec.tokens[p + 1] } else { final_top };
        targets.push(target);
        let mut stable_from = model.cfg.n_layers - 1;
        let mut stable = true;
        for (si, &site) in sites.iter().enumerate().rev() {
            if cancel.load(Ordering::Relaxed) {
                return Err(TraceError::Cancelled);
            }
            // the last layer is the step's own logits (A4: unembed there is bit-identical)
            let logits = if site == last { final_logits.to_vec() } else { model.unembed(plan, need(trace, site)?) };
            let lp = log_softmax(&logits);
            let tl = lp[target as usize];
            let rank = lp.iter().filter(|&&x| x > tl).count() as u32;
            let entropy: f64 = -lp.iter().map(|&x| x.exp() * x).sum::<f64>();
            let kl: f64 = final_lp.iter().zip(&lp).map(|(&f, &s)| f.exp() * (f - s)).sum::<f64>().max(0.0);
            let mut order: Vec<u32> = (0..lp.len() as u32).collect();
            let k = spec.k.min(order.len());
            if k > 0 && k < order.len() {
                order.select_nth_unstable_by(k - 1, |&a, &b| lp[b as usize].total_cmp(&lp[a as usize]).then(a.cmp(&b)));
            }
            order.truncate(k);
            order.sort_by(|&a, &b| lp[b as usize].total_cmp(&lp[a as usize]).then(a.cmp(&b)));
            if let Site::ResidPost(l) = site {
                if stable && argmax(&logits) == final_top {
                    stable_from = l;
                } else {
                    stable = false;
                }
            }
            cells[si].push(LensCell {
                top: order.iter().map(|&id| TopToken { id, logprob: lp[id as usize] as f32 }).collect(),
                target_logprob: tl as f32,
                target_rank: rank,
                entropy: entropy as f32,
                kl_to_final: kl as f32,
            });
            done += 1;
            progress(Progress { done, total, label: site_name(site) });
        }
        first_layer_top1.push(stable_from);
    }
    Ok(LensReport {
        header: Header::new(SCHEMA, model, plan, spec.common.top_k, &sites),
        tokens: spec.tokens.iter().map(|&id| TokenId { id }).collect(),
        positions,
        targets,
        depth: sites.iter().map(|s| site_name(*s)).collect(),
        cells,
        summary: LensSummary { first_layer_top1 },
    })
}
