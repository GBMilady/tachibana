//! Direct logit attribution: how much each component (the embedding, every attention
//! output, every FFN output, and for a MoE the shared expert and each routed expert times
//! its gate) contributes to one logit, or to the difference of two.
//!
//! The residual stream of this model family is not a plain sum of sublayer outputs: at every
//! layer after the first the stream is rescaled and the embedding blended back in
//! (`x = x_resid[i] * x + x0_resid[i] * x0`), and the decoder half re-adds the stream as it
//! stood at the mirrored encoder layer (U-Net skips). So each component is carried as a
//! `dim`-vector through those linear steps: all components are scaled by `x_resid[i]`, the
//! embedding component gains `x0_resid[i] * x0`, and a decoder layer adds
//! `unet_skip[j]` times a snapshot of the whole decomposition taken at encoder layer `j`.
//! The components then sum to `resid_post` of the last layer. The final RMSNorm is
//! linearised by freezing its scale at the observed value, which makes the classifier a
//! linear map of the stream and the component logits sum to the logit.

use super::{argmax, capture_run, check_tokens, check_top_k, invalid, need, site_name, Common, Header, Progress, TraceError};
use crate::model::{Model, Site};
use serde::{Deserialize, Serialize};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

pub const SCHEMA: &str = "lain-eval/trace-dla/v1";

fn d_true() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DlaSpec {
    pub tokens: Vec<u32>,
    #[serde(flatten)]
    pub common: Common,
    /// Position to explain (the last one when omitted).
    #[serde(default)]
    pub position: Option<usize>,
    /// Token whose logit is explained. Omitted: the next input token, or at the last
    /// position the model's top token.
    #[serde(default)]
    pub target: Option<u32>,
    /// With a baseline token the explained quantity is `logit[target] - logit[baseline]`.
    #[serde(default)]
    pub baseline: Option<u32>,
    /// MoE: split each layer's FFN output into the shared expert and each routed expert
    /// times its gate.
    #[serde(default = "d_true")]
    pub split_experts: bool,
    /// Dense models with a Q4 anchor spine: split each layer's FFN output into the main
    /// (ternary) FFN and the anchor.
    #[serde(default)]
    pub split_anchor: bool,
}

impl DlaSpec {
    pub fn new(tokens: Vec<u32>) -> Self {
        Self { tokens, common: Common::default(), position: None, target: None, baseline: None, split_experts: true, split_anchor: false }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DlaComponent {
    /// `embed`, `attn_out.L`, `ffn_out.L`, `shared.L`, `expert.L.E`, `ffn_main.L`,
    /// `anchor.L`, or `ffn_out.L.remainder` (what quantization rounding leaves unexplained
    /// by a split).
    pub name: String,
    /// `embed`, `attn`, `ffn`, `shared`, `expert`, `main`, `anchor` or `remainder`.
    pub kind: String,
    pub layer: Option<usize>,
    pub expert: Option<usize>,
    /// Router gate of a routed expert (already multiplied into `logit`).
    pub gate: Option<f32>,
    /// This component's contribution to the explained logit (or logit difference).
    pub logit: f32,
    /// `logit / sum of |logit| over all components`: signed share of the total attribution.
    pub share: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DlaReport {
    #[serde(flatten)]
    pub header: Header,
    pub position: usize,
    pub target: u32,
    pub baseline: Option<u32>,
    pub components: Vec<DlaComponent>,
    /// Sum of the component logits.
    pub sum: f32,
    /// The model's actual logit (or logit difference) at this position.
    pub logit: f32,
    /// `sum - logit`: float error in FP32; with activation quantization on, what the
    /// rounding between the sites breaks.
    pub residual_error: f32,
    /// `rsqrt(mean(resid_post_last^2) + eps)`: the final-norm scale the attribution froze.
    pub frozen_norm_scale: f32,
}

struct Comp {
    name: String,
    kind: &'static str,
    layer: Option<usize>,
    expert: Option<usize>,
    gate: Option<f32>,
    v: Vec<f32>,
}

fn axpy(dst: &mut [f32], a: f32, src: &[f32]) {
    for (d, s) in dst.iter_mut().zip(src) {
        *d += a * s;
    }
}

/// What a hidden-activation site writes into the stream: `sum_u hidden[u] * direction(u)`.
fn hidden_out(model: &Model, plan: crate::model::QuantPlan, site: Site, hidden: &[f32]) -> Result<Vec<f32>, TraceError> {
    let mut out = vec![0f32; model.cfg.dim];
    for (u, &a) in hidden.iter().enumerate() {
        if a == 0.0 {
            continue;
        }
        match model.hidden_unit_direction(plan, site, u) {
            Some(dir) => axpy(&mut out, a, &dir),
            None => return invalid(format!("no down-projection for {} unit {u}", site_name(site))),
        }
    }
    Ok(out)
}

fn has_anchor(model: &Model) -> bool {
    !model.cfg.is_moe() && model.hidden_width(Site::AnchorHidden(0)).is_some()
}

/// The sites a DLA run captures on this model.
pub fn dla_sites(model: &Model, split_experts: bool, split_anchor: bool) -> Vec<Site> {
    let cfg = &model.cfg;
    let mut v = vec![Site::Embed];
    for l in 0..cfg.n_layers {
        v.push(Site::AttnOut(l));
        v.push(Site::FfnOut(l));
        if split_anchor && has_anchor(model) {
            v.push(Site::FfnHidden(l));
            v.push(Site::AnchorHidden(l));
        }
        if split_experts && cfg.is_moe() {
            v.push(Site::RouterTopK(l));
            if cfg.shared_hidden_dim > 0 {
                v.push(Site::FfnHidden(l));
            }
            for e in 0..cfg.n_experts {
                v.push(Site::ExpertHidden(l, e));
            }
        }
    }
    v.push(Site::ResidPost(cfg.n_layers - 1));
    v.push(Site::Logits);
    v
}

pub fn run(model: &Arc<Model>, spec: &DlaSpec, cancel: &AtomicBool, progress: &mut dyn FnMut(Progress)) -> Result<DlaReport, TraceError> {
    check_tokens(model, &spec.tokens, "dla")?;
    check_top_k(model, spec.common.top_k)?;
    let cfg = &model.cfg;
    let t = spec.tokens.len();
    let position = spec.position.unwrap_or(t - 1);
    if position >= t {
        return invalid(format!("dla: position {position} is past the last token ({})", t - 1));
    }
    for (what, tok) in [("target", spec.target), ("baseline", spec.baseline)] {
        if let Some(tok) = tok {
            if tok as usize >= cfg.vocab_size {
                return invalid(format!("dla: {what} token {tok} is outside the vocabulary"));
            }
        }
    }
    let plan = spec.common.quant;
    let split = spec.split_experts && cfg.is_moe();
    let anchor_split = spec.split_anchor && has_anchor(model);
    let sites = dla_sites(model, spec.split_experts, spec.split_anchor);
    // only the prefix up to the explained position is needed
    let prefix = &spec.tokens[..=position];
    let total = prefix.len();
    let traces = capture_run(model, plan, spec.common.top_k, prefix, sites.clone(), cancel, |done| progress(Progress { done, total, label: "forward".into() }))?;
    let trace = &traces[position];
    let logits = need(trace, Site::Logits)?;
    let target = match spec.target {
        Some(tok) => tok,
        None if position + 1 < t => spec.tokens[position + 1],
        None => argmax(logits),
    };

    let (xr, x0r, unet) = model.residual_scalars();
    let n_layers = cfg.n_layers;
    let n_skips = cfg.n_unet_skips();
    let x0 = need(trace, Site::Embed)?.to_vec();
    let mut comps: Vec<Comp> = vec![Comp { name: "embed".into(), kind: "embed", layer: None, expert: None, gate: None, v: x0.clone() }];
    // snapshots of the decomposition at each encoder layer: (number of components, vectors)
    let mut snaps: Vec<Vec<Vec<f32>>> = Vec::with_capacity(n_skips);
    for l in 0..n_layers {
        if l > 0 && !xr.is_empty() && !x0r.is_empty() {
            for c in comps.iter_mut() {
                for v in c.v.iter_mut() {
                    *v *= xr[l];
                }
            }
            axpy(&mut comps[0].v, x0r[l], &x0);
        }
        if n_skips > 0 && l >= n_layers - n_skips {
            let s = n_layers - 1 - l;
            let w = unet[s];
            for (c, snap) in comps.iter_mut().zip(&snaps[s]) {
                axpy(&mut c.v, w, snap);
            }
        }
        if l < n_skips {
            snaps.push(comps.iter().map(|c| c.v.clone()).collect());
        }
        comps.push(Comp { name: format!("attn_out.{l}"), kind: "attn", layer: Some(l), expert: None, gate: None, v: need(trace, Site::AttnOut(l))?.to_vec() });
        let ffn_out = need(trace, Site::FfnOut(l))?;
        if split {
            let mut rest = ffn_out.to_vec();
            if cfg.shared_hidden_dim > 0 {
                let v = hidden_out(model, plan, Site::FfnHidden(l), need(trace, Site::FfnHidden(l))?)?;
                axpy(&mut rest, -1.0, &v);
                comps.push(Comp { name: format!("shared.{l}"), kind: "shared", layer: Some(l), expert: None, gate: None, v });
            }
            let topk = need(trace, Site::RouterTopK(l))?;
            let k = topk.len() / 2;
            let mut picked: Vec<(usize, f32)> = (0..k).map(|i| (topk[i] as usize, topk[k + i])).collect();
            picked.sort_by_key(|&(e, _)| e);
            for (e, gate) in picked {
                let site = Site::ExpertHidden(l, e);
                let mut v = hidden_out(model, plan, site, need(trace, site)?)?;
                for x in v.iter_mut() {
                    *x *= gate;
                }
                axpy(&mut rest, -1.0, &v);
                comps.push(Comp { name: format!("expert.{l}.{e}"), kind: "expert", layer: Some(l), expert: Some(e), gate: Some(gate), v });
            }
            // in FP32 the parts rebuild ffn_out to float error; activation rounding before
            // the down-projection leaves a remainder, kept so the attribution stays complete
            let scale = ffn_out.iter().fold(0f32, |m, x| m.max(x.abs())).max(1e-12);
            if rest.iter().any(|x| x.abs() > 1e-4 * scale) {
                comps.push(Comp { name: format!("ffn_out.{l}.remainder"), kind: "remainder", layer: Some(l), expert: None, gate: None, v: rest });
            } else {
                // fold float dust into the last part so the components still sum exactly
                if let Some(c) = comps.last_mut() {
                    axpy(&mut c.v, 1.0, &rest);
                }
            }
        } else if anchor_split {
            let mut rest = ffn_out.to_vec();
            for (site, name, kind) in [(Site::FfnHidden(l), format!("ffn_main.{l}"), "main"), (Site::AnchorHidden(l), format!("anchor.{l}"), "anchor")] {
                let v = hidden_out(model, plan, site, need(trace, site)?)?;
                axpy(&mut rest, -1.0, &v);
                comps.push(Comp { name, kind, layer: Some(l), expert: None, gate: None, v });
            }
            let scale = ffn_out.iter().fold(0f32, |m, x| m.max(x.abs())).max(1e-12);
            if rest.iter().any(|x| x.abs() > 1e-4 * scale) {
                comps.push(Comp { name: format!("ffn_out.{l}.remainder"), kind: "remainder", layer: Some(l), expert: None, gate: None, v: rest });
            } else if let Some(c) = comps.last_mut() {
                axpy(&mut c.v, 1.0, &rest);
            }
        } else {
            comps.push(Comp { name: format!("ffn_out.{l}"), kind: "ffn", layer: Some(l), expert: None, gate: None, v: ffn_out.to_vec() });
        }
    }

    // frozen final norm: h = x * scale * gain, logit = row . h
    let x_last = need(trace, Site::ResidPost(n_layers - 1))?;
    let ms: f64 = x_last.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / x_last.len() as f64;
    let scale = 1.0 / (ms + cfg.rms_eps as f64).sqrt();
    let gain = model.final_norm();
    let mut row = model.classifier_row(plan, target);
    if let Some(b) = spec.baseline {
        let rb = model.classifier_row(plan, b);
        for (r, x) in row.iter_mut().zip(&rb) {
            *r -= x;
        }
    }
    let dir: Vec<f64> = row.iter().zip(gain).map(|(&r, &g)| r as f64 * g as f64 * scale).collect();
    let contrib: Vec<f64> = comps.iter().map(|c| c.v.iter().zip(&dir).map(|(&v, &d)| v as f64 * d).sum()).collect();
    let sum: f64 = contrib.iter().sum();
    let abs_total: f64 = contrib.iter().map(|c| c.abs()).sum::<f64>().max(1e-30);
    let logit = logits[target as usize] as f64 - spec.baseline.map(|b| logits[b as usize] as f64).unwrap_or(0.0);

    Ok(DlaReport {
        header: Header::new(SCHEMA, model, plan, spec.common.top_k, &sites),
        position,
        target,
        baseline: spec.baseline,
        components: comps
            .iter()
            .zip(&contrib)
            .map(|(c, &l)| DlaComponent { name: c.name.clone(), kind: c.kind.to_string(), layer: c.layer, expert: c.expert, gate: c.gate, logit: l as f32, share: (l / abs_total) as f32 })
            .collect(),
        sum: sum as f32,
        logit: logit as f32,
        residual_error: (sum - logit) as f32,
        frozen_norm_scale: scale as f32,
    })
}
