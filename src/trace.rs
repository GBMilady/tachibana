//! Residual stream tracing (wave 3, I1): where in depth a prediction forms (`lens`), which
//! component wrote it (`dla`), what each head attends to (`attn`), and which (site,
//! position) carries the difference between two prompts (`patch`).
//!
//! Everything here is built on the engine probes (`model::probe`, see
//! `docs/engine-probes.md`) and never changes the forward pass. Inputs are token IDs; the
//! caller tokenizes. Every report carries its `schema`, the model, the quantization plan,
//! the probe sites it read, and `exact`, which is true only in FP32: with any N64
//! quantization on, activations are rounded between the sites, so a decomposition or a
//! patch describes the rounded model approximately. `docs/trace.md` has the details.
//!
//! Site names are the engine's (`AnySite::parse` / `label`); [`site`] holds what the three
//! interpretability tools share on top of them.

pub mod attn;
pub mod diverge;
pub mod dla;
pub mod flight_recorder;
pub mod flow;
pub mod hybrid;
pub mod lens;
pub mod patch;
pub mod site;
pub mod tuned_lens;

pub(crate) use site::capture_probe;
pub use site::{parse_site, site_name};

use crate::model::{AnySite, Model, Probe, QuantPlan, Session, Site, Trace};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Why a trace did not produce a report.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TraceError {
    /// The cancel flag was set.
    Cancelled,
    /// The spec cannot be run on this model (the message says why).
    Invalid(String),
}

impl std::fmt::Display for TraceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TraceError::Cancelled => write!(f, "cancelled"),
            TraceError::Invalid(m) => write!(f, "{m}"),
        }
    }
}

impl std::error::Error for TraceError {}

pub(crate) fn invalid<T>(msg: impl Into<String>) -> Result<T, TraceError> {
    Err(TraceError::Invalid(msg.into()))
}

/// Progress of a run: `done` of `total` forward steps (or cells), and what is running.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Progress {
    pub done: usize,
    pub total: usize,
    pub label: String,
}

/// What every trace report says about how it was made.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Header {
    pub schema: String,
    pub model_id: String,
    pub quant: QuantPlan,
    pub quant_label: String,
    /// True only in FP32. With any quantization on, the numbers describe the rounded model
    /// approximately (see the module doc).
    pub exact: bool,
    /// Probe sites the run captured or edited, by name.
    pub sites: Vec<String>,
    /// MoE experts active per token (`null` for a dense model).
    pub top_k: Option<usize>,
}

impl Header {
    pub(crate) fn new<S: Copy + Into<AnySite>>(schema: &str, model: &Model, plan: QuantPlan, top_k: Option<usize>, sites: &[S]) -> Self {
        let mut names: Vec<String> = sites.iter().map(|s| site_name(*s)).collect();
        names.dedup();
        Self {
            schema: schema.to_string(),
            model_id: model.id.clone(),
            quant: plan,
            quant_label: plan.label(),
            exact: plan == QuantPlan::FP32,
            sites: names,
            top_k: model.cfg.is_moe().then(|| top_k.unwrap_or(model.native_top_k())),
        }
    }
}

pub(crate) fn check_tokens(model: &Model, tokens: &[u32], what: &str) -> Result<(), TraceError> {
    if tokens.is_empty() {
        return invalid(format!("{what}: no tokens"));
    }
    if let Some(t) = tokens.iter().find(|&&t| t as usize >= model.cfg.vocab_size) {
        return invalid(format!("{what}: token {t} is outside the {}-token vocabulary", model.cfg.vocab_size));
    }
    Ok(())
}

pub(crate) fn check_top_k(model: &Model, top_k: Option<usize>) -> Result<(), TraceError> {
    match top_k {
        Some(k) if !model.cfg.is_moe() => invalid(format!("top_k={k} given for a model that is not a MoE")),
        Some(k) if k == 0 || k > model.cfg.n_experts => invalid(format!("top_k={k} is outside 1..={}", model.cfg.n_experts)),
        _ => Ok(()),
    }
}

/// A fresh session for `n` tokens (the capacity grows past `seq_len` when the prompt does).
pub(crate) fn session(model: &Arc<Model>, plan: QuantPlan, top_k: Option<usize>, n: usize) -> Session {
    let mut s = Session::with_plan(model.clone(), plan, n.max(model.capacity()));
    if let Some(k) = top_k {
        s.set_top_k(k);
    }
    s
}

/// Steps `tokens` through a fresh session capturing `sites`; one `Trace` per position.
pub(crate) fn capture_run(model: &Arc<Model>, plan: QuantPlan, top_k: Option<usize>, tokens: &[u32], sites: Vec<Site>, cancel: &AtomicBool, tick: impl FnMut(usize)) -> Result<Vec<Trace>, TraceError> {
    capture_run_probe(model, plan, top_k, tokens, Probe::capture(sites), cancel, tick)
}

/// `capture_run` under any capturing probe.
pub(crate) fn capture_run_probe(model: &Arc<Model>, plan: QuantPlan, top_k: Option<usize>, tokens: &[u32], probe: Probe, cancel: &AtomicBool, mut tick: impl FnMut(usize)) -> Result<Vec<Trace>, TraceError> {
    let mut s = session(model, plan, top_k, tokens.len());
    s.set_probe(Some(probe));
    let mut out = Vec::with_capacity(tokens.len());
    for (i, &t) in tokens.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err(TraceError::Cancelled);
        }
        s.step(t);
        out.push(s.take_trace());
        tick(i + 1);
    }
    Ok(out)
}

pub(crate) fn need<'a>(trace: &'a Trace, site: impl Into<AnySite>) -> Result<&'a [f32], TraceError> {
    let site = site.into();
    match trace.get_any(site) {
        Some(v) => Ok(v),
        None => invalid(format!("the engine did not visit {} at position {}", site_name(site), trace.pos)),
    }
}

/// Natural-log softmax in f64.
pub(crate) fn log_softmax(logits: &[f32]) -> Vec<f64> {
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let z: f64 = logits.iter().map(|&l| (l as f64 - m).exp()).sum();
    let log_z = m + z.ln();
    logits.iter().map(|&l| l as f64 - log_z).collect()
}

pub(crate) fn argmax(v: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}

fn default_quant() -> QuantPlan {
    QuantPlan::FP32
}

/// The inputs every trace shares.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Common {
    /// Quantization plan; FP32 (exact) when omitted.
    #[serde(default = "default_quant")]
    pub quant: QuantPlan,
    /// MoE top-k override; the model's own when omitted.
    #[serde(default)]
    pub top_k: Option<usize>,
}

impl Default for Common {
    fn default() -> Self {
        Self { quant: QuantPlan::FP32, top_k: None }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The names this module has always printed and read still do both, now through the
    /// engine's parser (`site`), and the extended sites join them.
    #[test]
    fn site_names_round_trip() {
        for s in [
            Site::Embed,
            Site::ResidPre(3),
            Site::AttnOut(0),
            Site::ResidMid(9),
            Site::FfnHidden(2),
            Site::ExpertHidden(4, 7),
            Site::AnchorHidden(1),
            Site::FfnOut(5),
            Site::ResidPost(6),
            Site::FinalNorm,
            Site::Logits,
            Site::AttnPattern(2, 3),
            Site::Router(8),
            Site::RouterTopK(8),
        ] {
            assert_eq!(parse_site(&site_name(s)), Some(AnySite::Base(s)), "{}", site_name(s));
        }
        assert_eq!(site_name(Site::AttnPattern(2, 3)), "attn.2.3");
        assert_eq!(parse_site("attn_pattern.2.3"), Some(AnySite::Base(Site::AttnPattern(2, 3))));
        assert_eq!(parse_site("head_out.1.0"), Some(AnySite::Ext(crate::model::ExtSite::HeadOut(1, 0))));
        assert_eq!(parse_site("resid_post"), None);
        assert_eq!(parse_site("resid_post.x"), None);
        assert_eq!(parse_site("nope.1"), None);
    }

    #[test]
    fn log_softmax_normalizes() {
        let lp = log_softmax(&[0.0, 1.0, 2.0, -3.0]);
        let total: f64 = lp.iter().map(|l| l.exp()).sum();
        assert!((total - 1.0).abs() < 1e-12);
        assert_eq!(argmax(&[0.0, 1.0, 2.0, -3.0]), 2);
    }
}
