//! Neuron steerer: find the FFN units and MoE experts that fire for a prompt set or a token
//! class (`find`), change them and measure what that does to CE, logits and generated text
//! (`edit`), build and apply residual steering vectors (`vector`), and MoE router analytics
//! (`router`). Built on the engine probes (`model::probe`); `docs/steer.md` has the
//! semantics, what is checked against PyTorch, and what is not.
//!
//! All inputs are token IDs: text is tokenized by the caller. Every report carries
//! `schema`, the model ID, the quant mode, the probe sites used and `exact`, which is true
//! only for FP32. An effect measured in FP32 says nothing certain about the cartridge, so
//! `edit` and `vector::sweep` report FP32 and N64 side by side.
//!
//! **Hidden activations are reported as the value multiplied into `W2`** (after ReLU², the
//! block top-K mask and `expert_gain`), the tensor a torch `forward_pre_hook` on `w2` sees.
//! The engine's `FfnHidden` / `ExpertHidden` sites sit before `expert_gain`, so captures are
//! scaled by the gain here and a clamp is divided by it before it is handed to the engine.

pub mod carve;
pub mod causal;
pub mod controls;
pub mod edit;
pub mod find;
pub mod guard;
pub mod router;
pub mod subspace_sketch;
pub mod vector;
pub mod xray;
pub mod xray_catalog;
pub mod xray_remote;

/// The site names every interpretability package uses: the engine's `AnySite::label` and
/// `AnySite::parse`, shared through `trace::site` (an attention pattern prints as
/// `attn.L.H`).
pub use crate::trace::site::{parse_site, site_name};

use crate::model::{Ffn, Mixer, Model, Probe, QuantMode, QuantPlan, Session, Site};
use crate::sample::{Rng, SampleParams, Sampler};
use anyhow::{anyhow, bail, Result};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// The two modes results are reported in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Quant {
    Fp32,
    N64,
}

impl Quant {
    pub const BOTH: [Quant; 2] = [Quant::Fp32, Quant::N64];
    pub fn mode(self) -> QuantMode {
        match self {
            Quant::Fp32 => QuantMode::FP32,
            Quant::N64 => QuantMode::N64,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Quant::Fp32 => "fp32",
            Quant::N64 => "n64",
        }
    }
    /// Only FP32 results are exact with respect to the reference; N64 results carry
    /// activation and KV rounding.
    pub fn exact(self) -> bool {
        self == Quant::Fp32
    }
}

pub(crate) fn d_quants() -> Vec<Quant> {
    Quant::BOTH.to_vec()
}

/// The modes as `(plan, label)`, for `trace::site::EditReference`.
pub(crate) fn plans(quants: &[Quant]) -> Vec<(QuantPlan, String)> {
    quants.iter().map(|q| (QuantPlan::from(q.mode()), q.label().to_string())).collect()
}

/// Which hidden vector of a layer an intervention or statistic refers to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Target {
    /// The main FFN of a dense layer, or (with `expert`) a routed MoE expert.
    #[default]
    Ffn,
    /// The dense Q4 anchor spine.
    Anchor,
    /// The always-on shared expert of a MoE layer.
    Shared,
}

/// A set of token IDs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TokenClass {
    /// `id < 32`: the canonical specials, as `eval_lain_val_ce` buckets them.
    Special,
    /// IDs 10..=24: the action tokens of the SFT weight rule.
    Action,
    Ids(Vec<u32>),
}

impl TokenClass {
    pub fn contains(&self, id: u32) -> bool {
        match self {
            TokenClass::Special => id < 32,
            TokenClass::Action => (10..=24).contains(&id),
            TokenClass::Ids(v) => v.contains(&id),
        }
    }
}

/// Whether a class is matched on the token at a position or on the token that follows it
/// (the one the position predicts).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClassOn {
    #[default]
    Current,
    Next,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Progress {
    pub done: usize,
    pub total: usize,
    pub label: String,
}

fn ffn_of(model: &Model, site: Site) -> Option<&Ffn> {
    match site {
        Site::FfnHidden(l) => match &model.layers.get(l)?.mixer {
            Mixer::Dense(f) => Some(f),
            Mixer::Moe(m) => m.shared.as_ref(),
        },
        Site::ExpertHidden(l, e) => match &model.layers.get(l)?.mixer {
            Mixer::Moe(m) => m.experts.get(e),
            Mixer::Dense(_) => None,
        },
        _ => None,
    }
}

/// `expert_gain` of a hidden site, when the FFN has one (scale-free ternary).
pub fn gain_of(model: &Model, site: Site) -> Option<&[f32]> {
    match ffn_of(model, site)? {
        Ffn::Relu2(r) => r.gain.as_deref(),
        Ffn::Swiglu(_) => None,
    }
}

/// Block size of a block-sparse FFN at this site.
pub fn block_of(model: &Model, site: Site) -> Option<usize> {
    match ffn_of(model, site)? {
        Ffn::Relu2(r) if r.block > 0 => Some(r.block),
        _ => None,
    }
}

/// Every hidden site of the model: main FFN / shared expert, anchor, routed experts.
pub fn hidden_sites(model: &Model) -> Vec<Site> {
    let mut v = Vec::new();
    for l in 0..model.cfg.n_layers {
        for s in [Site::FfnHidden(l), Site::AnchorHidden(l)] {
            if model.hidden_width(s).is_some() {
                v.push(s);
            }
        }
        if model.cfg.is_moe() {
            for e in 0..model.cfg.n_experts {
                v.push(Site::ExpertHidden(l, e));
            }
        }
    }
    v
}

/// The hidden site a `(layer, expert, target)` triple names, with the errors a caller
/// should see for a wrong combination.
pub fn hidden_site(model: &Model, layer: usize, expert: Option<usize>, target: Target) -> Result<Site> {
    let cfg = &model.cfg;
    if layer >= cfg.n_layers {
        bail!("layer {layer} out of range (model has {} layers)", cfg.n_layers);
    }
    let site = match (cfg.is_moe(), expert, target) {
        (true, Some(e), Target::Ffn) => {
            if e >= cfg.n_experts {
                bail!("expert {e} out of range (layer has {} experts)", cfg.n_experts);
            }
            Site::ExpertHidden(layer, e)
        }
        (true, None, Target::Shared) => Site::FfnHidden(layer),
        (true, None, Target::Ffn) => bail!("a MoE layer needs `expert` or `target: shared`"),
        (true, Some(_), _) => bail!("give either `expert` or `target`, not both"),
        (true, None, Target::Anchor) => bail!("a MoE layer has no anchor; use `target: shared`"),
        (false, Some(_), _) => bail!("`expert` given for a dense model"),
        (false, None, Target::Ffn) => Site::FfnHidden(layer),
        (false, None, Target::Anchor) => Site::AnchorHidden(layer),
        (false, None, Target::Shared) => bail!("a dense layer has no shared expert; use `target: anchor`"),
    };
    if model.hidden_width(site).is_none() {
        bail!("this model has no {}", site_name(site));
    }
    Ok(site)
}

/// `(target, expert)` of a hidden site, for reports.
pub(crate) fn target_of(model: &Model, site: Site) -> (Target, Option<usize>) {
    match site {
        Site::ExpertHidden(_, e) => (Target::Ffn, Some(e)),
        Site::AnchorHidden(_) => (Target::Anchor, None),
        Site::FfnHidden(_) if model.cfg.is_moe() => (Target::Shared, None),
        _ => (Target::Ffn, None),
    }
}

/// `log softmax(logits)[id]`, in f64.
pub fn logprob(logits: &[f32], id: u32) -> f64 {
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let z: f64 = logits.iter().map(|&l| (l as f64 - m).exp()).sum();
    logits[id as usize] as f64 - m - z.ln()
}

/// `KL(base || edited)` between the next-token distributions of two logit vectors, nats.
pub fn kl(base: &[f32], edited: &[f32]) -> f64 {
    let stats = |l: &[f32]| {
        let m = l.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let z: f64 = l.iter().map(|&v| (v as f64 - m).exp()).sum();
        m + z.ln()
    };
    let (zb, ze) = (stats(base), stats(edited));
    let mut k = 0f64;
    for (&b, &e) in base.iter().zip(edited) {
        let lb = b as f64 - zb;
        let p = lb.exp();
        if p > 0.0 {
            k += p * (lb - (e as f64 - ze));
        }
    }
    k.max(0.0)
}

/// A fresh session in `quant` with an optional probe and MoE top-k.
pub(crate) fn session(model: &Arc<Model>, quant: Quant, top_k: Option<usize>, probe: Option<Probe>) -> Session {
    let mut s = Session::new(model.clone(), quant.mode());
    if let Some(k) = top_k {
        s.set_top_k(k);
    }
    s.set_probe(probe);
    s
}

/// Tokens a session can take from a document.
pub(crate) fn clip<'a>(model: &Model, tokens: &'a [u32]) -> &'a [u32] {
    &tokens[..tokens.len().min(model.capacity())]
}

pub(crate) fn check_tokens(model: &Model, docs: &[Vec<u32>], what: &str) -> Result<()> {
    for (i, d) in docs.iter().enumerate() {
        if let Some(&t) = d.iter().find(|&&t| t as usize >= model.cfg.vocab_size) {
            return Err(anyhow!("{what} {i}: token {t} is outside the {}-token vocabulary", model.cfg.vocab_size));
        }
    }
    Ok(())
}

/// Sampling settings for the generation measurements.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenSpec {
    #[serde(default = "d_max_tokens")]
    pub max_tokens: usize,
    /// `<= 0` is greedy.
    #[serde(default)]
    pub temperature: f32,
    #[serde(default = "d_top_p")]
    pub top_p: f32,
    #[serde(default = "d_seed")]
    pub seed: u64,
    /// Generation stops after one of these (default: `<|eos|>` and `<|end|>`).
    #[serde(default = "d_stop")]
    pub stop: Vec<u32>,
}

fn d_max_tokens() -> usize {
    32
}
fn d_top_p() -> f32 {
    1.0
}
fn d_seed() -> u64 {
    42
}
fn d_stop() -> Vec<u32> {
    vec![crate::tok::EOS, crate::tok::END]
}

impl Default for GenSpec {
    fn default() -> Self {
        Self { max_tokens: d_max_tokens(), temperature: 0.0, top_p: d_top_p(), seed: d_seed(), stop: d_stop() }
    }
}

/// Feeds `prompt` and generates from one seed. The probe, when given, is attached from
/// position `probe_from` on (0 = during the prompt too).
pub(crate) fn generate(model: &Arc<Model>, quant: Quant, top_k: Option<usize>, probe: Option<&Probe>, probe_from: usize, prompt: &[u32], g: &GenSpec) -> Vec<u32> {
    let prompt = clip(model, prompt);
    let mut s = session(model, quant, top_k, None);
    let mut out = Vec::new();
    if prompt.is_empty() {
        return out;
    }
    for (i, &t) in prompt.iter().enumerate() {
        if i == probe_from {
            s.set_probe(probe.cloned());
        }
        s.step(t);
    }
    if probe_from >= prompt.len() {
        s.set_probe(probe.cloned());
    }
    let mut rng = Rng::new(g.seed);
    let mut sampler = Sampler::default();
    let params = SampleParams { temperature: g.temperature, top_p: g.top_p };
    while out.len() < g.max_tokens {
        let id = sampler.sample(s.logits(), params, &mut rng);
        out.push(id);
        if g.stop.contains(&id) || s.remaining() == 0 {
            break;
        }
        s.step(id);
    }
    out
}

/// Two generations from one seed, compared.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GenPair {
    pub prompt: usize,
    pub seed: u64,
    pub base: Vec<u32>,
    pub edited: Vec<u32>,
    /// Tokens both produced (the shorter length).
    pub common: usize,
    /// Of those, positions with the same token.
    pub same_tokens: usize,
    /// First position where they differ (including one ending before the other).
    pub first_divergence: Option<usize>,
}

pub(crate) fn gen_pair(prompt: usize, seed: u64, base: Vec<u32>, edited: Vec<u32>) -> GenPair {
    let common = base.len().min(edited.len());
    let same_tokens = (0..common).filter(|&i| base[i] == edited[i]).count();
    let first_divergence = (0..common).find(|&i| base[i] != edited[i]).or((base.len() != edited.len()).then_some(common));
    GenPair { prompt, seed, base, edited, common, same_tokens, first_divergence }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The names this module has always printed and read still do both, now through the
    /// engine's parser (`trace::site`).
    #[test]
    fn site_names_round_trip() {
        use crate::model::{AnySite, ExtSite};
        for s in [Site::Embed, Site::ResidPre(3), Site::AttnOut(1), Site::ResidMid(0), Site::FfnHidden(9), Site::ExpertHidden(2, 7), Site::AnchorHidden(4), Site::FfnOut(5), Site::ResidPost(6), Site::FinalNorm, Site::Logits, Site::AttnPattern(1, 4), Site::Router(8), Site::RouterTopK(8)] {
            assert_eq!(parse_site(&site_name(s)), Some(AnySite::Base(s)), "{}", site_name(s));
        }
        assert_eq!(site_name(Site::AttnPattern(1, 4)), "attn.1.4");
        // the engine's own label for the pattern, which this module's parser did not read
        assert_eq!(parse_site("attn_pattern.1.4"), Some(AnySite::Base(Site::AttnPattern(1, 4))));
        assert_eq!(parse_site("expert_gates.2"), Some(AnySite::Ext(ExtSite::ExpertGates(2))));
        assert_eq!(parse_site("expert_hidden.2"), None);
        assert_eq!(parse_site("resid_post.2.1"), None);
        assert_eq!(parse_site("nonsense.1"), None);
    }

    #[test]
    fn kl_and_logprob() {
        let a = [0.0f32, 1.0, 2.0, -1.0];
        assert!(kl(&a, &a) < 1e-12);
        let b = [2.0f32, 1.0, 0.0, -1.0];
        assert!(kl(&a, &b) > 0.1);
        let total: f64 = (0..4).map(|i| logprob(&a, i).exp()).sum();
        assert!((total - 1.0).abs() < 1e-9);
        // a constant shift of the logits changes nothing
        let c: Vec<f32> = a.iter().map(|v| v + 5.0).collect();
        assert!(kl(&a, &c) < 1e-9);
    }

    #[test]
    fn token_classes() {
        assert!(TokenClass::Special.contains(31) && !TokenClass::Special.contains(32));
        assert!(TokenClass::Action.contains(10) && TokenClass::Action.contains(24) && !TokenClass::Action.contains(9) && !TokenClass::Action.contains(25));
        assert!(TokenClass::Ids(vec![7, 300]).contains(300));
    }

    #[test]
    fn gen_pair_divergence() {
        let p = gen_pair(0, 1, vec![1, 2, 3], vec![1, 2, 3]);
        assert_eq!((p.common, p.same_tokens, p.first_divergence), (3, 3, None));
        let p = gen_pair(0, 1, vec![1, 2, 3], vec![1, 9, 3, 4]);
        assert_eq!((p.common, p.same_tokens, p.first_divergence), (3, 2, Some(1)));
        let p = gen_pair(0, 1, vec![1, 2], vec![1, 2, 3]);
        assert_eq!(p.first_divergence, Some(2));
    }
}
