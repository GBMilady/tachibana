//! Probe points in the forward pass: capture what flows through a site, or edit it before
//! anything downstream uses it. This is the engine side of residual-stream tracing, neuron
//! steering and activation patching; `docs/engine-probes.md` says exactly where each site
//! sits, also relative to the QAT rounding steps.
//!
//! A session without a probe pays one `Option` check per site and nothing else.

use crate::config::ModelConfig;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

/// A place in `Session::step`. Layer indices are 0-based.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Site {
    /// The token's residual-stream input (after `emb_proj` when the embedding is factorized);
    /// also the `x0` every later layer blends back in. `[dim]`
    Embed,
    /// The block input, after the x0 blend and the U-Net skip add. `[dim]`
    ResidPre(usize),
    /// Attention output (after `wo`), before it joins the residual stream. `[dim]`
    AttnOut(usize),
    /// Residual stream between attention and FFN. Absent in parallel attn+ffn blocks. `[dim]`
    ResidMid(usize),
    /// Hidden activation of the layer's main FFN: post-ReLU² (after the block-sparse cap),
    /// before `expert_gain`; for SwiGLU the gated hidden `silu(w1 x) * w3 x`. In a MoE layer
    /// this is the *shared* expert. `[hidden]`
    FfnHidden(usize),
    /// The same for routed MoE expert `(layer, expert)`, visited only when it ran. `[moe_hidden]`
    ExpertHidden(usize, usize),
    /// Hidden activation of the dense Q4 anchor spine (post-ReLU²). `[shared_hidden]`
    AnchorHidden(usize),
    /// What the FFN / MoE adds to the residual stream (anchor and shared expert included). `[dim]`
    FfnOut(usize),
    /// Residual stream after the block. `[dim]`
    ResidPost(usize),
    /// Output of the final norm: the classifier's input. `[dim]`
    FinalNorm,
    /// Next-token logits. `[vocab]`
    Logits,
    /// Attention weights of query head `(layer, head)` over the positions it attends:
    /// index 0 is position `max(0, pos + 1 - window)`, the last entry is the current
    /// position. `[attended positions]`
    AttnPattern(usize, usize),
    /// Raw router logits, before the bias and the top-k selection. `[n_experts]`
    Router(usize),
    /// Capture only: the selected experts in rank order followed by their gate weights.
    /// `[2 * k]`
    RouterTopK(usize),
}

/// Sites added by the second engine pass. They are a second enum, not more `Site` variants,
/// because the tools built on the first pass match `Site` exhaustively: `Site` keeps exactly
/// its first-pass list. A probe captures them with `Probe::capture_ext`, edits them with
/// `Edit::Ext` and reads them with `Trace::get_ext`; `AnySite` names either kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExtSite {
    /// Output of query head `(layer, head)` before `wo`: `sum(weights * V)` over the
    /// attended positions. The concatenation over heads is `wo`'s input. `[head_dim]`
    HeadOut(usize, usize),
    /// What the active LoRA adapter adds to the output of one linear of `layer`:
    /// `(alpha / rank) * scale * B (A x)`. The second field is the target index in LNLR
    /// order (`0..7` = q, k, v, o, w1, w2, w3). Visited only while an adapter with that
    /// target is attached. `[out_dim of the linear]`
    LoraDelta(usize, usize),
    /// The main FFN's hidden activation after `expert_gain`: exactly what the down
    /// projection `w2` is given, before its BF8 rounding. Equal to `Site::FfnHidden` where
    /// the FFN has no gain (SwiGLU included). In a MoE layer this is the shared expert.
    /// An edit here sets a unit's contribution whatever its gain is. `[hidden]`
    FfnGained(usize),
    /// The same for routed MoE expert `(layer, expert)`, visited only when it ran. `[moe_hidden]`
    ExpertGained(usize, usize),
    /// Capture only: the block-sparse top-K mask of the main FFN, one entry per hidden block,
    /// 1.0 for a block the cap kept and 0.0 for one it zeroed (all ones where the layer has
    /// blocks but no cap is active). Visited only in block-sparse FFNs. `[hidden / block]`
    SparseMask(usize),
    /// Capture only: the gate weight of every MoE expert at this position, 0.0 for the
    /// experts that did not run (the reference's dense `gate_w`). `[n_experts]`
    ExpertGates(usize),
}

/// LNLR target names in bit order; `ExtSite::LoraDelta(layer, i)` indexes this.
pub const LORA_TARGETS: [&str; 7] = ["q", "k", "v", "o", "w1", "w2", "w3"];

/// A first-pass `Site` or an `ExtSite`: one name for any place a probe can look at.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(untagged)]
pub enum AnySite {
    Base(Site),
    Ext(ExtSite),
}

impl From<Site> for AnySite {
    fn from(s: Site) -> Self {
        AnySite::Base(s)
    }
}

impl From<ExtSite> for AnySite {
    fn from(s: ExtSite) -> Self {
        AnySite::Ext(s)
    }
}

impl AnySite {
    pub fn layer(&self) -> Option<usize> {
        match self {
            AnySite::Base(s) => s.layer(),
            AnySite::Ext(s) => Some(s.layer()),
        }
    }
    pub fn label(&self) -> String {
        match self {
            AnySite::Base(s) => s.label(),
            AnySite::Ext(s) => s.label(),
        }
    }
    /// Parses any site label (`Site::parse`, then `ExtSite::parse`).
    pub fn parse(s: &str) -> Option<AnySite> {
        Site::parse(s).map(AnySite::Base).or_else(|| ExtSite::parse(s).map(AnySite::Ext))
    }
    /// Sites a probe can record but not edit.
    pub fn capture_only(&self) -> bool {
        match self {
            AnySite::Base(s) => matches!(s, Site::RouterTopK(_)),
            AnySite::Ext(s) => s.capture_only(),
        }
    }
}

/// `name`, `name.L` or `name.L.X` split into the name and its indices.
fn split_label(s: &str) -> Option<(&str, Vec<&str>)> {
    let mut it = s.split('.');
    let head = it.next()?;
    Some((head, it.collect()))
}

fn num(s: &str) -> Option<usize> {
    // digits only: `usize::from_str` would also take a leading `+`
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse().ok()
}

impl ExtSite {
    pub fn layer(&self) -> usize {
        match *self {
            ExtSite::HeadOut(l, _) | ExtSite::LoraDelta(l, _) | ExtSite::FfnGained(l) | ExtSite::ExpertGained(l, _) | ExtSite::SparseMask(l) | ExtSite::ExpertGates(l) => l,
        }
    }

    /// Sites a probe can record but not edit.
    pub fn capture_only(&self) -> bool {
        matches!(self, ExtSite::SparseMask(_) | ExtSite::ExpertGates(_))
    }

    /// The per-head attention outputs (`HeadOut`) of every layer: what per-head direct logit
    /// attribution and head patching read.
    pub fn heads(cfg: &ModelConfig) -> Vec<ExtSite> {
        (0..cfg.n_layers).flat_map(|l| (0..cfg.n_heads).map(move |h| ExtSite::HeadOut(l, h))).collect()
    }

    /// Every extended site this model can visit without an adapter, in visiting order
    /// (`LoraDelta` exists only while an adapter is attached, and is named directly).
    pub fn all(cfg: &ModelConfig) -> Vec<ExtSite> {
        let mut v = Vec::new();
        for l in 0..cfg.n_layers {
            v.extend((0..cfg.n_heads).map(|h| ExtSite::HeadOut(l, h)));
            if cfg.is_moe() {
                v.push(ExtSite::ExpertGates(l));
                if cfg.shared_hidden_dim > 0 {
                    v.push(ExtSite::FfnGained(l));
                }
                v.extend((0..cfg.n_experts).map(|e| ExtSite::ExpertGained(l, e)));
            } else {
                if cfg.ffn_type == "relu2" && cfg.sparse_block_size > 0 {
                    v.push(ExtSite::SparseMask(l));
                }
                v.push(ExtSite::FfnGained(l));
            }
        }
        v
    }

    pub fn label(&self) -> String {
        match *self {
            ExtSite::HeadOut(l, h) => format!("head_out.{l}.{h}"),
            ExtSite::LoraDelta(l, t) => format!("lora_delta.{l}.{}", LORA_TARGETS.get(t).copied().unwrap_or("?")),
            ExtSite::FfnGained(l) => format!("ffn_gained.{l}"),
            ExtSite::ExpertGained(l, e) => format!("expert_gained.{l}.{e}"),
            ExtSite::SparseMask(l) => format!("sparse_mask.{l}"),
            ExtSite::ExpertGates(l) => format!("expert_gates.{l}"),
        }
    }

    /// Inverse of `label`. A `lora_delta` target is its LNLR name (`lora_delta.0.w2`).
    pub fn parse(s: &str) -> Option<ExtSite> {
        let (head, rest) = split_label(s)?;
        Some(match (head, rest.as_slice()) {
            ("head_out", [l, h]) => ExtSite::HeadOut(num(l)?, num(h)?),
            ("lora_delta", [l, t]) => ExtSite::LoraDelta(num(l)?, LORA_TARGETS.iter().position(|n| n == t)?),
            ("ffn_gained", [l]) => ExtSite::FfnGained(num(l)?),
            ("expert_gained", [l, e]) => ExtSite::ExpertGained(num(l)?, num(e)?),
            ("sparse_mask", [l]) => ExtSite::SparseMask(num(l)?),
            ("expert_gates", [l]) => ExtSite::ExpertGates(num(l)?),
            _ => return None,
        })
    }
}

impl Site {
    pub fn layer(&self) -> Option<usize> {
        match *self {
            Site::ResidPre(l) | Site::AttnOut(l) | Site::ResidMid(l) | Site::FfnHidden(l) | Site::ExpertHidden(l, _) | Site::AnchorHidden(l) | Site::FfnOut(l) | Site::ResidPost(l) | Site::AttnPattern(l, _) | Site::Router(l) | Site::RouterTopK(l) => Some(l),
            Site::Embed | Site::FinalNorm | Site::Logits => None,
        }
    }

    /// `Embed` and every `ResidPost`: the residual stream layer by layer.
    pub fn residual_stream(cfg: &ModelConfig) -> Vec<Site> {
        std::iter::once(Site::Embed).chain((0..cfg.n_layers).map(Site::ResidPost)).collect()
    }

    /// Every site this model can visit (the extended sites are listed by `ExtSite::all`).
    pub fn all(cfg: &ModelConfig) -> Vec<Site> {
        let mut v = vec![Site::Embed];
        for l in 0..cfg.n_layers {
            v.push(Site::ResidPre(l));
            for h in 0..cfg.n_heads {
                v.push(Site::AttnPattern(l, h));
            }
            v.push(Site::AttnOut(l));
            if !cfg.parallel_attn_ffn {
                v.push(Site::ResidMid(l));
            }
            if cfg.is_moe() {
                v.push(Site::Router(l));
                v.push(Site::RouterTopK(l));
                if cfg.shared_hidden_dim > 0 {
                    v.push(Site::FfnHidden(l));
                }
                for e in 0..cfg.n_experts {
                    v.push(Site::ExpertHidden(l, e));
                }
            } else {
                v.push(Site::FfnHidden(l));
                if cfg.shared_hidden_dim > 0 && cfg.ffn_type == "relu2" {
                    v.push(Site::AnchorHidden(l));
                }
            }
            v.push(Site::FfnOut(l));
            v.push(Site::ResidPost(l));
        }
        v.push(Site::FinalNorm);
        v.push(Site::Logits);
        v
    }

    pub fn label(&self) -> String {
        match *self {
            Site::Embed => "embed".into(),
            Site::ResidPre(l) => format!("resid_pre.{l}"),
            Site::AttnOut(l) => format!("attn_out.{l}"),
            Site::ResidMid(l) => format!("resid_mid.{l}"),
            Site::FfnHidden(l) => format!("ffn_hidden.{l}"),
            Site::ExpertHidden(l, e) => format!("expert_hidden.{l}.{e}"),
            Site::AnchorHidden(l) => format!("anchor_hidden.{l}"),
            Site::FfnOut(l) => format!("ffn_out.{l}"),
            Site::ResidPost(l) => format!("resid_post.{l}"),
            Site::FinalNorm => "final_norm".into(),
            Site::Logits => "logits".into(),
            Site::AttnPattern(l, h) => format!("attn_pattern.{l}.{h}"),
            Site::Router(l) => format!("router.{l}"),
            Site::RouterTopK(l) => format!("router_topk.{l}"),
        }
    }

    /// Inverse of `label`, for the site strings every tool takes. The attention pattern is
    /// also accepted under the tools' shorter name `attn.L.H`. `None` for an unknown name,
    /// a missing or extra index, or an index that is not a plain number. The indices are
    /// not checked against a model.
    pub fn parse(s: &str) -> Option<Site> {
        let (head, rest) = split_label(s)?;
        Some(match (head, rest.as_slice()) {
            ("embed", []) => Site::Embed,
            ("final_norm", []) => Site::FinalNorm,
            ("logits", []) => Site::Logits,
            ("resid_pre", [l]) => Site::ResidPre(num(l)?),
            ("attn_out", [l]) => Site::AttnOut(num(l)?),
            ("resid_mid", [l]) => Site::ResidMid(num(l)?),
            ("ffn_hidden", [l]) => Site::FfnHidden(num(l)?),
            ("anchor_hidden", [l]) => Site::AnchorHidden(num(l)?),
            ("ffn_out", [l]) => Site::FfnOut(num(l)?),
            ("resid_post", [l]) => Site::ResidPost(num(l)?),
            ("router", [l]) => Site::Router(num(l)?),
            ("router_topk", [l]) => Site::RouterTopK(num(l)?),
            ("expert_hidden", [l, e]) => Site::ExpertHidden(num(l)?, num(e)?),
            ("attn_pattern" | "attn", [l, h]) => Site::AttnPattern(num(l)?, num(h)?),
            _ => return None,
        })
    }
}

/// Which positions an edit applies to. The position is the index of the token being
/// stepped (`Session::pos()` before the step).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum When {
    #[default]
    Always,
    /// This position and every later one.
    From(usize),
    /// Only this position.
    At(usize),
}

impl When {
    #[inline]
    pub fn hits(self, pos: usize) -> bool {
        match self {
            When::Always => true,
            When::From(p) => pos >= p,
            When::At(p) => pos == p,
        }
    }
}

/// A change applied at a site before anything downstream reads it. Edits run in list order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Edit {
    /// `x += scale * vector` (a steering vector; shorter of the two lengths).
    Add { site: Site, vector: Vec<f32>, scale: f32, when: When },
    /// `x[index] *= factor`.
    Scale { site: Site, index: usize, factor: f32, when: When },
    /// `x[index] = value`.
    Set { site: Site, index: usize, value: f32, when: When },
    /// `x[i] = 0` for each index (ablation).
    Zero { site: Site, indices: Vec<usize>, when: When },
    /// Route this layer to exactly these experts (in this order), whatever the router scores.
    /// Gate weights still come from the router rule over the forced set.
    ForceExperts { layer: usize, experts: Vec<usize>, when: When },
    /// Never select these experts in this layer; top-k is taken over the rest.
    BanExperts { layer: usize, experts: Vec<usize>, when: When },
    /// `x = vector` (activation patching: put another run's activation here). Entries beyond
    /// the shorter of the two lengths are left alone.
    Replace { site: Site, vector: Vec<f32>, when: When },
    /// `op` applied at an extended site (the capture-only ones ignore it).
    Ext { site: ExtSite, op: EditOp, when: When },
}

/// What an `Edit::Ext` does to its site's vector: the same operations the `Site` edits have.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EditOp {
    /// `x += scale * vector` (shorter of the two lengths).
    Add { vector: Vec<f32>, scale: f32 },
    /// `x[index] *= factor`.
    Scale { index: usize, factor: f32 },
    /// `x[index] = value`.
    Set { index: usize, value: f32 },
    /// `x[i] = 0` for each index.
    Zero { indices: Vec<usize> },
    /// `x = vector` (entries beyond the shorter of the two lengths are left alone).
    Replace { vector: Vec<f32> },
}

impl EditOp {
    pub fn add(vector: Vec<f32>, scale: f32) -> Self {
        EditOp::Add { vector, scale }
    }
    pub fn scale(index: usize, factor: f32) -> Self {
        EditOp::Scale { index, factor }
    }
    pub fn set(index: usize, value: f32) -> Self {
        EditOp::Set { index, value }
    }
    pub fn zero(indices: Vec<usize>) -> Self {
        EditOp::Zero { indices }
    }
    pub fn replace(vector: Vec<f32>) -> Self {
        EditOp::Replace { vector }
    }

    pub fn apply(&self, v: &mut [f32]) {
        match self {
            EditOp::Add { vector, scale } => {
                for (x, a) in v.iter_mut().zip(vector) {
                    *x += scale * a;
                }
            }
            EditOp::Scale { index, factor } => {
                if let Some(x) = v.get_mut(*index) {
                    *x *= factor;
                }
            }
            EditOp::Set { index, value } => {
                if let Some(x) = v.get_mut(*index) {
                    *x = *value;
                }
            }
            EditOp::Zero { indices } => {
                for &i in indices {
                    if let Some(x) = v.get_mut(i) {
                        *x = 0.0;
                    }
                }
            }
            EditOp::Replace { vector } => {
                for (x, a) in v.iter_mut().zip(vector) {
                    *x = *a;
                }
            }
        }
    }
}

impl Edit {
    pub fn add(site: Site, vector: Vec<f32>, scale: f32) -> Self {
        Edit::Add { site, vector, scale, when: When::Always }
    }
    pub fn scale(site: Site, index: usize, factor: f32) -> Self {
        Edit::Scale { site, index, factor, when: When::Always }
    }
    pub fn set(site: Site, index: usize, value: f32) -> Self {
        Edit::Set { site, index, value, when: When::Always }
    }
    pub fn zero(site: Site, indices: Vec<usize>) -> Self {
        Edit::Zero { site, indices, when: When::Always }
    }
    pub fn force_experts(layer: usize, experts: Vec<usize>) -> Self {
        Edit::ForceExperts { layer, experts, when: When::Always }
    }
    pub fn ban_experts(layer: usize, experts: Vec<usize>) -> Self {
        Edit::BanExperts { layer, experts, when: When::Always }
    }
    pub fn replace(site: Site, vector: Vec<f32>) -> Self {
        Edit::Replace { site, vector, when: When::Always }
    }
    /// One `Replace` per position: patch `site` with `vectors[i]` at position `first + i`.
    /// With this a whole patched run is one pass, with no truncate-and-restep.
    pub fn patch_run(site: Site, first: usize, vectors: impl IntoIterator<Item = Vec<f32>>) -> Vec<Edit> {
        vectors.into_iter().enumerate().map(|(i, v)| Edit::Replace { site, vector: v, when: When::At(first + i) }).collect()
    }
    /// An edit at an extended site: `Edit::ext(ExtSite::HeadOut(2, 1), EditOp::zero(units))`.
    pub fn ext(site: ExtSite, op: EditOp) -> Self {
        Edit::Ext { site, op, when: When::Always }
    }
    /// `patch_run` for an extended site.
    pub fn patch_run_ext(site: ExtSite, first: usize, vectors: impl IntoIterator<Item = Vec<f32>>) -> Vec<Edit> {
        vectors.into_iter().enumerate().map(|(i, v)| Edit::Ext { site, op: EditOp::Replace { vector: v }, when: When::At(first + i) }).collect()
    }
    /// Restricts the edit to some positions.
    pub fn when(mut self, w: When) -> Self {
        match &mut self {
            Edit::Add { when, .. } | Edit::Scale { when, .. } | Edit::Set { when, .. } | Edit::Zero { when, .. } | Edit::ForceExperts { when, .. } | Edit::BanExperts { when, .. } | Edit::Replace { when, .. } | Edit::Ext { when, .. } => *when = w,
        }
        self
    }
}

/// What to record and what to change. Attach with `Session::set_probe`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Probe {
    /// Sites recorded into the step's `Trace` (after any edits at that site).
    #[serde(default)]
    pub capture: Vec<Site>,
    #[serde(default)]
    pub edits: Vec<Edit>,
    /// Extended sites recorded into `Trace::ext`. Left out of the serialized form when
    /// empty, so a first-pass probe serializes as it always did.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub capture_ext: Vec<ExtSite>,
}

impl Probe {
    pub fn capture(sites: impl IntoIterator<Item = Site>) -> Self {
        Self { capture: sites.into_iter().collect(), ..Self::default() }
    }
    /// A probe recording these extended sites.
    pub fn capture_ext(sites: impl IntoIterator<Item = ExtSite>) -> Self {
        Self { capture_ext: sites.into_iter().collect(), ..Self::default() }
    }
    pub fn capture_all(cfg: &ModelConfig) -> Self {
        Self::capture(Site::all(cfg))
    }
    pub fn edits(edits: impl IntoIterator<Item = Edit>) -> Self {
        Self { edits: edits.into_iter().collect(), ..Self::default() }
    }
    pub fn with_edit(mut self, e: Edit) -> Self {
        self.edits.push(e);
        self
    }
    pub fn with_capture(mut self, s: Site) -> Self {
        self.capture.push(s);
        self
    }
    pub fn with_capture_ext(mut self, s: ExtSite) -> Self {
        self.capture_ext.push(s);
        self
    }
}

/// The captures of one step, in the order the sites were visited.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Trace {
    /// Position of the token that was stepped.
    pub pos: usize,
    pub token: u32,
    pub sites: Vec<(Site, Vec<f32>)>,
    /// Captures of extended sites, in visiting order (left out of the serialized form when
    /// empty).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ext: Vec<(ExtSite, Vec<f32>)>,
}

impl Trace {
    pub fn get(&self, site: Site) -> Option<&[f32]> {
        self.sites.iter().find(|(s, _)| *s == site).map(|(_, v)| &v[..])
    }
    pub fn get_ext(&self, site: ExtSite) -> Option<&[f32]> {
        self.ext.iter().find(|(s, _)| *s == site).map(|(_, v)| &v[..])
    }
    /// Either kind of site.
    pub fn get_any(&self, site: impl Into<AnySite>) -> Option<&[f32]> {
        match site.into() {
            AnySite::Base(s) => self.get(s),
            AnySite::Ext(s) => self.get_ext(s),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.sites.is_empty() && self.ext.is_empty()
    }
    pub fn bytes(&self) -> usize {
        self.sites.iter().map(|(_, v)| v.capacity() * 4 + 24).sum::<usize>() + self.ext.iter().map(|(_, v)| v.capacity() * 4 + 24).sum::<usize>()
    }
}

/// Streaming consumer for activation captures (`compute -> hand off -> drop`).
///
/// Attach a `TraceSink` via `Session::set_probe_with_sink` or
/// `TransformerSession::set_probe_with_sink` for long-context sweeps, activation dumps, or
/// agent-mapped slices: each captured tensor is handed off directly as `&[f32]` without
/// buffering copies inside `Trace::sites`, keeping probe memory O(1) across arbitrarily
/// long sequences.
pub trait TraceSink: Send {
    fn on_step_begin(&mut self, _pos: usize, _token: u32) {}
    fn on_site(&mut self, pos: usize, site: AnySite, values: &[f32]);
    fn on_step_end(&mut self, _pos: usize) {}
}

/// A probe attached to a session, with its lookup sets and the current step's trace.
pub(crate) struct ProbeState {
    pub probe: Probe,
    capture: HashSet<Site>,
    capture_ext: HashSet<ExtSite>,
    pub trace: Trace,
    pub sink: Option<Box<dyn TraceSink>>,
}

impl ProbeState {
    pub fn new(probe: Probe) -> Self {
        let capture = probe.capture.iter().copied().collect();
        let capture_ext = probe.capture_ext.iter().copied().collect();
        Self { probe, capture, capture_ext, trace: Trace::default(), sink: None }
    }

    pub fn with_sink(probe: Probe, sink: Box<dyn TraceSink>) -> Self {
        let mut st = Self::new(probe);
        st.sink = Some(sink);
        st
    }

    /// Starts a step: in buffered mode resets `self.trace`; in streaming mode notifies `sink`
    /// without retaining any site buffers.
    pub fn begin(&mut self, pos: usize, token: u32) {
        self.trace = Trace { pos, token, sites: Vec::new(), ext: Vec::new() };
        if let Some(sink) = &mut self.sink {
            sink.on_step_begin(pos, token);
        }
    }

    /// Marks the end of a step for streaming sinks.
    pub fn finish_step(&mut self) {
        if let Some(sink) = &mut self.sink {
            sink.on_step_end(self.trace.pos);
        }
    }

    /// Applies the edits for `site`, then records or streams it if captured.
    pub fn visit(&mut self, site: Site, pos: usize, v: &mut [f32]) {
        for e in &self.probe.edits {
            match e {
                Edit::Add { site: s, vector, scale, when } if *s == site && when.hits(pos) => {
                    for (x, a) in v.iter_mut().zip(vector) {
                        *x += scale * a;
                    }
                }
                Edit::Scale { site: s, index, factor, when } if *s == site && when.hits(pos) => {
                    if let Some(x) = v.get_mut(*index) {
                        *x *= factor;
                    }
                }
                Edit::Set { site: s, index, value, when } if *s == site && when.hits(pos) => {
                    if let Some(x) = v.get_mut(*index) {
                        *x = *value;
                    }
                }
                Edit::Zero { site: s, indices, when } if *s == site && when.hits(pos) => {
                    for &i in indices {
                        if let Some(x) = v.get_mut(i) {
                            *x = 0.0;
                        }
                    }
                }
                Edit::Replace { site: s, vector, when } if *s == site && when.hits(pos) => {
                    for (x, a) in v.iter_mut().zip(vector) {
                        *x = *a;
                    }
                }
                _ => {}
            }
        }
        if self.capture.contains(&site) {
            if let Some(sink) = &mut self.sink {
                sink.on_site(pos, AnySite::Base(site), v);
            } else {
                self.trace.sites.push((site, v.to_vec()));
            }
        }
    }

    /// `visit` for an extended site.
    pub fn visit_ext(&mut self, site: ExtSite, pos: usize, v: &mut [f32]) {
        for e in &self.probe.edits {
            if let Edit::Ext { site: s, op, when } = e {
                if *s == site && when.hits(pos) {
                    op.apply(v);
                }
            }
        }
        if self.capture_ext.contains(&site) {
            if let Some(sink) = &mut self.sink {
                sink.on_site(pos, AnySite::Ext(site), v);
            } else {
                self.trace.ext.push((site, v.to_vec()));
            }
        }
    }

    /// Records or streams a capture-only extended site.
    pub fn record_ext(&mut self, site: ExtSite, make: impl FnOnce() -> Vec<f32>) {
        if self.capture_ext.contains(&site) {
            let v = make();
            if let Some(sink) = &mut self.sink {
                sink.on_site(self.trace.pos, AnySite::Ext(site), &v);
            } else {
                self.trace.ext.push((site, v));
            }
        }
    }

    /// Records or streams a capture-only site.
    pub fn record(&mut self, site: Site, make: impl FnOnce() -> Vec<f32>) {
        if self.capture.contains(&site) {
            let v = make();
            if let Some(sink) = &mut self.sink {
                sink.on_site(self.trace.pos, AnySite::Base(site), &v);
            } else {
                self.trace.sites.push((site, v));
            }
        }
    }

    /// `(forced experts, banned experts)` for a layer at this position.
    pub fn router_override(&self, layer: usize, pos: usize) -> (Option<Vec<usize>>, Vec<usize>) {
        let mut forced = None;
        let mut banned = Vec::new();
        for e in &self.probe.edits {
            match e {
                Edit::ForceExperts { layer: l, experts, when } if *l == layer && when.hits(pos) => forced = Some(experts.clone()),
                Edit::BanExperts { layer: l, experts, when } if *l == layer && when.hits(pos) => banned.extend_from_slice(experts),
                _ => {}
            }
        }
        (forced, banned)
    }
}
