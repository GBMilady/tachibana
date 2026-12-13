//! Full-depth 3D flow trace (`trace_flow`): captures per-token, per-layer residual stream
//! states, logit-lens readouts, neuron activation landscapes, attention graphs, and MoE
//! router flows across a prompt and optional generated continuation — with live neuron
//! interventions (`ablate`, `boost`, `clamp`, `force_experts`, `ban_experts`), steering
//! vector dosing, optional lockstep baseline comparison, and an exact 3D PCA manifold
//! projection of both the residual stream and a sampled vocabulary embedding cloud.
//!
//! Designed as the engine-side telemetry feed for the 3D Observatory in `tachibana web`
//! (and equally callable through the CLI and MCP server).

use super::{check_tokens, check_top_k, invalid, log_softmax, session, site_name, Common, Header, Progress, TraceError};
use crate::blas::gemv;
use crate::latent::{token_class, TOKEN_CLASSES};
use crate::model::{AnySite, Edit, EditOp, Model, Probe, QuantPlan, Site, Trace, When};
use crate::quant::act_quant_g32;
use crate::sample::{Rng, SampleParams, Sampler};
use crate::steer::{self, edit::Intervention, gain_of, GenSpec};
use crate::tok::Tokenizer;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub const SCHEMA: &str = "lain-eval/trace-flow/v1";

fn d_true() -> bool {
    true
}
fn d_one() -> f32 {
    1.0
}
fn d_lens_top_k() -> usize {
    4
}
fn d_top_neurons() -> usize {
    24
}
fn d_neuron_bins() -> usize {
    48
}
fn d_embed_cloud() -> usize {
    256
}

/// One additive steering-vector dose applied at a residual-width or per-head site.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlowDose {
    /// Site name (`embed`, `resid_pre.L`, `resid_mid.L`, `resid_post.L`, `attn_out.L`,
    /// `ffn_out.L`, `head_out.L.H`).
    pub site: String,
    /// Vector matching the site's width.
    pub vector: Vec<f32>,
    /// Signed dose multiplier (`x += scale * vector`).
    #[serde(default = "d_one")]
    pub scale: f32,
    /// Apply while priming the prompt as well as during generation (default: true).
    #[serde(default = "d_true")]
    pub include_prompt: bool,
    /// Optional human label kept in the report.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlowSpec {
    pub tokens: Vec<u32>,
    #[serde(flatten)]
    pub common: Common,
    /// Optional generation after the prompt.
    #[serde(default)]
    pub generate: Option<GenSpec>,
    /// Neuron and MoE router interventions applied during the run.
    #[serde(default)]
    pub interventions: Vec<Intervention>,
    /// Additive steering vector doses applied during the run.
    #[serde(default)]
    pub doses: Vec<FlowDose>,
    /// When interventions or doses are present, also run the unedited baseline in lockstep
    /// from the same seed so trajectories, neurons, logits, and continuations can be diffed.
    #[serde(default = "d_true")]
    pub compare_base: bool,
    /// Capture per-head attention arcs and head entropies.
    #[serde(default = "d_true")]
    pub include_attention: bool,
    /// Top-k logit-lens predictions per depth (0 disables intermediate unembeds).
    #[serde(default = "d_lens_top_k")]
    pub lens_top_k: usize,
    /// Top firing hidden units recorded per layer per step.
    #[serde(default = "d_top_neurons")]
    pub top_neurons: usize,
    /// Number of horizontal bins for the per-layer neuron activation terrain.
    #[serde(default = "d_neuron_bins")]
    pub neuron_bins: usize,
    /// Vocabulary anchor tokens projected into the same 3D PCA manifold for Latent Galaxy.
    #[serde(default = "d_embed_cloud")]
    pub embed_cloud: usize,
}

impl FlowSpec {
    pub fn new(tokens: Vec<u32>) -> Self {
        Self {
            tokens,
            common: Common::default(),
            generate: None,
            interventions: Vec::new(),
            doses: Vec::new(),
            compare_base: true,
            include_attention: true,
            lens_top_k: d_lens_top_k(),
            top_neurons: d_top_neurons(),
            neuron_bins: d_neuron_bins(),
            embed_cloud: d_embed_cloud(),
        }
    }
}

/// Model geometry summary so the 3D scene lays out layers, heads, experts, and skip arcs accurately.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArchInfo {
    pub n_layers: usize,
    pub dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub hidden_dim: usize,
    pub shared_hidden_dim: usize,
    pub moe_hidden_dim: usize,
    pub n_experts: usize,
    pub n_experts_active: usize,
    pub is_moe: bool,
    pub has_anchor: bool,
    pub unet_skips: bool,
    pub x0_residual: bool,
    pub parallel_attn_ffn: bool,
    pub kv_sliding_window: usize,
    pub kv_global_period: usize,
    pub vocab_size: usize,
}

impl ArchInfo {
    fn of(model: &Model, top_k: Option<usize>) -> Self {
        let c = &model.cfg;
        let is_moe = c.is_moe();
        let has_anchor = !is_moe && model.hidden_width(Site::AnchorHidden(0)).is_some();
        Self {
            n_layers: c.n_layers,
            dim: c.dim,
            n_heads: c.n_heads,
            n_kv_heads: c.n_kv_heads,
            hidden_dim: c.hidden_dim,
            shared_hidden_dim: c.shared_hidden_dim,
            moe_hidden_dim: c.moe_hidden_dim,
            n_experts: c.n_experts,
            n_experts_active: if is_moe { top_k.unwrap_or(model.native_top_k()) } else { 0 },
            is_moe,
            has_anchor,
            unet_skips: c.unet_skips,
            x0_residual: c.x0_residual,
            parallel_attn_ffn: c.parallel_attn_ffn,
            kv_sliding_window: c.kv_sliding_window.max(0) as usize,
            kv_global_period: c.kv_global_period,
            vocab_size: c.vocab_size,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TopPred {
    pub id: u32,
    pub piece: String,
    pub prob: f32,
    pub logprob: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NeuronHit {
    pub index: usize,
    /// `"ffn"`, `"anchor"`, or `"shared"`.
    pub target: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expert: Option<usize>,
    pub value: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_value: Option<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RouterStep {
    pub selected: Vec<usize>,
    pub weights: Vec<f32>,
    pub logits: Vec<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub base_selected: Vec<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub base_weights: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AttnEdge {
    pub head: usize,
    pub from: usize,
    pub weight: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerActivity {
    pub layer: usize,
    pub attn_norm: f32,
    pub ffn_norm: f32,
    pub resid_norm: f32,
    pub attn_delta: f32,
    pub ffn_delta: f32,
    pub sparsity: f32,
    pub max_act: f32,
    pub mean_act: f32,
    /// Max activation per bucket across the layer's main FFN/expert width (`[neuron_bins]`).
    pub bins: Vec<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub base_bins: Vec<f32>,
    pub top_neurons: Vec<NeuronHit>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub router: Option<RouterStep>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attn_edges: Vec<AttnEdge>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub head_entropy: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlowStep {
    pub step: usize,
    pub is_generated: bool,
    pub token: u32,
    pub piece: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logprob: Option<f32>,
    pub entropy: f32,
    pub top_logits: Vec<TopPred>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_token: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_piece: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub base_top_logits: Vec<TopPred>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kl_from_base: Option<f32>,
    pub diverged: bool,
    /// 3D PCA coordinates at each depth (`[depths.len()][3]`).
    pub trajectory: Vec<[f32; 3]>,
    /// Baseline 3D PCA coordinates at each depth when `compare_base` is active.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub base_trajectory: Vec<[f32; 3]>,
    pub depth_norms: Vec<f32>,
    pub depth_deltas: Vec<f32>,
    pub depth_cos_x0: Vec<f32>,
    pub depth_lens: Vec<Vec<TopPred>>,
    pub depth_entropy: Vec<f32>,
    pub layers: Vec<LayerActivity>,
}

/// Live frame published on `call:<call_id>` (`item` event) as each token is stepped.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlowLiveFrame {
    pub kind: &'static str,
    pub step: usize,
    pub total_est: usize,
    pub is_generated: bool,
    pub token: u32,
    pub piece: String,
    pub entropy: f32,
    pub kl_from_base: Option<f32>,
    pub diverged: bool,
    pub depth_norms: Vec<f32>,
    pub depth_deltas: Vec<f32>,
    pub top_pred: Option<TopPred>,
    pub layer_max_act: Vec<f32>,
    pub layer_sparsity: Vec<f32>,
    pub router_selected: Vec<Vec<usize>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PcaBasis {
    pub explained: [f64; 3],
    pub total_variance: f64,
    pub mean_norm: f64,
    /// Top 3 principal axes (`[3][dim]`) for projecting custom directions on the client.
    pub components: Vec<Vec<f32>>,
    /// Center of the 3D manifold (`[dim]`).
    pub mean: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CloudPoint {
    pub token: u32,
    pub piece: String,
    pub class: String,
    pub pos: [f32; 3],
    pub norm: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DoseVec3d {
    pub site: String,
    pub label: String,
    pub scale: f32,
    pub norm: f32,
    pub dir: [f32; 3],
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlowReport {
    #[serde(flatten)]
    pub header: Header,
    pub arch: ArchInfo,
    pub depths: Vec<String>,
    pub prompt_len: usize,
    pub has_edits: bool,
    pub compare_base: bool,
    pub pca: PcaBasis,
    pub cloud: Vec<CloudPoint>,
    pub dose_vectors: Vec<DoseVec3d>,
    pub base_text: String,
    pub edited_text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_difference: Option<usize>,
    pub steps: Vec<FlowStep>,
}

// ---- math helpers ------------------------------------------------------------------------------

fn l2_norm(v: &[f32]) -> f32 {
    v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt() as f32
}

fn l2_dist(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| {
            let d = x as f64 - y as f64;
            d * d
        })
        .sum::<f64>()
        .sqrt() as f32
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = (na * nb).sqrt();
    if denom > 1e-12 {
        (dot / denom) as f32
    } else {
        0.0
    }
}

fn piece_text(tok: Option<&Tokenizer>, prev: Option<u32>, id: u32) -> String {
    match tok {
        Some(t) => String::from_utf8_lossy(t.decode_token(prev, id)).into_owned(),
        None => format!("#{id}"),
    }
}

fn top_k_preds(lp: &[f64], k: usize, tok: Option<&Tokenizer>, prev: Option<u32>) -> Vec<TopPred> {
    if k == 0 || lp.is_empty() {
        return Vec::new();
    }
    let k = k.min(lp.len());
    let mut order: Vec<u32> = (0..lp.len() as u32).collect();
    if k < order.len() {
        order.select_nth_unstable_by(k - 1, |&a, &b| lp[b as usize].total_cmp(&lp[a as usize]).then(a.cmp(&b)));
    }
    order.truncate(k);
    order.sort_by(|&a, &b| lp[b as usize].total_cmp(&lp[a as usize]).then(a.cmp(&b)));
    order
        .into_iter()
        .map(|id| {
            let logp = lp[id as usize];
            TopPred { id, piece: piece_text(tok, prev, id), prob: logp.exp() as f32, logprob: logp as f32 }
        })
        .collect()
}

fn entropy_nats(lp: &[f64]) -> f32 {
    let h: f64 = -lp.iter().map(|&x| x.exp() * x).sum::<f64>();
    h.max(0.0) as f32
}

fn kl_divergence(base_lp: &[f64], edited_lp: &[f64]) -> f32 {
    let kl: f64 = base_lp.iter().zip(edited_lp).map(|(&p, &q)| p.exp() * (p - q)).sum::<f64>();
    kl.max(0.0) as f32
}

/// Deterministic top-3 PCA via deflated power iteration on the sample covariance `C = (1/N) X^T X`.
/// Runs in O(N * d * iters) with zero d×d matrix allocation — < 1 ms for typical d = 320.
fn pca3(samples: &[&[f32]], dim: usize) -> PcaBasis {
    if samples.is_empty() || dim == 0 {
        return PcaBasis { explained: [0.0; 3], total_variance: 0.0, mean_norm: 0.0, components: vec![vec![0.0; dim]; 3], mean: vec![0.0; dim] };
    }
    let n = samples.len() as f64;
    let mut mean = vec![0.0f64; dim];
    for s in samples {
        for (m, &x) in mean.iter_mut().zip(*s) {
            *m += x as f64;
        }
    }
    for m in &mut mean {
        *m /= n;
    }
    let mean_norm = mean.iter().map(|m| m * m).sum::<f64>().sqrt();

    let centered: Vec<Vec<f64>> = samples.iter().map(|s| s.iter().zip(&mean).map(|(&x, &m)| x as f64 - m).collect()).collect();
    let total_var: f64 = centered.iter().map(|r| r.iter().map(|&x| x * x).sum::<f64>()).sum::<f64>() / n;

    let mut axes: Vec<Vec<f64>> = Vec::with_capacity(3);
    let mut lambdas = [0.0f64; 3];

    for c_idx in 0..3 {
        // Deterministic linearly-independent seed vector
        let mut v: Vec<f64> = (0..dim)
            .map(|i| {
                let x = ((i + 1) as f64) * ((c_idx + 1) as f64 * 0.61803398875);
                (x.sin() + ((i % (c_idx + 2)) as f64) * 0.13) + if i == c_idx { 1.0 } else { 0.0 }
            })
            .collect();
        // Orthogonalize against previous axes
        for prev in &axes {
            let dot: f64 = v.iter().zip(prev).map(|(a, b)| a * b).sum();
            for (vi, &pi) in v.iter_mut().zip(prev) {
                *vi -= dot * pi;
            }
        }
        let vn = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if vn > 1e-12 {
            for vi in &mut v {
                *vi /= vn;
            }
        } else {
            let mut basis = vec![0.0; dim];
            if c_idx < dim {
                basis[c_idx] = 1.0;
            }
            axes.push(basis);
            continue;
        }

        let mut next = vec![0.0f64; dim];
        let mut eig = 0.0f64;
        for _ in 0..48 {
            next.fill(0.0);
            // next = (1/N) X^T (X v)
            for row in &centered {
                let dot: f64 = row.iter().zip(&v).map(|(a, b)| a * b).sum();
                for (ni, &ri) in next.iter_mut().zip(row) {
                    *ni += dot * ri;
                }
            }
            for ni in &mut next {
                *ni /= n;
            }
            // Deflate against previously found eigenvectors
            for prev in &axes {
                let dot: f64 = next.iter().zip(prev).map(|(a, b)| a * b).sum();
                for (ni, &pi) in next.iter_mut().zip(prev) {
                    *ni -= dot * pi;
                }
            }
            let norm = next.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm <= 1e-14 {
                eig = 0.0;
                break;
            }
            eig = norm;
            let mut diff = 0.0f64;
            for (vi, &ni) in v.iter_mut().zip(&next) {
                let nv = ni / norm;
                diff += (*vi - nv) * (*vi - nv);
                *vi = nv;
            }
            if diff < 1e-18 {
                break;
            }
        }

        // Canonical sign: largest-magnitude component positive
        let big = v.iter().copied().fold(0.0f64, |m, x| if x.abs() > m.abs() { x } else { m });
        if big < 0.0 {
            for vi in &mut v {
                *vi = -*vi;
            }
        }
        lambdas[c_idx] = eig;
        axes.push(v);
    }

    let explained = if total_var > 1e-14 {
        [lambdas[0] / total_var, lambdas[1] / total_var, lambdas[2] / total_var]
    } else {
        [0.0; 3]
    };
    PcaBasis {
        explained,
        total_variance: total_var,
        mean_norm,
        components: axes.into_iter().map(|a| a.into_iter().map(|x| x as f32).collect()).collect(),
        mean: mean.into_iter().map(|x| x as f32).collect(),
    }
}

fn project3(v: &[f32], pca: &PcaBasis) -> [f32; 3] {
    let mut out = [0.0f32; 3];
    for k in 0..3 {
        if let Some(axis) = pca.components.get(k) {
            let mut s = 0.0f64;
            for ((&x, &m), &a) in v.iter().zip(&pca.mean).zip(axis) {
                s += (x as f64 - m as f64) * (a as f64);
            }
            out[k] = s as f32;
        }
    }
    out
}

fn project_dir3(v: &[f32], pca: &PcaBasis) -> [f32; 3] {
    let mut out = [0.0f32; 3];
    for k in 0..3 {
        if let Some(axis) = pca.components.get(k) {
            let mut s = 0.0f64;
            for (&x, &a) in v.iter().zip(axis) {
                s += (x as f64) * (a as f64);
            }
            out[k] = s as f32;
        }
    }
    out
}

/// Captures residual, attn/ffn outputs, hidden activations, router, and attention patterns.
fn capture_sites(model: &Model, include_attention: bool) -> Vec<Site> {
    let c = &model.cfg;
    let mut v = vec![Site::Embed];
    for l in 0..c.n_layers {
        v.push(Site::AttnOut(l));
        v.push(Site::FfnOut(l));
        v.push(Site::ResidPost(l));
        if c.is_moe() {
            v.push(Site::Router(l));
            v.push(Site::RouterTopK(l));
            if c.shared_hidden_dim > 0 {
                v.push(Site::FfnHidden(l));
            }
            for e in 0..c.n_experts {
                v.push(Site::ExpertHidden(l, e));
            }
        } else {
            v.push(Site::FfnHidden(l));
            if model.hidden_width(Site::AnchorHidden(l)).is_some() {
                v.push(Site::AnchorHidden(l));
            }
        }
        if include_attention {
            for h in 0..c.n_heads {
                v.push(Site::AttnPattern(l, h));
            }
        }
    }
    v.push(Site::FinalNorm);
    v.push(Site::Logits);
    v
}

/// Depths along the residual stream reported per step.
fn depth_sites(model: &Model) -> Vec<Site> {
    let mut v = Vec::with_capacity(model.cfg.n_layers + 2);
    v.push(Site::Embed);
    for l in 0..model.cfg.n_layers {
        v.push(Site::ResidPost(l));
    }
    v.push(Site::FinalNorm);
    v
}

/// Resolve interventions and doses into engine `Edit`s.
fn build_edits(model: &Model, spec: &FlowSpec, top_k: usize, prompt_len: usize) -> Result<Vec<Edit>, TraceError> {
    let mut edits = Vec::new();
    if !spec.interventions.is_empty() {
        let (iv_edits, _) = steer::edit::to_edits(model, &spec.interventions, top_k).map_err(|e| TraceError::Invalid(format!("{e:#}")))?;
        edits.extend(iv_edits);
    }
    for dose in &spec.doses {
        let site = crate::trace::site::resolve(&dose.site).map_err(|e| TraceError::Invalid(format!("dose site {:?}: {e:#}", dose.site)))?;
        let width = steer::vector::vector_width(model, site).map_err(|e| TraceError::Invalid(format!("dose site {:?}: {e:#}", dose.site)))?;
        if dose.vector.len() != width {
            return invalid(format!("dose at {}: vector length {} does not match width {}", dose.site, dose.vector.len(), width));
        }
        let when = if dose.include_prompt { When::Always } else { When::From(prompt_len.saturating_sub(1)) };
        let edit = match site {
            AnySite::Base(s) => Edit::add(s, dose.vector.clone(), dose.scale).when(when),
            AnySite::Ext(s) => Edit::ext(s, EditOp::add(dose.vector.clone(), dose.scale)).when(when),
        };
        edits.push(edit);
    }
    Ok(edits)
}

/// Compute `gain * act` for a hidden site so values reflect what enters W2.
fn scaled_hidden(model: &Model, site: Site, raw: &[f32]) -> Vec<f32> {
    match gain_of(model, site) {
        Some(g) => raw.iter().zip(g).map(|(&x, &k)| x * k).collect(),
        None => raw.to_vec(),
    }
}

/// Downsample a vector into `n_bins` buckets taking the largest-magnitude activation per bucket.
fn bin_profile(v: &[f32], n_bins: usize) -> Vec<f32> {
    if v.is_empty() || n_bins == 0 {
        return vec![0.0; n_bins];
    }
    let mut out = vec![0.0f32; n_bins];
    let len = v.len();
    for b in 0..n_bins {
        let start = (b * len) / n_bins;
        let end = (((b + 1) * len) / n_bins).max(start + 1).min(len);
        let mut best = 0.0f32;
        for &val in &v[start..end] {
            if val.abs() > best.abs() {
                best = val;
            }
        }
        out[b] = best;
    }
    out
}

/// Extract per-layer summary (neurons, router, attention edges, norms) from one step's `Trace`.
fn summarize_layer(
    model: &Model,
    layer: usize,
    pos: usize,
    trace: &Trace,
    base: Option<&Trace>,
    include_attention: bool,
    top_neurons: usize,
    neuron_bins: usize,
) -> LayerActivity {
    let c = &model.cfg;
    let attn = trace.get(Site::AttnOut(layer)).unwrap_or(&[]);
    let ffn = trace.get(Site::FfnOut(layer)).unwrap_or(&[]);
    let resid = trace.get(Site::ResidPost(layer)).unwrap_or(&[]);
    let attn_norm = l2_norm(attn);
    let ffn_norm = l2_norm(ffn);
    let resid_norm = l2_norm(resid);
    let attn_delta = base.and_then(|b| b.get(Site::AttnOut(layer))).map(|b| l2_dist(attn, b)).unwrap_or(0.0);
    let ffn_delta = base.and_then(|b| b.get(Site::FfnOut(layer))).map(|b| l2_dist(ffn, b)).unwrap_or(0.0);

    // Collect hidden unit activations across dense/anchor or MoE shared + active routed experts
    let mut flat_act: Vec<f32> = Vec::new();
    let mut flat_base: Vec<f32> = Vec::new();
    let mut candidates: Vec<NeuronHit> = Vec::new();

    if c.is_moe() {
        // Shared expert (if present)
        if let Some(raw) = trace.get(Site::FfnHidden(layer)) {
            let act = scaled_hidden(model, Site::FfnHidden(layer), raw);
            let bact = base.and_then(|b| b.get(Site::FfnHidden(layer))).map(|r| scaled_hidden(model, Site::FfnHidden(layer), r));
            flat_act.extend_from_slice(&act);
            if let Some(ref b) = bact {
                flat_base.extend_from_slice(b);
            }
            for (idx, &val) in act.iter().enumerate() {
                let bv = bact.as_ref().and_then(|b| b.get(idx).copied());
                if val.abs() > 1e-6 || bv.map(|x| x.abs() > 1e-6).unwrap_or(false) {
                    candidates.push(NeuronHit { index: idx, target: "shared".into(), expert: None, value: val, base_value: bv });
                }
            }
        }
        // Routed experts that fired
        for e in 0..c.n_experts {
            if let Some(raw) = trace.get(Site::ExpertHidden(layer, e)) {
                let act = scaled_hidden(model, Site::ExpertHidden(layer, e), raw);
                let bact = base.and_then(|b| b.get(Site::ExpertHidden(layer, e))).map(|r| scaled_hidden(model, Site::ExpertHidden(layer, e), r));
                flat_act.extend_from_slice(&act);
                if let Some(ref b) = bact {
                    flat_base.extend_from_slice(b);
                } else if base.is_some() {
                    flat_base.resize(flat_base.len() + act.len(), 0.0);
                }
                for (idx, &val) in act.iter().enumerate() {
                    let bv = bact.as_ref().and_then(|b| b.get(idx).copied());
                    if val.abs() > 1e-6 || bv.map(|x| x.abs() > 1e-6).unwrap_or(false) {
                        candidates.push(NeuronHit { index: idx, target: "ffn".into(), expert: Some(e), value: val, base_value: bv });
                    }
                }
            }
        }
    } else {
        if let Some(raw) = trace.get(Site::FfnHidden(layer)) {
            let act = scaled_hidden(model, Site::FfnHidden(layer), raw);
            let bact = base.and_then(|b| b.get(Site::FfnHidden(layer))).map(|r| scaled_hidden(model, Site::FfnHidden(layer), r));
            flat_act.extend_from_slice(&act);
            if let Some(ref b) = bact {
                flat_base.extend_from_slice(b);
            }
            for (idx, &val) in act.iter().enumerate() {
                let bv = bact.as_ref().and_then(|b| b.get(idx).copied());
                if val.abs() > 1e-6 || bv.map(|x| x.abs() > 1e-6).unwrap_or(false) {
                    candidates.push(NeuronHit { index: idx, target: "ffn".into(), expert: None, value: val, base_value: bv });
                }
            }
        }
        if let Some(raw) = trace.get(Site::AnchorHidden(layer)) {
            let act = raw;
            let bact = base.and_then(|b| b.get(Site::AnchorHidden(layer)));
            for (idx, &val) in act.iter().enumerate() {
                let bv = bact.and_then(|b| b.get(idx).copied());
                if val.abs() > 1e-6 || bv.map(|x| x.abs() > 1e-6).unwrap_or(false) {
                    candidates.push(NeuronHit { index: idx, target: "anchor".into(), expert: None, value: val, base_value: bv });
                }
            }
        }
    }

    let total_units = flat_act.len().max(1);
    let zeros = flat_act.iter().filter(|&&x| x.abs() <= 1e-6).count();
    let sparsity = zeros as f32 / total_units as f32;
    let max_act = flat_act.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
    let mean_act = flat_act.iter().map(|x| x.abs()).sum::<f32>() / total_units as f32;
    let bins = bin_profile(&flat_act, neuron_bins);
    let base_bins = if !flat_base.is_empty() { bin_profile(&flat_base, neuron_bins) } else { Vec::new() };

    // Sort candidates by max(|value|, |value - base_value|) so both peak neurons & edited neurons surface!
    let rank_key = |h: &NeuronHit| -> f32 {
        let diff = h.base_value.map(|b| (h.value - b).abs()).unwrap_or(0.0);
        h.value.abs().max(diff * 1.5)
    };
    candidates.sort_by(|a, b| rank_key(b).total_cmp(&rank_key(a)).then(a.target.cmp(&b.target)).then(a.expert.cmp(&b.expert)).then(a.index.cmp(&b.index)));
    candidates.truncate(top_neurons);

    // MoE router info
    let router = if c.is_moe() {
        let logits = trace.get(Site::Router(layer)).map(|v| v.to_vec()).unwrap_or_default();
        let parse_topk = |t: &Trace| -> (Vec<usize>, Vec<f32>) {
            match t.get(Site::RouterTopK(layer)) {
                Some(rt) => {
                    let k = rt.len() / 2;
                    let sel = rt[..k].iter().map(|&x| x.round() as usize).collect();
                    let wts = rt[k..].to_vec();
                    (sel, wts)
                }
                None => (Vec::new(), Vec::new()),
            }
        };
        let (selected, weights) = parse_topk(trace);
        let (base_selected, base_weights) = base.map(parse_topk).unwrap_or_default();
        Some(RouterStep { selected, weights, logits, base_selected, base_weights })
    } else {
        None
    };

    // Attention edges & per-head entropy
    let mut attn_edges = Vec::new();
    let mut head_entropy = Vec::new();
    if include_attention {
        let window = c.layer_window(layer);
        let key_start = if window > 0 { (pos + 1).saturating_sub(window) } else { 0 };
        for h in 0..c.n_heads {
            if let Some(weights) = trace.get(Site::AttnPattern(layer, h)) {
                let ent: f64 = -weights.iter().filter(|&&w| w > 1e-12).map(|&w| (w as f64) * (w as f64).ln()).sum::<f64>();
                head_entropy.push(ent.max(0.0) as f32);
                // Keep top 4 keys per head with weight >= 0.04
                let mut pairs: Vec<(usize, f32)> = weights.iter().enumerate().filter(|(_, &w)| w >= 0.04).map(|(i, &w)| (key_start + i, w)).collect();
                pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                pairs.truncate(4);
                for (from, weight) in pairs {
                    attn_edges.push(AttnEdge { head: h, from, weight });
                }
            }
        }
    }

    LayerActivity { layer, attn_norm, ffn_norm, resid_norm, attn_delta, ffn_delta, sparsity, max_act, mean_act, bins, base_bins, top_neurons: candidates, router, attn_edges, head_entropy }
}

/// Sample vocabulary embedding vectors (projected into residual space if factorized) for Latent Galaxy.
fn sample_embed_cloud(model: &Model, quant: QuantPlan, pca: &PcaBasis, tok: Option<&Tokenizer>, seen_tokens: &BTreeSet<u32>, count: usize) -> Vec<CloudPoint> {
    if count == 0 {
        return Vec::new();
    }
    let vocab = model.cfg.vocab_size;
    let mut picked: BTreeSet<u32> = BTreeSet::new();
    // Always include prompt + generated tokens first
    for &t in seen_tokens {
        if (t as usize) < vocab {
            picked.insert(t);
        }
    }
    // Include canonical specials (0..32) so control/card/action tokens anchor the cloud
    for t in 0..32u32.min(vocab as u32) {
        if picked.len() >= count {
            break;
        }
        picked.insert(t);
    }
    // Deterministic stride across the remaining vocabulary
    if picked.len() < count && vocab > 32 {
        let need = count - picked.len();
        let stride = ((vocab - 32) / need.max(1)).max(1);
        let mut idx = 32usize;
        while picked.len() < count && idx < vocab {
            picked.insert(idx as u32);
            idx += stride;
        }
    }

    let wi = usize::from(quant.emb);
    let actq = quant.act_bf8 && model.act_bf8;
    let mut scratch = Vec::new();
    let mut proj_buf = vec![0.0f32; model.cfg.dim];
    let mut out = Vec::with_capacity(picked.len());
    for t in picked {
        let raw = model.embedding(quant, t);
        let vec_ref: &[f32] = match &model.emb_proj {
            Some(p) => {
                let x = if actq {
                    act_quant_g32(raw, &mut scratch);
                    &scratch[..]
                } else {
                    raw
                };
                gemv(p.weights(wi), p.rows, p.cols, x, &mut proj_buf);
                &proj_buf[..]
            }
            None => raw,
        };
        if vec_ref.len() != model.cfg.dim {
            continue;
        }
        out.push(CloudPoint {
            token: t,
            piece: piece_text(tok, None, t),
            class: TOKEN_CLASSES[token_class(t)].to_string(),
            pos: project3(vec_ref, pca),
            norm: l2_norm(vec_ref),
        });
    }
    out
}

/// Capture memory estimate for the governor (two sessions when comparing base + retained residual vectors).
pub fn capture_bytes(model: &Model, spec: &FlowSpec) -> u64 {
    let gen_max = spec.generate.as_ref().map(|g| g.max_tokens).unwrap_or(0);
    let steps = spec.tokens.len().saturating_add(gen_max) as u64;
    let depths = (model.cfg.n_layers + 2) as u64;
    let dim = model.cfg.dim as u64;
    // Retained residual vectors for PCA (edited + optional base)
    let mult = if spec.compare_base && (!spec.interventions.is_empty() || !spec.doses.is_empty()) { 2 } else { 1 };
    steps.saturating_mul(depths).saturating_mul(dim).saturating_mul(4).saturating_mul(mult)
}

/// Run a full 3D flow trace over prompt + optional generated continuation.
pub fn run(
    model: &Arc<Model>,
    tok: Option<&Tokenizer>,
    spec: &FlowSpec,
    cancel: &AtomicBool,
    mut progress: impl FnMut(Progress),
    mut on_live: impl FnMut(&FlowLiveFrame),
) -> Result<FlowReport, TraceError> {
    check_tokens(model, &spec.tokens, "trace_flow")?;
    check_top_k(model, spec.common.top_k)?;

    let plan = spec.common.quant;
    let eff_top_k = spec.common.top_k.unwrap_or_else(|| model.native_top_k());
    let prompt_len = spec.tokens.len();
    let max_gen = spec.generate.as_ref().map(|g| g.max_tokens).unwrap_or(0);
    let total_est = prompt_len + max_gen;
    let has_edits = !spec.interventions.is_empty() || !spec.doses.is_empty();
    let compare_base = has_edits && spec.compare_base;

    let edits = build_edits(model, spec, eff_top_k, prompt_len)?;
    let cap_sites = capture_sites(model, spec.include_attention);
    let d_sites = depth_sites(model);
    let depths: Vec<String> = d_sites.iter().map(|&s| site_name(s)).collect();
    let last_post = Site::ResidPost(model.cfg.n_layers - 1);

    let lens_k = spec.lens_top_k.min(10);
    let top_n = spec.top_neurons.clamp(4, 64);
    let bins_n = spec.neuron_bins.clamp(8, 128);
    let cloud_n = spec.embed_cloud.min(512);

    let cap_needed = (prompt_len + max_gen + 1).max(model.capacity());
    let mut edited_sess = session(model, plan, spec.common.top_k, cap_needed);
    let mut edited_probe = Probe::capture(cap_sites.clone());
    edited_probe.edits = edits;
    edited_sess.set_probe(Some(edited_probe));

    let mut base_sess = if compare_base {
        let mut s = session(model, plan, spec.common.top_k, cap_needed);
        s.set_probe(Some(Probe::capture(cap_sites.clone())));
        Some(s)
    } else {
        None
    };

    struct RawStep {
        step: usize,
        is_generated: bool,
        token: u32,
        piece: String,
        logprob: Option<f32>,
        entropy: f32,
        top_logits: Vec<TopPred>,
        base_token: Option<u32>,
        base_piece: Option<String>,
        base_top_logits: Vec<TopPred>,
        kl_from_base: Option<f32>,
        diverged: bool,
        depth_vecs: Vec<Vec<f32>>,
        base_depth_vecs: Vec<Vec<f32>>,
        depth_norms: Vec<f32>,
        depth_deltas: Vec<f32>,
        depth_cos_x0: Vec<f32>,
        depth_lens: Vec<Vec<TopPred>>,
        depth_entropy: Vec<f32>,
        layers: Vec<LayerActivity>,
    }

    let mut raw_steps: Vec<RawStep> = Vec::with_capacity(total_est);
    let mut seen_tokens: BTreeSet<u32> = BTreeSet::new();
    let mut edited_gen_ids: Vec<u32> = Vec::new();
    let mut base_gen_ids: Vec<u32> = Vec::new();
    let mut prev_ed: Option<u32> = None;
    let mut prev_ba: Option<u32> = None;

    let mut process_step = |step: usize,
                            is_generated: bool,
                            ed_tok: u32,
                            ed_lp_chosen: Option<f32>,
                            ba_tok: Option<u32>,
                            ed_trace: Trace,
                            ba_trace: Option<Trace>,
                            prev_ed: &mut Option<u32>,
                            prev_ba: &mut Option<u32>,
                            seen_tokens: &mut BTreeSet<u32>|
     -> Result<RawStep, TraceError> {
        seen_tokens.insert(ed_tok);
        if let Some(bt) = ba_tok {
            seen_tokens.insert(bt);
        }
        let ed_piece = piece_text(tok, *prev_ed, ed_tok);
        *prev_ed = Some(ed_tok);
        let ba_piece = ba_tok.map(|bt| {
            let p = piece_text(tok, *prev_ba, bt);
            *prev_ba = Some(bt);
            p
        });

        let final_logits = ed_trace.get(Site::Logits).unwrap_or(&[]);
        let final_lp = log_softmax(final_logits);
        let entropy = entropy_nats(&final_lp);
        let top_logits = top_k_preds(&final_lp, lens_k.max(5), tok, Some(ed_tok));

        let (base_top_logits, kl_from_base) = match ba_trace.as_ref().and_then(|t| t.get(Site::Logits)) {
            Some(bl) => {
                let blp = log_softmax(bl);
                (top_k_preds(&blp, lens_k.max(5), tok, ba_tok), Some(kl_divergence(&blp, &final_lp)))
            }
            None => (Vec::new(), None),
        };

        let x0 = ed_trace.get(Site::Embed).unwrap_or(&[]);
        let mut depth_vecs = Vec::with_capacity(d_sites.len());
        let mut base_depth_vecs = Vec::with_capacity(if ba_trace.is_some() { d_sites.len() } else { 0 });
        let mut depth_norms = Vec::with_capacity(d_sites.len());
        let mut depth_deltas = Vec::with_capacity(d_sites.len());
        let mut depth_cos_x0 = Vec::with_capacity(d_sites.len());
        let mut depth_lens = Vec::with_capacity(d_sites.len());
        let mut depth_entropy = Vec::with_capacity(d_sites.len());

        for &ds in &d_sites {
            let dv = ed_trace.get(ds).map(|s| s.to_vec()).unwrap_or_else(|| vec![0.0; model.cfg.dim]);
            depth_norms.push(l2_norm(&dv));
            depth_cos_x0.push(if x0.len() == dv.len() { cosine(&dv, x0) } else { 0.0 });
            if let Some(bt) = ba_trace.as_ref() {
                let bv = bt.get(ds).map(|s| s.to_vec()).unwrap_or_else(|| vec![0.0; model.cfg.dim]);
                depth_deltas.push(l2_dist(&dv, &bv));
                base_depth_vecs.push(bv);
            } else {
                depth_deltas.push(0.0);
            }
            if lens_k > 0 {
                if ds == last_post || ds == Site::FinalNorm {
                    depth_lens.push(top_logits.iter().take(lens_k).cloned().collect());
                    depth_entropy.push(entropy);
                } else {
                    let lg = model.unembed(plan, &dv);
                    let lp = log_softmax(&lg);
                    depth_lens.push(top_k_preds(&lp, lens_k, tok, Some(ed_tok)));
                    depth_entropy.push(entropy_nats(&lp));
                }
            } else {
                depth_lens.push(Vec::new());
                depth_entropy.push(0.0);
            }
            depth_vecs.push(dv);
        }

        let layers: Vec<LayerActivity> = (0..model.cfg.n_layers)
            .map(|l| summarize_layer(model, l, step, &ed_trace, ba_trace.as_ref(), spec.include_attention, top_n, bins_n))
            .collect();

        let diverged = ba_tok.map(|bt| bt != ed_tok).unwrap_or(false);
        let live = FlowLiveFrame {
            kind: "flow_step",
            step,
            total_est,
            is_generated,
            token: ed_tok,
            piece: ed_piece.clone(),
            entropy,
            kl_from_base,
            diverged,
            depth_norms: depth_norms.clone(),
            depth_deltas: depth_deltas.clone(),
            top_pred: top_logits.first().cloned(),
            layer_max_act: layers.iter().map(|l| l.max_act).collect(),
            layer_sparsity: layers.iter().map(|l| l.sparsity).collect(),
            router_selected: layers.iter().map(|l| l.router.as_ref().map(|r| r.selected.clone()).unwrap_or_default()).collect(),
        };
        on_live(&live);

        Ok(RawStep {
            step,
            is_generated,
            token: ed_tok,
            piece: ed_piece,
            logprob: ed_lp_chosen,
            entropy,
            top_logits,
            base_token: ba_tok,
            base_piece: ba_piece,
            base_top_logits,
            kl_from_base,
            diverged,
            depth_vecs,
            base_depth_vecs,
            depth_norms,
            depth_deltas,
            depth_cos_x0,
            depth_lens,
            depth_entropy,
            layers,
        })
    };

    // 1. Prime prompt tokens
    for (i, &t) in spec.tokens.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err(TraceError::Cancelled);
        }
        edited_sess.step(t);
        let ed_trace = edited_sess.take_trace();
        let ba_trace = base_sess.as_mut().map(|s| {
            s.step(t);
            s.take_trace()
        });
        let raw = process_step(i, false, t, None, compare_base.then_some(t), ed_trace, ba_trace, &mut prev_ed, &mut prev_ba, &mut seen_tokens)?;
        raw_steps.push(raw);
        progress(Progress { done: i + 1, total: total_est, label: "prompt".into() });
    }

    // 2. Optional generated continuation (lockstep with baseline when compare_base is on)
    if let Some(gs) = &spec.generate {
        let sp = SampleParams { temperature: gs.temperature, top_p: gs.top_p };
        let mut ed_rng = Rng::new(gs.seed);
        let mut ba_rng = Rng::new(gs.seed);
        let mut ed_sampler = Sampler::default();
        let mut ba_sampler = Sampler::default();
        let mut ed_done = false;
        let mut ba_done = !compare_base;

        for g in 0..gs.max_tokens {
            if cancel.load(Ordering::Relaxed) {
                return Err(TraceError::Cancelled);
            }
            if ed_done {
                break;
            }
            if edited_sess.remaining() == 0 {
                break;
            }
            let ed_tok = ed_sampler.sample(edited_sess.logits(), sp, &mut ed_rng);
            let ed_stat = ed_sampler.stat(edited_sess.logits(), ed_tok);
            edited_gen_ids.push(ed_tok);
            let ed_stop = gs.stop.contains(&ed_tok);

            let ba_tok = if let Some(bs) = base_sess.as_mut() {
                if !ba_done && bs.remaining() > 0 {
                    let bt = ba_sampler.sample(bs.logits(), sp, &mut ba_rng);
                    base_gen_ids.push(bt);
                    if gs.stop.contains(&bt) {
                        ba_done = true;
                    }
                    Some(bt)
                } else {
                    None
                }
            } else {
                None
            };

            edited_sess.step(ed_tok);
            let ed_trace = edited_sess.take_trace();
            let ba_trace = match (base_sess.as_mut(), ba_tok) {
                (Some(bs), Some(bt)) => {
                    bs.step(bt);
                    Some(bs.take_trace())
                }
                _ => None,
            };

            let step_idx = prompt_len + g;
            let raw = process_step(step_idx, true, ed_tok, Some(ed_stat.logprob), ba_tok, ed_trace, ba_trace, &mut prev_ed, &mut prev_ba, &mut seen_tokens)?;
            raw_steps.push(raw);
            progress(Progress { done: prompt_len + g + 1, total: total_est, label: "generate".into() });

            if ed_stop {
                ed_done = true;
            }
        }
    }

    // 3. Fit exact 3D PCA manifold over all captured residual stream vectors (edited + base)
    let mut pca_samples: Vec<&[f32]> = Vec::new();
    for s in &raw_steps {
        for v in &s.depth_vecs {
            pca_samples.push(v.as_slice());
        }
        for v in &s.base_depth_vecs {
            pca_samples.push(v.as_slice());
        }
    }
    let pca = pca3(&pca_samples, model.cfg.dim);

    // 4. Project trajectories, sampled vocab embedding cloud, and active dose vectors into 3D
    let steps: Vec<FlowStep> = raw_steps
        .into_iter()
        .map(|r| {
            let trajectory = r.depth_vecs.iter().map(|v| project3(v, &pca)).collect();
            let base_trajectory = r.base_depth_vecs.iter().map(|v| project3(v, &pca)).collect();
            FlowStep {
                step: r.step,
                is_generated: r.is_generated,
                token: r.token,
                piece: r.piece,
                logprob: r.logprob,
                entropy: r.entropy,
                top_logits: r.top_logits,
                base_token: r.base_token,
                base_piece: r.base_piece,
                base_top_logits: r.base_top_logits,
                kl_from_base: r.kl_from_base,
                diverged: r.diverged,
                trajectory,
                base_trajectory,
                depth_norms: r.depth_norms,
                depth_deltas: r.depth_deltas,
                depth_cos_x0: r.depth_cos_x0,
                depth_lens: r.depth_lens,
                depth_entropy: r.depth_entropy,
                layers: r.layers,
            }
        })
        .collect();

    let cloud = sample_embed_cloud(model, plan, &pca, tok, &seen_tokens, cloud_n);

    let dose_vectors: Vec<DoseVec3d> = spec
        .doses
        .iter()
        .enumerate()
        .filter(|(_, d)| d.vector.len() == model.cfg.dim)
        .map(|(i, d)| DoseVec3d {
            site: d.site.clone(),
            label: d.label.clone().unwrap_or_else(|| format!("dose #{} @ {}", i + 1, d.site)),
            scale: d.scale,
            norm: l2_norm(&d.vector),
            dir: project_dir3(&d.vector, &pca),
        })
        .collect();

    let decode_seq = |ids: &[u32]| -> String {
        match tok {
            Some(t) => String::from_utf8_lossy(&t.decode_bytes(ids)).into_owned(),
            None => ids.iter().map(|id| format!("#{id}")).collect::<Vec<_>>().join(" "),
        }
    };
    let edited_text = decode_seq(&edited_gen_ids);
    let base_text = if compare_base { decode_seq(&base_gen_ids) } else { edited_text.clone() };
    let first_difference = if compare_base {
        edited_gen_ids.iter().zip(&base_gen_ids).position(|(a, b)| a != b).or_else(|| (edited_gen_ids.len() != base_gen_ids.len()).then_some(edited_gen_ids.len().min(base_gen_ids.len())))
    } else {
        None
    };

    Ok(FlowReport {
        header: Header::new(SCHEMA, model, plan, spec.common.top_k, &d_sites),
        arch: ArchInfo::of(model, spec.common.top_k),
        depths,
        prompt_len,
        has_edits,
        compare_base,
        pca,
        cloud,
        dose_vectors,
        base_text,
        edited_text,
        first_difference,
        steps,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::steer::Target;
    use std::path::Path;

    fn tiny(name: &str) -> Arc<Model> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny").join(name);
        Arc::new(Model::load(&dir).unwrap_or_else(|e| panic!("{name}: {e:#}")))
    }

    #[test]
    fn flow_traces_dense_and_moe_with_edits_and_doses() {
        for name in ["tiny-l1", "tiny-moe-nobias"] {
            let m = tiny(name);
            let mut spec = FlowSpec::new(vec![1, 4, 7, 9]);
            spec.generate = Some(GenSpec { max_tokens: 4, temperature: 0.0, top_p: 1.0, seed: 7, stop: vec![] });
            spec.embed_cloud = 24;
            spec.neuron_bins = 16;
            spec.interventions.push(Intervention::Ablate {
                layer: 0,
                expert: m.cfg.is_moe().then_some(0),
                target: Target::Ffn,
                indices: vec![0, 1],
            });
            spec.doses.push(FlowDose {
                site: "resid_post.0".into(),
                vector: vec![0.25; m.cfg.dim],
                scale: 1.5,
                include_prompt: true,
                label: Some("probe".into()),
            });
            let mut live_count = 0usize;
            let rep = run(&m, None, &spec, &AtomicBool::new(false), |_| {}, |_| live_count += 1).unwrap();
            assert_eq!(rep.steps.len(), 8);
            assert_eq!(live_count, 8);
            assert_eq!(rep.depths.len(), m.cfg.n_layers + 2);
            assert!(rep.has_edits && rep.compare_base);
            assert_eq!(rep.dose_vectors.len(), 1);
            assert!(!rep.cloud.is_empty());
            for step in &rep.steps {
                assert_eq!(step.trajectory.len(), rep.depths.len());
                assert_eq!(step.base_trajectory.len(), rep.depths.len());
                assert_eq!(step.layers.len(), m.cfg.n_layers);
                assert!(step.kl_from_base.is_some());
                // After layer 0 dose + ablation, depth_deltas[1] (resid_post.0) must be strictly > 0
                assert!(step.depth_deltas[1] > 0.0, "{name} step {}", step.step);
                if m.cfg.is_moe() {
                    assert!(step.layers[0].router.is_some());
                }
            }
            // Determinism: running twice gives identical PCA and trajectories
            let rep2 = run(&m, None, &spec, &AtomicBool::new(false), |_| {}, |_| {}).unwrap();
            assert_eq!(rep.pca.explained, rep2.pca.explained);
            assert_eq!(rep.steps[7].trajectory, rep2.steps[7].trajectory);
        }
    }
}
