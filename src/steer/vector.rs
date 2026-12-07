//! Residual steering vectors: fit one from a contrast of two document sets, apply it while
//! generating, and sweep its scale in FP32 and N64.
//!
//! A vector lives at a residual-width site, or at one head's output before `wo`
//! (`head_out.L.H`, `[head_dim]` wide); `vector_width` names the reason for every other
//! site.
//!
//! An added residual vector is not quantized itself, but in a model trained with BF8
//! activations every quantized linear behind it rounds its (normed) input per 32 values
//! with a max-abs scale, so one large component coarsens the other 31 of its group. That is
//! why a sweep reports both modes, and why a vector fitted in one mode and applied in the
//! other is flagged (`cross_mode`).

use super::{check_tokens, clip, d_quants, gen_pair, generate, kl, logprob, plans, session, site_name, ClassOn, GenPair, GenSpec, Quant, TokenClass};
use crate::eval::data::{Doc, LongDocs};
use crate::eval::score::score_doc;
use crate::model::{AnySite, Edit, EditOp, ExtSite, Model, Probe, Site, When};
use crate::trace::site::{self, EditBy, EditReference};
use crate::sample::Sampler;
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub const VECTOR_SCHEMA: &str = "lain-eval/steer-vector/v1";
pub const APPLY_SCHEMA: &str = "lain-eval/steer-apply/v1";
pub const SWEEP_SCHEMA: &str = "lain-eval/steer-sweep/v1";

/// Which positions of a document contribute to a mean.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Positions {
    /// The last token of each document.
    #[default]
    Last,
    All,
    Class {
        class: TokenClass,
        #[serde(default)]
        on: ClassOn,
    },
}

/// Where a vector came from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Source {
    /// `contrast_mean`: mean over the positive set minus mean over the negative set.
    pub kind: String,
    pub model_id: String,
    /// The mode the vector was fitted in.
    pub quant: Quant,
    pub positions: Positions,
    pub pos_docs: usize,
    pub neg_docs: usize,
    pub pos_positions: u64,
    pub neg_positions: u64,
    /// Mean L2 norm of the residual at the site over both sets.
    pub mean_resid_norm: f64,
    /// SHA-256 over the model's FP32 weights (names and values), to tell models apart
    /// when no file hash was supplied.
    pub weights_fingerprint: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<usize>,
}

/// The `source` of a vector file in either shape the tool writes (`source_from_value`).
fn source_any<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Source, D::Error> {
    Ok(source_from_value(&serde_json::Value::deserialize(d)?))
}

/// A string, or `null` / nothing for the empty string (`latent_direction` writes
/// `model_sha256` as an option).
fn string_or_null<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<String, D::Error> {
    Ok(Option::<String>::deserialize(d)?.unwrap_or_default())
}

/// Reads a vector file's `source` block. Two shapes share the schema string
/// `lain-eval/steer-vector/v1`:
///
/// - the full `Source` that `fit` writes (taken as it is);
/// - the free-form provenance `latent::direction` writes with `write_vector`
///   (`{tool, kind: "latent-direction", space, quant, model_id, terms, label}`), or any
///   other object: `kind`, `model_id`, `quant` (a label naming `n64` or `fp32`; FP32
///   otherwise), `top_k`, `mean_resid_norm` and `weights_fingerprint` are taken where they
///   are present. What such a file does not say stays empty: no document counts, no
///   weights fingerprint (`SteerVector::check` then reports "not fitted on these weights"),
///   and a `mean_resid_norm` of 0, so `norm_matched` scaling has no unit and gives 0
///   (`SteerVector::has_resid_norm`). Raw scales work as for any vector.
pub fn source_from_value(v: &serde_json::Value) -> Source {
    if let Ok(s) = serde_json::from_value::<Source>(v.clone()) {
        return s;
    }
    let text = |k: &str| v.get(k).and_then(|x| x.as_str()).unwrap_or("").to_string();
    let quant = v.get("quant").and_then(|q| serde_json::from_value::<Quant>(q.clone()).ok()).unwrap_or_else(|| if text("quant").to_ascii_lowercase().contains("n64") { Quant::N64 } else { Quant::Fp32 });
    let kind = text("kind");
    Source {
        kind: if kind.is_empty() { "external".into() } else { kind },
        model_id: text("model_id"),
        quant,
        positions: v.get("positions").and_then(|p| serde_json::from_value(p.clone()).ok()).unwrap_or_default(),
        pos_docs: 0,
        neg_docs: 0,
        pos_positions: 0,
        neg_positions: 0,
        mean_resid_norm: v.get("mean_resid_norm").and_then(|x| x.as_f64()).filter(|x| x.is_finite() && *x > 0.0).unwrap_or(0.0),
        weights_fingerprint: text("weights_fingerprint"),
        top_k: v.get("top_k").and_then(|x| x.as_u64()).map(|k| k as usize),
    }
}

/// A steering vector file. Reading accepts both shapes of `source` (`source_from_value`)
/// and a `null` or missing `model_sha256`; writing is unchanged.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SteerVector {
    pub schema: String,
    /// SHA-256 of `model.safetensors` when the caller supplied it, else empty.
    #[serde(default, deserialize_with = "string_or_null")]
    pub model_sha256: String,
    pub site: String,
    pub dim: usize,
    /// The raw difference of means.
    pub vector: Vec<f32>,
    /// Its L2 norm.
    pub norm: f64,
    #[serde(deserialize_with = "source_any")]
    pub source: Source,
}

impl SteerVector {
    /// The scale at which the vector is as long as a typical residual at its site.
    pub fn norm_matched_scale(&self) -> f64 {
        if self.norm > 0.0 {
            self.source.mean_resid_norm / self.norm
        } else {
            0.0
        }
    }

    /// Whether the file says how long a residual is at the site, which `norm_matched`
    /// scaling needs. False for a vector that was not fitted by `fit` (a
    /// `latent_direction` file).
    pub fn has_resid_norm(&self) -> bool {
        self.source.mean_resid_norm > 0.0
    }

    /// The site the vector is added at, read by the engine's parser.
    pub fn site(&self) -> Result<AnySite> {
        site::resolve(&self.site).map_err(anyhow::Error::msg)
    }

    /// `x += scale * vector` at the site, from position `from` on. With `norm_matched` the
    /// scale is in units of the mean residual norm.
    pub fn to_edit(&self, scale: f32, norm_matched: bool, when: When) -> Result<Edit> {
        let eff = self.effective_scale(scale, norm_matched);
        Ok(match self.site()? {
            AnySite::Base(s) => Edit::add(s, self.vector.clone(), eff),
            AnySite::Ext(s) => Edit::ext(s, EditOp::add(self.vector.clone(), eff)),
        }
        .when(when))
    }

    pub fn effective_scale(&self, scale: f32, norm_matched: bool) -> f32 {
        if norm_matched {
            (scale as f64 * self.norm_matched_scale()) as f32
        } else {
            scale
        }
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, serde_json::to_vec_pretty(self)?).with_context(|| format!("writing {}", tmp.display()))?;
        std::fs::rename(&tmp, path).with_context(|| format!("renaming to {}", path.display()))?;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self> {
        let v: SteerVector = serde_json::from_slice(&std::fs::read(path).with_context(|| format!("reading {}", path.display()))?).with_context(|| format!("parsing {}", path.display()))?;
        if v.schema != VECTOR_SCHEMA {
            bail!("{}: schema {:?}, expected {VECTOR_SCHEMA:?}", path.display(), v.schema);
        }
        if v.vector.len() != v.dim {
            bail!("{}: dim {} but {} values", path.display(), v.dim, v.vector.len());
        }
        Ok(v)
    }

    /// Checks the vector fits the model and says whether it was fitted on these weights.
    pub fn check(&self, model: &Model) -> Result<bool> {
        let site = self.site()?;
        let width = vector_width(model, site)?;
        if self.dim != width || self.vector.len() != self.dim {
            match site {
                AnySite::Base(_) => bail!("vector has {} values, the model's residual stream {}", self.vector.len(), width),
                AnySite::Ext(_) => bail!("vector has {} values, {} is {width} wide", self.vector.len(), site_name(site)),
            }
        }
        Ok(self.source.weights_fingerprint == fingerprint(model))
    }
}

/// Sites whose vector is the residual width and that this model visits.
pub fn residual_site(model: &Model, site: Site) -> bool {
    let n = model.cfg.n_layers;
    match site {
        Site::Embed => true,
        Site::ResidPre(l) | Site::AttnOut(l) | Site::FfnOut(l) | Site::ResidPost(l) => l < n,
        Site::ResidMid(l) => l < n && !model.cfg.parallel_attn_ffn,
        _ => false,
    }
}

/// Width of a site a steering vector can be fitted and added at: the residual width for
/// the sites of `residual_site`, `head_dim` for `head_out.L.H`. `Err` names why another
/// site cannot carry one.
pub fn vector_width(model: &Model, site: AnySite) -> Result<usize> {
    let name = site_name(site);
    match site {
        AnySite::Base(s) if residual_site(model, s) => Ok(model.cfg.dim),
        AnySite::Base(_) => bail!("{name} is not a residual-width site of this model"),
        AnySite::Ext(ExtSite::HeadOut(..)) => match site::absent(model, site) {
            None => Ok(model.cfg.head_dim()),
            Some(why) => bail!("{why}"),
        },
        AnySite::Ext(ExtSite::LoraDelta(..)) => bail!("{}", site::absent(model, site).unwrap_or_else(|| format!("{name} needs a LoRA adapter"))),
        AnySite::Ext(ExtSite::FfnGained(_) | ExtSite::ExpertGained(..)) => bail!("{name} is a hidden activation, not a site for a steering vector: neuron_edit changes hidden units (a vector goes at a residual-width site or at head_out.L.H)"),
        AnySite::Ext(ExtSite::SparseMask(_) | ExtSite::ExpertGates(_)) => bail!("{name} is capture only: the engine ignores an edit there, so a vector cannot be added"),
    }
}

/// SHA-256 over the FP32 weights, names included.
pub fn fingerprint(model: &Model) -> String {
    let mut h = Sha256::new();
    for (name, w) in model.named_weights(crate::model::FP32) {
        h.update(name.as_bytes());
        h.update((w.len() as u64).to_le_bytes());
        for v in w {
            h.update(v.to_le_bytes());
        }
    }
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FitSpec {
    /// A residual-width site: `embed`, `resid_pre.L`, `resid_mid.L`, `resid_post.L`,
    /// `attn_out.L`, `ffn_out.L`; or one head's output, `head_out.L.H`.
    pub site: String,
    #[serde(default = "d_fit_quant")]
    pub quant: Quant,
    #[serde(default)]
    pub positions: Positions,
    #[serde(default)]
    pub top_k: Option<usize>,
    /// SHA-256 of the model file, recorded in the vector when given.
    #[serde(default)]
    pub model_sha256: Option<String>,
}

fn d_fit_quant() -> Quant {
    Quant::Fp32
}

/// Mean of the site over the chosen positions of a document set: `(sum, count, norm sum)`.
fn site_sum(model: &Arc<Model>, docs: &[Vec<u32>], site: AnySite, width: usize, spec: &FitSpec, cancel: &AtomicBool) -> Option<(Vec<f64>, u64, f64)> {
    let mut s = session(model, spec.quant, spec.top_k, Some(site::capture_probe([site])));
    let mut sum = vec![0f64; width];
    let (mut n, mut norms) = (0u64, 0f64);
    for doc in docs {
        let toks = clip(model, doc);
        s.reset();
        for (pos, &t) in toks.iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                return None;
            }
            s.step(t);
            let take = match &spec.positions {
                Positions::Last => pos + 1 == toks.len(),
                Positions::All => true,
                Positions::Class { class, on: ClassOn::Current } => class.contains(t),
                Positions::Class { class, on: ClassOn::Next } => toks.get(pos + 1).map(|&x| class.contains(x)).unwrap_or(false),
            };
            let trace = s.take_trace();
            if !take {
                continue;
            }
            if let Some(v) = trace.get_any(site) {
                for (a, &x) in sum.iter_mut().zip(v) {
                    *a += x as f64;
                }
                norms += v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
                n += 1;
            }
        }
    }
    Some((sum, n, norms))
}

/// Mean of a residual site over the positive set minus the mean over the negative set.
/// `Ok(None)` when cancelled.
pub fn fit(model: &Arc<Model>, pos_docs: &[Vec<u32>], neg_docs: &[Vec<u32>], spec: &FitSpec, cancel: &AtomicBool) -> Result<Option<SteerVector>> {
    let site = site::resolve(&spec.site).map_err(anyhow::Error::msg)?;
    let width = vector_width(model, site)?;
    check_tokens(model, pos_docs, "positive document")?;
    check_tokens(model, neg_docs, "negative document")?;
    let Some((ps, pn, pnorm)) = site_sum(model, pos_docs, site, width, spec, cancel) else { return Ok(None) };
    let Some((ns, nn, nnorm)) = site_sum(model, neg_docs, site, width, spec, cancel) else { return Ok(None) };
    if pn == 0 || nn == 0 {
        bail!("no positions selected ({pn} positive, {nn} negative): each set needs at least one");
    }
    let vector: Vec<f32> = ps.iter().zip(&ns).map(|(p, n)| (p / pn as f64 - n / nn as f64) as f32).collect();
    let norm = vector.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
    Ok(Some(SteerVector {
        schema: VECTOR_SCHEMA.into(),
        model_sha256: spec.model_sha256.clone().unwrap_or_default(),
        site: site_name(site),
        dim: width,
        vector,
        norm,
        source: Source {
            kind: "contrast_mean".into(),
            model_id: model.id.clone(),
            quant: spec.quant,
            positions: spec.positions.clone(),
            pos_docs: pos_docs.len(),
            neg_docs: neg_docs.len(),
            pos_positions: pn,
            neg_positions: nn,
            mean_resid_norm: (pnorm + nnorm) / (pn + nn) as f64,
            weights_fingerprint: fingerprint(model),
            top_k: spec.top_k,
        },
    }))
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ApplySpec {
    pub scale: f32,
    /// Scale in units of the mean residual norm at the site instead of the raw vector.
    #[serde(default)]
    pub norm_matched: bool,
    #[serde(default = "d_quants")]
    pub quants: Vec<Quant>,
    pub prompts: Vec<Vec<u32>>,
    /// Steer while the prompt is fed too, not only on generated steps.
    #[serde(default)]
    pub include_prompt: bool,
    #[serde(default)]
    pub generate: GenSpec,
    #[serde(default)]
    pub top_k: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ApplyMode {
    pub quant: String,
    pub exact: bool,
    /// The vector was fitted in the other mode.
    pub cross_mode: bool,
    pub generations: Vec<GenPair>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ApplyReport {
    pub schema: String,
    pub model_id: String,
    pub site: String,
    pub scale: f32,
    pub effective_scale: f32,
    pub norm_matched: bool,
    pub include_prompt: bool,
    /// False when the vector was fitted on different weights.
    pub same_weights: bool,
    pub modes: Vec<ApplyMode>,
    /// `edits_reference_checked` and `unchecked_edits`: whether an edit at the vector's
    /// site was ever compared with the PyTorch reference, per mode.
    #[serde(flatten)]
    pub reference: EditReference,
}

/// Generates from each prompt with and without the vector, from one seed. `Ok(None)` when
/// cancelled.
pub fn apply(model: &Arc<Model>, vector: &SteerVector, spec: &ApplySpec, cancel: &AtomicBool) -> Result<Option<ApplyReport>> {
    let same_weights = vector.check(model)?;
    check_tokens(model, &spec.prompts, "prompt")?;
    if spec.prompts.iter().any(|p| p.is_empty()) {
        bail!("an empty prompt cannot be generated from");
    }
    let mut modes = Vec::new();
    for &quant in &spec.quants {
        let mut generations = Vec::new();
        for (pi, prompt) in spec.prompts.iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                return Ok(None);
            }
            let from = if spec.include_prompt { 0 } else { clip(model, prompt).len() };
            let probe = Probe::edits([vector.to_edit(spec.scale, spec.norm_matched, When::From(from))?]);
            let base = generate(model, quant, spec.top_k, None, 0, prompt, &spec.generate);
            let steered = generate(model, quant, spec.top_k, Some(&probe), 0, prompt, &spec.generate);
            generations.push(gen_pair(pi, spec.generate.seed, base, steered));
        }
        modes.push(ApplyMode { quant: quant.label().into(), exact: quant.exact(), cross_mode: quant != vector.source.quant, generations });
    }
    Ok(Some(ApplyReport {
        schema: APPLY_SCHEMA.into(),
        model_id: model.id.clone(),
        site: vector.site.clone(),
        scale: spec.scale,
        effective_scale: vector.effective_scale(spec.scale, spec.norm_matched),
        norm_matched: spec.norm_matched,
        include_prompt: spec.include_prompt,
        same_weights,
        modes,
        reference: EditReference::of_sites(&[vector.site()?], &plans(&spec.quants), EditBy::Other),
    }))
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SweepSpec {
    pub scales: Vec<f32>,
    #[serde(default)]
    pub norm_matched: bool,
    #[serde(default = "d_quants")]
    pub quants: Vec<Quant>,
    /// Prompts whose last-position distribution is compared with the unsteered one; the
    /// first is also generated from for `sample`.
    pub prompts: Vec<Vec<u32>>,
    /// Tokens whose log-probability shift is averaged into `target_logprob_shift`.
    #[serde(default)]
    pub targets: Vec<u32>,
    /// Documents for `ce_pos` / `ce_neg` under steering.
    #[serde(default)]
    pub pos_docs: Vec<Vec<u32>>,
    #[serde(default)]
    pub neg_docs: Vec<Vec<u32>>,
    #[serde(default)]
    pub generate: GenSpec,
    #[serde(default)]
    pub top_k: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SweepRow {
    pub scale: f32,
    pub effective_scale: f32,
    pub quant: String,
    pub exact: bool,
    pub cross_mode: bool,
    /// Mean over prompts and targets of `logprob(target | steered) - logprob(target | base)`.
    pub target_logprob_shift: Option<f64>,
    /// Mean over prompts of `KL(base || steered)` at the last position.
    pub kl_to_base: f64,
    pub ce_pos: Option<f64>,
    pub ce_neg: Option<f64>,
    /// Tokens generated from the first prompt under steering.
    pub sample: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SweepReport {
    pub schema: String,
    pub model_id: String,
    pub site: String,
    pub norm_matched: bool,
    pub fit_quant: String,
    pub same_weights: bool,
    pub rows: Vec<SweepRow>,
    /// `edits_reference_checked` and `unchecked_edits`: whether an edit at the vector's
    /// site was ever compared with the PyTorch reference, per mode.
    #[serde(flatten)]
    pub reference: EditReference,
}

fn ce_under(model: &Arc<Model>, quant: Quant, top_k: Option<usize>, probe: &Probe, docs: &[Vec<u32>], cancel: &AtomicBool) -> Option<Option<f64>> {
    let docs: Vec<Doc> = docs.iter().enumerate().filter(|(_, d)| d.len() >= 2).map(|(i, d)| Doc { id: format!("doc{i}"), tokens: d.clone(), token_bytes: None }).collect();
    if docs.is_empty() {
        return Some(None);
    }
    let mut s = session(model, quant, top_k, Some(probe.clone()));
    let mut sampler = Sampler::default();
    let (mut nll, mut n) = (0f64, 0u64);
    for d in &docs {
        let sc = score_doc(&mut s, &mut sampler, d, LongDocs::Windows, 1.0, cancel)?;
        nll += sc.nll;
        n += sc.tokens;
    }
    Some((n > 0).then(|| nll / n as f64))
}

/// Scales x quant modes. The vector acts at every position (prompt and generated).
/// `Ok(None)` when cancelled.
pub fn sweep(model: &Arc<Model>, vector: &SteerVector, spec: &SweepSpec, cancel: &AtomicBool) -> Result<Option<SweepReport>> {
    let same_weights = vector.check(model)?;
    check_tokens(model, &spec.prompts, "prompt")?;
    check_tokens(model, &spec.pos_docs, "positive document")?;
    check_tokens(model, &spec.neg_docs, "negative document")?;
    if spec.prompts.is_empty() || spec.prompts.iter().any(|p| p.is_empty()) {
        bail!("a sweep needs at least one non-empty prompt");
    }
    if let Some(&t) = spec.targets.iter().find(|&&t| t as usize >= model.cfg.vocab_size) {
        bail!("target token {t} is outside the {}-token vocabulary", model.cfg.vocab_size);
    }
    let mut rows = Vec::new();
    for &quant in &spec.quants {
        let base: Vec<Vec<f32>> = spec.prompts.iter().map(|p| session(model, quant, spec.top_k, None).feed(clip(model, p)).to_vec()).collect();
        for &scale in &spec.scales {
            if cancel.load(Ordering::Relaxed) {
                return Ok(None);
            }
            let probe = Probe::edits([vector.to_edit(scale, spec.norm_matched, When::Always)?]);
            let (mut kl_sum, mut shift_sum, mut shift_n) = (0f64, 0f64, 0usize);
            for (p, lb) in spec.prompts.iter().zip(&base) {
                let ls = session(model, quant, spec.top_k, Some(probe.clone())).feed(clip(model, p)).to_vec();
                kl_sum += kl(lb, &ls);
                for &t in &spec.targets {
                    shift_sum += logprob(&ls, t) - logprob(lb, t);
                    shift_n += 1;
                }
            }
            let Some(ce_pos) = ce_under(model, quant, spec.top_k, &probe, &spec.pos_docs, cancel) else { return Ok(None) };
            let Some(ce_neg) = ce_under(model, quant, spec.top_k, &probe, &spec.neg_docs, cancel) else { return Ok(None) };
            rows.push(SweepRow {
                scale,
                effective_scale: vector.effective_scale(scale, spec.norm_matched),
                quant: quant.label().into(),
                exact: quant.exact(),
                cross_mode: quant != vector.source.quant,
                target_logprob_shift: (shift_n > 0).then(|| shift_sum / shift_n as f64),
                kl_to_base: kl_sum / spec.prompts.len() as f64,
                ce_pos,
                ce_neg,
                sample: generate(model, quant, spec.top_k, Some(&probe), 0, &spec.prompts[0], &spec.generate),
            });
        }
    }
    Ok(Some(SweepReport {
        schema: SWEEP_SCHEMA.into(),
        model_id: model.id.clone(),
        site: vector.site.clone(),
        norm_matched: spec.norm_matched,
        fit_quant: vector.source.quant.label().into(),
        same_weights,
        rows,
        reference: EditReference::of_sites(&[vector.site()?], &plans(&spec.quants), EditBy::Other),
    }))
}
