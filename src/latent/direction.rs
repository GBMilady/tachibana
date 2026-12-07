//! Arithmetic on directions: a weighted sum of token embeddings, stored rows, class means
//! or given vectors (`a - b + c`), with its neighbours, its logit-lens reading, the
//! distribution of a store along it, and an optional steer-vector file.

use super::neighbors::{embedding_matrix, scan_matrix, scan_store, Metric, Neighbor, Space};
use super::{is_stream_site, norm64, resolve, site_name, token_class, Histogram, SteerVector, Store, TOKEN_CLASSES};
use crate::model::{AnySite, ExtSite, Model, QuantPlan, Site};
use anyhow::{anyhow, bail, Result};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub const DIRECTION_SCHEMA: &str = "lain-eval/latent-direction/v1";

fn one() -> f64 {
    1.0
}

/// One term of the sum.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "term")]
pub enum Term {
    /// A token's embedding row (embedding space).
    Token {
        token: u32,
        #[serde(default = "one")]
        weight: f64,
    },
    /// A stored row (store space).
    Row {
        row: usize,
        #[serde(default = "one")]
        weight: f64,
    },
    /// The mean of a token class in the store (`control`, `card`, `action`, `byte`, `merged`).
    ClassMean {
        class: String,
        #[serde(default = "one")]
        weight: f64,
    },
    /// The mean of every stored row.
    Mean {
        #[serde(default = "one")]
        weight: f64,
    },
    Vector {
        vector: Vec<f32>,
        #[serde(default = "one")]
        weight: f64,
    },
}

fn d_k() -> usize {
    16
}
fn d_bins() -> usize {
    32
}
fn fp32() -> QuantPlan {
    QuantPlan::FP32
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DirectionSpec {
    #[serde(flatten)]
    pub space: Space,
    pub terms: Vec<Term>,
    #[serde(default)]
    pub metric: Metric,
    /// Neighbours of the result to return.
    #[serde(default = "d_k")]
    pub k: usize,
    /// Tokens to list from each end of the logit-lens reading.
    #[serde(default = "d_k")]
    pub lens_top: usize,
    #[serde(default = "d_bins")]
    pub hist_bins: usize,
    /// Weight set for the embedding space and the logit lens.
    #[serde(default = "fp32")]
    pub quant: QuantPlan,
    /// Write the result as a steer-vector file here. Nothing is written without it.
    #[serde(default)]
    pub write_vector: Option<PathBuf>,
    /// Free text kept in the vector file's `source`.
    #[serde(default)]
    pub label: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LensToken {
    pub token: u32,
    pub logit: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DirectionReport {
    pub schema: String,
    pub model_id: String,
    pub model_sha256: Option<String>,
    pub quant: String,
    pub exact: bool,
    pub space: String,
    /// The probe site this vector can be added at, when it is residual-width.
    pub site: Option<String>,
    pub dim: usize,
    pub norm: f64,
    pub vector: Vec<f32>,
    pub neighbors: Vec<Neighbor>,
    /// Logit lens of the vector: highest and lowest logits (stream sites and `final_norm`).
    pub unembed_top: Option<Vec<LensToken>>,
    pub unembed_bottom: Option<Vec<LensToken>>,
    /// Stored rows projected on the unit vector (store space only).
    pub projection_hist: Option<Histogram>,
    pub projection_mean: Option<f64>,
    pub projection_std: Option<f64>,
    pub vector_file: Option<String>,
}

fn add(acc: &mut [f64], v: impl Iterator<Item = f64>, w: f64) {
    for (a, x) in acc.iter_mut().zip(v) {
        *a += w * x;
    }
}

/// Builds the direction and reports on it. `Ok(None)` when cancelled.
pub fn run(model: Option<&Arc<Model>>, store: Option<&Store>, spec: &DirectionSpec, cancel: &AtomicBool, progress: &mut dyn FnMut(usize, usize)) -> Result<Option<DirectionReport>> {
    if spec.terms.is_empty() {
        bail!("a direction needs at least one term");
    }
    let mut report = DirectionReport {
        schema: DIRECTION_SCHEMA.into(),
        model_id: String::new(),
        model_sha256: None,
        quant: String::new(),
        exact: false,
        space: String::new(),
        site: None,
        dim: 0,
        norm: 0.0,
        vector: Vec::new(),
        neighbors: Vec::new(),
        unembed_top: None,
        unembed_bottom: None,
        projection_hist: None,
        projection_mean: None,
        projection_std: None,
        vector_file: None,
    };
    let quant: QuantPlan;
    let lens_site: Option<Site>;
    let mut head_site: Option<String> = None;
    let vector: Vec<f32>;
    match &spec.space {
        Space::Embedding { projected } => {
            let model = model.ok_or_else(|| anyhow!("embedding directions need a model"))?;
            let (rows, dim) = embedding_matrix(model, spec.quant, *projected);
            let mut acc = vec![0f64; dim];
            for t in &spec.terms {
                match t {
                    Term::Token { token, weight } => {
                        let i = *token as usize;
                        if i >= model.cfg.vocab_size {
                            bail!("token {token} is outside the model's vocabulary");
                        }
                        add(&mut acc, rows[i * dim..(i + 1) * dim].iter().map(|x| *x as f64), *weight);
                    }
                    Term::Vector { vector, weight } => {
                        if vector.len() != dim {
                            bail!("a vector term has {} values, this space is {dim} wide", vector.len());
                        }
                        add(&mut acc, vector.iter().map(|x| *x as f64), *weight);
                    }
                    _ => bail!("embedding space takes token and vector terms"),
                }
            }
            vector = acc.iter().map(|x| *x as f32).collect();
            let found = scan_matrix(&rows, dim, &vector, spec.metric, spec.k, None);
            report.neighbors = found.into_iter().map(|(score, i)| Neighbor { index: i, score, token: Some(i as u32), class: Some(TOKEN_CLASSES[token_class(i as u32)].to_string()), doc: None, pos: None }).collect();
            report.model_id = model.id.clone();
            quant = spec.quant;
            let residual = dim == model.cfg.dim && (*projected || model.emb_proj.is_none());
            report.space = if *projected && model.emb_proj.is_some() { "embedding.projected".into() } else { "embedding".into() };
            // residual-width embedding vectors are what the `embed` site carries
            lens_site = residual.then_some(Site::Embed);
            report.dim = dim;
        }
        Space::Store { site } => {
            let store = store.ok_or_else(|| anyhow!("store directions need a capture store"))?;
            let meta = store.site(site)?.clone();
            let dim = meta.dim;
            let stats = store.stats(&meta.site)?;
            let mut acc = vec![0f64; dim];
            for t in &spec.terms {
                match t {
                    Term::Row { row, weight } => {
                        if *row >= meta.rows {
                            bail!("row {row} is past the store's {} rows", meta.rows);
                        }
                        add(&mut acc, store.row(&meta.site, *row)?.iter().map(|x| *x as f64), *weight);
                    }
                    Term::ClassMean { class, weight } => {
                        let c = stats.classes.iter().find(|c| &c.class == class).ok_or_else(|| anyhow!("unknown token class {class:?} (classes: {})", TOKEN_CLASSES.join(", ")))?;
                        if c.mean.is_empty() {
                            bail!("the store has no rows of class {class:?}");
                        }
                        add(&mut acc, c.mean.iter().cloned(), *weight);
                    }
                    Term::Mean { weight } => add(&mut acc, stats.mean.iter().cloned(), *weight),
                    Term::Vector { vector, weight } => {
                        if vector.len() != dim {
                            bail!("a vector term has {} values, site {} is {dim} wide", vector.len(), meta.site);
                        }
                        add(&mut acc, vector.iter().map(|x| *x as f64), *weight);
                    }
                    Term::Token { .. } => bail!("store space takes row, class-mean, mean and vector terms"),
                }
            }
            vector = acc.iter().map(|x| *x as f32).collect();
            let Some(found) = scan_store(store, &meta.site, &vector, spec.metric, spec.k, None, cancel, progress)? else { return Ok(None) };
            let index = store.index()?;
            report.neighbors = found
                .into_iter()
                .map(|(score, i)| {
                    let ix = index[i];
                    Neighbor { index: i, score, token: Some(ix.token), class: Some(TOKEN_CLASSES[token_class(ix.token)].to_string()), doc: Some(ix.doc), pos: Some(ix.pos) }
                })
                .collect();
            // the store along the unit vector
            let n = norm64(&vector);
            if n > 0.0 && meta.rows > 0 {
                let unit: Vec<f64> = vector.iter().map(|x| *x as f64 / n).collect();
                let mut reader = store.rows(&meta.site)?;
                let chunk = ((1usize << 20) / (dim * 4)).max(1);
                let mut buf = vec![0f32; chunk * dim];
                let mut proj: Vec<f64> = Vec::with_capacity(meta.rows);
                loop {
                    if cancel.load(Ordering::Relaxed) {
                        return Ok(None);
                    }
                    let got = reader.read_into(&mut buf)?;
                    if got == 0 {
                        break;
                    }
                    for r in buf[..got * dim].chunks_exact(dim) {
                        proj.push(r.iter().zip(&unit).map(|(x, u)| *x as f64 * u).sum());
                    }
                }
                let (lo, hi) = proj.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), &p| (l.min(p), h.max(p)));
                let mut hist = Histogram::linear(lo, hi, spec.hist_bins.max(1));
                for &p in &proj {
                    hist.add(p);
                }
                let mean = proj.iter().sum::<f64>() / proj.len() as f64;
                let var = proj.iter().map(|p| (p - mean) * (p - mean)).sum::<f64>() / proj.len() as f64;
                report.projection_hist = Some(hist);
                report.projection_mean = Some(mean);
                report.projection_std = Some(var.sqrt());
            }
            report.model_id = store.meta.model_id.clone();
            report.model_sha256 = store.meta.model_sha256.clone();
            quant = store.meta.quant;
            report.space = meta.site.clone();
            lens_site = match resolve(&meta.site)? {
                AnySite::Base(s) if dim == store.meta.dim && (is_stream_site(s) || s == Site::FinalNorm || matches!(s, Site::AttnOut(_) | Site::FfnOut(_))) => Some(s),
                AnySite::Base(_) => None,
                AnySite::Ext(s) => {
                    // a head's output is not read by the lens, but the steerer adds a vector there
                    head_site = matches!(s, ExtSite::HeadOut(..)).then(|| meta.site.clone());
                    None
                }
            };
            report.dim = dim;
        }
    }
    report.quant = quant.label();
    report.exact = quant == QuantPlan::FP32;
    report.norm = norm64(&vector);
    report.site = lens_site.map(site_name);
    // logit lens: only where the vector is read by the final norm + classifier
    if let (Some(model), Some(s)) = (model, lens_site) {
        let logits = match s {
            Site::FinalNorm => Some(model.classify(quant, &vector)),
            s if is_stream_site(s) => Some(model.unembed(quant, &vector)),
            _ => None,
        };
        if let Some(l) = logits {
            let mut order: Vec<u32> = (0..l.len() as u32).collect();
            order.sort_by(|&a, &b| l[b as usize].total_cmp(&l[a as usize]).then(a.cmp(&b)));
            let n = spec.lens_top.min(order.len());
            report.unembed_top = Some(order[..n].iter().map(|&t| LensToken { token: t, logit: l[t as usize] }).collect());
            report.unembed_bottom = Some(order[order.len() - n..].iter().rev().map(|&t| LensToken { token: t, logit: l[t as usize] }).collect());
        }
    }
    if let Some(path) = &spec.write_vector {
        let site = report.site.clone().or(head_site).ok_or_else(|| anyhow!("this vector is not residual-width at a probe site, nor a head output (space {}), so it cannot be a steer vector", report.space))?;
        let source = serde_json::json!({
            "tool": format!("lain-eval-tui {}", env!("CARGO_PKG_VERSION")),
            "kind": "latent-direction",
            "space": report.space,
            "quant": report.quant,
            "model_id": report.model_id,
            "terms": spec.terms,
            "label": spec.label,
        });
        SteerVector::new(report.model_sha256.clone(), &site, vector.clone(), source).save(path)?;
        report.vector_file = Some(path.display().to_string());
    }
    report.vector = vector;
    Ok(Some(report))
}
