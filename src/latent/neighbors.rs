//! Nearest neighbours: among token embedding rows, or by brute-force scan of a capture store.
//! Scores are computed in f64; ties go to the lower index.

use super::{dot64, norm64, resolve, token_class, Store, TOKEN_CLASSES};
use crate::trace::site::capture_probe;
use crate::blas::gemv;
use crate::model::{Model, QuantPlan, Session};
use crate::quant::act_quant_g32;
use anyhow::{anyhow, bail, Result};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub const NEIGHBORS_SCHEMA: &str = "lain-eval/latent-neighbors/v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Metric {
    #[default]
    Cosine,
    Dot,
}

/// Where the neighbours are looked for.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "space")]
pub enum Space {
    /// Rows of the token embedding table. For a factorized embedding `projected: false` is
    /// the factor space (`emb_factor_dim` wide) and `projected: true` the residual-width
    /// vectors after `emb_proj`, which is what the `embed` site sees.
    Embedding {
        #[serde(default)]
        projected: bool,
    },
    /// Rows of one site of a capture store.
    Store { site: String },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "query")]
pub enum Query {
    /// A token's embedding row (embedding space only).
    Token { token: u32 },
    /// A stored row (store space only).
    Row { row: usize },
    /// The activation a fresh prompt produces at the store's site (store space only), at
    /// `pos` or the last token.
    Prompt {
        tokens: Vec<u32>,
        #[serde(default)]
        pos: Option<usize>,
    },
    Vector { vector: Vec<f32> },
}

fn d_k() -> usize {
    16
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NeighborSpec {
    #[serde(flatten)]
    pub space: Space,
    #[serde(flatten)]
    pub query: Query,
    #[serde(default)]
    pub metric: Metric,
    #[serde(default = "d_k")]
    pub k: usize,
    /// Weight set for the embedding space (`emb` component). A store carries its own plan.
    #[serde(default = "fp32")]
    pub quant: QuantPlan,
    /// Leave the query's own row / token out of the result.
    #[serde(default)]
    pub exclude_query: bool,
}

fn fp32() -> QuantPlan {
    QuantPlan::FP32
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Neighbor {
    /// Token ID in embedding space, row number in a store.
    pub index: usize,
    pub score: f64,
    pub token: Option<u32>,
    pub class: Option<String>,
    pub doc: Option<u32>,
    pub pos: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NeighborReport {
    pub schema: String,
    pub model_id: String,
    pub model_sha256: Option<String>,
    pub quant: String,
    pub exact: bool,
    /// `embedding`, `embedding.projected` or the store site name.
    pub space: String,
    pub metric: Metric,
    pub dim: usize,
    pub candidates: usize,
    pub query_norm: f64,
    pub neighbors: Vec<Neighbor>,
}

/// The embedding table as residual inputs or factor rows: `(rows, dim)`.
pub fn embedding_matrix(model: &Model, quant: QuantPlan, projected: bool) -> (Vec<f32>, usize) {
    let v = model.cfg.vocab_size;
    let ed = model.embedding_dim();
    match (&model.emb_proj, projected) {
        (Some(p), true) => {
            // x = emb_proj(e), with the BF8 rounding of its input in a BF8 plan
            let wi = usize::from(quant.emb);
            let actq = quant.act_bf8 && model.act_bf8;
            let mut out = vec![0f32; v * p.rows];
            let mut scratch = Vec::new();
            for t in 0..v {
                let e = model.embedding(quant, t as u32);
                let x = if actq {
                    act_quant_g32(e, &mut scratch);
                    &scratch[..]
                } else {
                    e
                };
                gemv(p.weights(wi), p.rows, p.cols, x, &mut out[t * p.rows..(t + 1) * p.rows]);
            }
            (out, p.rows)
        }
        _ => {
            let mut out = Vec::with_capacity(v * ed);
            for t in 0..v {
                out.extend_from_slice(model.embedding(quant, t as u32));
            }
            (out, ed)
        }
    }
}

/// Keeps the best `k` of a stream visited in ascending index order.
pub(crate) struct TopK {
    k: usize,
    /// `(score, index)`, unordered.
    items: Vec<(f64, usize)>,
}

impl TopK {
    pub fn new(k: usize) -> Self {
        Self { k, items: Vec::with_capacity(k + 1) }
    }
    pub fn offer(&mut self, score: f64, index: usize) {
        if self.k == 0 || score.is_nan() {
            return;
        }
        if self.items.len() < self.k {
            self.items.push((score, index));
            return;
        }
        // the worst kept item: lowest score, and among equals the highest index
        let (mut w, mut ws, mut wi) = (0usize, self.items[0].0, self.items[0].1);
        for (n, &(s, i)) in self.items.iter().enumerate().skip(1) {
            if s < ws || (s == ws && i > wi) {
                (w, ws, wi) = (n, s, i);
            }
        }
        if score > ws || (score == ws && index < wi) {
            self.items[w] = (score, index);
        }
    }
    pub fn finish(mut self) -> Vec<(f64, usize)> {
        self.items.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        self.items
    }
}

fn score(metric: Metric, row: &[f32], q: &[f32], qn: f64) -> f64 {
    let d = dot64(row, q);
    match metric {
        Metric::Dot => d,
        Metric::Cosine => {
            let rn = norm64(row);
            if rn > 0.0 && qn > 0.0 {
                d / (rn * qn)
            } else {
                0.0
            }
        }
    }
}

/// Top-k rows of an in-memory matrix.
pub fn scan_matrix(rows: &[f32], dim: usize, q: &[f32], metric: Metric, k: usize, skip: Option<usize>) -> Vec<(f64, usize)> {
    let qn = norm64(q);
    let mut top = TopK::new(k);
    for (i, r) in rows.chunks_exact(dim).enumerate() {
        if Some(i) != skip {
            top.offer(score(metric, r, q, qn), i);
        }
    }
    top.finish()
}

/// Top-k rows of a stored site, streamed in chunks. `Ok(None)` when cancelled.
pub fn scan_store(store: &Store, site: &str, q: &[f32], metric: Metric, k: usize, skip: Option<usize>, cancel: &AtomicBool, progress: &mut dyn FnMut(usize, usize)) -> Result<Option<Vec<(f64, usize)>>> {
    let mut reader = store.rows(site)?;
    let d = reader.dim;
    if q.len() != d {
        bail!("the query has {} values, site {site} is {d} wide", q.len());
    }
    let qn = norm64(q);
    let chunk_rows = ((1usize << 20) / (d * 4)).max(1);
    let mut buf = vec![0f32; chunk_rows * d];
    let mut top = TopK::new(k);
    let total = reader.rows;
    loop {
        if cancel.load(Ordering::Relaxed) {
            return Ok(None);
        }
        let base = reader.position();
        let n = reader.read_into(&mut buf)?;
        if n == 0 {
            break;
        }
        for (j, r) in buf[..n * d].chunks_exact(d).enumerate() {
            if Some(base + j) != skip {
                top.offer(score(metric, r, q, qn), base + j);
            }
        }
        progress(base + n, total);
    }
    Ok(Some(top.finish()))
}

/// The activation `tokens` produces at `site` (at `pos`, default the last token), under the
/// store's plan and top-k.
pub fn prompt_activation(model: &Arc<Model>, store: &Store, site: &str, tokens: &[u32], pos: Option<usize>) -> Result<Vec<f32>> {
    if tokens.is_empty() {
        bail!("the prompt has no tokens");
    }
    let pos = pos.unwrap_or(tokens.len() - 1);
    if pos >= tokens.len() {
        bail!("pos {pos} is past the prompt's {} tokens", tokens.len());
    }
    if let Some(&t) = tokens.iter().find(|&&t| t as usize >= model.cfg.vocab_size) {
        bail!("token {t} is outside the model's vocabulary");
    }
    let s = resolve(site)?;
    let cap = store.meta.spec.ctx_cap.unwrap_or(model.capacity()).max(pos + 1);
    let mut sess = Session::with_plan(model.clone(), store.meta.quant, cap);
    if let Some(k) = store.meta.top_k {
        sess.set_top_k(k);
    }
    for &t in &tokens[..pos] {
        sess.step(t);
    }
    sess.set_probe(Some(capture_probe([s])));
    sess.step(tokens[pos]);
    let trace = sess.take_trace();
    trace.get_any(s).map(|v| v.to_vec()).ok_or_else(|| anyhow!("site {site} was not visited for this prompt"))
}

/// Nearest neighbours. Embedding space needs `model`; store space needs `store` (and
/// `model` for a prompt query). `Ok(None)` when cancelled.
pub fn run(model: Option<&Arc<Model>>, store: Option<&Store>, spec: &NeighborSpec, cancel: &AtomicBool, progress: &mut dyn FnMut(usize, usize)) -> Result<Option<NeighborReport>> {
    match &spec.space {
        Space::Embedding { projected } => {
            let model = model.ok_or_else(|| anyhow!("embedding neighbours need a model"))?;
            let (rows, dim) = embedding_matrix(model, spec.quant, *projected);
            let (q, skip): (Vec<f32>, Option<usize>) = match &spec.query {
                Query::Token { token } => {
                    let t = *token as usize;
                    if t >= model.cfg.vocab_size {
                        bail!("token {token} is outside the model's vocabulary");
                    }
                    (rows[t * dim..(t + 1) * dim].to_vec(), spec.exclude_query.then_some(t))
                }
                Query::Vector { vector } => (vector.clone(), None),
                Query::Row { .. } | Query::Prompt { .. } => bail!("embedding space takes a token or a vector query"),
            };
            if q.len() != dim {
                bail!("the query has {} values, this embedding space is {dim} wide", q.len());
            }
            let found = scan_matrix(&rows, dim, &q, spec.metric, spec.k, skip);
            progress(model.cfg.vocab_size, model.cfg.vocab_size);
            Ok(Some(NeighborReport {
                schema: NEIGHBORS_SCHEMA.into(),
                model_id: model.id.clone(),
                model_sha256: None,
                quant: spec.quant.label(),
                exact: spec.quant == QuantPlan::FP32,
                space: if *projected && model.emb_proj.is_some() { "embedding.projected".into() } else { "embedding".into() },
                metric: spec.metric,
                dim,
                candidates: model.cfg.vocab_size,
                query_norm: norm64(&q),
                neighbors: found.into_iter().map(|(score, i)| Neighbor { index: i, score, token: Some(i as u32), class: Some(TOKEN_CLASSES[token_class(i as u32)].to_string()), doc: None, pos: None }).collect(),
            }))
        }
        Space::Store { site } => {
            let store = store.ok_or_else(|| anyhow!("store neighbours need a capture store"))?;
            let meta = store.site(site)?.clone();
            let (q, skip): (Vec<f32>, Option<usize>) = match &spec.query {
                Query::Row { row } => {
                    if *row >= meta.rows {
                        bail!("row {row} is past the store's {} rows", meta.rows);
                    }
                    (store.row(&meta.site, *row)?, spec.exclude_query.then_some(*row))
                }
                Query::Vector { vector } => (vector.clone(), None),
                Query::Prompt { tokens, pos } => {
                    let model = model.ok_or_else(|| anyhow!("a prompt query needs the model"))?;
                    (prompt_activation(model, store, &meta.site, tokens, *pos)?, None)
                }
                Query::Token { .. } => bail!("store space takes a row, a prompt or a vector query"),
            };
            let Some(found) = scan_store(store, &meta.site, &q, spec.metric, spec.k, skip, cancel, progress)? else { return Ok(None) };
            let index = store.index()?;
            Ok(Some(NeighborReport {
                schema: NEIGHBORS_SCHEMA.into(),
                model_id: store.meta.model_id.clone(),
                model_sha256: store.meta.model_sha256.clone(),
                quant: store.meta.quant_label.clone(),
                exact: store.meta.exact,
                space: meta.site.clone(),
                metric: spec.metric,
                dim: meta.dim,
                candidates: meta.rows,
                query_norm: norm64(&q),
                neighbors: found
                    .into_iter()
                    .map(|(score, i)| {
                        let ix = index[i];
                        Neighbor { index: i, score, token: Some(ix.token), class: Some(TOKEN_CLASSES[token_class(ix.token)].to_string()), doc: Some(ix.doc), pos: Some(ix.pos) }
                    })
                    .collect(),
            }))
        }
    }
}
