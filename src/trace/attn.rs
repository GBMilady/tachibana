//! Attention patterns: what each query head attends to at every position.

use super::{capture_run, check_tokens, check_top_k, invalid, need, Common, Header, Progress, TraceError};
use crate::model::{Model, Site};
use serde::{Deserialize, Serialize};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

pub const SCHEMA: &str = "lain-eval/trace-attn/v1";

/// Longest prompt for which every layer and head may be returned without a selection.
pub const MAX_UNSELECTED_TOKENS: usize = 128;

fn d_true() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AttnSpec {
    pub tokens: Vec<u32>,
    #[serde(flatten)]
    pub common: Common,
    /// Layers to read (all when omitted). Required, with `heads` or alone, past
    /// `MAX_UNSELECTED_TOKENS` tokens.
    #[serde(default)]
    pub layers: Option<Vec<usize>>,
    /// Query heads to read (all when omitted).
    #[serde(default)]
    pub heads: Option<Vec<usize>>,
    /// Return the weights themselves; with `false` only the per-head summaries.
    #[serde(default = "d_true")]
    pub include_patterns: bool,
}

impl AttnSpec {
    pub fn new(tokens: Vec<u32>) -> Self {
        Self { tokens, common: Common::default(), layers: None, heads: None, include_patterns: true }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HeadSummary {
    pub layer: usize,
    pub head: usize,
    /// The shared K/V head this query head reads (`head / (n_heads / n_kv_heads)`).
    pub kv_head: usize,
    /// Mean over queries of the entropy of the attention row, nats.
    pub entropy_mean: f32,
    /// Mean weight on the previous token (queries 1..).
    pub prev_token_score: f32,
    /// Mean weight on position 0, over the queries whose window still includes it
    /// (`null` when none does).
    pub bos_score: Option<f32>,
    /// Mean weight on the query's own position.
    pub self_score: f32,
    /// Per query: the key position with the largest weight.
    pub max_key: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AttnReport {
    #[serde(flatten)]
    pub header: Header,
    pub tokens: usize,
    /// Layers read, in the order of the first axis of `patterns`.
    pub layers: Vec<usize>,
    /// Query heads read, in the order of the second axis of `patterns`.
    pub head_ids: Vec<usize>,
    /// Per read layer: the sliding window (`0` = global). A sliding layer's query `q` reads
    /// keys `q + 1 - window ..= q`; keys before that are outside the window, not zero weight.
    pub window: Vec<usize>,
    /// `[layer][head][query][key]`, `key` in `0..=query`; entries outside a sliding window
    /// are `0`. Empty when `include_patterns` is false.
    pub patterns: Vec<Vec<Vec<Vec<f32>>>>,
    pub heads: Vec<HeadSummary>,
}

fn select(what: &str, wanted: &Option<Vec<usize>>, n: usize) -> Result<Vec<usize>, TraceError> {
    match wanted {
        None => Ok((0..n).collect()),
        Some(v) => {
            if v.is_empty() {
                return invalid(format!("attn: empty {what} selection"));
            }
            if let Some(x) = v.iter().find(|&&x| x >= n) {
                return invalid(format!("attn: {what} {x} is outside 0..{n}"));
            }
            let mut v = v.clone();
            v.sort_unstable();
            v.dedup();
            Ok(v)
        }
    }
}

pub fn run(model: &Arc<Model>, spec: &AttnSpec, cancel: &AtomicBool, progress: &mut dyn FnMut(Progress)) -> Result<AttnReport, TraceError> {
    check_tokens(model, &spec.tokens, "attn")?;
    check_top_k(model, spec.common.top_k)?;
    let cfg = &model.cfg;
    let t = spec.tokens.len();
    if t > MAX_UNSELECTED_TOKENS && spec.layers.is_none() && spec.heads.is_none() && spec.include_patterns {
        return invalid(format!(
            "attn: {t} tokens is past {MAX_UNSELECTED_TOKENS}; select layers and / or heads (all {} x {} heads would be {} weights), or set include_patterns to false",
            cfg.n_layers,
            cfg.n_heads,
            cfg.n_layers * cfg.n_heads * t * (t + 1) / 2
        ));
    }
    let layers = select("layer", &spec.layers, cfg.n_layers)?;
    let head_ids = select("head", &spec.heads, cfg.n_heads)?;
    let sites: Vec<Site> = layers.iter().flat_map(|&l| head_ids.iter().map(move |&h| Site::AttnPattern(l, h))).collect();
    let plan = spec.common.quant;
    let traces = capture_run(model, plan, spec.common.top_k, &spec.tokens, sites.clone(), cancel, |done| progress(Progress { done, total: t, label: "forward".into() }))?;

    let kv_mul = cfg.n_heads / cfg.n_kv_heads;
    let window: Vec<usize> = layers.iter().map(|&l| cfg.layer_window(l)).collect();
    let mut patterns: Vec<Vec<Vec<Vec<f32>>>> = Vec::new();
    let mut heads = Vec::with_capacity(layers.len() * head_ids.len());
    for (li, &l) in layers.iter().enumerate() {
        let mut layer_rows = Vec::with_capacity(head_ids.len());
        for &h in &head_ids {
            let mut rows: Vec<Vec<f32>> = Vec::with_capacity(if spec.include_patterns { t } else { 0 });
            let (mut ent, mut prev, mut bos, mut bos_n, mut own) = (0f64, 0f64, 0f64, 0usize, 0f64);
            let mut max_key = Vec::with_capacity(t);
            for (q, trace) in traces.iter().enumerate() {
                let w = need(trace, Site::AttnPattern(l, h))?;
                // the captured vector covers the attended positions only: the last entry
                // is the query itself
                let start = q + 1 - w.len();
                debug_assert!(window[li] == 0 || w.len() <= window[li]);
                ent -= w.iter().filter(|&&x| x > 0.0).map(|&x| x as f64 * (x as f64).ln()).sum::<f64>();
                own += w[w.len() - 1] as f64;
                if q >= 1 && w.len() >= 2 {
                    prev += w[w.len() - 2] as f64;
                }
                if start == 0 {
                    bos += w[0] as f64;
                    bos_n += 1;
                }
                let mut best = 0;
                for (i, &x) in w.iter().enumerate() {
                    if x > w[best] {
                        best = i;
                    }
                }
                max_key.push(start + best);
                if spec.include_patterns {
                    let mut row = vec![0f32; q + 1];
                    row[start..].copy_from_slice(w);
                    rows.push(row);
                }
            }
            heads.push(HeadSummary {
                layer: l,
                head: h,
                kv_head: h / kv_mul,
                entropy_mean: (ent / t as f64) as f32,
                prev_token_score: if t > 1 { (prev / (t - 1) as f64) as f32 } else { 0.0 },
                bos_score: (bos_n > 0).then(|| (bos / bos_n as f64) as f32),
                self_score: (own / t as f64) as f32,
                max_key,
            });
            if spec.include_patterns {
                layer_rows.push(rows);
            }
        }
        if spec.include_patterns {
            patterns.push(layer_rows);
        }
    }
    Ok(AttnReport { header: Header::new(SCHEMA, model, plan, spec.common.top_k, &sites), tokens: t, layers, head_ids, window, patterns, heads })
}
