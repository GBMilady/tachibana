//! Prompt matrix: a handful of prompts across any number of models and variants, every
//! side stepped in lockstep on the same prompt and seed (the arena, generalised), with the
//! token agreement of every pair of sides.

use super::prompts::{prompts_from_values, PromptOptions, Template};
use super::{parse_stop, resolve_sides, BulkModel, Grid};
use crate::gen::{self, GenEvent, GenParams, StopReason};
use crate::sample::TokenStat;
use crate::tok::{Tokenizer, Utf8Stream};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::sync::atomic::{AtomicBool, Ordering};

pub const SCHEMA: &str = "lain-eval/prompt-matrix/v1";

fn d_true() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MatrixSpec {
    /// Prompt records, in any of the templates of `bulk::prompts`.
    pub prompts: Vec<Value>,
    #[serde(flatten)]
    pub grid: Grid,
    #[serde(flatten)]
    pub options: PromptOptions,
    /// Include every token with its log-probability, entropy and rank.
    #[serde(default = "d_true")]
    pub per_token: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct TokenOut {
    pub id: u32,
    pub piece: String,
    pub logprob: f32,
    pub entropy: f32,
    pub rank: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct MatrixCell {
    pub prompt: usize,
    pub prompt_id: String,
    pub side: usize,
    pub side_label: String,
    pub sampling: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
    pub prompt_tokens: usize,
    /// Prompt tokens dropped from the front to fit the model's context.
    pub dropped: usize,
    pub completion: String,
    /// `token:<id>`, `max_tokens`, `context_full` or `cancelled`.
    pub stop: String,
    /// Generated tokens, the stop token not counted.
    pub n_tokens: usize,
    pub mean_logprob: f64,
    pub mean_entropy: f64,
    /// Measured, so not reproducible.
    pub tok_per_s: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokens: Option<Vec<TokenOut>>,
    #[serde(skip)]
    pub token_ids: Vec<u32>,
}

/// How two sides compare on one prompt, sampling setting and seed.
#[derive(Debug, Clone, Serialize)]
pub struct PairAgreement {
    pub prompt: usize,
    pub sampling: usize,
    pub seed: u64,
    pub a: usize,
    pub b: usize,
    /// Positions both sides generated.
    pub common: usize,
    pub same_tokens: usize,
    /// `same_tokens / common` (1 when both generated nothing).
    pub same_rate: f64,
    /// First position where the sides differ, a length difference included.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub first_divergence: Option<usize>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PairSummary {
    pub a: usize,
    pub b: usize,
    pub a_label: String,
    pub b_label: String,
    pub cells: usize,
    pub mean_same_rate: f64,
    /// Cells where both sides produced exactly the same tokens.
    pub identical: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct PromptInfo {
    pub id: String,
    pub template: Template,
    pub tokens: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct MatrixReport {
    pub schema: &'static str,
    pub sides: Vec<String>,
    pub prompts: Vec<PromptInfo>,
    pub cells: Vec<MatrixCell>,
    pub agreement: Vec<PairAgreement>,
    pub pairs: Vec<PairSummary>,
}

/// Runs the matrix. `progress(done, total)` counts (prompt, sampling, seed) groups; each
/// group runs every side. `None` when cancelled.
pub fn run_matrix(models: &[BulkModel], tok: &Tokenizer, spec: &MatrixSpec, cancel: &AtomicBool, progress: &mut dyn FnMut(usize, usize)) -> Result<Option<MatrixReport>> {
    let sides = resolve_sides(models, &spec.grid)?;
    let stop = parse_stop(&spec.grid.stop)?;
    let prompts = prompts_from_values(&spec.prompts, "prompt", tok, &spec.options)?;
    let gen_sides: Vec<gen::Side> = sides.iter().map(|s| gen::Side { model: s.model.clone(), quant: s.quant, top_k: s.top_k }).collect();
    let total = prompts.len() * spec.grid.sampling.len() * spec.grid.seeds.len();
    let mut cells = Vec::with_capacity(total * sides.len());
    let mut agreement = Vec::new();
    let mut done = 0;
    for (pi, p) in prompts.iter().enumerate() {
        for (gi, g) in spec.grid.sampling.iter().enumerate() {
            for &seed in &spec.grid.seeds {
                if cancel.load(Ordering::Relaxed) {
                    return Ok(None);
                }
                let params = GenParams { sample: g.params(), max_tokens: spec.grid.max_tokens, seed, stop: stop.clone() };
                let n = sides.len();
                let mut toks: Vec<Vec<TokenStat>> = vec![Vec::new(); n];
                let mut primed = vec![(0usize, 0usize); n];
                let mut fin: Vec<(StopReason, f64)> = vec![(StopReason::Cancelled, 0.0); n];
                gen::run(&gen_sides, &p.tokens, &params, cancel, |ev| match ev {
                    GenEvent::Primed { side, prompt_tokens, dropped, .. } => primed[side] = (prompt_tokens, dropped),
                    GenEvent::Token { side, stat, .. } => toks[side].push(stat),
                    GenEvent::Done { side, reason, gen_seconds, .. } => fin[side] = (reason, gen_seconds),
                });
                if cancel.load(Ordering::Relaxed) {
                    return Ok(None);
                }
                let first = cells.len();
                for (si, side) in sides.iter().enumerate() {
                    let (reason, seconds) = fin[si];
                    let mut stats = std::mem::take(&mut toks[si]);
                    let stop_label = match reason {
                        StopReason::StopToken => {
                            let id = stats.pop().map(|s| s.id).unwrap_or(0);
                            format!("token:{id}")
                        }
                        StopReason::MaxTokens => "max_tokens".into(),
                        StopReason::ContextFull => "context_full".into(),
                        StopReason::Cancelled => "cancelled".into(),
                    };
                    let mut utf8 = Utf8Stream::default();
                    let mut completion = String::new();
                    let mut out = Vec::with_capacity(stats.len());
                    for s in &stats {
                        let piece = utf8.push(tok.decode_token(None, s.id));
                        completion.push_str(&piece);
                        out.push(TokenOut { id: s.id, piece, logprob: s.logprob, entropy: s.entropy, rank: s.rank });
                    }
                    completion.push_str(&utf8.flush());
                    let nt = stats.len();
                    let mean = |f: fn(&TokenStat) -> f32| if nt > 0 { stats.iter().map(|s| f(s) as f64).sum::<f64>() / nt as f64 } else { 0.0 };
                    cells.push(MatrixCell {
                        prompt: pi,
                        prompt_id: p.id.clone(),
                        side: si,
                        side_label: side.label.clone(),
                        sampling: gi,
                        temperature: g.temperature,
                        top_p: g.top_p,
                        seed,
                        prompt_tokens: primed[si].0,
                        dropped: primed[si].1,
                        completion,
                        stop: stop_label,
                        n_tokens: nt,
                        mean_logprob: mean(|s| s.logprob),
                        mean_entropy: mean(|s| s.entropy),
                        tok_per_s: if seconds > 0.0 { nt as f64 / seconds } else { 0.0 },
                        tokens: spec.per_token.then_some(out),
                        token_ids: stats.iter().map(|s| s.id).collect(),
                    });
                }
                for a in 0..n {
                    for b in a + 1..n {
                        let (ta, tb) = (&cells[first + a].token_ids, &cells[first + b].token_ids);
                        let common = ta.len().min(tb.len());
                        let same = (0..common).filter(|&i| ta[i] == tb[i]).count();
                        let first_divergence = (0..common).find(|&i| ta[i] != tb[i]).or((ta.len() != tb.len()).then_some(common));
                        agreement.push(PairAgreement { prompt: pi, sampling: gi, seed, a, b, common, same_tokens: same, same_rate: if common > 0 { same as f64 / common as f64 } else { 1.0 }, first_divergence });
                    }
                }
                done += 1;
                progress(done, total);
            }
        }
    }
    let mut pairs = Vec::new();
    for a in 0..sides.len() {
        for b in a + 1..sides.len() {
            let rows: Vec<&PairAgreement> = agreement.iter().filter(|r| r.a == a && r.b == b).collect();
            pairs.push(PairSummary {
                a,
                b,
                a_label: sides[a].label.clone(),
                b_label: sides[b].label.clone(),
                cells: rows.len(),
                mean_same_rate: if rows.is_empty() { 1.0 } else { rows.iter().map(|r| r.same_rate).sum::<f64>() / rows.len() as f64 },
                identical: rows.iter().filter(|r| r.first_divergence.is_none()).count(),
            });
        }
    }
    Ok(Some(MatrixReport {
        schema: SCHEMA,
        sides: sides.iter().map(|s| s.label.clone()).collect(),
        prompts: prompts.iter().map(|p| PromptInfo { id: p.id.clone(), template: p.template, tokens: p.tokens.len() }).collect(),
        cells,
        agreement,
        pairs,
    }))
}
