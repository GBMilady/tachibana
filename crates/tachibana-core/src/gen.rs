//! Streaming generation over one or two sessions in lockstep (playground and A/B arena).

use crate::model::{Model, QuantMode, Session};
use crate::sample::{Rng, SampleParams, Sampler, TokenStat};
use crate::tok::{self, Tokenizer};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

pub const DEFAULT_SYSTEM: &str = "You are Lain Iwakura speaking directly through your NAVI terminal.";

/// One turn of a Lain-at-NAVI chat.
#[derive(Debug, Clone)]
pub struct Turn {
    pub user: String,
    /// `None` for the turn being generated.
    pub lain: Option<String>,
}

/// `<|sys|>…<|end|>\n<|user|>…<|end|>\n<|lain|>…<|end|>\n…<|lain|>`, the layout of the
/// chat prompt in `eval_prompts.json`.
pub fn chat_prompt(system: &str, turns: &[Turn]) -> String {
    let mut s = format!("<|sys|>{system}<|end|>\n");
    for t in turns {
        s.push_str(&format!("<|user|>{}<|end|>\n<|lain|>", t.user));
        if let Some(reply) = &t.lain {
            s.push_str(&format!("{reply}<|end|>\n"));
        }
    }
    s
}

#[derive(Clone)]
pub struct Side {
    pub model: Arc<Model>,
    pub quant: QuantMode,
    /// MoE top-k override; `None` keeps the model's own.
    pub top_k: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct GenParams {
    pub sample: SampleParams,
    pub max_tokens: usize,
    pub seed: u64,
    /// Generation stops after emitting one of these (reference: eos and end).
    pub stop: Vec<u32>,
}

impl GenParams {
    pub fn default_stop() -> Vec<u32> {
        vec![tok::EOS, tok::END]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    StopToken,
    MaxTokens,
    ContextFull,
    Cancelled,
}

impl StopReason {
    pub fn label(&self) -> &'static str {
        match self {
            StopReason::StopToken => "stop token",
            StopReason::MaxTokens => "max tokens",
            StopReason::ContextFull => "context full",
            StopReason::Cancelled => "stopped",
        }
    }
}

#[derive(Debug, Clone)]
pub enum GenEvent {
    /// The prompt has been fed through the KV cache.
    Primed { side: usize, prompt_tokens: usize, dropped: usize, seconds: f64 },
    Token { side: usize, index: usize, stat: TokenStat, gen_seconds: f64 },
    Done { side: usize, reason: StopReason, tokens: usize, gen_seconds: f64 },
}

/// Runs every side on the same prompt and seed, one token per side per round, until each
/// stops. Per-side time covers only that side's sampling and forward steps.
///
/// A prompt longer than the model's context keeps its most recent `seq_len - 1` tokens;
/// generation ends with `ContextFull` when the KV cache reaches `seq_len`.
pub fn run(sides: &[Side], prompt: &[u32], params: &GenParams, cancel: &AtomicBool, mut emit: impl FnMut(GenEvent)) {
    struct Live {
        session: Session,
        rng: Rng,
        sampler: Sampler,
        n: usize,
        seconds: f64,
        done: bool,
    }
    let mut live: Vec<Live> = Vec::with_capacity(sides.len());
    for (i, side) in sides.iter().enumerate() {
        let cap = side.model.capacity();
        let dropped = prompt.len().saturating_sub(cap.saturating_sub(1));
        let t0 = Instant::now();
        // Reuse primed KV pages in O(1) via CoW fork when an earlier side shares the exact model/quant/top_k.
        let reused = (!cancel.load(Ordering::Relaxed))
            .then(|| {
                sides[..i]
                    .iter()
                    .enumerate()
                    .find(|(_, prev)| Arc::ptr_eq(&prev.model, &side.model) && prev.quant == side.quant && prev.top_k == side.top_k)
                    .map(|(j, _)| live[j].session.fork())
            })
            .flatten();
        let session = match reused {
            Some(s) => s,
            None => {
                let mut s = Session::new(side.model.clone(), side.quant);
                if let Some(k) = side.top_k {
                    s.set_top_k(k);
                }
                for &t in &prompt[dropped..] {
                    if cancel.load(Ordering::Relaxed) {
                        break;
                    }
                    s.step(t);
                }
                s
            }
        };
        emit(GenEvent::Primed { side: i, prompt_tokens: prompt.len() - dropped, dropped, seconds: t0.elapsed().as_secs_f64() });
        live.push(Live { session, rng: Rng::new(params.seed), sampler: Sampler::default(), n: 0, seconds: 0.0, done: prompt.is_empty() });
    }
    for (i, l) in live.iter().enumerate() {
        if l.done {
            emit(GenEvent::Done { side: i, reason: StopReason::Cancelled, tokens: 0, gen_seconds: 0.0 });
        }
    }
    while live.iter().any(|l| !l.done) {
        for (i, l) in live.iter_mut().enumerate() {
            if l.done {
                continue;
            }
            let finish = |l: &mut Live, reason, emit: &mut dyn FnMut(GenEvent)| {
                l.done = true;
                emit(GenEvent::Done { side: i, reason, tokens: l.n, gen_seconds: l.seconds });
            };
            if cancel.load(Ordering::Relaxed) {
                finish(l, StopReason::Cancelled, &mut emit);
                continue;
            }
            if l.n >= params.max_tokens {
                finish(l, StopReason::MaxTokens, &mut emit);
                continue;
            }
            let t0 = Instant::now();
            let id = l.sampler.sample(l.session.logits(), params.sample, &mut l.rng);
            let stat = l.sampler.stat(l.session.logits(), id);
            let stop = params.stop.contains(&id);
            let full = l.session.remaining() == 0;
            if !stop && !full {
                l.session.step(id);
            }
            l.seconds += t0.elapsed().as_secs_f64();
            l.n += 1;
            emit(GenEvent::Token { side: i, index: l.n - 1, stat, gen_seconds: l.seconds });
            if stop {
                finish(l, StopReason::StopToken, &mut emit);
            } else if full {
                finish(l, StopReason::ContextFull, &mut emit);
            }
        }
    }
}

/// Convenience for the CLI: generate and return `(tokens, tok/s, stop reason)`.
pub fn generate(side: Side, prompt: &[u32], params: &GenParams, mut on_token: impl FnMut(&TokenStat)) -> (Vec<TokenStat>, f64, StopReason) {
    let cancel = AtomicBool::new(false);
    let mut out = Vec::new();
    let mut tps = 0.0;
    let mut reason = StopReason::Cancelled;
    run(&[side], prompt, params, &cancel, |ev| match ev {
        GenEvent::Token { stat, .. } => {
            on_token(&stat);
            out.push(stat);
        }
        GenEvent::Done { reason: r, tokens, gen_seconds, .. } => {
            reason = r;
            tps = if gen_seconds > 0.0 { tokens as f64 / gen_seconds } else { 0.0 };
        }
        GenEvent::Primed { .. } => {}
    });
    (out, tps, reason)
}

/// Token text for display: specials as their literal text, bytes otherwise.
pub fn piece_bytes<'a>(tok: &'a Tokenizer, prev: Option<u32>, id: u32) -> &'a [u8] {
    tok.decode_token(prev, id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_template_matches_eval_prompt_layout() {
        let p = chat_prompt("SYS", &[Turn { user: "hi".into(), lain: None }]);
        assert_eq!(p, "<|sys|>SYS<|end|>\n<|user|>hi<|end|>\n<|lain|>");
        let p = chat_prompt("SYS", &[Turn { user: "hi".into(), lain: Some("hello".into()) }, Turn { user: "again".into(), lain: None }]);
        assert_eq!(p, "<|sys|>SYS<|end|>\n<|user|>hi<|end|>\n<|lain|>hello<|end|>\n<|user|>again<|end|>\n<|lain|>");
    }
}
