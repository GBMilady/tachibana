//! Reward components for one reply. Every component is reported on its own; the total is
//! the weighted sum of the components that apply to the context.
//!
//! The binary components restate rules the training side already has (see `docs/rl.md` for
//! file and line): tag syntax as the dataset validator sees it, `<mood:…>` first, the slop
//! list and the 4-gram loop test of `eval_lain.py`, and the 12–65 visible-word rhythm of the
//! teacher prompt. `cartridge` is what the game's parser does with the reply. Weights and
//! the way components combine are this tool's design: the training side has no reward
//! function.

use super::Context;
use crate::agent::{Event, Memory};
use crate::chat::gates::{self, ReplyAssessment};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Component names, in report order.
pub const COMPONENTS: [&str; 13] =
    ["protocol", "mood_first", "cartridge", "no_slop", "no_loop", "length", "no_role_tokens", "finished", "memory_tags", "recall", "judge", "policy", "advantage"];

/// Components whose value is a pass / fail (or a score in 0..=1).
pub const GRADED: [&str; 10] = ["protocol", "mood_first", "cartridge", "no_slop", "no_loop", "length", "no_role_tokens", "finished", "memory_tags", "recall"];

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RewardWeights {
    /// The dataset validator finds no tag error (`scan_turn_tags`).
    pub protocol: f64,
    /// The reply opens with `<mood:`.
    pub mood_first: f64,
    /// The cartridge parser leaves no tag text on screen and refuses no memory write.
    pub cartridge: f64,
    /// None of the assistant-slop phrases.
    pub no_slop: f64,
    /// No 4-gram repetition loop.
    pub no_loop: f64,
    /// Visible word count inside the band.
    pub length: f64,
    /// No `<|sys|>` / `<|user|>` / `<|lain|>` inside the reply.
    pub no_role_tokens: f64,
    /// The reply ended on a stop token instead of running to the cap.
    pub finished: f64,
    /// Memory writes match what the context expects (or none, for small talk).
    pub memory_tags: f64,
    /// The visible text contains a fact the card carried.
    pub recall: f64,
    /// Mean per-token log-likelihood of the reply under the judge models (nats, <= 0).
    pub judge: f64,
    /// Mean per-token log-probability the policy gave its own reply (nats, <= 0).
    pub policy: f64,
    /// `judge - policy`: how much more the judges like the reply than the policy does.
    pub advantage: f64,
}

impl Default for RewardWeights {
    fn default() -> Self {
        Self {
            protocol: 2.0,
            mood_first: 1.0,
            cartridge: 1.0,
            no_slop: 1.0,
            no_loop: 1.0,
            length: 0.5,
            no_role_tokens: 1.0,
            finished: 0.5,
            memory_tags: 2.0,
            recall: 2.0,
            judge: 0.25,
            policy: 0.0,
            advantage: 0.0,
        }
    }
}

impl RewardWeights {
    pub fn get(&self, name: &str) -> f64 {
        match name {
            "protocol" => self.protocol,
            "mood_first" => self.mood_first,
            "cartridge" => self.cartridge,
            "no_slop" => self.no_slop,
            "no_loop" => self.no_loop,
            "length" => self.length,
            "no_role_tokens" => self.no_role_tokens,
            "finished" => self.finished,
            "memory_tags" => self.memory_tags,
            "recall" => self.recall,
            "judge" => self.judge,
            "policy" => self.policy,
            "advantage" => self.advantage,
            _ => 0.0,
        }
    }
}

fn d_min_words() -> usize {
    12
}
fn d_max_words() -> usize {
    65
}
fn d_true() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RewardSpec {
    #[serde(default)]
    pub weights: RewardWeights,
    /// Visible words per turn, inclusive.
    #[serde(default = "d_min_words")]
    pub min_words: usize,
    #[serde(default = "d_max_words")]
    pub max_words: usize,
    /// Treat `<tool:key=val>` as executed. `chat_memory.c` prints it verbatim today; turn
    /// this off to score what the shipped cartridge does.
    #[serde(default = "d_true")]
    pub sim_tools: bool,
}

impl Default for RewardSpec {
    fn default() -> Self {
        Self { weights: RewardWeights::default(), min_words: d_min_words(), max_words: d_max_words(), sim_tools: true }
    }
}

/// The reward of one reply.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Reward {
    /// Weighted sum of `components`.
    pub total: f64,
    /// Only the components that apply: `memory_tags` and `recall` need expectations in the
    /// context, `judge` needs a judge model, `policy` a policy log-probability.
    pub components: BTreeMap<String, f64>,
    /// Graded components scoring below 1.
    pub failed: Vec<String>,
    /// What is wrong, in words: the critique a teacher rewrite prompt can be given.
    pub critique: Vec<String>,
}

/// What is known about a reply besides its text.
#[derive(Debug, Clone, Copy, Default)]
pub struct ReplyFacts<'a> {
    /// Generated token IDs, when the reply was sampled.
    pub ids: Option<&'a [u32]>,
    /// The reply ran to the token cap without a stop token.
    pub hit_cap: bool,
    /// Mean per-token log-likelihood under the judges.
    pub judge_avg_logprob: Option<f64>,
    /// Mean per-token log-probability under the policy that produced (or is asked about) it.
    pub policy_avg_logprob: Option<f64>,
}

const CONTROL_LITERALS: [&str; 13] =
    ["<|bos|>", "<|eos|>", "<|sys|>", "<|user|>", "<|lain|>", "<|end|>", "<|rsv2|>", "<|rsv3|>", "<|rsv4|>", "<|rsv5|>", "<|rsv6|>", "<|rsv7|>", "<|rsv8|>"];

/// A memory write as the cartridge would execute it: `(kind, key, text)`. Identity and
/// forget tags use the kinds `name`, `nick` and `forget`.
pub type MemoryWrite = (String, String, String);

/// The memory writes a reply performs when the game's parser runs it on an empty memory.
/// Refused upserts (slur guard, empty text) are not writes.
pub fn memory_writes(reply: &str) -> Vec<MemoryWrite> {
    let mut text = reply.to_string();
    for lit in CONTROL_LITERALS {
        if text.contains(lit) {
            text = text.replace(lit, "");
        }
    }
    let mut mem = Memory::new(1);
    let (_, res) = mem.process_model_output(text.as_bytes(), text.len() + 8);
    let mut out = Vec::new();
    for e in res.events {
        match e {
            Event::Upsert { kind, key, text, index } if index >= 0 => out.push((kind.name().to_string(), key, text)),
            Event::Name(n) => out.push(("name".into(), String::new(), n)),
            Event::Nick(n) => out.push(("nick".into(), String::new(), n)),
            Event::Forget { key, .. } => out.push(("forget".into(), key, String::new())),
            _ => {}
        }
    }
    out
}

/// Agreement between expected and actual memory writes, 0..=1: an expected write found with
/// the same text counts 1, one found under the same kind and key with other text counts 0.5,
/// and the sum is divided by the larger of the two counts, so extra writes cost too.
pub fn memory_agreement(expected: &[MemoryWrite], got: &[MemoryWrite]) -> f64 {
    if expected.is_empty() {
        return if got.is_empty() { 1.0 } else { 0.0 };
    }
    let same = |a: &str, b: &str| a.trim().eq_ignore_ascii_case(b.trim());
    let mut credit = 0.0;
    for e in expected {
        if got.iter().any(|g| g.0 == e.0 && g.1 == e.1 && same(&g.2, &e.2)) {
            credit += 1.0;
        } else if got.iter().any(|g| g.0 == e.0 && g.1 == e.1) {
            credit += 0.5;
        }
    }
    credit / expected.len().max(got.len()) as f64
}

/// Rounds to 9 decimals. Every stored number goes through this so a value read back from a
/// shard file is bit-identical to the one computed (short decimals parse exactly), which
/// is what makes a resumed run equal an uninterrupted one.
pub fn q9(x: f64) -> f64 {
    if x.is_finite() {
        (x * 1e9).round() / 1e9
    } else {
        x
    }
}

fn flag(b: bool) -> f64 {
    if b {
        1.0
    } else {
        0.0
    }
}

/// Scores `reply` in `ctx`. Returns the reward and the underlying assessment (validator
/// codes, cartridge view, slop hits).
pub fn score(ctx: &Context, reply: &str, facts: &ReplyFacts, spec: &RewardSpec) -> (Reward, ReplyAssessment) {
    let a = gates::assess_reply(0, 0, reply, facts.ids, facts.hit_cap, spec.sim_tools);
    let mut c: BTreeMap<String, f64> = BTreeMap::new();
    let mut critique = Vec::new();

    c.insert("protocol".into(), flag(a.tag_errors.is_empty()));
    if !a.tag_errors.is_empty() {
        critique.push(format!("malformed tags: {}", a.tag_errors.join(", ")));
    }
    c.insert("mood_first".into(), flag(a.mood_first));
    if !a.mood_first {
        critique.push("does not open with <mood:...>".into());
    }
    let cart_ok = a.cartridge.leaked.is_empty() && a.cartridge.upserts_refused == 0;
    c.insert("cartridge".into(), flag(cart_ok));
    if !a.cartridge.leaked.is_empty() {
        critique.push(format!("tag text the N64 would print: {}", a.cartridge.leaked.join(" ")));
    }
    if a.cartridge.upserts_refused > 0 {
        critique.push(format!("{} memory write(s) the N64 would refuse", a.cartridge.upserts_refused));
    }
    c.insert("no_slop".into(), flag(a.slop.is_empty()));
    if !a.slop.is_empty() {
        critique.push(format!("assistant-slop phrasing: {}", a.slop.join(", ")));
    }
    c.insert("no_loop".into(), flag(!a.repeat_loop));
    if a.repeat_loop {
        critique.push("repetition loop".into());
    }
    let words = a.cartridge.visible.split_whitespace().count();
    let in_band = words >= spec.min_words && words <= spec.max_words;
    c.insert("length".into(), flag(in_band));
    if !in_band {
        critique.push(format!("{words} visible words, outside {}-{}", spec.min_words, spec.max_words));
    }
    c.insert("no_role_tokens".into(), flag(a.role_tokens == 0));
    if a.role_tokens > 0 {
        critique.push("opens another turn inside the reply".into());
    }
    c.insert("finished".into(), flag(!facts.hit_cap));
    if facts.hit_cap {
        critique.push("ran to the token cap without ending the turn".into());
    }

    if ctx.expect_no_mem || !ctx.expect_tags.is_empty() {
        let expected: Vec<MemoryWrite> = if ctx.expect_no_mem { Vec::new() } else { ctx.expect_tags.iter().flat_map(|t| memory_writes(t)).collect() };
        let got = memory_writes(reply);
        let v = memory_agreement(&expected, &got);
        let v = q9(v);
        c.insert("memory_tags".into(), v);
        if v < 1.0 {
            let show = |w: &[MemoryWrite]| if w.is_empty() { "none".to_string() } else { w.iter().map(|(k, key, t)| format!("{k}:{key}={t}")).collect::<Vec<_>>().join("; ") };
            critique.push(format!("memory writes: expected {}, got {}", show(&expected), show(&got)));
        }
    }
    if !ctx.recall_any.is_empty() {
        let vis = a.cartridge.visible.to_lowercase();
        let hit = ctx.recall_any.iter().any(|f| !f.is_empty() && vis.contains(&f.to_lowercase()));
        c.insert("recall".into(), flag(hit));
        if !hit {
            critique.push(format!("does not use the fact in the card ({})", ctx.recall_any.join(" / ")));
        }
    }
    if let Some(j) = facts.judge_avg_logprob {
        c.insert("judge".into(), q9(j));
    }
    if let Some(p) = facts.policy_avg_logprob {
        c.insert("policy".into(), q9(p));
    }
    if let (Some(j), Some(p)) = (facts.judge_avg_logprob, facts.policy_avg_logprob) {
        c.insert("advantage".into(), q9(q9(j) - q9(p)));
    }

    let total = q9(c.iter().map(|(name, v)| spec.weights.get(name) * v).sum());
    let failed = GRADED.iter().filter(|n| c.get(**n).map(|v| *v < 1.0).unwrap_or(false)).map(|n| n.to_string()).collect();
    (Reward { total, components: c, failed, critique }, a)
}
