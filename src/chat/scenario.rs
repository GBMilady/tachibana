//! Chat scenarios: a scripted conversation with assertions, as JSON, so "does memory work"
//! is a repeatable pass/fail instead of something watched in the TUI.
//!
//! A scenario holds model-independent settings, an optional preloaded agent memory, and
//! steps. A step with `scripted_reply` runs no model: the reply goes through the same path
//! as model output (tags execute). A step without one is generated. `expect` asserts on
//! the turn and on the state after it.
//!
//! `recall` is the vehicle for the G-MEM gate that `tools/train/eval_lain.py` names in its
//! docstring but never computes: the same question asked with the fact in the memory card
//! and with an empty card.

use super::session::{base_config, stop_label, ConfigSpec, MemoryFile, ToolFile, TurnStatsFile, VariantSpec};
use super::{headless_turn, ChatConfig, Conversation, KvState};
use crate::agent::{Kind, MOODS};
use crate::model::Model;
use crate::sample::SampleParams;
use crate::tok::Tokenizer;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub const SCHEMA: &str = "lain-eval/chat-scenario/v1";
pub const RECALL_SCHEMA: &str = "lain-eval/chat-recall/v1";

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemoryExpect {
    /// Normalised memory key (`n64`, `user_name`, …).
    pub key: String,
    /// Restrict to one kind (`fact`, `like`, …).
    #[serde(default)]
    pub kind: Option<String>,
    /// Exact text.
    #[serde(default)]
    pub value: Option<String>,
    /// Text contains this (case-insensitive).
    #[serde(default)]
    pub value_contains: Option<String>,
    /// The key must not be present.
    #[serde(default)]
    pub absent: bool,
}

/// Exact change of the bond axes over the step (heuristics and tags together).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BondDelta {
    #[serde(default)]
    pub affinity: Option<i32>,
    #[serde(default)]
    pub trust: Option<i32>,
    #[serde(default)]
    pub playfulness: Option<i32>,
    #[serde(default)]
    pub wired: Option<i32>,
}

/// Assertions on one step. Text matches are case-insensitive substrings.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Expect {
    #[serde(default)]
    pub visible_contains: Vec<String>,
    #[serde(default)]
    pub visible_not_contains: Vec<String>,
    #[serde(default)]
    pub raw_contains: Vec<String>,
    /// The memory card injected for this turn.
    #[serde(default)]
    pub card_contains: Vec<String>,
    #[serde(default)]
    pub card_not_contains: Vec<String>,
    /// Expression set by this turn's `<mood:…>`.
    #[serde(default)]
    pub mood: Option<String>,
    #[serde(default)]
    pub mood_first: Option<bool>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub nick: Option<String>,
    /// Bond tier after the step (`stranger`, `acquaint`, `friend`, …).
    #[serde(default)]
    pub tier: Option<String>,
    #[serde(default)]
    pub memory: Vec<MemoryExpect>,
    #[serde(default)]
    pub bond_delta: Option<BondDelta>,
    /// Tags the parser executed in this reply, exactly.
    #[serde(default)]
    pub tags: Option<i32>,
    #[serde(default)]
    pub tags_min: Option<i32>,
    /// `scripted`, `max_tokens`, `context_full`, `cancelled` or `token:<id>` (`token:5` is `<|end|>`).
    #[serde(default)]
    pub stop: Option<String>,
    #[serde(default)]
    pub role_tokens_max: Option<usize>,
    /// Tool state recorded by `<tool:key=val>` (needs `sim_tools`).
    #[serde(default)]
    pub tools: Vec<ToolFile>,
    /// The newest episode summary contains this.
    #[serde(default)]
    pub episode_contains: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Step {
    pub user: String,
    /// Lain's reply, processed as model output; nothing is generated.
    #[serde(default)]
    pub scripted_reply: Option<String>,
    #[serde(default)]
    pub expect: Option<Expect>,
    /// Seed for a generated step (default: scenario seed + step index).
    #[serde(default)]
    pub seed: Option<u64>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scenario {
    pub name: String,
    #[serde(default)]
    pub description: String,
    /// Settings to override; `ctx_cap` left out means the model's `seq_len`.
    #[serde(default)]
    pub config: ConfigSpec,
    /// Agent memory to start from.
    #[serde(default)]
    pub memory: Option<MemoryFile>,
    pub steps: Vec<Step>,
    /// Sampling for generated steps; 0 temperature is greedy.
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub seed: Option<u64>,
}

impl Scenario {
    pub fn from_json(s: &str) -> Result<Self, String> {
        serde_json::from_str(s).map_err(|e| format!("not a chat scenario: {e}"))
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct StepResult {
    pub index: usize,
    pub user: String,
    pub scripted: bool,
    pub visible: String,
    pub raw: String,
    pub card: String,
    pub mood: Option<String>,
    pub stop: Option<String>,
    pub tags: i32,
    /// State changes this step made, as the event log words them.
    pub events: Vec<String>,
    pub notice: Option<String>,
    pub stats: TurnStatsFile,
    pub passed: bool,
    /// One line per failed assertion.
    pub failures: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScenarioResult {
    pub schema: String,
    pub name: String,
    pub model_id: Option<String>,
    pub variant: VariantSpec,
    pub passed: bool,
    /// First step with a failed assertion.
    pub failed_step: Option<usize>,
    pub steps: Vec<StepResult>,
    /// Agent memory after the last step.
    pub state: MemoryFile,
    pub mood: String,
    pub cancelled: bool,
}

impl ScenarioResult {
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".into())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ScenarioProgress {
    pub step: usize,
    pub total: usize,
}

fn has(hay: &str, needle: &str) -> bool {
    hay.to_lowercase().contains(&needle.to_lowercase())
}

struct Before {
    aff: i32,
    trust: i32,
    play: i32,
    wired: i32,
}

fn check(expect: &Expect, conv: &Conversation, before: &Before) -> Vec<String> {
    let mut f = Vec::new();
    let Some(t) = conv.turns.last() else { return vec!["no turn was produced".into()] };
    let m = &conv.memory;
    for s in &expect.visible_contains {
        if !has(&t.visible, s) {
            f.push(format!("visible text does not contain {s:?}: {:?}", t.visible));
        }
    }
    for s in &expect.visible_not_contains {
        if has(&t.visible, s) {
            f.push(format!("visible text contains {s:?}: {:?}", t.visible));
        }
    }
    for s in &expect.raw_contains {
        if !has(&t.raw, s) {
            f.push(format!("raw reply does not contain {s:?}"));
        }
    }
    for s in &expect.card_contains {
        if !has(&t.card, s) {
            f.push(format!("card does not contain {s:?}: {:?}", t.card));
        }
    }
    for s in &expect.card_not_contains {
        if has(&t.card, s) {
            f.push(format!("card contains {s:?}: {:?}", t.card));
        }
    }
    if let Some(want) = &expect.mood {
        let got = t.mood.map(|i| MOODS[i.min(MOODS.len() - 1)]);
        if got != Some(want.as_str()) {
            f.push(format!("mood {:?}, expected {want:?}", got.unwrap_or("none")));
        }
    }
    if let Some(want) = expect.mood_first {
        if t.mood_first != want {
            f.push(format!("mood_first is {}, expected {want}", t.mood_first));
        }
    }
    if let Some(want) = &expect.name {
        if &m.user_name != want {
            f.push(format!("user_name {:?}, expected {want:?}", m.user_name));
        }
    }
    if let Some(want) = &expect.nick {
        if &m.user_nick != want {
            f.push(format!("user_nick {:?}, expected {want:?}", m.user_nick));
        }
    }
    if let Some(want) = &expect.tier {
        if m.tier().name() != want {
            f.push(format!("tier {:?}, expected {want:?}", m.tier().name()));
        }
    }
    for me in &expect.memory {
        let kind = match &me.kind {
            Some(k) => match Kind::parse(k) {
                Some(k) => Some(k),
                None => {
                    f.push(format!("memory expectation names unknown kind {k:?}"));
                    continue;
                }
            },
            None => None,
        };
        let found: Vec<_> = m.entries.iter().filter(|e| e.key == me.key && kind.map(|k| e.kind == k).unwrap_or(true)).collect();
        if me.absent {
            if !found.is_empty() {
                f.push(format!("memory key {:?} is present ({:?}), expected absent", me.key, found[0].text));
            }
            continue;
        }
        if found.is_empty() {
            let keys: Vec<&str> = m.entries.iter().map(|e| e.key.as_str()).collect();
            f.push(format!("no memory with key {:?} (have: {})", me.key, keys.join(", ")));
            continue;
        }
        if let Some(v) = &me.value {
            if !found.iter().any(|e| &e.text == v) {
                f.push(format!("memory {:?} is {:?}, expected {v:?}", me.key, found[0].text));
            }
        }
        if let Some(v) = &me.value_contains {
            if !found.iter().any(|e| has(&e.text, v)) {
                f.push(format!("memory {:?} is {:?}, expected it to contain {v:?}", me.key, found[0].text));
            }
        }
    }
    if let Some(d) = &expect.bond_delta {
        for (name, want, got) in [
            ("affinity", d.affinity, m.affinity as i32 - before.aff),
            ("trust", d.trust, m.trust as i32 - before.trust),
            ("playfulness", d.playfulness, m.playfulness as i32 - before.play),
            ("wired", d.wired, m.wired_sync as i32 - before.wired),
        ] {
            if let Some(want) = want {
                if got != want {
                    f.push(format!("{name} changed by {got:+}, expected {want:+}"));
                }
            }
        }
    }
    if let Some(want) = expect.tags {
        if t.tags != want {
            f.push(format!("{} tags executed, expected {want}", t.tags));
        }
    }
    if let Some(want) = expect.tags_min {
        if t.tags < want {
            f.push(format!("{} tags executed, expected at least {want}", t.tags));
        }
    }
    if let Some(want) = &expect.stop {
        let got = t.stop.map(stop_label).unwrap_or_else(|| "none".into());
        if &got != want {
            f.push(format!("stop {got:?}, expected {want:?}"));
        }
    }
    if let Some(max) = expect.role_tokens_max {
        if t.role_tokens > max {
            f.push(format!("{} role tokens inside the reply, expected at most {max}", t.role_tokens));
        }
    }
    for want in &expect.tools {
        if !m.tools.iter().any(|(k, v)| k == &want.key && v == &want.value) {
            f.push(format!("tool {} = {} not recorded (have: {:?})", want.key, want.value, m.tools));
        }
    }
    for s in &expect.episode_contains {
        let newest = m.episode(0).map(|e| e.summary.clone()).unwrap_or_default();
        if !has(&newest, s) {
            f.push(format!("newest episode {newest:?} does not contain {s:?}"));
        }
    }
    f
}

fn start_config(model: Option<&Arc<Model>>, spec: &ConfigSpec) -> Result<ChatConfig, String> {
    let mut cfg = match model {
        Some(m) => ChatConfig::for_model(&m.cfg),
        None => base_config(512),
    };
    spec.apply(&mut cfg)?;
    Ok(cfg)
}

/// Runs a scenario. `model` is needed only when a step has no `scripted_reply`; such a step
/// fails with a clear message when there is none. `Err` is a scenario that cannot start
/// (bad settings or an impossible preloaded memory).
pub fn run(sc: &Scenario, tok: &Tokenizer, model: Option<&Arc<Model>>, variant: &VariantSpec, cancel: &AtomicBool, progress: &mut dyn FnMut(ScenarioProgress)) -> Result<ScenarioResult, String> {
    let quant = variant.quant_mode()?;
    let mut conv = Conversation::new(start_config(model, &sc.config)?);
    if let Some(m) = &sc.memory {
        conv.memory = m.to_memory()?;
    }
    let sample = SampleParams { temperature: sc.temperature.unwrap_or(0.0), top_p: sc.top_p.unwrap_or(1.0) };
    let mut kv: Option<KvState> = None;
    let mut steps = Vec::with_capacity(sc.steps.len());
    let mut failed_step = None;
    let mut cancelled = false;
    for (i, step) in sc.steps.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            cancelled = true;
            break;
        }
        let before = Before { aff: conv.memory.affinity as i32, trust: conv.memory.trust as i32, play: conv.memory.playfulness as i32, wired: conv.memory.wired_sync as i32 };
        let log_from = conv.log.len();
        let seed = step.seed.unwrap_or(sc.seed.unwrap_or(0).wrapping_add(i as u64));
        let mut failures = Vec::new();
        let outcome = match (&step.scripted_reply, model) {
            (Some(reply), _) => conv.scripted_turn(tok, &step.user, reply),
            (None, Some(m)) => headless_turn(&mut conv, &mut kv, tok, m, quant, variant.top_k, sample, seed, &step.user),
            (None, None) => Err("this step generates a reply and no model was given".to_string()),
        };
        let mut r = StepResult { index: i, user: step.user.clone(), scripted: step.scripted_reply.is_some(), ..Default::default() };
        match outcome {
            Err(notice) => {
                failures.push(format!("turn refused: {notice}"));
                r.notice = Some(notice);
            }
            Ok(()) => {
                if let Some(e) = &step.expect {
                    failures.extend(check(e, &conv, &before));
                }
                if let Some(t) = conv.turns.last() {
                    r.visible = t.visible.clone();
                    r.raw = t.raw.clone();
                    r.card = t.card.clone();
                    r.mood = t.mood.map(|m| MOODS[m.min(MOODS.len() - 1)].to_string());
                    r.stop = t.stop.map(stop_label);
                    r.tags = t.tags;
                    r.stats = TurnStatsFile::from_stats(&t.stats);
                }
            }
        }
        r.events = conv.log[log_from.min(conv.log.len())..].to_vec();
        r.passed = failures.is_empty();
        r.failures = failures;
        if !r.passed && failed_step.is_none() {
            failed_step = Some(i);
        }
        steps.push(r);
        progress(ScenarioProgress { step: i + 1, total: sc.steps.len() });
    }
    Ok(ScenarioResult {
        schema: SCHEMA.to_string(),
        name: sc.name.clone(),
        model_id: model.map(|m| m.id.clone()),
        variant: variant.clone(),
        passed: failed_step.is_none() && !cancelled,
        failed_step,
        steps,
        state: MemoryFile::from_memory(&conv.memory),
        mood: conv.mood_name().to_string(),
        cancelled,
    })
}

// ---- G-MEM: grounded recall vs empty-card answers -----------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecallCase {
    pub id: String,
    /// Memory holding the fact.
    pub memory: MemoryFile,
    pub question: String,
    /// The reply counts as a recall when it contains any of these (case-insensitive).
    pub expect_any: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecallSpec {
    pub cases: Vec<RecallCase>,
    #[serde(default)]
    pub config: ConfigSpec,
    #[serde(default)]
    pub variant: VariantSpec,
    /// 0 = greedy.
    #[serde(default)]
    pub temperature: f32,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub seed: u64,
    /// Gate: recall with the fact in the card, at least this %.
    #[serde(default)]
    pub recall_min_pct: Option<f64>,
    /// Gate: the answer given with an empty card (a guess or a hallucination), at most this %.
    #[serde(default)]
    pub empty_card_max_pct: Option<f64>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RecallCaseResult {
    pub id: String,
    pub question: String,
    pub card: String,
    /// The card really carried one of the expected strings.
    pub fact_in_card: bool,
    pub with_card_reply: String,
    pub with_card_hit: bool,
    pub empty_card: String,
    pub empty_card_reply: String,
    pub empty_card_hit: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecallReport {
    pub schema: String,
    pub model_id: String,
    pub variant: VariantSpec,
    pub cases: usize,
    /// Replies containing the fact when the card carried it.
    pub recall_hits: usize,
    pub recall_pct: f64,
    /// Replies containing the fact although the card was empty.
    pub empty_card_hits: usize,
    pub empty_card_pct: f64,
    /// Cases whose card did not carry the fact (retrieval or the 384-byte cap dropped it).
    pub fact_missing_from_card: usize,
    pub recall_pass: Option<bool>,
    pub empty_card_pass: Option<bool>,
    pub passed: bool,
    pub cancelled: bool,
    pub results: Vec<RecallCaseResult>,
}

impl RecallReport {
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".into())
    }
}

/// G-MEM: each question once with its fact in agent memory and once with an empty memory,
/// one fresh conversation per arm. A hit is the expected string in the visible reply.
pub fn recall(model: &Arc<Model>, tok: &Tokenizer, spec: &RecallSpec, cancel: &AtomicBool, progress: &mut dyn FnMut(ScenarioProgress)) -> Result<RecallReport, String> {
    let quant = spec.variant.quant_mode()?;
    let cfg = start_config(Some(model), &spec.config)?;
    let sample = SampleParams { temperature: spec.temperature, top_p: spec.top_p.unwrap_or(1.0) };
    let mut results = Vec::with_capacity(spec.cases.len());
    let mut cancelled = false;
    for (i, case) in spec.cases.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            cancelled = true;
            break;
        }
        let seed = spec.seed.wrapping_add(i as u64);
        let ask = |memory: Option<&MemoryFile>| -> Result<(String, String), String> {
            let mut conv = Conversation::new(cfg.clone());
            if let Some(m) = memory {
                conv.memory = m.to_memory()?;
            }
            let mut kv = None;
            headless_turn(&mut conv, &mut kv, tok, model, quant, spec.variant.top_k, sample, seed, &case.question)?;
            let t = conv.turns.last().ok_or("no turn")?;
            Ok((t.card.clone(), t.visible.clone()))
        };
        let (card, with_reply) = ask(Some(&case.memory))?;
        let (empty_card, empty_reply) = ask(None)?;
        let hit = |s: &str| case.expect_any.iter().any(|e| has(s, e));
        results.push(RecallCaseResult {
            id: case.id.clone(),
            question: case.question.clone(),
            fact_in_card: hit(&card),
            with_card_hit: hit(&with_reply),
            empty_card_hit: hit(&empty_reply),
            card,
            with_card_reply: with_reply,
            empty_card,
            empty_card_reply: empty_reply,
        });
        progress(ScenarioProgress { step: i + 1, total: spec.cases.len() });
    }
    let n = results.len();
    let pct = |k: usize| if n > 0 { 100.0 * k as f64 / n as f64 } else { 0.0 };
    let recall_hits = results.iter().filter(|r| r.with_card_hit).count();
    let empty_hits = results.iter().filter(|r| r.empty_card_hit).count();
    let recall_pass = spec.recall_min_pct.map(|t| pct(recall_hits) >= t);
    let empty_card_pass = spec.empty_card_max_pct.map(|t| pct(empty_hits) <= t);
    Ok(RecallReport {
        schema: RECALL_SCHEMA.to_string(),
        model_id: model.id.clone(),
        variant: spec.variant.clone(),
        cases: n,
        recall_hits,
        recall_pct: pct(recall_hits),
        empty_card_hits: empty_hits,
        empty_card_pct: pct(empty_hits),
        fact_missing_from_card: results.iter().filter(|r| !r.fact_in_card).count(),
        recall_pass,
        empty_card_pass,
        passed: n > 0 && !cancelled && recall_pass != Some(false) && empty_card_pass != Some(false),
        cancelled,
        results,
    })
}
