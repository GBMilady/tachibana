//! From a flag ledger to the files the training side reads.
//!
//! | File | Rows | Reader (`Lain-Language-Model/tools/train`) |
//! |---|---|---|
//! | `pairs.simpo.jsonl` | `{prompt, chosen, rejected, …}` | `train_lain.py` `load_simpo_pairs` (`--stage simpo`) |
//! | `rejected.jsonl` | `{prompt, rejected, critique, …}` | `teachers/generate_dataset.py` `load_rejected` (`--mode rewrite --rejected-jsonl`) |
//! | `weighted.sft.jsonl` | `{text, weight, …}` | `train_lain.py` `build_sft_examples(record_weights=True)` |
//! | `sft.jsonl` | `{messages, …}` or `{text, …}`, windows and conversations only | `train_lain.py` `render_jsonl_record` / `build_sft_examples` |
//! | `sessions/<flag id>.json` | a `chat::session::SessionFile` | this tool (`Conversation::from_session`) |
//!
//! A scope's label applies to every reply in it. A correction applies to the flag's target
//! reply only. Extra keys in a row are bookkeeping the readers ignore.
//!
//! A reply generated under a Cart-LoRA adapter keeps that in its rows, as extra keys beside
//! `policy` (the base model): `adapter` on a rejected, weighted or SFT row, `chosen_adapter`
//! / `rejected_adapter` on a pair, and `history_adapters` on a weighted or SFT row whose
//! prompt holds earlier replies generated under one. They are absent for the base model, so
//! a ledger without adapters exports the bytes it always did.

use super::{context_key, prompt_before_reply, AdapterRef, FlagRecord, Label, Ledger, Scope};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

pub const EXPORT_SCHEMA: &str = "lain-eval/flag-export/v1";

/// What an empty student reply becomes on the rejected side, as `generate_dataset.py` does.
const EMPTY_REPLY: &str = "uh...";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExportSpec {
    pub ledger_dir: PathBuf,
    pub out_dir: PathBuf,
    /// With a temperature `T > 0`, a good reply's weight is also multiplied by
    /// `exp((reward - best) / T)`, `best` being the highest reward among the good replies.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reward_temperature: Option<f64>,
}

/// A preference pair: the three keys `load_simpo_pairs` reads, plus bookkeeping.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairRow {
    pub prompt: String,
    pub chosen: String,
    pub rejected: String,
    pub context_key: String,
    /// `correction` (the user's rewrite against the model's reply), `regenerate` (a reply
    /// flagged good against one flagged bad for the same prompt) or `arena` (the picked slot
    /// against another).
    pub source: String,
    pub chosen_flag: String,
    pub rejected_flag: String,
    pub chosen_policy: String,
    pub rejected_policy: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chosen_reward: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rejected_reward: Option<f64>,
    /// The adapter the chosen / the rejected reply was generated under, beside its
    /// `*_policy` (the base model). Absent for the base model and for the user's rewrite.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chosen_adapter: Option<AdapterRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rejected_adapter: Option<AdapterRef>,
}

/// A flawed reply for a teacher to rewrite: the arguments of `build_simpo_rewrite_prompt`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RejectedRow {
    pub prompt: String,
    pub rejected: String,
    pub critique: Vec<String>,
    pub reward: f64,
    pub context_key: String,
    pub policy: String,
    pub flag_id: String,
    /// The adapter the rejected reply was generated under; absent for the base model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter: Option<AdapterRef>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WeightedRow {
    pub text: String,
    pub weight: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reward: Option<f64>,
    pub context_key: String,
    pub policy: String,
    /// `good` (the model's reply, endorsed) or `corrected` (the user's rewrite).
    pub label: String,
    pub flag_id: String,
    /// The adapter the row's reply (the text after the last `<|lain|>`) was generated
    /// under; absent for the base model and for a `corrected` row.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter: Option<AdapterRef>,
    /// The distinct adapters of the earlier replies in the row's prompt (the turn's
    /// `history_adapters`): with `--record-weights` the loader trains on those too. Absent
    /// when none of them ran under one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub history_adapters: Vec<AdapterRef>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SftRow {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub messages: Option<Vec<Message>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    pub flag_id: String,
    pub scope: String,
    /// The adapter the row's last reply was generated under; absent for the base model, a
    /// scripted reply and the user's correction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter: Option<AdapterRef>,
    /// The distinct adapters of the earlier replies of the row (the loader trains on
    /// those too). Absent when none of them ran under one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub history_adapters: Vec<AdapterRef>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ExportReport {
    pub schema: String,
    pub tool: String,
    pub generated_utc: String,
    pub ledger: PathBuf,
    pub out_dir: PathBuf,
    /// Records read, and ledger lines that could not be read.
    pub records: usize,
    pub skipped_lines: usize,
    pub pairs: usize,
    pub rejected: usize,
    pub weighted: usize,
    pub sft: usize,
    pub sessions: usize,
    /// Why something was left out, with counts.
    pub skipped: BTreeMap<String, usize>,
    pub files: BTreeMap<String, String>,
    /// Rows that name an adapter (for a reply, a side of a pair, or the history), by file
    /// key (`pairs`, `rejected`, `weighted`, `sft`). Absent when no row does.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub adapter_rows: BTreeMap<String, usize>,
}

/// Everything an export derives, before it is written.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Derived {
    pub pairs: Vec<PairRow>,
    pub rejected: Vec<RejectedRow>,
    pub weighted: Vec<WeightedRow>,
    pub sft: Vec<SftRow>,
    pub skipped: BTreeMap<String, usize>,
}

/// `render_jsonl_record` for a `messages` record: `tag + content + <|end|>`, joined by `\n`.
pub fn render_messages(msgs: &[Message]) -> String {
    msgs.iter()
        .filter_map(|m| {
            let tag = match m.role.as_str() {
                "system" | "sys" => "<|sys|>",
                "user" => "<|user|>",
                "lain" | "assistant" => "<|lain|>",
                _ => return None,
            };
            Some(format!("{tag}{}<|end|>", m.content))
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Splits a prompt as fed (ending in an open `<|lain|>`) back into messages. `None` when
/// the text is not a clean sequence of whole turns (a folded prompt, stray control tokens).
pub fn parse_prompt(prompt: &str) -> Option<Vec<Message>> {
    let mut rest = prompt;
    let mut out = Vec::new();
    loop {
        let (role, tag) = [("system", "<|sys|>"), ("user", "<|user|>"), ("lain", "<|lain|>")].into_iter().find(|(_, t)| rest.starts_with(t))?;
        rest = &rest[tag.len()..];
        match rest.find("<|end|>") {
            Some(e) => {
                out.push(Message { role: role.into(), content: rest[..e].to_string() });
                rest = &rest[e + "<|end|>".len()..];
                rest = rest.strip_prefix('\n')?;
            }
            None => {
                // the open turn the reply continues
                if role != "lain" || !rest.is_empty() {
                    return None;
                }
                break;
            }
        }
    }
    // the split must render back to exactly what was fed
    let mut check = render_messages(&out);
    if !out.is_empty() {
        check.push('\n');
    }
    check.push_str("<|lain|>");
    (check == prompt).then_some(out)
}

struct Item {
    flag_id: String,
    key: String,
    /// The prompt up to where the reply starts.
    prompt: String,
    reply: String,
    /// The reply sits inside an open `<|lain|>` turn: it closes with `<|end|>`, and the SFT
    /// loader (which trains only on `<|lain|>…<|end|>`) will see it.
    lain: bool,
    label: Label,
    /// The usable correction of this reply, if the flag carries one.
    corrected: Option<String>,
    /// Why a correction that was given is not used.
    correction_skip: Option<&'static str>,
    /// This reply ends an SFT row of its flag (see `cover`).
    cover: bool,
    policy: String,
    /// The adapter the reply was generated under.
    adapter: Option<AdapterRef>,
    /// The distinct adapters of the earlier replies in the prompt.
    history_adapters: Vec<AdapterRef>,
    reward: Option<f64>,
    critique: Vec<String>,
    rating: Option<f64>,
    scope: String,
    tags: Vec<String>,
    note: Option<String>,
}

/// Whether text appended to `prompt` lands inside a Lain turn: the last `<|lain|>` is still
/// open. `build_sft_examples` gives weight to exactly those tokens.
pub fn in_lain_turn(prompt: &str) -> bool {
    prompt.rfind("<|lain|>").map(|at| !prompt[at..].contains("<|end|>") && !prompt[at..].contains("<|eos|>")).unwrap_or(false)
}

/// The turns of a chat flag whose as-fed prompt + reply become SFT rows (indices into
/// `turns`). `reply` and `window`: the target, whose prompt already holds the window.
/// `conversation`: the target, then the newest turn its prompt did not hold, and so on back
/// to the start, so every reply of the log is in exactly one row, each row is a prompt the
/// model was really fed (card included), and none is longer than the context.
pub fn cover(r: &FlagRecord) -> Vec<usize> {
    let Some(target) = r.target.filter(|&t| t < r.turns.len()) else { return Vec::new() };
    if r.scope != Some(Scope::Conversation) {
        return vec![target];
    }
    let answered: Vec<usize> = (0..r.turns.len()).filter(|&i| r.turns[i].notice.is_none() && !r.turns[i].prompt.is_empty()).collect();
    let Some(mut at) = answered.iter().position(|&i| i == target) else { return Vec::new() };
    let mut out = Vec::new();
    loop {
        out.push(answered[at]);
        // a fold cuts history: `held_replies` counts the Lain turns actually in the prompt
        let held = r.turns[answered[at]].held_replies();
        if at < held + 1 {
            break;
        }
        at -= held + 1;
    }
    out.reverse();
    out
}

/// Adds the adapters of `more` that `into` does not have yet (`AdapterRef::same_run`).
fn merge_adapters(into: &mut Vec<AdapterRef>, more: &[AdapterRef]) {
    for a in more {
        if !into.iter().any(|x| x.same_run(a)) {
            into.push(a.clone());
        }
    }
}

fn items_of(r: &FlagRecord) -> Vec<Item> {
    let policy = r.model.as_ref().map(|m| m.id.clone()).unwrap_or_default();
    let mut out = Vec::new();
    match r.kind.as_str() {
        "chat" => {
            let cover = cover(r);
            for (i, t) in r.turns.iter().enumerate() {
                if t.notice.is_some() || t.prompt.is_empty() {
                    continue;
                }
                let prompt = prompt_before_reply(&t.prompt, &t.prefill).to_string();
                let fix = if r.target == Some(i) { r.verdict.corrected_reply.as_deref().map(|c| correction_of(c, &t.raw)) } else { None };
                out.push(Item {
                    flag_id: r.id.clone(),
                    key: context_key(&prompt),
                    lain: in_lain_turn(&prompt),
                    prompt,
                    reply: t.raw.clone(),
                    label: r.verdict.label,
                    corrected: fix.clone().and_then(|f| f.ok()),
                    correction_skip: fix.and_then(|f| f.err()),
                    cover: cover.contains(&i),
                    policy: t.run.as_ref().map(|x| x.model_id.clone()).filter(|s| !s.is_empty()).unwrap_or_else(|| if t.scripted { "scripted".to_string() } else { policy.clone() }),
                    adapter: t.adapter.clone(),
                    history_adapters: t.history_adapters.clone(),
                    reward: t.reward.as_ref().map(|x| x.total),
                    critique: t.reward.as_ref().map(|x| x.critique.clone()).unwrap_or_default(),
                    rating: r.verdict.rating,
                    scope: r.scope.map(|s| s.label().to_string()).unwrap_or_default(),
                    tags: r.verdict.tags.clone(),
                    note: r.verdict.note.clone(),
                });
            }
        }
        "generation" => {
            if let Some(g) = &r.generation {
                let fix = r.verdict.corrected_reply.as_deref().map(|c| correction_of(c, &g.output));
                out.push(Item {
                    flag_id: r.id.clone(),
                    key: context_key(&g.prompt),
                    lain: in_lain_turn(&g.prompt),
                    prompt: g.prompt.clone(),
                    reply: g.output.clone(),
                    label: r.verdict.label,
                    corrected: fix.clone().and_then(|f| f.ok()),
                    correction_skip: fix.and_then(|f| f.err()),
                    cover: true,
                    policy: g.model.id.clone(),
                    adapter: g.adapter.clone(),
                    history_adapters: Vec::new(),
                    reward: g.reward.as_ref().map(|x| x.total),
                    critique: g.reward.as_ref().map(|x| x.critique.clone()).unwrap_or_default(),
                    rating: r.verdict.rating,
                    scope: "generation".into(),
                    tags: r.verdict.tags.clone(),
                    note: r.verdict.note.clone(),
                });
            }
        }
        _ => {}
    }
    out
}

/// A correction as it will be used: trimmed, without a closing `<|end|>`. `Err(reason)`
/// when it says nothing (blank, or the same text as the reply it corrects).
fn correction_of(corrected: &str, reply: &str) -> Result<String, &'static str> {
    let c = corrected.trim();
    let c = c.strip_suffix("<|end|>").unwrap_or(c).trim_end();
    if c.is_empty() {
        return Err("correction_empty");
    }
    if c == reply.trim() {
        return Err("pair_chosen_equals_rejected");
    }
    Ok(c.to_string())
}

fn closed(text: &str, end: bool) -> String {
    if end {
        format!("{text}<|end|>")
    } else {
        text.to_string()
    }
}

fn rejected_side(reply: &str) -> String {
    if reply.trim().is_empty() {
        EMPTY_REPLY.to_string()
    } else {
        reply.to_string()
    }
}

fn q9(x: f64) -> f64 {
    (x * 1e9).round() / 1e9
}

fn bump(skipped: &mut BTreeMap<String, usize>, why: &str) {
    *skipped.entry(why.to_string()).or_default() += 1;
}

fn add_pair(pairs: &mut BTreeMap<(String, String, String), PairRow>, skipped: &mut BTreeMap<String, usize>, p: PairRow) {
    if p.chosen == p.rejected {
        bump(skipped, "pair_chosen_equals_rejected");
        return;
    }
    match pairs.entry((p.prompt.clone(), p.chosen.clone(), p.rejected.clone())) {
        std::collections::btree_map::Entry::Occupied(_) => bump(skipped, "pair_duplicate"),
        std::collections::btree_map::Entry::Vacant(v) => {
            v.insert(p);
        }
    }
}

/// The critique of a rejected reply: the reviewer's verdict first, then what the automatic
/// checks found (`Reward.critique`, one line per failed component).
fn critique_of(it: &Item) -> Vec<String> {
    let mut critique = Vec::new();
    let mut head = format!("flagged bad by a reviewer ({})", it.scope);
    if !it.tags.is_empty() {
        head.push_str(&format!(": {}", it.tags.join(", ")));
    }
    critique.push(head);
    if let Some(n) = it.note.as_ref().filter(|n| !n.trim().is_empty()) {
        critique.push(format!("reviewer note: {}", n.trim()));
    }
    critique.extend(it.critique.iter().cloned());
    critique
}

/// Derives every training row from the records. Deterministic: the result depends on the
/// set of records, not on their order in the ledger (they are taken in order of creation
/// time, then id, and the first of two equal rows is the one kept).
pub fn derive(records: &[FlagRecord], reward_temperature: Option<f64>) -> Derived {
    let mut d = Derived::default();
    let mut records: Vec<&FlagRecord> = records.iter().collect();
    records.sort_by(|a, b| (&a.created_utc, &a.id).cmp(&(&b.created_utc, &b.id)));
    let items: Vec<Item> = records.iter().flat_map(|r| items_of(r)).collect();
    // turns restored from a session written before the capture existed have no prompt
    for _ in records.iter().flat_map(|r| r.turns.iter()).filter(|t| t.notice.is_none() && t.prompt.is_empty()) {
        bump(&mut d.skipped, "turn_without_prompt");
    }

    // ---- pairs
    let mut pairs: BTreeMap<(String, String, String), PairRow> = BTreeMap::new();
    for it in &items {
        if let Some(why) = it.correction_skip {
            bump(&mut d.skipped, why);
        }
        let Some(c) = &it.corrected else { continue };
        add_pair(
            &mut pairs,
            &mut d.skipped,
            PairRow {
                prompt: it.prompt.clone(),
                chosen: closed(c, it.lain),
                rejected: closed(&rejected_side(&it.reply), it.lain),
                context_key: it.key.clone(),
                source: "correction".into(),
                chosen_flag: it.flag_id.clone(),
                rejected_flag: it.flag_id.clone(),
                chosen_policy: "user".into(),
                rejected_policy: it.policy.clone(),
                chosen_reward: None,
                rejected_reward: it.reward,
                chosen_adapter: None,
                rejected_adapter: it.adapter.clone(),
            },
        );
    }
    let mut by_key: BTreeMap<&str, Vec<&Item>> = BTreeMap::new();
    for it in &items {
        by_key.entry(&it.key).or_default().push(it);
    }
    for group in by_key.values() {
        for good in group.iter().filter(|x| x.label == Label::Good && !x.reply.trim().is_empty()) {
            for bad in group.iter().filter(|x| x.label == Label::Bad) {
                add_pair(
                    &mut pairs,
                    &mut d.skipped,
                    PairRow {
                        prompt: good.prompt.clone(),
                        chosen: closed(&good.reply, good.lain),
                        rejected: closed(&rejected_side(&bad.reply), good.lain),
                        context_key: good.key.clone(),
                        source: "regenerate".into(),
                        chosen_flag: good.flag_id.clone(),
                        rejected_flag: bad.flag_id.clone(),
                        chosen_policy: good.policy.clone(),
                        rejected_policy: bad.policy.clone(),
                        chosen_reward: good.reward,
                        rejected_reward: bad.reward,
                        chosen_adapter: good.adapter.clone(),
                        rejected_adapter: bad.adapter.clone(),
                    },
                );
            }
        }
    }
    for r in records.iter().filter(|r| r.kind == "arena") {
        let Some(a) = &r.arena else { continue };
        for p in &a.preferences {
            let (Some(c), Some(x)) = (a.slots.get(p.chosen), a.slots.get(p.rejected)) else { continue };
            if c.output.trim().is_empty() {
                bump(&mut d.skipped, "arena_winner_empty");
                continue;
            }
            if c.prompt != x.prompt {
                bump(&mut d.skipped, "arena_prompts_differ");
                continue;
            }
            let end = in_lain_turn(&c.prompt);
            add_pair(
                &mut pairs,
                &mut d.skipped,
                PairRow {
                    prompt: c.prompt.clone(),
                    chosen: closed(&c.output, end),
                    rejected: closed(&rejected_side(&x.output), end),
                    context_key: context_key(&c.prompt),
                    source: "arena".into(),
                    chosen_flag: r.id.clone(),
                    rejected_flag: r.id.clone(),
                    chosen_policy: c.model.id.clone(),
                    rejected_policy: x.model.id.clone(),
                    chosen_reward: c.reward.as_ref().map(|w| w.total),
                    rejected_reward: x.reward.as_ref().map(|w| w.total),
                    chosen_adapter: c.adapter.clone(),
                    rejected_adapter: x.adapter.clone(),
                },
            );
        }
    }
    d.pairs = pairs.into_values().collect();

    // ---- rejected replies for teacher rewrite: bad, and not already corrected
    let mut rej: BTreeMap<(String, String), RejectedRow> = BTreeMap::new();
    for it in items.iter().filter(|x| x.label == Label::Bad) {
        if it.corrected.is_some() {
            bump(&mut d.skipped, "rejected_already_corrected");
            continue;
        }
        if it.prompt.trim().is_empty() {
            // `load_rejected` refuses a file with a blank prompt in any row
            bump(&mut d.skipped, "rejected_empty_prompt");
            continue;
        }
        let rejected = rejected_side(&it.reply);
        match rej.entry((it.prompt.clone(), rejected.clone())) {
            std::collections::btree_map::Entry::Occupied(_) => bump(&mut d.skipped, "rejected_duplicate"),
            std::collections::btree_map::Entry::Vacant(v) => {
                v.insert(RejectedRow { prompt: it.prompt.clone(), rejected, critique: critique_of(it), reward: it.reward.unwrap_or(0.0), context_key: it.key.clone(), policy: it.policy.clone(), flag_id: it.flag_id.clone(), adapter: it.adapter.clone() });
            }
        }
    }
    d.rejected = rej.into_values().collect();

    // ---- SFT: a weighted row per covering reply that was endorsed or fixed; a plain row
    // too when the flag was on a window or a conversation
    let best = items.iter().filter(|x| x.cover && x.label == Label::Good && x.corrected.is_none()).filter_map(|x| x.reward).fold(f64::NEG_INFINITY, f64::max);
    let mut weighted: BTreeMap<String, WeightedRow> = BTreeMap::new();
    let mut sft: BTreeMap<String, SftRow> = BTreeMap::new();
    for it in items.iter().filter(|x| x.cover) {
        // `adapter` goes with `policy`: who wrote the row's reply
        let (reply, weight, label, policy, reward, adapter) = if let Some(c) = &it.corrected {
            (c.clone(), 1.0, "corrected", "user".to_string(), None, None)
        } else {
            match it.label {
                Label::Bad => {
                    bump(&mut d.skipped, "sft_bad_without_correction");
                    continue;
                }
                Label::Good if it.reply.trim().is_empty() => {
                    bump(&mut d.skipped, "sft_empty_reply");
                    continue;
                }
                Label::Good => {
                    let mut w = it.rating.map(|r| (r / 5.0).clamp(0.0, 1.0)).unwrap_or(1.0);
                    if let (Some(t), Some(r)) = (reward_temperature.filter(|t| *t > 0.0), it.reward) {
                        w *= ((r - best) / t).exp();
                    }
                    (it.reply.clone(), q9(w), "good", it.policy.clone(), it.reward, it.adapter.clone())
                }
            }
        };
        if !it.lain {
            // the SFT loader trains only inside <|lain|>…<|end|>: this row would be dropped
            bump(&mut d.skipped, "sft_not_a_lain_turn");
            continue;
        }
        let text = format!("{}{}", it.prompt, closed(&reply, true));
        let row = WeightedRow { text: text.clone(), weight, reward, context_key: it.key.clone(), policy, label: label.into(), flag_id: it.flag_id.clone(), adapter: adapter.clone(), history_adapters: it.history_adapters.clone() };
        match weighted.get_mut(&text) {
            Some(old) => {
                bump(&mut d.skipped, "weighted_duplicate");
                // the same text: what either flag knew of its history holds for the row kept
                let mut history = std::mem::take(&mut old.history_adapters);
                merge_adapters(&mut history, &row.history_adapters);
                if old.weight < row.weight {
                    *old = row;
                }
                old.history_adapters = history;
            }
            None => {
                weighted.insert(text.clone(), row);
            }
        }
        // plain SFT is for windows and conversations: the loader trains on every Lain turn
        // of a row, and a flag on one reply says nothing about the history in its prompt
        if it.scope != "window" && it.scope != "conversation" {
            bump(&mut d.skipped, "sft_single_reply");
            continue;
        }
        if let Some(old) = sft.get_mut(&text) {
            bump(&mut d.skipped, "sft_duplicate");
            merge_adapters(&mut old.history_adapters, &it.history_adapters);
            continue;
        }
        // as messages when the prompt is whole turns (it then renders back to exactly the
        // text that was fed); as text otherwise (a folded prompt)
        let row = match parse_prompt(&it.prompt) {
            Some(mut msgs) => {
                msgs.push(Message { role: "lain".into(), content: reply });
                SftRow { messages: Some(msgs), text: None, flag_id: it.flag_id.clone(), scope: it.scope.clone(), adapter, history_adapters: it.history_adapters.clone() }
            }
            None => SftRow { messages: None, text: Some(text.clone()), flag_id: it.flag_id.clone(), scope: it.scope.clone(), adapter, history_adapters: it.history_adapters.clone() },
        };
        sft.insert(text, row);
    }
    d.weighted = weighted.into_values().collect();
    d.sft = sft.into_values().collect();
    d
}

fn jsonl<T: Serialize>(items: &[T]) -> String {
    let mut s = String::new();
    for it in items {
        s.push_str(&serde_json::to_string(it).unwrap_or_else(|_| "{}".into()));
        s.push('\n');
    }
    s
}

/// Reads the ledger and writes every derived file into `out_dir` (write-then-rename).
/// Running it again on the same ledger writes the same rows.
pub fn export(spec: &ExportSpec) -> Result<ExportReport, String> {
    let ledger = Ledger::open(&spec.ledger_dir)?;
    let loaded = ledger.load()?;
    // the same record appended twice counts once
    let mut seen = BTreeSet::new();
    let records: Vec<FlagRecord> = loaded.records.iter().filter(|r| seen.insert(r.id.clone())).cloned().collect();
    let d = derive(&records, spec.reward_temperature);
    std::fs::create_dir_all(&spec.out_dir).map_err(|e| format!("creating {}: {e}", spec.out_dir.display()))?;
    let put = |name: &str, body: String| -> Result<(), String> { super::write_atomic(&spec.out_dir.join(name), body.as_bytes()) };
    put("pairs.simpo.jsonl", jsonl(&d.pairs))?;
    put("rejected.jsonl", jsonl(&d.rejected))?;
    put("weighted.sft.jsonl", jsonl(&d.weighted))?;
    put("sft.jsonl", jsonl(&d.sft))?;
    let mut files: BTreeMap<String, String> =
        [("pairs", "pairs.simpo.jsonl"), ("rejected", "rejected.jsonl"), ("weighted", "weighted.sft.jsonl"), ("sft", "sft.jsonl")].into_iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
    let mut sessions = 0;
    for r in records.iter().filter(|r| r.session.is_some()) {
        let dir = spec.out_dir.join("sessions");
        std::fs::create_dir_all(&dir).map_err(|e| format!("creating {}: {e}", dir.display()))?;
        let body = serde_json::to_string_pretty(r.session.as_ref().unwrap()).map_err(|e| e.to_string())?;
        super::write_atomic(&dir.join(format!("{}.json", r.id)), body.as_bytes())?;
        sessions += 1;
    }
    if sessions > 0 {
        files.insert("sessions".into(), "sessions/".into());
    }
    files.insert("report".into(), "export.json".into());
    let adapter_rows: BTreeMap<String, usize> = [
        ("pairs", d.pairs.iter().filter(|p| p.chosen_adapter.is_some() || p.rejected_adapter.is_some()).count()),
        ("rejected", d.rejected.iter().filter(|r| r.adapter.is_some()).count()),
        ("weighted", d.weighted.iter().filter(|w| w.adapter.is_some() || !w.history_adapters.is_empty()).count()),
        ("sft", d.sft.iter().filter(|x| x.adapter.is_some() || !x.history_adapters.is_empty()).count()),
    ]
    .into_iter()
    .filter(|(_, n)| *n > 0)
    .map(|(k, n)| (k.to_string(), n))
    .collect();
    let report = ExportReport {
        schema: EXPORT_SCHEMA.to_string(),
        tool: format!("lain-eval-tui {}", env!("CARGO_PKG_VERSION")),
        generated_utc: crate::eval::utc_now().0,
        ledger: ledger.path(),
        out_dir: spec.out_dir.clone(),
        records: records.len(),
        skipped_lines: loaded.skipped,
        pairs: d.pairs.len(),
        rejected: d.rejected.len(),
        weighted: d.weighted.len(),
        sft: d.sft.len(),
        sessions,
        skipped: d.skipped,
        files,
        adapter_rows,
    };
    put("export.json", serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?)?;
    Ok(report)
}

/// A spec with the defaults, for callers that only have the two paths.
pub fn spec_for(ledger_dir: &Path, out_dir: &Path) -> ExportSpec {
    ExportSpec { ledger_dir: ledger_dir.to_path_buf(), out_dir: out_dir.to_path_buf(), reward_temperature: None }
}
