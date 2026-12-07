//! Chat session files: a conversation (settings, agent memory, mood, transcript, counters)
//! as JSON, so a state reached interactively can be saved, edited, replayed and compared.
//!
//! `schema: "lain-eval/chat-session/v1"`. A restored conversation composes the same next
//! prompt as the one that was saved. Three things are not carried: the KV session (the next
//! turn re-primes), the per-turn undo snapshots (undoing a restored turn removes it from
//! the transcript but cannot roll memory back), and the LNLR adapter a session or a turn
//! ran under (`TurnCapture::adapter`: the format is frozen and has no field for it; the
//! turn's log line `#N adapter: ...` is all that a file keeps).
//!
//! The agent memory is written through mirror structs; `agent.rs` stays the port of
//! `chat_memory.c` and knows nothing about serde. Loading is strict: a memory the
//! cartridge could not hold (over-long text, more than 128 entries, non-ASCII) is refused
//! rather than simulated.

use super::{CardMode, ChatConfig, Conversation, History, KvMode, Stop, StopMode, Turn, TurnStats, N_SPECIALS};
use crate::agent::{Entry, Episode, Kind, Memory, EP_TEXT_LEN, KEY_LEN, MAX_ENTRIES, MAX_EPISODES, MOODS, NAME_LEN, TEXT_LEN};
use serde::{Deserialize, Serialize};
use std::path::Path;

pub const SCHEMA: &str = "lain-eval/chat-session/v1";

/// Which weights a run uses: `{"quant": "n64" | "fp32", "top_k": int?}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VariantSpec {
    /// `n64` (fake-quantized weights and activations + INT8 KV, the default) or `fp32`.
    #[serde(default = "default_quant")]
    pub quant: String,
    /// MoE experts per token; leave out for the model's own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<usize>,
}

fn default_quant() -> String {
    "n64".into()
}

impl Default for VariantSpec {
    fn default() -> Self {
        Self { quant: default_quant(), top_k: None }
    }
}

impl VariantSpec {
    /// The mode `quant` names: `n64`, `n64-qat` or `fp32` in exact case (it does not take
    /// `qat`: `variant::Accept::Stored`). The stored spelling is kept as written.
    pub fn quant_mode(&self) -> Result<crate::model::QuantMode, String> {
        crate::variant::parse_quant(&self.quant, crate::variant::Accept::Stored)
    }

    pub fn label(&self) -> String {
        match self.top_k {
            Some(k) => format!("{} k={k}", self.quant),
            None => self.quant.clone(),
        }
    }
}

/// Chat settings with every field optional: a session file writes them all, a scenario or
/// a budget run sets only what it cares about and inherits the rest.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConfigSpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system: Option<String>,
    /// `verbose`, `compact` or `off`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub card: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub episodes: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heuristics: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exec_tags: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sim_tools: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_episode: Option<bool>,
    /// `reset`, `prefix` or `stream`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_mode: Option<String>,
    /// Leave out to use the model's `seq_len`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ctx_cap: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reply_cap: Option<usize>,
    /// `fit`, `all`, or a number of turns as a string (`"4"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub history: Option<String>,
    /// `eos`, `eos+end` or `eos+end+roles`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill: Option<String>,
}

pub fn history_label(h: History) -> String {
    match h {
        History::Fit => "fit".into(),
        History::All => "all".into(),
        History::Turns(n) => n.to_string(),
    }
}

pub fn parse_history(s: &str) -> Result<History, String> {
    match s.trim() {
        "fit" => Ok(History::Fit),
        "all" => Ok(History::All),
        n => n.parse().map(History::Turns).map_err(|_| format!("history {s:?}: expected fit, all or a number of turns")),
    }
}

pub fn parse_stop_mode(s: &str) -> Result<StopMode, String> {
    StopMode::ALL.into_iter().find(|m| m.label() == s).ok_or_else(|| format!("stop {s:?}: expected eos, eos+end or eos+end+roles"))
}

/// The settings a conversation starts from when a file leaves something out and no model
/// is at hand: `ChatConfig::for_model` with a 512-token context.
pub fn base_config(ctx_cap: usize) -> ChatConfig {
    ChatConfig {
        system: String::new(),
        card: CardMode::Verbose,
        episodes: true,
        heuristics: true,
        exec_tags: true,
        sim_tools: true,
        auto_episode: true,
        kv_mode: KvMode::Stream,
        ctx_cap,
        reply_cap: 128,
        history: History::Fit,
        stop: StopMode::EosEnd,
        prefill: String::new(),
    }
}

impl ConfigSpec {
    /// Every field set, from a live configuration.
    pub fn from_config(c: &ChatConfig) -> Self {
        Self {
            system: Some(c.system.clone()),
            card: Some(c.card.label().to_string()),
            episodes: Some(c.episodes),
            heuristics: Some(c.heuristics),
            exec_tags: Some(c.exec_tags),
            sim_tools: Some(c.sim_tools),
            auto_episode: Some(c.auto_episode),
            kv_mode: Some(c.kv_mode.label().to_string()),
            ctx_cap: Some(c.ctx_cap),
            reply_cap: Some(c.reply_cap),
            history: Some(history_label(c.history)),
            stop: Some(c.stop.label().to_string()),
            prefill: Some(c.prefill.clone()),
        }
    }

    /// Overrides the fields that are set.
    pub fn apply(&self, c: &mut ChatConfig) -> Result<(), String> {
        if let Some(v) = &self.system {
            c.system = v.clone();
        }
        if let Some(v) = &self.card {
            c.card = CardMode::parse(v).ok_or_else(|| format!("card {v:?}: expected verbose, compact or off"))?;
        }
        if let Some(v) = self.episodes {
            c.episodes = v;
        }
        if let Some(v) = self.heuristics {
            c.heuristics = v;
        }
        if let Some(v) = self.exec_tags {
            c.exec_tags = v;
        }
        if let Some(v) = self.sim_tools {
            c.sim_tools = v;
        }
        if let Some(v) = self.auto_episode {
            c.auto_episode = v;
        }
        if let Some(v) = &self.kv_mode {
            c.kv_mode = KvMode::parse(v).ok_or_else(|| format!("kv_mode {v:?}: expected reset, prefix or stream"))?;
        }
        if let Some(v) = self.ctx_cap {
            if v < 64 {
                return Err(format!("ctx_cap {v}: must be at least 64"));
            }
            c.ctx_cap = v;
        }
        if let Some(v) = self.reply_cap {
            c.reply_cap = v;
        }
        if let Some(v) = &self.history {
            c.history = parse_history(v)?;
        }
        if let Some(v) = &self.stop {
            c.stop = parse_stop_mode(v)?;
        }
        if let Some(v) = &self.prefill {
            c.prefill = v.clone();
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EntryFile {
    /// `fact`, `like`, `dislike`, `episode`, `bond` or `note`.
    pub kind: String,
    pub key: String,
    pub text: String,
    /// 1..=10
    pub importance: u8,
    /// -10..=10
    pub valence: i8,
    #[serde(default)]
    pub pinned: bool,
    /// Written by a model control tag.
    #[serde(default)]
    pub model: bool,
    #[serde(default)]
    pub locked: bool,
    #[serde(default)]
    pub created_boot: u16,
    #[serde(default)]
    pub recalled_boot: u16,
    #[serde(default)]
    pub recall_count: u16,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EpisodeFile {
    pub summary: String,
    #[serde(default)]
    pub turn_id: u16,
    #[serde(default)]
    pub boot: u16,
    #[serde(default)]
    pub valence: i8,
    /// 1 = extractive `u:…;l:…`, 2 = model-emitted `<ep:…>`.
    #[serde(default)]
    pub flags: u8,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolFile {
    pub key: String,
    pub value: String,
}

/// `agent::Memory`, field for field.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MemoryFile {
    #[serde(default)]
    pub user_name: String,
    #[serde(default)]
    pub user_nick: String,
    #[serde(default)]
    pub affinity: i16,
    #[serde(default)]
    pub trust: i16,
    #[serde(default)]
    pub playfulness: i16,
    #[serde(default)]
    pub wired_sync: u8,
    #[serde(default = "one")]
    pub current_boot: u16,
    #[serde(default)]
    pub entries: Vec<EntryFile>,
    /// Oldest first.
    #[serde(default)]
    pub episodes: Vec<EpisodeFile>,
    #[serde(default)]
    pub ep_turn_seq: u16,
    #[serde(default)]
    pub sim_tools: bool,
    #[serde(default)]
    pub tools: Vec<ToolFile>,
}

fn one() -> u16 {
    1
}

fn check_text(what: &str, s: &str, cap: usize) -> Result<(), String> {
    if s.len() >= cap {
        return Err(format!("{what} is {} bytes; the cartridge holds at most {}", s.len(), cap - 1));
    }
    if let Some(c) = s.chars().find(|c| !(' '..='~').contains(c)) {
        return Err(format!("{what} contains {c:?}; the cartridge stores printable ASCII only"));
    }
    Ok(())
}

impl MemoryFile {
    pub fn from_memory(m: &Memory) -> Self {
        Self {
            user_name: m.user_name.clone(),
            user_nick: m.user_nick.clone(),
            affinity: m.affinity,
            trust: m.trust,
            playfulness: m.playfulness,
            wired_sync: m.wired_sync,
            current_boot: m.current_boot,
            entries: m
                .entries
                .iter()
                .map(|e| EntryFile {
                    kind: e.kind.name().to_string(),
                    key: e.key.clone(),
                    text: e.text.clone(),
                    importance: e.importance,
                    valence: e.valence,
                    pinned: e.flags & crate::agent::FLAG_PINNED != 0,
                    model: e.flags & crate::agent::FLAG_MODEL != 0,
                    locked: e.flags & crate::agent::FLAG_LOCKED != 0,
                    created_boot: e.created_boot,
                    recalled_boot: e.recalled_boot,
                    recall_count: e.recall_count,
                })
                .collect(),
            episodes: m.episodes.iter().map(|e| EpisodeFile { summary: e.summary.clone(), turn_id: e.turn_id, boot: e.boot, valence: e.valence, flags: e.flags }).collect(),
            ep_turn_seq: m.ep_turn_seq,
            sim_tools: m.sim_tools,
            tools: m.tools.iter().map(|(k, v)| ToolFile { key: k.clone(), value: v.clone() }).collect(),
        }
    }

    /// Rebuilds the memory exactly as written. Refuses a state the SRAM layout cannot hold.
    pub fn to_memory(&self) -> Result<Memory, String> {
        check_text("user_name", &self.user_name, NAME_LEN)?;
        check_text("user_nick", &self.user_nick, NAME_LEN)?;
        if !(-100..=100).contains(&self.affinity) || !(-100..=100).contains(&self.trust) || !(-100..=100).contains(&self.playfulness) || self.wired_sync > 100 {
            return Err("bond axes out of range (affinity, trust, playfulness -100..=100; wired_sync 0..=100)".into());
        }
        if self.entries.len() > MAX_ENTRIES {
            return Err(format!("{} memory entries; the cartridge holds {MAX_ENTRIES}", self.entries.len()));
        }
        if self.episodes.len() > MAX_EPISODES {
            return Err(format!("{} episodes; the ring holds {MAX_EPISODES}", self.episodes.len()));
        }
        let mut m = Memory::new(self.current_boot);
        m.user_name = self.user_name.clone();
        m.user_nick = self.user_nick.clone();
        m.affinity = self.affinity;
        m.trust = self.trust;
        m.playfulness = self.playfulness;
        m.wired_sync = self.wired_sync;
        for (i, e) in self.entries.iter().enumerate() {
            let kind = Kind::parse(&e.kind).ok_or_else(|| format!("memory entry {i}: unknown kind {:?}", e.kind))?;
            check_text(&format!("memory entry {i} key"), &e.key, KEY_LEN)?;
            check_text(&format!("memory entry {i} text"), &e.text, TEXT_LEN)?;
            if e.key.is_empty() || e.text.is_empty() {
                return Err(format!("memory entry {i}: empty key or text"));
            }
            if !(1..=10).contains(&e.importance) || !(-10..=10).contains(&e.valence) {
                return Err(format!("memory entry {i}: importance must be 1..=10 and valence -10..=10"));
            }
            let flags = if e.pinned { crate::agent::FLAG_PINNED } else { 0 } | if e.model { crate::agent::FLAG_MODEL } else { 0 } | if e.locked { crate::agent::FLAG_LOCKED } else { 0 };
            m.entries.push(Entry { kind, flags, importance: e.importance, valence: e.valence, created_boot: e.created_boot, recalled_boot: e.recalled_boot, recall_count: e.recall_count, key: e.key.clone(), text: e.text.clone() });
        }
        for (i, e) in self.episodes.iter().enumerate() {
            check_text(&format!("episode {i}"), &e.summary, EP_TEXT_LEN)?;
            m.episodes.push_back(Episode { turn_id: e.turn_id, boot: e.boot, valence: e.valence, flags: e.flags, summary: e.summary.clone() });
        }
        m.ep_turn_seq = self.ep_turn_seq;
        m.sim_tools = self.sim_tools;
        m.tools = self.tools.iter().map(|t| (t.key.clone(), t.value.clone())).collect();
        Ok(m)
    }
}

/// `chat::Stop` as text: `token:<id>`, `max_tokens`, `context_full`, `cancelled`, `scripted`.
pub fn stop_label(s: Stop) -> String {
    match s {
        Stop::Token(id) => format!("token:{id}"),
        Stop::MaxTokens => "max_tokens".into(),
        Stop::ContextFull => "context_full".into(),
        Stop::Cancelled => "cancelled".into(),
        Stop::Scripted => "scripted".into(),
    }
}

pub fn parse_stop(s: &str) -> Result<Stop, String> {
    match s {
        "max_tokens" => Ok(Stop::MaxTokens),
        "context_full" => Ok(Stop::ContextFull),
        "cancelled" => Ok(Stop::Cancelled),
        "scripted" => Ok(Stop::Scripted),
        t => t.strip_prefix("token:").and_then(|id| id.parse().ok()).map(Stop::Token).ok_or_else(|| format!("stop {s:?}: expected token:<id>, max_tokens, context_full, cancelled or scripted")),
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TurnStatsFile {
    #[serde(default)]
    pub prompt_tokens: usize,
    #[serde(default)]
    pub reused: usize,
    #[serde(default)]
    pub fed: usize,
    #[serde(default)]
    pub generated: usize,
    #[serde(default)]
    pub shifts: usize,
    #[serde(default)]
    pub ctx_used: usize,
    #[serde(default)]
    pub ctx_cap: usize,
    #[serde(default)]
    pub prime_seconds: f64,
    #[serde(default)]
    pub gen_seconds: f64,
    #[serde(default)]
    pub sum_logprob: f64,
    #[serde(default)]
    pub sum_entropy: f64,
    #[serde(default)]
    pub seed: u64,
}

impl TurnStatsFile {
    /// The four floating-point fields are stored to 9 decimals, so a value read back from
    /// JSON is bit-identical to the one written (as `rl` does for its shards).
    pub fn from_stats(s: &TurnStats) -> Self {
        let q9 = |x: f64| (x * 1e9).round() / 1e9;
        Self {
            prompt_tokens: s.prompt_tokens,
            reused: s.reused,
            fed: s.fed,
            generated: s.generated,
            shifts: s.shifts,
            ctx_used: s.ctx_used,
            ctx_cap: s.ctx_cap,
            prime_seconds: q9(s.prime_seconds),
            gen_seconds: q9(s.gen_seconds),
            sum_logprob: q9(s.sum_logprob),
            sum_entropy: q9(s.sum_entropy),
            seed: s.seed,
        }
    }
    pub fn to_stats(&self) -> TurnStats {
        TurnStats {
            prompt_tokens: self.prompt_tokens,
            reused: self.reused,
            fed: self.fed,
            generated: self.generated,
            shifts: self.shifts,
            ctx_used: self.ctx_used,
            ctx_cap: self.ctx_cap,
            prime_seconds: self.prime_seconds,
            gen_seconds: self.gen_seconds,
            sum_logprob: self.sum_logprob,
            sum_entropy: self.sum_entropy,
            seed: self.seed,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TurnFile {
    pub user: String,
    /// Lain's reply as emitted, tags included: what goes back into the prompt as history.
    #[serde(default)]
    pub raw: String,
    /// What the N64 would show.
    #[serde(default)]
    pub visible: String,
    /// Expression name set by this turn's `<mood:…>`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mood: Option<String>,
    #[serde(default)]
    pub has_ep: bool,
    #[serde(default)]
    pub tags: i32,
    #[serde(default)]
    pub role_tokens: usize,
    #[serde(default)]
    pub mood_first: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop: Option<String>,
    #[serde(default)]
    pub stats: TurnStatsFile,
    #[serde(default)]
    pub card: String,
    #[serde(default)]
    pub turns_in_context: usize,
    #[serde(default)]
    pub turns_dropped: usize,
    /// `stream` fold: [tokens kept from the tail, tokens cut].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub folded: Option<[usize; 2]>,
    #[serde(default)]
    pub card_dropped: bool,
    /// Set on a turn the composer refused; such a turn is never history.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notice: Option<String>,
    /// The turn's training capture: prompt, per-token statistics, run settings, memory on
    /// both sides. Absent in files written before it existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capture: Option<CaptureFile>,
}

/// One generated token (`chat::TokenRecord`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenFile {
    pub id: u32,
    pub piece: String,
    pub logprob: f32,
    pub entropy: f32,
    #[serde(default)]
    pub rank: u32,
}

impl TokenFile {
    pub fn from_token(t: &super::TokenRecord) -> Self {
        Self { id: t.id, piece: t.piece.clone(), logprob: t.logprob, entropy: t.entropy, rank: t.rank }
    }
    pub fn to_token(&self) -> super::TokenRecord {
        super::TokenRecord { id: self.id, piece: self.piece.clone(), logprob: self.logprob, entropy: self.entropy, rank: self.rank }
    }
}

/// How a turn was run (`chat::RunInfo`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RunFile {
    #[serde(default)]
    pub model_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer_sha256: Option<String>,
    #[serde(default)]
    pub quant: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub temperature: f32,
    #[serde(default)]
    pub top_p: f32,
    #[serde(default)]
    pub max_new: usize,
}

impl RunFile {
    pub fn from_run(r: &super::RunInfo) -> Self {
        Self {
            model_id: r.model_id.clone(),
            weights_sha256: r.weights_sha256.clone(),
            tokenizer_sha256: r.tokenizer_sha256.clone(),
            quant: r.quant.clone(),
            top_k: r.top_k,
            temperature: r.temperature,
            top_p: r.top_p,
            max_new: r.max_new,
        }
    }
    pub fn to_run(&self) -> super::RunInfo {
        super::RunInfo {
            model_id: self.model_id.clone(),
            weights_sha256: self.weights_sha256.clone(),
            tokenizer_sha256: self.tokenizer_sha256.clone(),
            quant: self.quant.clone(),
            top_k: self.top_k,
            temperature: self.temperature,
            top_p: self.top_p,
            max_new: self.max_new,
        }
    }
}

/// `chat::TurnCapture` on disk.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CaptureFile {
    #[serde(default)]
    pub prompt_ids: Vec<u32>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub prefill: String,
    #[serde(default)]
    pub tokens: Vec<TokenFile>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run: Option<RunFile>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub config: Option<ConfigSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_before: Option<MemoryFile>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_after: Option<MemoryFile>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mood_before: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mood_after: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub events: Vec<String>,
}

impl CaptureFile {
    pub fn from_capture(c: &super::TurnCapture) -> Self {
        let mood = |m: usize| Some(MOODS[m.min(MOODS.len() - 1)].to_string());
        Self {
            prompt_ids: c.prompt_ids.clone(),
            prefill: c.prefill.clone(),
            tokens: c.tokens.iter().map(TokenFile::from_token).collect(),
            run: c.run.as_ref().map(RunFile::from_run),
            config: c.config.as_ref().map(ConfigSpec::from_config),
            memory_before: c.memory_before.as_ref().map(MemoryFile::from_memory),
            memory_after: c.memory_after.as_ref().map(MemoryFile::from_memory),
            mood_before: mood(c.mood_before),
            mood_after: mood(c.mood_after),
            events: c.events.clone(),
        }
    }

    /// `base` is the configuration fields a `ConfigSpec` leaves unset are taken from.
    pub fn to_capture(&self, base: &ChatConfig) -> Result<super::TurnCapture, String> {
        let config = match &self.config {
            Some(spec) => {
                let mut c = base.clone();
                spec.apply(&mut c)?;
                Some(c)
            }
            None => None,
        };
        Ok(super::TurnCapture {
            prompt_ids: self.prompt_ids.clone(),
            prefill: self.prefill.clone(),
            tokens: self.tokens.iter().map(TokenFile::to_token).collect(),
            run: self.run.as_ref().map(RunFile::to_run),
            config,
            memory_before: self.memory_before.as_ref().map(MemoryFile::to_memory).transpose()?,
            memory_after: self.memory_after.as_ref().map(MemoryFile::to_memory).transpose()?,
            mood_before: self.mood_before.as_deref().map(mood_index).transpose()?.unwrap_or(0),
            mood_after: self.mood_after.as_deref().map(mood_index).transpose()?.unwrap_or(0),
            events: self.events.clone(),
            ..Default::default()
        })
    }
}

fn mood_index(name: &str) -> Result<usize, String> {
    MOODS.iter().position(|m| *m == name).ok_or_else(|| format!("unknown mood {name:?}"))
}

impl TurnFile {
    pub fn from_turn(t: &Turn) -> Self {
        Self {
            user: t.user.clone(),
            raw: t.raw.clone(),
            visible: t.visible.clone(),
            mood: t.mood.map(|m| MOODS[m.min(MOODS.len() - 1)].to_string()),
            has_ep: t.has_ep,
            tags: t.tags,
            role_tokens: t.role_tokens,
            mood_first: t.mood_first,
            stop: t.stop.map(stop_label),
            stats: TurnStatsFile::from_stats(&t.stats),
            card: t.card.clone(),
            turns_in_context: t.turns_in_context,
            turns_dropped: t.turns_dropped,
            folded: t.folded.map(|(a, b)| [a, b]),
            card_dropped: t.card_dropped,
            notice: t.notice.clone(),
            capture: {
                let c = &t.capture;
                let empty = c.prompt_ids.is_empty() && c.tokens.is_empty() && c.run.is_none() && c.memory_before.is_none() && c.memory_after.is_none();
                (!empty).then(|| CaptureFile::from_capture(c))
            },
        }
    }

    pub fn to_turn(&self) -> Result<Turn, String> {
        Ok(Turn {
            user: self.user.clone(),
            raw: self.raw.clone(),
            visible: self.visible.clone(),
            mood: self.mood.as_deref().map(mood_index).transpose()?,
            has_ep: self.has_ep,
            tags: self.tags,
            role_tokens: self.role_tokens,
            mood_first: self.mood_first,
            stop: self.stop.as_deref().map(parse_stop).transpose()?,
            stats: self.stats.to_stats(),
            card: self.card.clone(),
            turns_in_context: self.turns_in_context,
            turns_dropped: self.turns_dropped,
            folded: self.folded.map(|[a, b]| (a, b)),
            card_dropped: self.card_dropped,
            notice: self.notice.clone(),
            open: false,
            capture: match &self.capture {
                Some(c) => c.to_capture(&base_config(512))?,
                None => Default::default(),
            },
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionFile {
    pub schema: String,
    /// Tool name and version that wrote the file.
    #[serde(default)]
    pub tool: String,
    #[serde(default)]
    pub saved_utc: String,
    /// Free text: which model, why it was saved.
    #[serde(default)]
    pub note: String,
    pub config: ConfigSpec,
    pub memory: MemoryFile,
    /// Current portrait expression.
    pub mood: String,
    #[serde(default)]
    pub turns: Vec<TurnFile>,
    /// Times the model emitted each of the 32 specials (index = token ID).
    #[serde(default)]
    pub specials_emitted: Vec<u32>,
    #[serde(default)]
    pub log: Vec<String>,
}

impl SessionFile {
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".into())
    }

    pub fn from_json(s: &str) -> Result<Self, String> {
        let f: SessionFile = serde_json::from_str(s).map_err(|e| format!("not a chat session file: {e}"))?;
        if f.schema != SCHEMA {
            return Err(format!("schema {:?}, expected {SCHEMA:?}", f.schema));
        }
        Ok(f)
    }

    /// Writes the file next to its final name first and renames it into place, so a reader
    /// never sees half a session.
    pub fn save(&self, path: &Path) -> Result<(), String> {
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, self.to_json()).map_err(|e| format!("writing {}: {e}", tmp.display()))?;
        std::fs::rename(&tmp, path).map_err(|e| format!("renaming to {}: {e}", path.display()))
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let s = std::fs::read_to_string(path).map_err(|e| format!("reading {}: {e}", path.display()))?;
        Self::from_json(&s).map_err(|e| format!("{}: {e}", path.display()))
    }
}

impl Conversation {
    /// The conversation as a session file. Refused while a turn is open: its reply is not
    /// final and its tags may not all have run.
    pub fn to_session(&self) -> Result<SessionFile, String> {
        if self.busy() {
            return Err("a turn is still open; stop or finish it first".into());
        }
        Ok(SessionFile {
            schema: SCHEMA.to_string(),
            tool: format!("lain-eval-tui {}", env!("CARGO_PKG_VERSION")),
            saved_utc: crate::eval::utc_now().0,
            note: String::new(),
            config: ConfigSpec::from_config(&self.cfg),
            memory: MemoryFile::from_memory(&self.memory),
            mood: self.mood_name().to_string(),
            turns: self.turns.iter().map(TurnFile::from_turn).collect(),
            specials_emitted: self.emitted.to_vec(),
            log: self.log.clone(),
        })
    }

    /// Rebuilds a conversation. Settings the file leaves out fall back to the defaults with
    /// a 512-token context. There is no KV session and no undo history behind the restored
    /// turns.
    pub fn from_session(f: &SessionFile) -> Result<Conversation, String> {
        if f.schema != SCHEMA {
            return Err(format!("schema {:?}, expected {SCHEMA:?}", f.schema));
        }
        let mut cfg = base_config(512);
        f.config.apply(&mut cfg)?;
        let mut conv = Conversation::new(cfg);
        conv.memory = f.memory.to_memory()?;
        conv.mood = mood_index(&f.mood)?;
        conv.turns = f.turns.iter().map(TurnFile::to_turn).collect::<Result<_, _>>()?;
        if f.specials_emitted.len() > N_SPECIALS {
            return Err(format!("specials_emitted has {} counters, expected at most {N_SPECIALS}", f.specials_emitted.len()));
        }
        for (i, c) in f.specials_emitted.iter().enumerate() {
            conv.emitted[i] = *c;
        }
        conv.log = f.log.clone();
        Ok(conv)
    }
}
