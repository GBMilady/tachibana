//! Flagging outputs and conversations for RL, fine-tuning and post-training.
//!
//! A *flag* is a judgement on something the model produced: one reply, the conversation as
//! it stood inside the model's context window, a whole conversation log, a one-off
//! generation, or the winner among several models on one prompt. Each flag is one record
//! (`lain-eval/flag/v1`) appended to a JSONL ledger, and carries what training needs to use
//! it without the tool: the exact prompt as fed, the reply with its tags, every generated
//! token with its log-probability, entropy and rank, the sampling settings and seed, the
//! model and its hashes, the chat configuration, the memory card and the agent memory on
//! both sides of the turn, plus the automatic assessments (`chat::gates`, `rl::reward`).
//! Text generated under a Cart-LoRA adapter says so (`AdapterRef`, on the turn or the
//! generation it belongs to): the model alone does not say what produced it.
//!
//! `flag::export` turns a ledger into the files the training side reads: SimPO pairs,
//! rejected replies for teacher rewrite, weighted and plain SFT records, session files.
//!
//! Library only: nothing here prints. The TUI, the CLI and the MCP server call the same
//! functions (`flag_chat`, `flag_generation`, `flag_arena`, `Ledger`, `list`,
//! `export::export`).

pub mod export;

use crate::chat::gates::ReplyAssessment;
use crate::chat::session::{CaptureFile, ConfigSpec, MemoryFile, RunFile, SessionFile, TokenFile, TurnStatsFile};
use crate::chat::{AdapterRun, Conversation, Stop, Turn};
use crate::rl::reward::{self, ReplyFacts, Reward, RewardSpec};
use crate::tok::Tokenizer;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

pub const SCHEMA: &str = "lain-eval/flag/v1";
pub const LEDGER_SCHEMA: &str = "lain-eval/flag-ledger/v1";
/// The ledger file inside a ledger directory.
pub const LEDGER_FILE: &str = "flags.jsonl";
pub const MANIFEST_FILE: &str = "manifest.json";

/// Where the TUI keeps its ledger unless told otherwise: `<models root>/flags`.
pub fn default_dir(root: &Path) -> PathBuf {
    root.join("flags")
}

/// What a flag covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Scope {
    /// One reply (the last one, or a turn by index).
    Reply,
    /// The turns that were in the model's context for the latest prompt, with the system
    /// turn as fed.
    Window,
    /// The whole log, including turns that had been dropped from the context.
    Conversation,
}

impl Scope {
    pub const ALL: [Scope; 3] = [Scope::Reply, Scope::Window, Scope::Conversation];
    pub fn label(self) -> &'static str {
        match self {
            Scope::Reply => "reply",
            Scope::Window => "window",
            Scope::Conversation => "conversation",
        }
    }
    pub fn parse(s: &str) -> Option<Scope> {
        Self::ALL.into_iter().find(|x| x.label() == s)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Label {
    Good,
    Bad,
}

impl Label {
    pub fn label(self) -> &'static str {
        match self {
            Label::Good => "good",
            Label::Bad => "bad",
        }
    }
    pub fn parse(s: &str) -> Option<Label> {
        match s {
            "good" => Some(Label::Good),
            "bad" => Some(Label::Bad),
            _ => None,
        }
    }
}

/// Which model produced something, with the hashes that pin it.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ModelRef {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer_sha256: Option<String>,
}

fn is_false(b: &bool) -> bool {
    !*b
}

/// The Cart-LoRA (LNLR) adapter a text was generated under, beside the `ModelRef` of the
/// base model. Absent everywhere for the base model alone, so a record without an adapter
/// is written exactly as it was before records carried one.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdapterRef {
    /// The adapter's name (the LNLR header's, or the file stem of a state dict).
    pub name: String,
    /// SHA-256 of the adapter file: 64 hex digits. With `from_log`, as many as the log
    /// line held (12 in sessions saved before the line carried the whole hash).
    pub sha256: String,
    /// `lnlr` (an LNLR v1 image) or `safetensors` (a LoRA state dict). Absent with `from_log`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// How the matrices were stored: `fp32`, `int8` or `q4_0` (`lora::WeightFmt::label`).
    pub weight_fmt: String,
    /// The runtime intensity the text was generated at, `[0, 2]` (0 is the base model).
    pub scale: f32,
    /// Whether the PyTorch reference was compared with such a run when the record was
    /// written (`chat::reference_checked`: FP32 matrices at intensity 1 or 0). False for an
    /// INT8 / Q4_0 payload and for any other intensity.
    pub reference_checked: bool,
    /// The adapter was not in memory when the flag was made: these fields were read back
    /// from the turn's `#N adapter: …` log line, all that a session file keeps of it.
    #[serde(default, skip_serializing_if = "is_false")]
    pub from_log: bool,
}

impl AdapterRef {
    /// The adapter of a run, as the engine reported it.
    pub fn of_run(a: &AdapterRun) -> Self {
        Self { name: a.name.clone(), sha256: a.sha256.clone(), source: Some(a.source.clone()), weight_fmt: a.weight_fmt.label().to_string(), scale: a.scale, reference_checked: crate::chat::reference_checked(a.weight_fmt, a.scale).0, from_log: false }
    }

    /// Two refs name the same adapter at the same intensity.
    pub fn same_run(&self, other: &AdapterRef) -> bool {
        self.sha256 == other.sha256 && self.weight_fmt == other.weight_fmt && self.scale.to_bits() == other.scale.to_bits() && self.name == other.name
    }
}

/// The adapter a turn's log lines name (`chat::adapter_log_line`), for a turn that no
/// longer has its `TurnCapture::adapter`: one restored from a session file, whose format
/// has no adapter field. The last such line counts. An unknown payload format is kept as
/// written and is not reference-checked.
pub fn adapter_from_log(events: &[String]) -> Option<AdapterRef> {
    let (name, fmt, scale, sha256) = events.iter().rev().find_map(|l| crate::chat::parse_adapter_log_line(l))?;
    let known = [crate::lora::WeightFmt::Fp32, crate::lora::WeightFmt::Int8, crate::lora::WeightFmt::Q4_0].into_iter().find(|f| f.label() == fmt);
    let reference_checked = known.map(|f| crate::chat::reference_checked(f, scale).0).unwrap_or(false);
    Some(AdapterRef { name, sha256, source: None, weight_fmt: fmt, scale, reference_checked, from_log: true })
}

/// The judgement itself, common to every kind of flag.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Verdict {
    pub label: Label,
    /// Free-form tags such as `off_voice`, `hallucinated_memory`, `tag_error`, `loop`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    /// 1 (worst) to 5 (best). Scales the SFT weight of a good reply.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rating: Option<f64>,
    /// What the reply should have been, written by the user. With it, a bad reply becomes
    /// a preference pair (this = chosen, the model's reply = rejected).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub corrected_reply: Option<String>,
}

impl Verdict {
    pub fn new(label: Label) -> Self {
        Self { label, tags: Vec::new(), note: None, rating: None, corrected_reply: None }
    }

    /// Tidies what a form or a caller passed: tags trimmed, de-duplicated and without
    /// blanks; a blank note or correction means none; the rating is kept inside 1..=5.
    pub fn normalised(mut self) -> Self {
        let mut tags: Vec<String> = Vec::new();
        for t in self.tags.iter().map(|t| t.trim()).filter(|t| !t.is_empty()) {
            if !tags.iter().any(|x| x == t) {
                tags.push(t.to_string());
            }
        }
        self.tags = tags;
        self.note = self.note.map(|n| n.trim().to_string()).filter(|n| !n.is_empty());
        self.corrected_reply = self.corrected_reply.filter(|c| !c.trim().is_empty());
        self.rating = self.rating.filter(|r| r.is_finite()).map(|r| r.clamp(1.0, 5.0));
        self
    }
}

/// Splits a tag list as typed: commas or spaces between tags.
pub fn parse_tags(s: &str) -> Vec<String> {
    s.split(|c: char| c == ',' || c.is_whitespace()).map(str::trim).filter(|t| !t.is_empty()).map(str::to_string).collect()
}

/// A request to flag part of a chat. Serde, so the CLI and MCP pass it through unchanged.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatFlagRequest {
    pub scope: Scope,
    /// Turn index for `reply` scope; the last turn when left out. Ignored otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn: Option<usize>,
    #[serde(flatten)]
    pub verdict: Verdict,
    /// `tui`, `mcp` or `cli`.
    #[serde(default)]
    pub source: String,
    /// Overrides the model recorded on the turns (to add hashes the turn did not have).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<ModelRef>,
}

/// One turn inside a flag record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TurnRecord {
    /// Index in the conversation log.
    pub index: usize,
    pub user: String,
    /// The reply as emitted, tags and stray control tokens included, no closing `<|end|>`.
    pub raw: String,
    /// What the N64 would show.
    pub visible: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mood: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop: Option<String>,
    /// The composer refused this turn; it has no reply and was never history.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notice: Option<String>,
    /// Typed in as Lain's reply (`Ctrl-Y`, script): nothing was generated.
    #[serde(default)]
    pub scripted: bool,
    /// This turn was in the model's context for the latest prompt of the conversation.
    pub in_context: bool,
    /// The prompt as fed, as text, without the leading `<|bos|>`: it ends with `<|lain|>`
    /// followed by the prefill, if any. `encode(prompt, bos=true)` gives `prompt_ids`.
    pub prompt: String,
    pub prompt_ids: Vec<u32>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub prefill: String,
    /// Generated tokens in order: id, piece, logprob, entropy, rank.
    #[serde(default)]
    pub tokens: Vec<TokenFile>,
    /// Model, quant, MoE top-k, temperature, top-p, max new tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run: Option<RunFile>,
    /// The Cart-LoRA adapter the reply was generated under; absent for the base model, a
    /// scripted turn and a refused one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter: Option<AdapterRef>,
    /// The distinct adapters of the earlier replies this turn's prompt holds (its history),
    /// in order of first use, whether or not those turns are in the record. Absent when
    /// none of them ran under an adapter.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub history_adapters: Vec<AdapterRef>,
    /// Counts, seed, timing, context use (`TurnStats`).
    pub stats: TurnStatsFile,
    /// The memory card injected for this turn (empty when off or dropped).
    #[serde(default)]
    pub card: String,
    #[serde(default)]
    pub card_dropped: bool,
    pub turns_in_context: usize,
    pub turns_dropped: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub folded: Option<[usize; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub config: Option<ConfigSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_before: Option<MemoryFile>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_after: Option<MemoryFile>,
    /// What the heuristics and the tags of this turn did.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub events: Vec<String>,
    /// `chat::gates::assess_reply`: validator codes, cartridge view, slop, loops.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assessment: Option<ReplyAssessment>,
    /// `rl::reward::score` with its component breakdown and critique.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reward: Option<Reward>,
}

impl TurnRecord {
    /// How many earlier replies the prompt of this turn holds: `turns_in_context`, or under
    /// a fold (which cuts history) the Lain turns that are actually in the prompt.
    pub fn held_replies(&self) -> usize {
        let mut held = self.turns_in_context;
        if self.folded.is_some() {
            held = held.min(prompt_before_reply(&self.prompt, &self.prefill).matches("<|lain|>").count().saturating_sub(1));
        }
        held
    }
}

/// A one-off generation (the playground), or one slot of an arena run.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct GenerationRecord {
    pub model: ModelRef,
    /// The Cart-LoRA adapter the output was generated under; absent for the base model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter: Option<AdapterRef>,
    /// `FP32` / `N64-QAT`.
    #[serde(default)]
    pub quant: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<usize>,
    pub temperature: f32,
    pub top_p: f32,
    pub max_new: usize,
    pub seed: u64,
    /// The prompt text, without `<|bos|>`.
    pub prompt: String,
    #[serde(default)]
    pub prompt_ids: Vec<u32>,
    pub output: String,
    #[serde(default)]
    pub tokens: Vec<TokenFile>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop: Option<String>,
    #[serde(default)]
    pub tok_per_s: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assessment: Option<ReplyAssessment>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reward: Option<Reward>,
}

/// One preference of an arena pick: indices into `ArenaRecord::slots`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Preference {
    pub chosen: usize,
    pub rejected: usize,
}

/// Several models on one prompt and seed, with the user's pick.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArenaRecord {
    pub slots: Vec<GenerationRecord>,
    pub winner: usize,
    /// The winner against each other slot.
    pub preferences: Vec<Preference>,
}

/// A request to flag a one-off generation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerationFlagRequest {
    pub generation: GenerationRecord,
    #[serde(flatten)]
    pub verdict: Verdict,
    #[serde(default)]
    pub source: String,
}

/// A request to record an arena pick.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArenaFlagRequest {
    pub slots: Vec<GenerationRecord>,
    pub winner: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    #[serde(default)]
    pub source: String,
}

/// One line of the ledger.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlagRecord {
    pub schema: String,
    /// 16 hex digits: a hash of the record's content and creation time.
    pub id: String,
    pub tool: String,
    pub created_utc: String,
    /// `tui`, `mcp` or `cli`.
    pub source: String,
    /// `chat`, `generation` or `arena`.
    pub kind: String,
    /// Chat flags only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope: Option<Scope>,
    #[serde(flatten)]
    pub verdict: Verdict,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<ModelRef>,
    /// The adapter the flagged text ran under, beside `model`: the target reply's (chat),
    /// the generation's, the winning slot's (arena). Absent when that was the base model;
    /// other turns and slots of the record carry their own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter: Option<AdapterRef>,
    /// Chat: index into `turns` of the reply the flag is about (the flagged reply for
    /// `reply`, the latest reply for `window` and `conversation`). A correction applies to it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<usize>,
    /// Chat: the content of the system turn of the latest prompt, as fed (free text and
    /// card), when there was one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_turn: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub turns: Vec<TurnRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generation: Option<GenerationRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arena: Option<ArenaRecord>,
    /// `conversation` scope: the whole session, replayable with `Conversation::from_session`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session: Option<SessionFile>,
}

fn tool() -> String {
    format!("lain-eval-tui {}", env!("CARGO_PKG_VERSION"))
}

pub use crate::hash::sha256_hex;
/// SHA-256 of a file, remembered for the life of the process (keyed by path, size and
/// modification time), so flagging does not re-hash the weights every time.
pub use crate::hash::sha256_file_cached as sha256_cached;

/// SHA-256 of a file, streamed. `None` when it cannot be read.
pub fn sha256_file(path: &Path) -> Option<String> {
    crate::hash::sha256_file(path).ok()
}

/// A model with its hashes: `<model_dir>/model.safetensors` and the tokenizer file.
pub fn model_ref(id: &str, model_dir: &Path, tokenizer: &Path) -> ModelRef {
    ModelRef { id: id.to_string(), weights_sha256: sha256_cached(&model_dir.join("model.safetensors")), tokenizer_sha256: sha256_cached(tokenizer) }
}

/// What a generation run produced, as the engine reports it.
pub struct GenerationInput<'a> {
    pub model: ModelRef,
    /// The adapter the run was under (`None`: the base model).
    pub adapter: Option<&'a AdapterRun>,
    /// `QuantMode::label()`.
    pub quant: &'a str,
    pub top_k: Option<usize>,
    pub temperature: f32,
    pub top_p: f32,
    pub max_new: usize,
    pub seed: u64,
    /// The prompt as fed (`<|bos|>` first).
    pub prompt_ids: &'a [u32],
    /// Every generated token, in order.
    pub tokens: &'a [crate::sample::TokenStat],
    /// Tokens that end the output and are not part of it (`GenParams::stop`).
    pub stop_ids: &'a [u32],
    /// `token:<id>`, `max_tokens`, `context_full` or `cancelled` (`chat::session::stop_label`).
    pub stop: Option<String>,
    pub tok_per_s: f64,
}

/// Builds the record of a one-off generation. A stop token ends the output and is left out
/// of it, as in chat turns.
pub fn generation_record(tok: &Tokenizer, g: &GenerationInput) -> GenerationRecord {
    let mut bytes: Vec<u8> = Vec::new();
    let mut tokens = Vec::new();
    for s in g.tokens.iter().filter(|s| !g.stop_ids.contains(&s.id)) {
        let piece = tok.decode_token(None, s.id);
        bytes.extend_from_slice(piece);
        tokens.push(TokenFile { id: s.id, piece: String::from_utf8_lossy(piece).into_owned(), logprob: s.logprob, entropy: s.entropy, rank: s.rank });
    }
    GenerationRecord {
        model: g.model.clone(),
        adapter: g.adapter.map(AdapterRef::of_run),
        quant: g.quant.to_string(),
        top_k: g.top_k,
        temperature: g.temperature,
        top_p: g.top_p,
        max_new: g.max_new,
        seed: g.seed,
        prompt: prompt_text(tok, g.prompt_ids),
        prompt_ids: g.prompt_ids.to_vec(),
        output: String::from_utf8_lossy(&bytes).into_owned(),
        tokens,
        stop: g.stop.clone(),
        tok_per_s: (g.tok_per_s * 1e9).round() / 1e9,
        assessment: None,
        reward: None,
    }
}

/// The key that identifies a context across flags: a hash of the prompt text. Two replies
/// to the same prompt (a regenerate) share it.
pub fn context_key(prompt: &str) -> String {
    sha256_hex(prompt.as_bytes())[..16].to_string()
}

fn seal(mut rec: FlagRecord) -> FlagRecord {
    rec.id = String::new();
    let body = serde_json::to_vec(&rec).unwrap_or_default();
    rec.id = sha256_hex(&body)[..16].to_string();
    rec
}

fn prompt_text(tok: &Tokenizer, ids: &[u32]) -> String {
    let text = tok.decode(ids);
    text.strip_prefix("<|bos|>").map(str::to_string).unwrap_or(text)
}

/// The prompt a reply continues, cut where the reply (including any prefill) starts.
pub fn prompt_before_reply<'a>(prompt: &'a str, prefill: &str) -> &'a str {
    if !prefill.is_empty() {
        if let Some(p) = prompt.strip_suffix(prefill) {
            return p;
        }
    }
    prompt
}

fn assess(prompt: &str, reply: &str, ids: Option<&[u32]>, hit_cap: bool, mean_logprob: Option<f64>, sim_tools: bool) -> (ReplyAssessment, Reward) {
    let ctx = crate::rl::Context { key: context_key(prompt), prompt: prompt.to_string(), ..Default::default() };
    let facts = ReplyFacts { ids, hit_cap, judge_avg_logprob: None, policy_avg_logprob: mean_logprob };
    let spec = RewardSpec { sim_tools, ..Default::default() };
    let (r, a) = reward::score(&ctx, reply, &facts, &spec);
    (a, r)
}

/// The adapter a turn's reply was generated under. A scripted or refused turn generated
/// nothing; a turn restored from a session file has only its log line left.
fn turn_adapter(t: &Turn) -> Option<AdapterRef> {
    if t.stop == Some(Stop::Scripted) || t.notice.is_some() {
        return None;
    }
    t.capture.adapter.as_ref().map(AdapterRef::of_run).or_else(|| adapter_from_log(&t.capture.events))
}

/// The distinct adapters of the replies the prompt of `rec` holds: the composer feeds the
/// last `held_replies` answered turns before it.
fn history_adapters(conv: &Conversation, rec: &TurnRecord) -> Vec<AdapterRef> {
    if rec.notice.is_some() || rec.prompt_ids.is_empty() {
        return Vec::new();
    }
    let before: Vec<&Turn> = conv.turns[..rec.index.min(conv.turns.len())].iter().filter(|t| t.notice.is_none()).collect();
    let mut out: Vec<AdapterRef> = Vec::new();
    for t in &before[before.len().saturating_sub(rec.held_replies())..] {
        if let Some(a) = turn_adapter(t) {
            if !out.iter().any(|x| x.same_run(&a)) {
                out.push(a);
            }
        }
    }
    out
}

fn turn_record(tok: &Tokenizer, index: usize, t: &Turn, in_context: bool, model: Option<&ModelRef>) -> TurnRecord {
    let cap = CaptureFile::from_capture(&t.capture);
    let prompt = prompt_text(tok, &t.capture.prompt_ids);
    let scripted = t.stop == Some(Stop::Scripted);
    let mut run = cap.run.clone();
    if let (Some(r), Some(m)) = (run.as_mut(), model) {
        if !m.id.is_empty() {
            r.model_id = m.id.clone();
        }
        r.weights_sha256 = r.weights_sha256.take().or_else(|| m.weights_sha256.clone());
        r.tokenizer_sha256 = r.tokenizer_sha256.take().or_else(|| m.tokenizer_sha256.clone());
    }
    let (assessment, reward) = if t.notice.is_some() || t.capture.prompt_ids.is_empty() {
        (None, None)
    } else {
        let ids: Vec<u32> = t.capture.tokens.iter().map(|x| x.id).collect();
        let sim_tools = t.capture.config.as_ref().map(|c| c.sim_tools).unwrap_or(true);
        let mean_lp = (!ids.is_empty()).then(|| t.stats.mean_logprob());
        let before = prompt_before_reply(&prompt, &t.capture.prefill).to_string();
        let (a, r) = assess(&before, &t.raw, (!ids.is_empty()).then_some(&ids[..]), t.stop == Some(Stop::MaxTokens), mean_lp, sim_tools);
        (Some(a), Some(r))
    };
    TurnRecord {
        index,
        user: t.user.clone(),
        raw: t.raw.clone(),
        visible: t.visible.clone(),
        mood: t.mood.map(|m| crate::agent::MOODS[m.min(crate::agent::MOODS.len() - 1)].to_string()),
        stop: t.stop.map(crate::chat::session::stop_label),
        notice: t.notice.clone(),
        scripted,
        in_context,
        prompt,
        prompt_ids: t.capture.prompt_ids.clone(),
        prefill: t.capture.prefill.clone(),
        tokens: cap.tokens,
        run,
        adapter: turn_adapter(t),
        history_adapters: Vec::new(),
        stats: TurnStatsFile::from_stats(&t.stats),
        card: t.card.clone(),
        card_dropped: t.card_dropped,
        turns_in_context: t.turns_in_context,
        turns_dropped: t.turns_dropped,
        folded: t.folded.map(|(a, b)| [a, b]),
        config: cap.config,
        memory_before: cap.memory_before,
        memory_after: cap.memory_after,
        events: t.capture.events.clone(),
        assessment,
        reward,
    }
}

/// Indices of the turns that were in the model's context for the latest prompt: the last
/// `turns_in_context` answered turns before the latest turn, and that turn itself. When the
/// prompt was folded (`stream` with all history), only the turns whose whole text survived
/// the cut count: a turn cut in half was not in the context as a turn.
pub fn window_indices(conv: &Conversation, tok: &Tokenizer) -> Vec<usize> {
    let Some(last) = conv.turns.iter().rposition(|t| t.notice.is_none()) else { return Vec::new() };
    let n = conv.turns[last].turns_in_context;
    let mut before: Vec<usize> = (0..last).filter(|&i| conv.turns[i].notice.is_none()).collect();
    let keep = before.len().saturating_sub(n);
    before.drain(..keep);
    if conv.turns[last].folded.is_some() {
        let fed = tok.decode(&conv.turns[last].capture.prompt_ids);
        // newest first: the fold keeps a tail, so membership ends at the first turn cut
        let mut whole = 0;
        let mut end = fed.len();
        for &i in before.iter().rev() {
            let t = &conv.turns[i];
            let text = format!("<|user|>{}<|end|>\n<|lain|>{}<|end|>\n", t.user, t.raw);
            match fed[..end].rfind(&text) {
                Some(at) => {
                    whole += 1;
                    end = at;
                }
                None => break,
            }
        }
        let cut = before.len() - whole;
        before.drain(..cut);
    }
    before.push(last);
    before
}

/// The content of the system turn of a prompt, as fed (`<|sys|>…<|end|>` at its head).
pub fn system_turn_of(prompt: &str) -> Option<String> {
    let rest = prompt.strip_prefix("<|bos|>").unwrap_or(prompt).strip_prefix("<|sys|>")?;
    rest.find("<|end|>").map(|e| rest[..e].to_string())
}

/// Builds the record for a chat flag. The conversation must be idle (no open turn). Nothing
/// is written: append the result to a `Ledger`.
pub fn flag_chat(conv: &Conversation, tok: &Tokenizer, req: &ChatFlagRequest) -> Result<FlagRecord, String> {
    if conv.busy() {
        return Err("a reply is still being generated; stop it or wait before flagging".into());
    }
    if conv.turns.is_empty() {
        return Err("nothing to flag: the conversation has no turns".into());
    }
    let window = window_indices(conv, tok);
    let last = *window.last().ok_or_else(|| "nothing to flag: no turn has a reply".to_string())?;
    let (indices, target_turn): (Vec<usize>, usize) = match req.scope {
        Scope::Reply => {
            let i = req.turn.unwrap_or(last);
            let t = conv.turns.get(i).ok_or_else(|| format!("turn {i} does not exist ({} turns)", conv.turns.len()))?;
            if t.notice.is_some() {
                return Err(format!("turn {i} was refused by the composer and has no reply"));
            }
            (vec![i], i)
        }
        Scope::Window => (window.clone(), last),
        Scope::Conversation => ((0..conv.turns.len()).collect(), last),
    };
    let model = req.model.clone().or_else(|| {
        conv.turns[target_turn].capture.run.as_ref().map(|r| ModelRef { id: r.model_id.clone(), weights_sha256: r.weights_sha256.clone(), tokenizer_sha256: r.tokenizer_sha256.clone() })
    });
    let mut turns: Vec<TurnRecord> = indices.iter().map(|&i| turn_record(tok, i, &conv.turns[i], window.contains(&i), model.as_ref())).collect();
    for t in turns.iter_mut() {
        t.history_adapters = history_adapters(conv, t);
    }
    let target = indices.iter().position(|&i| i == target_turn);
    let adapter = target.and_then(|i| turns[i].adapter.clone());
    // a fold cuts the system turn away (only its first tokens stay, as sinks)
    let system_turn = if conv.turns[last].folded.is_some() { None } else { system_turn_of(&prompt_text(tok, &conv.turns[last].capture.prompt_ids)) };
    let session = match req.scope {
        Scope::Conversation => Some(conv.to_session()?),
        _ => None,
    };
    Ok(seal(FlagRecord {
        schema: SCHEMA.to_string(),
        id: String::new(),
        tool: tool(),
        created_utc: crate::eval::utc_now().0,
        source: req.source.clone(),
        kind: "chat".into(),
        scope: Some(req.scope),
        verdict: req.verdict.clone().normalised(),
        model,
        adapter,
        target,
        system_turn,
        turns,
        generation: None,
        arena: None,
        session,
    }))
}

fn finish_generation(mut g: GenerationRecord) -> GenerationRecord {
    if g.assessment.is_none() || g.reward.is_none() {
        let ids: Vec<u32> = g.tokens.iter().map(|t| t.id).collect();
        let mean = (!g.tokens.is_empty()).then(|| g.tokens.iter().map(|t| t.logprob as f64).sum::<f64>() / g.tokens.len() as f64);
        let hit_cap = g.stop.as_deref() == Some("max tokens") || g.stop.as_deref() == Some("max_tokens");
        let (a, r) = assess(&g.prompt, &g.output, (!ids.is_empty()).then_some(&ids[..]), hit_cap, mean, true);
        g.assessment = Some(a);
        g.reward = Some(r);
    }
    g
}

/// Builds the record for a one-off generation (the playground, or `generate` over MCP).
pub fn flag_generation(req: &GenerationFlagRequest) -> FlagRecord {
    let g = finish_generation(req.generation.clone());
    seal(FlagRecord {
        schema: SCHEMA.to_string(),
        id: String::new(),
        tool: tool(),
        created_utc: crate::eval::utc_now().0,
        source: req.source.clone(),
        kind: "generation".into(),
        scope: None,
        verdict: req.verdict.clone().normalised(),
        model: Some(g.model.clone()),
        adapter: g.adapter.clone(),
        target: None,
        system_turn: None,
        turns: Vec::new(),
        generation: Some(g),
        arena: None,
        session: None,
    })
}

/// Builds the record for an arena pick: the winner is preferred over every other slot.
pub fn flag_arena(req: &ArenaFlagRequest) -> Result<FlagRecord, String> {
    if req.slots.len() < 2 {
        return Err("an arena pick needs at least two slots".into());
    }
    if req.winner >= req.slots.len() {
        return Err(format!("winner {} is not one of the {} slots", req.winner, req.slots.len()));
    }
    let slots: Vec<GenerationRecord> = req.slots.iter().cloned().map(finish_generation).collect();
    let preferences = (0..slots.len()).filter(|&i| i != req.winner).map(|i| Preference { chosen: req.winner, rejected: i }).collect();
    Ok(seal(FlagRecord {
        schema: SCHEMA.to_string(),
        id: String::new(),
        tool: tool(),
        created_utc: crate::eval::utc_now().0,
        source: req.source.clone(),
        kind: "arena".into(),
        scope: None,
        verdict: Verdict { label: Label::Good, tags: req.tags.clone(), note: req.note.clone(), rating: None, corrected_reply: None }.normalised(),
        model: Some(slots[req.winner].model.clone()),
        adapter: slots[req.winner].adapter.clone(),
        target: None,
        system_turn: None,
        turns: Vec::new(),
        generation: None,
        arena: Some(ArenaRecord { slots, winner: req.winner, preferences }),
        session: None,
    }))
}

// ---- the ledger --------------------------------------------------------------------------

/// Counts kept beside the ledger.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Manifest {
    pub schema: String,
    pub tool: String,
    pub updated_utc: String,
    pub records: usize,
    pub by_kind: BTreeMap<String, usize>,
    pub by_label: BTreeMap<String, usize>,
    pub by_scope: BTreeMap<String, usize>,
}

/// What reading a ledger found.
#[derive(Debug, Clone, Default)]
pub struct Loaded {
    pub records: Vec<FlagRecord>,
    /// Lines that did not parse and were skipped: a torn last line after an interrupted
    /// write, or anything else that is not a record.
    pub skipped: usize,
}

/// A directory holding `flags.jsonl` (one record per line, append-only) and
/// `manifest.json` (counts, rewritten by write-then-rename after each append).
#[derive(Debug, Clone)]
pub struct Ledger {
    dir: PathBuf,
}

fn write_atomic(path: &Path, body: &[u8]) -> Result<(), String> {
    let tmp = path.with_extension(format!("{}.tmp", path.extension().and_then(|e| e.to_str()).unwrap_or("out")));
    {
        let mut f = std::fs::File::create(&tmp).map_err(|e| format!("writing {}: {e}", tmp.display()))?;
        f.write_all(body).map_err(|e| format!("writing {}: {e}", tmp.display()))?;
        let _ = f.sync_all();
    }
    std::fs::rename(&tmp, path).map_err(|e| format!("renaming to {}: {e}", path.display()))
}

impl Ledger {
    /// Opens (creating the directory if needed) a ledger.
    pub fn open(dir: &Path) -> Result<Ledger, String> {
        std::fs::create_dir_all(dir).map_err(|e| format!("creating {}: {e}", dir.display()))?;
        Ok(Ledger { dir: dir.to_path_buf() })
    }

    /// A ledger at `dir` without touching the disk: for reading one that may not exist yet.
    pub fn at(dir: &Path) -> Ledger {
        Ledger { dir: dir.to_path_buf() }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Records in the ledger, from the manifest when there is one (no directory is created).
    pub fn count(&self) -> usize {
        match self.manifest() {
            Some(m) => m.records,
            None => self.load().map(|l| l.records.len()).unwrap_or(0),
        }
    }

    pub fn path(&self) -> PathBuf {
        self.dir.join(LEDGER_FILE)
    }

    /// Appends one record: a torn tail left by an interrupted write is cut off first, the
    /// line is written and synced, then the manifest is rewritten.
    pub fn append(&self, rec: &FlagRecord) -> Result<(), String> {
        let path = self.path();
        let mut line = serde_json::to_string(rec).map_err(|e| format!("encoding the flag: {e}"))?;
        line.push('\n');
        let mut f = std::fs::OpenOptions::new().create(true).read(true).append(true).open(&path).map_err(|e| format!("opening {}: {e}", path.display()))?;
        let len = f.metadata().map(|m| m.len()).unwrap_or(0);
        if len > 0 {
            // does the file end in a newline? if not, the last write was interrupted
            let mut last = [0u8; 1];
            f.seek(SeekFrom::Start(len - 1)).map_err(|e| e.to_string())?;
            f.read_exact(&mut last).map_err(|e| e.to_string())?;
            if last[0] != b'\n' {
                let mut all = Vec::new();
                f.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
                f.read_to_end(&mut all).map_err(|e| e.to_string())?;
                let keep = all.iter().rposition(|&b| b == b'\n').map(|p| p + 1).unwrap_or(0);
                f.set_len(keep as u64).map_err(|e| format!("repairing {}: {e}", path.display()))?;
            }
        }
        // one write: two processes appending to the same ledger cannot interleave a line
        f.write_all(line.as_bytes()).map_err(|e| format!("appending to {}: {e}", path.display()))?;
        f.sync_all().map_err(|e| format!("syncing {}: {e}", path.display()))?;
        self.write_manifest()
    }

    /// Every record in the ledger. Unparseable lines are skipped and counted.
    pub fn load(&self) -> Result<Loaded, String> {
        let path = self.path();
        if !path.is_file() {
            return Ok(Loaded::default());
        }
        // bytes, not text: a write cut inside a multi-byte character must not fail the load
        let raw = std::fs::read(&path).map_err(|e| format!("reading {}: {e}", path.display()))?;
        let mut out = Loaded::default();
        for line in raw.split(|&b| b == b'\n') {
            if line.iter().all(|b| b.is_ascii_whitespace()) {
                continue;
            }
            match serde_json::from_slice::<FlagRecord>(line) {
                Ok(r) if r.schema == SCHEMA => out.records.push(r),
                _ => out.skipped += 1,
            }
        }
        Ok(out)
    }

    fn write_manifest(&self) -> Result<(), String> {
        let loaded = self.load()?;
        let mut m = Manifest { schema: LEDGER_SCHEMA.to_string(), tool: tool(), updated_utc: crate::eval::utc_now().0, records: loaded.records.len(), ..Default::default() };
        for r in &loaded.records {
            *m.by_kind.entry(r.kind.clone()).or_default() += 1;
            *m.by_label.entry(r.verdict.label.label().to_string()).or_default() += 1;
            if let Some(s) = r.scope {
                *m.by_scope.entry(s.label().to_string()).or_default() += 1;
            }
        }
        let body = serde_json::to_vec_pretty(&m).map_err(|e| e.to_string())?;
        write_atomic(&self.dir.join(MANIFEST_FILE), &body)
    }

    pub fn manifest(&self) -> Option<Manifest> {
        serde_json::from_str(&std::fs::read_to_string(self.dir.join(MANIFEST_FILE)).ok()?).ok()
    }
}

/// One row of `list`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlagSummary {
    pub id: String,
    pub created_utc: String,
    pub source: String,
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope: Option<Scope>,
    pub label: Label,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    pub corrected: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// The name of the record's `adapter`, when the flagged text ran under one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter: Option<String>,
    pub turns: usize,
    /// The start of the flagged text.
    pub preview: String,
}

/// A filter for `list`: every field that is set must match.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ListFilter {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<Label>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope: Option<Scope>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tag: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ListReport {
    pub schema: String,
    pub ledger: PathBuf,
    pub records: usize,
    pub skipped_lines: usize,
    pub flags: Vec<FlagSummary>,
}

fn preview(s: &str) -> String {
    let flat: String = s.chars().map(|c| if c == '\n' { ' ' } else { c }).collect();
    flat.chars().take(72).collect()
}

pub fn summarize(r: &FlagRecord) -> FlagSummary {
    let text = match r.kind.as_str() {
        "chat" => r.target.and_then(|i| r.turns.get(i)).map(|t| t.visible.clone()).unwrap_or_default(),
        "generation" => r.generation.as_ref().map(|g| g.output.clone()).unwrap_or_default(),
        _ => r.arena.as_ref().and_then(|a| a.slots.get(a.winner)).map(|g| g.output.clone()).unwrap_or_default(),
    };
    FlagSummary {
        id: r.id.clone(),
        created_utc: r.created_utc.clone(),
        source: r.source.clone(),
        kind: r.kind.clone(),
        scope: r.scope,
        label: r.verdict.label,
        tags: r.verdict.tags.clone(),
        note: r.verdict.note.clone(),
        corrected: r.verdict.corrected_reply.is_some(),
        model: r.model.as_ref().map(|m| m.id.clone()),
        adapter: r.adapter.as_ref().map(|a| a.name.clone()),
        turns: r.turns.len(),
        preview: preview(&text),
    }
}

/// The flags of a ledger, oldest first, filtered.
pub fn list(dir: &Path, filter: &ListFilter) -> Result<ListReport, String> {
    let ledger = Ledger { dir: dir.to_path_buf() };
    let loaded = ledger.load()?;
    let flags = loaded
        .records
        .iter()
        .filter(|r| filter.kind.as_ref().map(|k| &r.kind == k).unwrap_or(true))
        .filter(|r| filter.label.map(|l| r.verdict.label == l).unwrap_or(true))
        .filter(|r| filter.scope.map(|s| r.scope == Some(s)).unwrap_or(true))
        .filter(|r| filter.model.as_ref().map(|m| r.model.as_ref().map(|x| &x.id == m).unwrap_or(false)).unwrap_or(true))
        .filter(|r| filter.tag.as_ref().map(|t| r.verdict.tags.contains(t)).unwrap_or(true))
        .map(summarize)
        .collect();
    Ok(ListReport { schema: "lain-eval/flag-list/v1".into(), ledger: ledger.path(), records: loaded.records.len(), skipped_lines: loaded.skipped, flags })
}

/// What appending a flag returns: where it went and a summary of it. This, not the whole
/// record, is what an op hands back to its caller.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlagReceipt {
    pub schema: String,
    /// The ledger file the record was appended to.
    pub ledger: PathBuf,
    /// Records in the ledger after the append.
    pub records: usize,
    pub flag: FlagSummary,
}

/// Appends a record to the ledger in `dir` (created if needed).
pub fn record_to(dir: &Path, rec: &FlagRecord) -> Result<FlagReceipt, String> {
    let ledger = Ledger::open(dir)?;
    ledger.append(rec)?;
    let records = ledger.manifest().map(|m| m.records).unwrap_or(0);
    Ok(FlagReceipt { schema: "lain-eval/flag-receipt/v1".into(), ledger: ledger.path(), records, flag: summarize(rec) })
}

/// Builds a chat flag and appends it: what `chat_flag` over MCP does.
pub fn flag_chat_to(dir: &Path, conv: &Conversation, tok: &Tokenizer, req: &ChatFlagRequest) -> Result<FlagReceipt, String> {
    record_to(dir, &flag_chat(conv, tok, req)?)
}

/// Flags a saved session: loads it as a conversation and flags that. What a caller that
/// holds only a session file does.
pub fn flag_session(session: &SessionFile, tok: &Tokenizer, req: &ChatFlagRequest) -> Result<FlagRecord, String> {
    let conv = Conversation::from_session(session)?;
    flag_chat(&conv, tok, req)
}

/// `flag_session` from a path, appended to a ledger.
pub fn flag_session_file_to(dir: &Path, session_path: &Path, tok: &Tokenizer, req: &ChatFlagRequest) -> Result<FlagReceipt, String> {
    record_to(dir, &flag_session(&SessionFile::load(session_path)?, tok, req)?)
}

/// Builds a generation flag and appends it.
pub fn flag_generation_to(dir: &Path, req: &GenerationFlagRequest) -> Result<FlagReceipt, String> {
    record_to(dir, &flag_generation(req))
}

/// Builds an arena pick and appends it.
pub fn flag_arena_to(dir: &Path, req: &ArenaFlagRequest) -> Result<FlagReceipt, String> {
    record_to(dir, &flag_arena(req)?)
}

/// One record by id (a unique prefix is enough).
pub fn get(dir: &Path, id: &str) -> Result<FlagRecord, String> {
    let loaded = Ledger { dir: dir.to_path_buf() }.load()?;
    let mut hits = loaded.records.into_iter().filter(|r| !id.is_empty() && r.id.starts_with(id));
    match (hits.next(), hits.next()) {
        (Some(r), None) => Ok(r),
        (Some(_), Some(_)) => Err(format!("flag id {id:?} matches more than one record")),
        _ => Err(format!("no flag with id {id:?}")),
    }
}

/// How to run a logged turn again, from the record alone: `chat::run_turn` with these
/// parameters, the turn's `prompt_ids` and an empty KV session samples the same tokens.
/// `Err` for a turn that was not generated (scripted, refused) or lacks its run settings.
pub fn replay_params(t: &TurnRecord) -> Result<crate::chat::RunParams, String> {
    if t.scripted || t.notice.is_some() {
        return Err("the turn was not generated by a model".into());
    }
    let run = t.run.as_ref().ok_or_else(|| "the turn has no run settings (model, quant, sampling)".to_string())?;
    let cfg = t.config.as_ref().ok_or_else(|| "the turn has no chat configuration".to_string())?;
    let quant = match run.quant.as_str() {
        "FP32" => crate::model::QuantMode::FP32,
        "N64-QAT" => crate::model::QuantMode::N64,
        other => return Err(format!("quant {other:?}: expected FP32 or N64-QAT")),
    };
    let kv_mode = cfg.kv_mode.as_deref().and_then(crate::chat::KvMode::parse).ok_or_else(|| "the turn's configuration has no KV mode".to_string())?;
    let stop = crate::chat::session::parse_stop_mode(cfg.stop.as_deref().ok_or_else(|| "the turn's configuration has no stop mode".to_string())?)?.ids();
    Ok(crate::chat::RunParams {
        quant,
        top_k: run.top_k,
        kv_mode,
        ctx_cap: cfg.ctx_cap.unwrap_or(t.stats.ctx_cap),
        max_new: run.max_new,
        stop,
        sample: crate::sample::SampleParams { temperature: run.temperature, top_p: run.top_p },
        seed: t.stats.seed,
    })
}

/// Tags the automatic assessment suggests for a reply, to pre-fill a flag.
pub fn suggested_tags(a: &ReplyAssessment) -> Vec<String> {
    let mut v = Vec::new();
    if !a.tag_errors.is_empty() || !a.cartridge.leaked.is_empty() {
        v.push("tag_error".to_string());
    }
    if a.repeat_loop {
        v.push("loop".to_string());
    }
    if !a.slop.is_empty() {
        v.push("slop".to_string());
    }
    if a.role_tokens > 0 {
        v.push("role_tokens".to_string());
    }
    v
}
