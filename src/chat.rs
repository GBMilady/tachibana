//! Multi-turn Lain-at-NAVI chat: prompt composition, context / KV policy, and the Lain
//! token protocol executed against the agent memory (`agent.rs`, a port of the game's
//! `chat_memory.c`).
//!
//! What is ported and what is this tool's design:
//!
//! * **Ported** from `SeriaLLM-Experiments-LaiN64/src/chat`: the memory card and its
//!   retrieval, heuristic extraction on user turns (Path A), control-tag execution on model
//!   output (Path B) with the streaming tag filter, the extractive episode added at the end
//!   of a turn, the reply budget (`<= ctx / 2`, `>= 32`), and the three KV modes of
//!   `chat_engine.c`: `reset`, `prefix` (longest-common-prefix session reuse) and `stream`
//!   (StreamingLLM: fold an over-long prompt to 4 sink tokens + the newest tail, and roll
//!   the KV window by 8 tokens when generation reaches the context cap).
//! * **From the training format** (`tools/train`): the turn template
//!   `<|sys|>…<|end|>\n<|user|>…<|end|>\n<|lain|>…<|end|>`, with the card inside the system
//!   turn and Lain's raw replies (tags included) in the history.
//! * **This tool's design**: how many past turns go into the prompt. The shipped C composer
//!   is the plain-text TinyStories path and keeps one previous exchange; no template
//!   composer exists there yet. Here `reset` / `prefix` drop the oldest whole turns until the
//!   prompt leaves room for the reply; `stream` sends every turn and lets the fold cut it.
//!
//! Not simulated: the `chat_mood.c` keyword valence (episodes get valence 0 and there is no
//! valence-driven bond drift) and per-turn Cart-LoRA routing (`lain_lora_route_turn`: a
//! turn runs under the adapter the caller attached with `run_turn_adapted`, or none; the
//! routing rule itself is `lora::route`). `<tool:key=val>` is recorded here, but
//! `chat_memory.c` does not execute it yet and the N64 prints it verbatim.

// The chat lab: repeatable measurements on top of the conversation engine below.
pub mod budget;
pub mod gates;
pub mod scenario;
pub mod session;

use crate::agent::{Memory, TagResult, TagStream, MOODS};
use crate::config::ModelConfig;
use crate::lora::{Adapter, WeightFmt};
use crate::model::{Model, QuantMode, Session};
use crate::sample::{Rng, SampleParams, Sampler, TokenStat};
use crate::tok::{self, Tokenizer, Utf8Stream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

/// `CHAT_STREAM_SINK_TOKENS`: positions pinned at the head of a rolling window.
pub const STREAM_SINK_TOKENS: usize = 4;
/// `CHAT_STREAM_SHIFT_STRIDE`: positions dropped per roll.
pub const STREAM_SHIFT_STRIDE: usize = 8;
/// `CHAT_REPLY_MIN_ROOM`: a prompt must leave at least this many positions.
pub const REPLY_MIN_ROOM: usize = 8;
/// `CHAT_REPLY_TOKENS_MIN`.
pub const REPLY_TOKENS_MIN: usize = 32;
/// `mem_ctx[384]` in `send_prompt`.
pub const CARD_CAP: usize = 384;
/// The 32 canonical specials occupy IDs 0..32.
pub const N_SPECIALS: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvMode {
    /// Clear the KV cache every turn.
    Reset,
    /// Reuse the longest common prefix of the previous session.
    Prefix,
    /// Prefix reuse + StreamingLLM fold and rolling window.
    Stream,
}

impl KvMode {
    pub const ALL: [KvMode; 3] = [KvMode::Reset, KvMode::Prefix, KvMode::Stream];
    pub fn label(self) -> &'static str {
        match self {
            KvMode::Reset => "reset",
            KvMode::Prefix => "prefix",
            KvMode::Stream => "stream",
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|m| m.label() == s)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CardMode {
    /// `[U:Name|B:tier(a,t,p,w)|M:…|E:…]`, the form the SFT data uses.
    Verbose,
    /// `[U:Name|tier|facts|E:…]`, the compact card shipped for the 15M engine.
    Compact,
    Off,
}

impl CardMode {
    pub const ALL: [CardMode; 3] = [CardMode::Verbose, CardMode::Compact, CardMode::Off];
    pub fn label(self) -> &'static str {
        match self {
            CardMode::Verbose => "verbose",
            CardMode::Compact => "compact",
            CardMode::Off => "off",
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|m| m.label() == s)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopMode {
    /// `<|eos|>` only: what `chat_engine.c` does today (other control tokens render as nothing).
    Eos,
    /// `<|eos|>` or `<|end|>`: the reference `generate()` and `eval_lain.py`.
    EosEnd,
    /// Also stop when the model opens a turn itself (`<|sys|>`, `<|user|>`, `<|lain|>`).
    EosEndRoles,
}

impl StopMode {
    pub const ALL: [StopMode; 3] = [StopMode::EosEnd, StopMode::EosEndRoles, StopMode::Eos];
    pub fn label(self) -> &'static str {
        match self {
            StopMode::Eos => "eos",
            StopMode::EosEnd => "eos+end",
            StopMode::EosEndRoles => "eos+end+roles",
        }
    }
    pub fn ids(self) -> Vec<u32> {
        match self {
            StopMode::Eos => vec![tok::EOS],
            StopMode::EosEnd => vec![tok::EOS, tok::END],
            StopMode::EosEndRoles => vec![tok::EOS, tok::END, tok::SYS, tok::USER, tok::LAIN],
        }
    }
}

/// How many past turns the composer may put in the prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum History {
    /// The newest whole turns that fit beside the card and the reply budget.
    Fit,
    /// At most this many (0 = single-turn; 1 = the C continue mode), also fitted.
    Turns(usize),
    /// Every turn, unbudgeted. In `stream` the fold then cuts the prompt to 4 sink tokens +
    /// the newest tail, which removes the card; in the other modes this behaves as `Fit`.
    All,
}

impl History {
    pub const ALL: [History; 8] = [History::Fit, History::Turns(0), History::Turns(1), History::Turns(2), History::Turns(4), History::Turns(8), History::Turns(16), History::All];
    pub fn label(self) -> String {
        match self {
            History::Fit => "fit".into(),
            History::Turns(n) => format!("{n} turns"),
            History::All => "all (stream folds)".into(),
        }
    }
}

/// Context caps offered in the UI. The C presets are 128 / 192 / 256 / 512 / 1024, clamped
/// to the model's `seq_len`; anything above `seq_len` is a what-if the N64 runtime cannot run.
pub const CTX_PRESETS: [usize; 9] = [128, 192, 256, 512, 1024, 2048, 4096, 8192, 16384];
pub const REPLY_PRESETS: [usize; 7] = [32, 48, 64, 96, 128, 192, 256];

#[derive(Debug, Clone)]
pub struct ChatConfig {
    /// Free text placed before the card inside the system turn. The SFT data uses the card
    /// alone, so this is empty by default.
    pub system: String,
    pub card: CardMode,
    /// Include `|E:` episode recall in the card (`ep_ring_enabled`).
    pub episodes: bool,
    /// Path A: heuristic extraction on user turns.
    pub heuristics: bool,
    /// Path B: execute and strip control tags in model output.
    pub exec_tags: bool,
    /// Record `<tool:key=val>` instead of printing it (not in `chat_memory.c` yet).
    pub sim_tools: bool,
    /// Add the extractive `u:…;l:…` episode at the end of a turn that emitted no `<ep:…>`.
    pub auto_episode: bool,
    pub kv_mode: KvMode,
    pub ctx_cap: usize,
    pub reply_cap: usize,
    pub history: History,
    pub stop: StopMode,
    /// Text Lain's turn starts with (for example `<mood:`), fed as part of the prompt.
    pub prefill: String,
}

impl ChatConfig {
    pub fn for_model(cfg: &ModelConfig) -> Self {
        Self {
            system: String::new(),
            card: CardMode::Verbose,
            episodes: true,
            heuristics: true,
            exec_tags: true,
            sim_tools: true,
            auto_episode: true,
            kv_mode: KvMode::Stream,
            ctx_cap: cfg.seq_len,
            reply_cap: 128,
            history: History::Fit,
            stop: StopMode::EosEnd,
            prefill: String::new(),
        }
    }

    /// `reply_cap`, at most half the context, at least `REPLY_TOKENS_MIN`.
    pub fn reply_budget(&self) -> usize {
        self.reply_cap.min(self.ctx_cap / 2).max(REPLY_TOKENS_MIN)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stop {
    /// A stop token (its ID).
    Token(u32),
    MaxTokens,
    ContextFull,
    Cancelled,
    /// Typed in by the user as Lain's reply; nothing was generated.
    Scripted,
}

impl Stop {
    pub fn label(&self, tok: &Tokenizer) -> String {
        match self {
            Stop::Token(id) => String::from_utf8_lossy(&tok.pieces[*id as usize].text).into_owned(),
            Stop::MaxTokens => "max tokens".into(),
            Stop::ContextFull => "context full".into(),
            Stop::Cancelled => "stopped".into(),
            Stop::Scripted => "scripted".into(),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct TurnStats {
    /// Tokens in the composed prompt (after any fold).
    pub prompt_tokens: usize,
    /// Positions reused from the previous session (LCP).
    pub reused: usize,
    /// Positions that had to be computed to prime the prompt.
    pub fed: usize,
    pub generated: usize,
    /// StreamingLLM window rolls during generation.
    pub shifts: usize,
    /// KV positions in use when the turn ended.
    pub ctx_used: usize,
    pub ctx_cap: usize,
    pub prime_seconds: f64,
    pub gen_seconds: f64,
    pub sum_logprob: f64,
    pub sum_entropy: f64,
    pub seed: u64,
}

impl TurnStats {
    pub fn mean_logprob(&self) -> f64 {
        if self.generated > 0 {
            self.sum_logprob / self.generated as f64
        } else {
            0.0
        }
    }
    pub fn mean_entropy(&self) -> f64 {
        if self.generated > 0 {
            self.sum_entropy / self.generated as f64
        } else {
            0.0
        }
    }
    pub fn gen_tps(&self) -> f64 {
        if self.gen_seconds > 0.0 {
            self.generated as f64 / self.gen_seconds
        } else {
            0.0
        }
    }
}

/// One generated token as it was shown.
#[derive(Debug, Clone, PartialEq)]
pub struct TokenRecord {
    pub id: u32,
    /// The token's text (lossy UTF-8 of its bytes; control tokens as their literal).
    pub piece: String,
    /// ln p(token) under the model's T=1 distribution.
    pub logprob: f32,
    /// Entropy of that distribution, nats.
    pub entropy: f32,
    /// Rank of the token in it (0 = argmax).
    pub rank: u32,
}

/// How a turn was run. The caller knows this; the conversation does not.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RunInfo {
    pub model_id: String,
    pub weights_sha256: Option<String>,
    pub tokenizer_sha256: Option<String>,
    /// `QuantMode::label()` (`FP32`, `N64-QAT`).
    pub quant: String,
    /// MoE experts active per token; `None` for a dense model.
    pub top_k: Option<usize>,
    pub temperature: f32,
    pub top_p: f32,
    pub max_new: usize,
}

/// Why a run under an INT8 / Q4_0 payload is not reference-checked.
pub const REF_QUANT_PAYLOAD: &str = "INT8 and Q4_0 adapter payloads have no PyTorch reference (training exports from FP32 matrices): the dequantized matrices are checked against the cartridge decoder only, and their effect on the logits is only bounded (docs/lora.md).";
/// Why a run at a runtime intensity other than 1 is not reference-checked.
pub const REF_SCALED: &str = "The PyTorch reference applies alpha / rank with no runtime intensity: a run at an adapter_scale other than 1 (or 0, which is the base model bit for bit) was never compared with it.";

/// Whether a run under an adapter stored as `fmt`, at runtime intensity `scale`, is one the
/// PyTorch reference was compared with (`tests/lora.rs`: FP32 matrices at intensity 1, in
/// FP32 and in full QAT), and the reason when it is not. The one rule behind every
/// `reference_checked` an op reports and a flag record keeps.
pub fn reference_checked(fmt: WeightFmt, scale: f32) -> (bool, Option<&'static str>) {
    if fmt != WeightFmt::Fp32 {
        (false, Some(REF_QUANT_PAYLOAD))
    } else if scale != 1.0 && scale != 0.0 {
        (false, Some(REF_SCALED))
    } else {
        (true, None)
    }
}

/// The LNLR adapter a turn (or a one-off run) was computed under. Kept in memory only: the
/// session-file format (`chat::session`) has no field for it, so a saved turn does not
/// carry it (its log line does, see `Conversation::set_run_adapter`). A flag record keeps
/// it as a `flag::AdapterRef`.
#[derive(Debug, Clone, PartialEq)]
pub struct AdapterRun {
    pub name: String,
    /// The file it was loaded from.
    pub path: String,
    /// SHA-256 of that file.
    pub sha256: String,
    /// `lnlr` (an LNLR v1 image) or `safetensors` (a state dict).
    pub source: String,
    /// How the matrices were stored: an INT8 or Q4_0 payload was dequantized on load.
    pub weight_fmt: WeightFmt,
    pub rank: usize,
    pub alpha: f32,
    pub targets: Vec<String>,
    /// The runtime intensity in force (`Session::set_adapter_scale`), `[0, 2]`.
    pub scale: f32,
    /// Bytes of the LNLR payload in `weight_fmt`: what the cartridge would copy into its
    /// `lora::SCRATCH_MAX` buffer.
    pub payload_bytes: usize,
}

/// The state-change log line of a turn run under an adapter:
/// `#N adapter: <name> (<fmt>, scale <s>, sha256 <64 hex>)`.
pub fn adapter_log_line(turn: usize, a: &AdapterRun) -> String {
    format!("#{turn} adapter: {} ({}, scale {}, sha256 {})", a.name, a.weight_fmt.label(), a.scale, a.sha256)
}

/// What an `adapter_log_line` holds, read back: `(name, payload format, intensity, sha256)`.
/// The hash is as long as the line had it (builds before the flag records kept the adapter
/// logged its first 12 digits). `None` for any other line.
pub fn parse_adapter_log_line(line: &str) -> Option<(String, String, f32, String)> {
    let rest = line.strip_prefix('#')?;
    let rest = rest.trim_start_matches(|c: char| c.is_ascii_digit()).strip_prefix(" adapter: ")?;
    // the name is free text (an LNLR header field): the fixed part is read from the right
    let (name, tail) = rest.rsplit_once(" (")?;
    let mut parts = tail.strip_suffix(')')?.split(", ");
    let fmt = parts.next()?;
    let scale: f32 = parts.next()?.strip_prefix("scale ")?.parse().ok()?;
    let sha256 = parts.next()?.strip_prefix("sha256 ")?;
    if parts.next().is_some() || fmt.is_empty() || !scale.is_finite() || sha256.is_empty() || !sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    Some((name.to_string(), fmt.to_string(), scale, sha256.to_string()))
}

/// Everything about a turn that a training record needs beyond the transcript: the exact
/// prompt, every generated token with its statistics, how it was run, and the agent memory
/// on both sides of it.
#[derive(Debug, Clone, Default)]
pub struct TurnCapture {
    /// The prompt as fed (after any fold), `<|bos|>` first.
    pub prompt_ids: Vec<u32>,
    /// The configured prefill; it ends the prompt and starts `raw`.
    pub prefill: String,
    /// Generated tokens in the order shown (a stop token is not among them).
    pub tokens: Vec<TokenRecord>,
    pub run: Option<RunInfo>,
    /// The adapter the turn ran under; `None` for the base model. Not written to session
    /// files (see `AdapterRun`).
    pub adapter: Option<AdapterRun>,
    /// The chat configuration the turn was composed under.
    pub config: Option<ChatConfig>,
    /// Agent memory before the turn (before the user-turn heuristics ran) and after it.
    pub memory_before: Option<Memory>,
    pub memory_after: Option<Memory>,
    pub mood_before: usize,
    pub mood_after: usize,
    /// The log lines this turn produced (heuristics, tags, episode, fold).
    pub events: Vec<String>,
    log_start: usize,
}

#[derive(Debug, Clone)]
pub struct Turn {
    pub user: String,
    /// Lain's reply as emitted: prefill + every generated piece, tags and stray control
    /// tokens included, without the closing `<|end|>`. This is what goes into the history.
    pub raw: String,
    /// What the N64 would show: tags executed and stripped, control tokens dropped.
    pub visible: String,
    pub mood: Option<usize>,
    pub has_ep: bool,
    pub tags: i32,
    /// `<|sys|>` / `<|user|>` / `<|lain|>` emitted inside the reply.
    pub role_tokens: usize,
    /// The reply began with a valid `<mood:…>` (protocol: mood at token 1).
    pub mood_first: bool,
    pub stop: Option<Stop>,
    pub stats: TurnStats,
    /// The card injected for this turn.
    pub card: String,
    pub turns_in_context: usize,
    pub turns_dropped: usize,
    /// `stream` fold: (tokens kept from the tail, tokens cut).
    pub folded: Option<(usize, usize)>,
    pub card_dropped: bool,
    pub notice: Option<String>,
    pub open: bool,
    /// What a training record needs about this turn (see `TurnCapture`).
    pub capture: TurnCapture,
}

/// A composed prompt, ready to prime.
#[derive(Debug, Clone)]
pub struct Prepared {
    pub tokens: Vec<u32>,
    pub max_new: usize,
}

#[derive(Clone)]
struct Snapshot {
    memory: Memory,
    mood: usize,
    emitted: [u32; N_SPECIALS],
    log_len: usize,
}

pub struct Conversation {
    pub cfg: ChatConfig,
    pub memory: Memory,
    pub turns: Vec<Turn>,
    /// Current portrait expression (index into `agent::MOODS`).
    pub mood: usize,
    /// One line per state change, newest last.
    pub log: Vec<String>,
    /// Times the model emitted each of the 32 specials.
    pub emitted: [u32; N_SPECIALS],
    /// Occurrences of each special in the last composed prompt.
    pub in_prompt: [u32; N_SPECIALS],
    /// The last composed prompt (after any fold), for the context view.
    pub last_prompt: Vec<u32>,
    snapshots: Vec<Snapshot>,
    stream: TagStream,
    vis_utf8: Utf8Stream,
    raw_utf8: Utf8Stream,
}

fn clip(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut n = max_bytes;
    while n > 0 && !s.is_char_boundary(n) {
        n -= 1;
    }
    &s[..n]
}

impl Conversation {
    pub fn new(cfg: ChatConfig) -> Self {
        Self {
            cfg,
            memory: Memory::new(1),
            turns: Vec::new(),
            mood: 0,
            log: Vec::new(),
            emitted: [0; N_SPECIALS],
            in_prompt: [0; N_SPECIALS],
            last_prompt: Vec::new(),
            snapshots: Vec::new(),
            stream: TagStream::new(),
            vis_utf8: Utf8Stream::default(),
            raw_utf8: Utf8Stream::default(),
        }
    }

    pub fn mood_name(&self) -> &'static str {
        MOODS[self.mood.min(MOODS.len() - 1)]
    }

    pub fn busy(&self) -> bool {
        self.turns.last().map(|t| t.open).unwrap_or(false)
    }

    /// The card the next turn would carry for `query` (does not touch recall counters).
    pub fn card_for(&mut self, query: &str) -> String {
        let max_k = if self.cfg.ctx_cap <= 128 { 3 } else { 5 };
        match self.cfg.card {
            CardMode::Off => String::new(),
            CardMode::Verbose => self.memory.format_context(query, CARD_CAP, max_k, false, self.cfg.episodes),
            CardMode::Compact => self.memory.format_context(query, CARD_CAP, max_k, true, self.cfg.episodes),
        }
    }

    fn sys_text(&self, card: &str) -> String {
        let mut parts: Vec<&str> = Vec::new();
        if !self.cfg.system.trim().is_empty() {
            parts.push(self.cfg.system.trim());
        }
        if !card.is_empty() {
            parts.push(card);
        }
        if parts.is_empty() {
            String::new()
        } else {
            format!("<|sys|>{}<|end|>\n", parts.join(" "))
        }
    }

    /// Starts a user turn: runs the heuristics, builds the card, composes and budgets the
    /// prompt, and opens Lain's reply. `Err` is the notice the N64 would show.
    ///
    /// Every piece of the template starts at a special token, so the prompt's tokens are the
    /// concatenation of the pieces' tokens and history can be budgeted turn by turn.
    pub fn begin_user_turn(&mut self, tok: &Tokenizer, msg: &str) -> Result<Prepared, String> {
        assert!(!self.busy(), "previous turn still open");
        self.snapshots.push(Snapshot { memory: self.memory.clone(), mood: self.mood, emitted: self.emitted, log_len: self.log.len() });
        self.memory.sim_tools = self.cfg.sim_tools;
        let turn_no = self.turns.len() + 1;
        if self.cfg.heuristics {
            let ex = self.memory.extract_user(msg);
            for e in &ex.events {
                self.log.push(format!("#{turn_no} user: {e}"));
            }
        }
        let card = self.card_for(msg);
        let ctx = self.cfg.ctx_cap;
        let reply_budget = self.cfg.reply_budget();
        let hard = ctx.saturating_sub(REPLY_MIN_ROOM);
        let enc = |s: &str| tok.encode(s, false, false);
        let tail = enc(&format!("<|user|>{msg}<|end|>\n<|lain|>{}", self.cfg.prefill));
        let sys = enc(&self.sys_text(&card));
        // a refused turn (notice) never reached the model and is not history
        let eligible: Vec<&Turn> = self.turns.iter().filter(|t| t.notice.is_none()).collect();
        let limit = match self.cfg.history {
            History::Fit | History::All => eligible.len(),
            History::Turns(n) => n.min(eligible.len()),
        };
        let hist: Vec<Vec<u32>> = eligible[eligible.len() - limit..].iter().map(|t| enc(&format!("<|user|>{}<|end|>\n<|lain|>{}<|end|>\n", t.user, t.raw))).collect();
        let n_eligible = eligible.len();
        drop(eligible);

        let stream = self.cfg.kv_mode == KvMode::Stream;
        let mut tokens = vec![tok.bos];
        let (mut in_ctx, mut folded, mut card_dropped) = (0usize, None, false);
        let mut error = None;
        let base = 1 + sys.len() + tail.len();
        if stream && self.cfg.history == History::All {
            // everything goes in; the fold below cuts it
            tokens.extend_from_slice(&sys);
            for h in &hist {
                tokens.extend_from_slice(h);
            }
            in_ctx = hist.len();
            tokens.extend_from_slice(&tail);
        } else if base <= hard {
            // newest turns first, while the prompt still leaves the reply budget
            let budget = ctx.saturating_sub(reply_budget);
            let mut total = base;
            let mut first = hist.len();
            while first > 0 && total + hist[first - 1].len() <= budget {
                first -= 1;
                total += hist[first].len();
            }
            tokens.extend_from_slice(&sys);
            for h in &hist[first..] {
                tokens.extend_from_slice(h);
            }
            in_ctx = hist.len() - first;
            tokens.extend_from_slice(&tail);
        } else if stream {
            // even the card and the message do not fit: stream folds them
            tokens.extend_from_slice(&sys);
            tokens.extend_from_slice(&tail);
        } else {
            // drop the card before giving up, as the C falls back to the bare prompt
            let sys_bare = enc(&self.sys_text(""));
            if 1 + sys_bare.len() + tail.len() <= hard {
                tokens.extend_from_slice(&sys_bare);
                tokens.extend_from_slice(&tail);
                card_dropped = !card.is_empty();
            } else {
                error = Some("That prompt is too long for the context.".to_string());
            }
        }
        if error.is_none() && tokens.len() > hard {
            if stream && hard > STREAM_SINK_TOKENS + 4 {
                // StreamingLLM prompt folding: the first sink tokens + the newest tail.
                // The system turn sits right after the sinks, so the card goes with the cut.
                let keep_tail = hard - STREAM_SINK_TOKENS;
                let cut = tokens.len() - hard;
                let start = tokens.len() - keep_tail;
                tokens.drain(STREAM_SINK_TOKENS..start);
                folded = Some((keep_tail, cut));
                card_dropped = !card.is_empty();
            } else {
                error = Some("That prompt is too long for the context.".to_string());
            }
        }

        let mut turn = Turn {
            user: msg.to_string(),
            raw: String::new(),
            visible: String::new(),
            mood: None,
            has_ep: false,
            tags: 0,
            role_tokens: 0,
            mood_first: false,
            stop: None,
            stats: TurnStats { ctx_cap: ctx, ..Default::default() },
            card: if card_dropped { String::new() } else { card },
            turns_in_context: in_ctx,
            turns_dropped: n_eligible - in_ctx,
            folded,
            card_dropped,
            notice: None,
            open: true,
            capture: TurnCapture {
                prefill: self.cfg.prefill.clone(),
                config: Some(self.cfg.clone()),
                memory_before: self.snapshots.last().map(|s| s.memory.clone()),
                mood_before: self.snapshots.last().map(|s| s.mood).unwrap_or(self.mood),
                log_start: self.snapshots.last().map(|s| s.log_len).unwrap_or(0),
                ..Default::default()
            },
        };
        self.stream.reset();
        self.vis_utf8 = Utf8Stream::default();
        self.raw_utf8 = Utf8Stream::default();
        if let Some(e) = error {
            turn.notice = Some(e.clone());
            turn.open = false;
            turn.capture.events = self.log[turn.capture.log_start.min(self.log.len())..].to_vec();
            self.turns.push(turn);
            return Err(e);
        }
        self.in_prompt = [0; N_SPECIALS];
        for &t in &tokens {
            if (t as usize) < N_SPECIALS {
                self.in_prompt[t as usize] += 1;
            }
        }
        if let Some((kept, cut)) = folded {
            self.log.push(format!("#{turn_no} fold: kept {STREAM_SINK_TOKENS} sinks + {kept} tail, cut {cut}"));
        }
        if card_dropped {
            self.log.push(format!("#{turn_no} card not in the prompt: {}", if folded.is_some() { "cut by the fold" } else { "dropped to fit" }));
        }
        turn.stats.prompt_tokens = tokens.len();
        turn.capture.prompt_ids = tokens.clone();
        self.last_prompt = tokens.clone();
        self.turns.push(turn);
        if !self.cfg.prefill.is_empty() {
            let prefill = self.cfg.prefill.clone();
            self.turns.last_mut().unwrap().raw.push_str(&prefill);
            self.feed_visible(prefill.as_bytes());
        }
        let room = ctx + 1 - tokens.len().min(ctx);
        let max_new = if self.cfg.kv_mode == KvMode::Stream { reply_budget } else { reply_budget.min(room) };
        Ok(Prepared { tokens, max_new })
    }

    fn apply_tags(&mut self, res: TagResult) {
        if let Some(m) = res.mood {
            self.mood = m;
        }
        let n = self.turns.len();
        for e in &res.events {
            self.log.push(format!("#{n} lain: {e}"));
        }
        if let Some(t) = self.turns.last_mut() {
            if res.mood.is_some() {
                if t.mood.is_none() && t.visible.trim().is_empty() && t.raw.trim_start().starts_with("<mood:") {
                    t.mood_first = true;
                }
                t.mood = res.mood;
            }
            t.has_ep |= res.has_ep;
            t.tags += res.tags_parsed;
        }
    }

    fn feed_visible(&mut self, bytes: &[u8]) {
        if self.cfg.exec_tags {
            let (vis, res) = self.stream.feed(&mut self.memory, bytes);
            self.apply_tags(res);
            if let Some(t) = self.turns.last_mut() {
                t.visible.push_str(&vis);
            }
        } else if let Some(t) = self.turns.last_mut() {
            t.visible.push_str(&String::from_utf8_lossy(bytes));
        }
    }

    /// One generated token becomes visible: it joins the raw reply, and its text runs
    /// through the streaming tag filter, executing any tag it completes. Control tokens add
    /// nothing visible and are not parsed (the N64 renders them as empty text). Call this
    /// when the token is *shown*, so a paced display executes tags at the paced moment.
    pub fn reveal(&mut self, tok: &Tokenizer, stat: &TokenStat) {
        let id = stat.id;
        if (id as usize) < N_SPECIALS {
            self.emitted[id as usize] += 1;
        }
        let piece = tok.decode_token(None, id).to_vec();
        let raw_chunk = self.raw_utf8.push(&piece);
        let control = tok.is_control(id);
        if let Some(t) = self.turns.last_mut() {
            t.raw.push_str(&raw_chunk);
            t.capture.tokens.push(TokenRecord { id, piece: String::from_utf8_lossy(&piece).into_owned(), logprob: stat.logprob, entropy: stat.entropy, rank: stat.rank });
            t.stats.generated += 1;
            t.stats.sum_logprob += stat.logprob as f64;
            t.stats.sum_entropy += stat.entropy as f64;
            if control && matches!(id, tok::SYS | tok::USER | tok::LAIN) {
                t.role_tokens += 1;
            }
        }
        if control {
            return;
        }
        let chunk = self.vis_utf8.push(&piece);
        if !chunk.is_empty() {
            self.feed_visible(chunk.as_bytes());
        }
    }

    /// Closes the open turn (`finish_reply`): flushes a dangling partial tag as prose and
    /// adds the extractive episode when the turn produced text and no `<ep:…>`.
    pub fn finish_turn(&mut self, stop: Stop) {
        let Some(open) = self.turns.last().map(|t| t.open) else { return };
        if !open {
            return;
        }
        let tail = self.vis_utf8.flush();
        if !tail.is_empty() {
            self.feed_visible(tail.as_bytes());
        }
        let raw_tail = self.raw_utf8.flush();
        let flushed = if self.cfg.exec_tags { self.stream.flush() } else { String::new() };
        let n = self.turns.len();
        let t = self.turns.last_mut().unwrap();
        t.raw.push_str(&raw_tail);
        t.visible.push_str(&flushed);
        t.stop = Some(stop);
        t.open = false;
        let produced = t.stats.generated > 0 || stop == Stop::Scripted;
        if self.cfg.auto_episode && produced && !t.has_ep {
            let (u, l) = (clip(&t.user, 63).to_string(), clip(&t.visible, 63).to_string());
            if !u.is_empty() && !l.is_empty() && self.memory.add_episode(&u, &l, 0) {
                if let Some(ep) = self.memory.episode(0) {
                    self.log.push(format!("#{n} episode: {}", ep.summary));
                }
            }
        }
        let (memory, mood) = (self.memory.clone(), self.mood);
        let t = self.turns.last_mut().unwrap();
        t.capture.memory_after = Some(memory);
        t.capture.mood_after = mood;
        t.capture.events = self.log[t.capture.log_start.min(self.log.len())..].to_vec();
    }

    /// Records how the open (or just closed) turn is being run: model, quant, sampling.
    pub fn set_run_info(&mut self, info: RunInfo) {
        if let Some(t) = self.turns.last_mut() {
            t.capture.run = Some(info);
        }
    }

    /// Records the adapter the open (or just closed) turn runs under, and says so in the
    /// state-change log. The log line is the only trace of it a session file keeps, so it
    /// holds what pins the adapter (name, payload format, intensity, the file's whole
    /// SHA-256): `flag::adapter_from_log` reads it back when a saved session is flagged.
    pub fn set_run_adapter(&mut self, adapter: Option<AdapterRun>) {
        let n = self.turns.len();
        if let Some(a) = &adapter {
            self.log.push(adapter_log_line(n, a));
        }
        if let Some(t) = self.turns.last_mut() {
            t.capture.adapter = adapter;
        }
    }

    /// Records how the prompt was primed (reported by the runner).
    pub fn set_prime(&mut self, reused: usize, fed: usize, seconds: f64, seed: u64) {
        if let Some(t) = self.turns.last_mut() {
            t.stats.reused = reused;
            t.stats.fed = fed;
            t.stats.prime_seconds = seconds;
            t.stats.seed = seed;
        }
    }

    pub fn set_done(&mut self, shifts: usize, ctx_used: usize, gen_seconds: f64) {
        if let Some(t) = self.turns.last_mut() {
            t.stats.shifts = shifts;
            t.stats.ctx_used = ctx_used;
            t.stats.gen_seconds = gen_seconds;
        }
    }

    /// Removes the last turn and restores memory, mood and counters to what they were
    /// before it. Returns the user message.
    pub fn undo(&mut self) -> Option<String> {
        let t = self.turns.pop()?;
        if let Some(s) = self.snapshots.pop() {
            self.memory = s.memory;
            self.mood = s.mood;
            self.emitted = s.emitted;
            self.log.truncate(s.log_len);
        }
        Some(t.user)
    }

    /// A whole turn without the model: `user` goes through the normal turn start (heuristics,
    /// card, prompt budget) and `reply` is processed exactly as model output. The
    /// deterministic way to exercise the tag protocol with a model that does not emit it.
    pub fn scripted_turn(&mut self, tok: &Tokenizer, user: &str, reply: &str) -> Result<(), String> {
        let saved = std::mem::take(&mut self.cfg.prefill);
        let r = self.begin_user_turn(tok, user);
        self.cfg.prefill = saved;
        r?;
        if let Some(t) = self.turns.last_mut() {
            t.raw.push_str(reply);
        }
        self.feed_visible(reply.as_bytes());
        self.finish_turn(Stop::Scripted);
        Ok(())
    }

    /// Replaces the last turn's reply with `text` (see `scripted_turn`), restoring the
    /// state from before that turn first.
    pub fn script_reply(&mut self, tok: &Tokenizer, text: &str) -> Result<(), String> {
        let user = self.undo().ok_or_else(|| "send a user message first".to_string())?;
        self.scripted_turn(tok, &user, text)
    }

    /// Starts a new conversation in the same boot: the transcript goes, memory stays.
    pub fn clear_turns(&mut self) {
        self.turns.clear();
        self.snapshots.clear();
        self.last_prompt.clear();
        self.in_prompt = [0; N_SPECIALS];
    }

    /// A power cycle: the transcript and KV are gone, SRAM memory stays, the boot counter
    /// advances (recency and eviction scores age by boots).
    pub fn new_boot(&mut self) {
        self.memory.current_boot = self.memory.current_boot.wrapping_add(1);
        self.clear_turns();
        let boot = self.memory.current_boot;
        self.log.push(format!("boot {boot}: transcript and KV cleared, memory kept"));
    }

    /// Tokens of the whole transcript in template form (no card), a measure of how much
    /// conversation there has been.
    pub fn transcript_tokens(&self, tok: &Tokenizer) -> usize {
        self.turns.iter().filter(|t| t.notice.is_none()).map(|t| tok.encode(&format!("<|user|>{}<|end|>\n<|lain|>{}<|end|>\n", t.user, t.raw), false, false).len()).sum()
    }

    /// Share of closed, generated Lain turns that opened with a valid `<mood:…>`.
    pub fn mood_first_rate(&self) -> Option<f64> {
        let done: Vec<&Turn> = self.turns.iter().filter(|t| !t.open && t.stop.is_some() && t.notice.is_none()).collect();
        (!done.is_empty()).then(|| done.iter().filter(|t| t.mood_first).count() as f64 / done.len() as f64)
    }
}

// ---- KV session runner -----------------------------------------------------------------

/// The engine session that persists across turns, with the token at each cached position.
pub struct KvState {
    pub session: Session,
    pub tokens: Vec<u32>,
    model_id: String,
    quant: QuantMode,
    top_k: usize,
}

#[derive(Debug, Clone)]
pub enum ChatEvent {
    /// Priming progress: `done` of `total` prompt positions are in the KV (`reused` came
    /// from the previous session).
    Prime { done: usize, total: usize, reused: usize },
    Primed { reused: usize, fed: usize, seconds: f64 },
    Token { stat: TokenStat, gen_seconds: f64 },
    /// The rolling window dropped `STREAM_SHIFT_STRIDE` positions.
    Shift { shifts: usize },
    Done { stop: Stop, generated: usize, shifts: usize, ctx_used: usize, gen_seconds: f64 },
}

pub struct RunParams {
    pub quant: QuantMode,
    pub top_k: Option<usize>,
    pub kv_mode: KvMode,
    pub ctx_cap: usize,
    pub max_new: usize,
    pub stop: Vec<u32>,
    pub sample: SampleParams,
    pub seed: u64,
}

/// Primes `prompt` into the KV session (reusing the common prefix unless `reset`) and
/// generates until a stop. Mirrors `chat_engine_start` / `chat_engine_work`. The base
/// model: no adapter.
pub fn run_turn(kv: &mut Option<KvState>, model: &Arc<Model>, p: &RunParams, prompt: &[u32], cancel: &AtomicBool, emit: impl FnMut(ChatEvent)) {
    // without an adapter nothing can be refused: a session made here never has one
    let _ = run_turn_adapted(kv, model, p, None, prompt, cancel, emit);
}

/// As `run_turn`, under an LNLR adapter at a runtime intensity (`None`: the base model).
///
/// The adapter and its intensity are part of what the cached K / V were computed under,
/// like the quant mode and the top-k: when either differs from the previous turn's, the KV
/// session starts empty, so no position computed under another adapter or another
/// intensity is ever reused (the cartridge likewise drops its KV session when the routed
/// bank changes). `Session::set_adapter_scale` on its own would keep the cache; that
/// mid-prefix behaviour is not what a chat turn does. The intensity is clamped to
/// `[0, 2]` as the engine clamps it.
///
/// `Err` is `Adapter::compatible`'s reason when the adapter does not fit the model;
/// nothing is emitted and the KV session is not stepped.
pub fn run_turn_adapted(kv: &mut Option<KvState>, model: &Arc<Model>, p: &RunParams, adapter: Option<(&Arc<Adapter>, f32)>, prompt: &[u32], cancel: &AtomicBool, mut emit: impl FnMut(ChatEvent)) -> Result<(), String> {
    if let Some((a, _)) = adapter {
        a.compatible(&model.cfg)?;
    }
    let top_k = p.top_k.unwrap_or(model.native_top_k());
    let fresh = match kv {
        Some(s) => s.model_id != model.id || s.quant != p.quant || s.top_k != top_k || s.session.capacity() != p.ctx_cap || !Arc::ptr_eq(&s.session.model, model),
        None => true,
    };
    if fresh {
        let mut session = Session::with_capacity(model.clone(), p.quant, p.ctx_cap);
        session.set_top_k(top_k);
        *kv = Some(KvState { session, tokens: Vec::new(), model_id: model.id.clone(), quant: p.quant, top_k });
    }
    let st = kv.as_mut().unwrap();
    let same = match (st.session.adapter(), adapter) {
        (Some(a), Some((b, _))) => Arc::ptr_eq(a, b),
        (None, None) => true,
        _ => false,
    };
    if !same {
        // `set_adapter` resets the session; the record of what each position holds goes too
        st.session.set_adapter(adapter.map(|(a, _)| a.clone()))?;
        st.tokens.clear();
    }
    if let Some((_, scale)) = adapter {
        let before = st.session.adapter_scale();
        st.session.set_adapter_scale(scale);
        if same && st.session.adapter_scale().to_bits() != before.to_bits() {
            st.session.reset();
            st.tokens.clear();
        }
    }
    debug_assert_eq!(st.session.pos(), st.tokens.len());
    if prompt.is_empty() || prompt.len() > p.ctx_cap {
        emit(ChatEvent::Done { stop: Stop::ContextFull, generated: 0, shifts: 0, ctx_used: st.session.pos(), gen_seconds: 0.0 });
        return Ok(());
    }

    // session prefix reuse: at most prompt_len - 1, one step is needed to get logits
    let mut lcp = 0;
    if p.kv_mode != KvMode::Reset {
        let max_lcp = st.tokens.len().min(prompt.len() - 1);
        while lcp < max_lcp && st.tokens[lcp] == prompt[lcp] {
            lcp += 1;
        }
    }
    st.session.truncate(lcp);
    st.tokens.truncate(lcp);
    let t0 = Instant::now();
    for (i, &t) in prompt.iter().enumerate().skip(lcp) {
        if cancel.load(Ordering::Relaxed) {
            emit(ChatEvent::Done { stop: Stop::Cancelled, generated: 0, shifts: 0, ctx_used: st.session.pos(), gen_seconds: 0.0 });
            return Ok(());
        }
        st.session.step(t);
        st.tokens.push(t);
        if (i - lcp) % 32 == 31 {
            emit(ChatEvent::Prime { done: i + 1, total: prompt.len(), reused: lcp });
        }
    }
    emit(ChatEvent::Primed { reused: lcp, fed: prompt.len() - lcp, seconds: t0.elapsed().as_secs_f64() });

    let can_stream = p.kv_mode == KvMode::Stream && p.ctx_cap > STREAM_SINK_TOKENS + STREAM_SHIFT_STRIDE + 4;
    let mut rng = Rng::new(p.seed);
    let mut sampler = Sampler::default();
    let (mut n, mut shifts, mut seconds) = (0usize, 0usize, 0f64);
    let stop = loop {
        if cancel.load(Ordering::Relaxed) {
            break Stop::Cancelled;
        }
        if n >= p.max_new {
            break Stop::MaxTokens;
        }
        let t1 = Instant::now();
        let id = sampler.sample(st.session.logits(), p.sample, &mut rng);
        let stat = sampler.stat(st.session.logits(), id);
        n += 1;
        let is_stop = p.stop.contains(&id);
        let (mut full, mut rolled) = (false, false);
        if !is_stop {
            if st.session.remaining() == 0 {
                if can_stream {
                    st.session.shift(STREAM_SINK_TOKENS, STREAM_SHIFT_STRIDE);
                    st.tokens.drain(STREAM_SINK_TOKENS..STREAM_SINK_TOKENS + STREAM_SHIFT_STRIDE);
                    shifts += 1;
                    rolled = true;
                } else {
                    full = true;
                }
            }
            if !full {
                st.session.step(id);
                st.tokens.push(id);
            }
        }
        seconds += t1.elapsed().as_secs_f64();
        emit(ChatEvent::Token { stat, gen_seconds: seconds });
        if rolled {
            emit(ChatEvent::Shift { shifts });
        }
        if is_stop {
            break Stop::Token(id);
        }
        if full {
            break Stop::ContextFull;
        }
    };
    emit(ChatEvent::Done { stop, generated: n, shifts, ctx_used: st.session.pos(), gen_seconds: seconds });
    Ok(())
}

/// INT8 KV bytes the N64 would hold for `positions` cached tokens: per layer, global layers
/// keep every position and sliding layers their window; K and V at 1 B per value plus an
/// FP32 scale per head-position (`PHASE-C-CONTEXT-AND-MEMORY-ARCHITECTURE.md` §2).
pub fn n64_kv_bytes(cfg: &ModelConfig, positions: usize) -> usize {
    (0..cfg.n_layers)
        .map(|l| {
            let w = cfg.layer_window(l);
            let n = if w == 0 { positions } else { positions.min(w) };
            n * cfg.kv_dim() * 2 + n * cfg.n_kv_heads * 2 * 4
        })
        .sum()
}

/// Drives one whole user turn headless: compose, prime, generate, reveal every token as it
/// arrives, finish. Returns the notice when the prompt cannot be composed.
pub fn headless_turn(conv: &mut Conversation, kv: &mut Option<KvState>, tok: &Tokenizer, model: &Arc<Model>, quant: QuantMode, top_k: Option<usize>, sample: SampleParams, seed: u64, msg: &str) -> Result<(), String> {
    let prep = conv.begin_user_turn(tok, msg)?;
    conv.set_run_info(RunInfo {
        model_id: model.id.clone(),
        weights_sha256: None,
        tokenizer_sha256: None,
        quant: quant.label().to_string(),
        top_k: model.cfg.is_moe().then(|| top_k.unwrap_or(model.native_top_k())),
        temperature: sample.temperature,
        top_p: sample.top_p,
        max_new: prep.max_new,
    });
    let p = RunParams { quant, top_k, kv_mode: conv.cfg.kv_mode, ctx_cap: conv.cfg.ctx_cap, max_new: prep.max_new, stop: conv.cfg.stop.ids(), sample, seed };
    let cancel = AtomicBool::new(false);
    let mut stop = Stop::Cancelled;
    run_turn(kv, model, &p, &prep.tokens, &cancel, |ev| match ev {
        ChatEvent::Primed { reused, fed, seconds } => conv.set_prime(reused, fed, seconds, seed),
        ChatEvent::Token { stat, .. } => {
            // a stop token ends the reply; it is not part of it
            if !p.stop.contains(&stat.id) {
                conv.reveal(tok, &stat);
            }
        }
        ChatEvent::Done { stop: s, shifts, ctx_used, gen_seconds, .. } => {
            conv.set_done(shifts, ctx_used, gen_seconds);
            stop = s;
        }
        ChatEvent::Prime { .. } | ChatEvent::Shift { .. } => {}
    });
    conv.finish_turn(stop);
    Ok(())
}
