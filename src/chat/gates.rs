//! Behaviour gates for Lain replies: the rollout half of `tools/train/eval_lain.py`
//! (`evaluate`, lines 102-146), with two views of tag correctness reported side by side.
//!
//! * **Training's G-TAG.** `eval_lain.py` takes tag-syntax % from the dataset validator,
//!   not from the C parser. `scan_turn_tags` / `validate_control_tag` here are ports of the
//!   functions of the same name in `validate_lain_dataset.py`, with their error codes. A
//!   reply is valid when it has no error. This is the number comparable with training.
//! * **What the cartridge does.** The same reply run through `agent::Memory` (the port of
//!   `chat_memory.c`). The C parser does not classify bad tags: an unrecognised `<...>` is
//!   printed verbatim, and a refused upsert is reported with a negative index. Counted:
//!   tags parsed, upserts refused, replies where tag-like text leaked into what the N64
//!   would show.
//!
//! Also from `eval_lain.py`: mood-first rate, assistant-slop phrases (its regex, matched by
//! hand: no regex crate), 4-gram repetition loops; plus role tokens inside replies and
//! replies that ran into the token cap.
//!
//! Differences from the reference rollout: the reference re-runs the model on the last
//! `seq_len` tokens every step, so a long prompt slides; this engine keeps a KV cache, so a
//! prompt that would not leave room for the reply keeps its most recent
//! `seq_len - max_new_tokens` tokens instead (counted in `truncated_prompts`). `\d` and
//! `\b` are evaluated on ASCII digits and Unicode alphanumerics + `_`.

use super::session::VariantSpec;
use crate::agent::{Event, Memory, MOODS};
use crate::model::{Model, Session};
use crate::sample::{argmax, Rng, SampleParams, Sampler};
use crate::tok::{self, Tokenizer};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

pub const SCHEMA: &str = "lain-eval/chat-gates/v1";

// ---- validate_lain_dataset.py ---------------------------------------------------------------

const CHAT_MEM_NAME_MAX: usize = 23;
const CHAT_MEM_KEY_MAX: usize = 15;
const CHAT_MEM_TEXT_MAX: usize = 67;
const CHAT_MEM_EP_TEXT_MAX: usize = 41;
const CHAT_TAG_INNER_MAX: usize = 94;
const VALID_MEM_KINDS: [&str; 6] = ["fact", "like", "dislike", "episode", "bond", "note"];
const VALID_REL_AXES: [&str; 4] = ["aff", "trust", "play", "wired"];

/// The turn delimiters and reserved slots: control tokens, which the N64 renders as nothing.
const CONTROL_LITERALS: [&str; 13] =
    ["<|bos|>", "<|eos|>", "<|sys|>", "<|user|>", "<|lain|>", "<|end|>", "<|rsv2|>", "<|rsv3|>", "<|rsv4|>", "<|rsv5|>", "<|rsv6|>", "<|rsv7|>", "<|rsv8|>"];

/// Result of `scan_turn_tags`: error and warning codes in the order the validator adds them.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TagScan {
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
    /// The validator's `turn_flags`.
    pub mem: bool,
    pub mood: bool,
    pub rel: bool,
    pub ep: bool,
}

impl TagScan {
    fn err(&mut self, code: &str) {
        self.errors.push(code.to_string());
    }
    fn warn(&mut self, code: &str) {
        self.warnings.push(code.to_string());
    }
}

/// Python's `str.isspace()` for one character.
fn py_isspace(c: char) -> bool {
    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
}

/// Python's `str.strip()`.
fn py_strip(s: &str) -> &str {
    s.trim_matches(py_isspace)
}

/// `normalize_key_len`: mirrors `normalize_key()` of `chat_memory.c` without its length cap.
fn normalize_key_len(raw: &str) -> String {
    let mut out: Vec<String> = Vec::new();
    for ch in raw.chars() {
        let c: String = ch.to_lowercase().collect();
        let c = c.as_str();
        if ("a" <= c && c <= "z") || ("0" <= c && c <= "9") || c == "_" || c == "-" {
            out.push(c.to_string());
        } else if c == " " && out.last().map(|l| l != "_").unwrap_or(false) {
            out.push("_".into());
        }
    }
    while out.last().map(|l| l == "_").unwrap_or(false) {
        out.pop();
    }
    out.concat()
}

fn chars_from(s: &str, n: usize) -> String {
    s.chars().skip(n).collect()
}

/// `INT_RE = ^[+-]?\d+$` followed by `int()`; `None` when it is not an integer, and a value
/// saturated far outside any range when it does not fit.
fn parse_int(s: &str) -> Option<i64> {
    let digits = s.strip_prefix(['+', '-']).unwrap_or(s);
    if digits.is_empty() || !digits.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    Some(s.parse::<i64>().unwrap_or(if s.starts_with('-') { i64::MIN } else { i64::MAX }))
}

/// `validate_control_tag(inner, line_no, role, report, turn_flags)`.
fn validate_control_tag(inner: &str, lain_role: bool, s: &mut TagScan) {
    if inner.len() > CHAT_TAG_INNER_MAX {
        s.err("tag_too_long");
        return;
    }
    if !lain_role {
        s.err("tag_wrong_role");
        return;
    }
    let low = inner.to_lowercase();
    if low.starts_with("mem:") {
        s.mem = true;
        let body = chars_from(inner, 4);
        let Some((lhs, rhs)) = body.split_once('=') else {
            s.err("mem_missing_eq");
            return;
        };
        if lhs.contains('|') {
            s.err("mem_pipe_syntax");
            return;
        }
        let lhs_low = lhs.to_lowercase();
        let rhs_clean = py_strip(rhs);
        if lhs_low == "name" || lhs_low == "nick" {
            if rhs_clean.is_empty() {
                s.err("mem_empty_value");
            } else if rhs_clean.chars().count() > CHAT_MEM_NAME_MAX {
                s.err("mem_value_len");
            }
            return;
        }
        if lhs_low == "forget" {
            if rhs_clean.is_empty() {
                s.err("mem_empty_key");
            } else if normalize_key_len(rhs_clean).chars().count() > CHAT_MEM_KEY_MAX {
                s.err("mem_key_len");
            }
            return;
        }
        let Some((kind, key)) = lhs.split_once(':') else {
            s.err("mem_missing_kind");
            return;
        };
        let kind_low = kind.to_lowercase();
        if !VALID_MEM_KINDS.contains(&kind_low.as_str()) {
            s.err("mem_bad_kind");
            return;
        }
        if kind != kind_low {
            s.warn("mem_case");
        }
        let nkey = normalize_key_len(key);
        if nkey.is_empty() {
            s.err("mem_empty_key");
        } else if nkey.chars().count() > CHAT_MEM_KEY_MAX {
            s.err("mem_key_len");
        }
        if rhs_clean.is_empty() {
            s.err("mem_empty_value");
        } else if rhs_clean.chars().count() > CHAT_MEM_TEXT_MAX {
            s.err("mem_value_len");
        }
        return;
    }
    if low.starts_with("rel:") {
        s.rel = true;
        let body = chars_from(inner, 4);
        if py_strip(&body).is_empty() {
            s.err("rel_empty");
            return;
        }
        let mut seen: HashSet<String> = HashSet::new();
        for seg in body.split(',') {
            let seg = py_strip(seg);
            let Some((axis, raw_delta)) = seg.split_once('=') else {
                s.err("rel_syntax");
                return;
            };
            let axis_low = py_strip(axis).to_lowercase();
            let raw_delta = py_strip(raw_delta);
            if !VALID_REL_AXES.contains(&axis_low.as_str()) {
                s.err("rel_bad_axis");
                return;
            }
            let Some(delta) = parse_int(raw_delta) else {
                s.err("rel_bad_delta");
                return;
            };
            if !(-100..=100).contains(&delta) {
                s.err("rel_delta_range");
            } else if delta.abs() > 25 {
                s.warn("rel_large_delta");
            }
            if seen.contains(&axis_low) {
                s.warn("rel_dup_axis");
            }
            seen.insert(axis_low);
        }
        return;
    }
    if low.starts_with("mood:") {
        s.mood = true;
        let rest = chars_from(inner, 5);
        let mood = py_strip(&rest);
        let mood_low = mood.to_lowercase();
        if !MOODS.contains(&mood_low.as_str()) {
            s.err("mood_unknown");
            return;
        }
        if mood != mood_low {
            s.warn("mood_case");
        }
        return;
    }
    if low.starts_with("ep:") {
        s.ep = true;
        let rest = chars_from(inner, 3);
        let summary = py_strip(&rest);
        if summary.is_empty() {
            s.err("ep_empty");
        } else if summary.chars().count() > CHAT_MEM_EP_TEXT_MAX {
            s.err("ep_too_long");
        }
        return;
    }
    if low.starts_with("tool:") {
        let body = chars_from(inner, 5);
        let ok = match body.split_once('=') {
            Some((k, v)) => !py_strip(k).is_empty() && !py_strip(v).is_empty(),
            None => false,
        };
        if !ok {
            s.err("tool_syntax");
        }
        return;
    }
    s.err("unknown_tag");
}

/// Walks tag-like sequences as `scan_turn_tags` does: a `<` followed by a letter, `|` or
/// `/`, closed by `>` before the next `<` or line end. Calls `closed(inner)` for each
/// closed one and `unclosed()` for each that is not; returns true when the text ends in a
/// lone `<`.
fn walk_tags(content: &str, mut closed: impl FnMut(&str), mut unclosed: impl FnMut()) -> bool {
    let c: Vec<char> = content.chars().collect();
    let n = c.len();
    let mut i = 0;
    while i < n {
        if c[i] != '<' {
            i += 1;
            continue;
        }
        if i + 1 >= n {
            return true;
        }
        let nxt = c[i + 1];
        if !(nxt.is_alphabetic() || nxt == '|' || nxt == '/') {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < n && !matches!(c[j], '>' | '<' | '\n' | '\r') {
            j += 1;
        }
        if j >= n || c[j] != '>' {
            unclosed();
            i = if j > i { j } else { i + 1 };
            continue;
        }
        let inner: String = c[i + 1..j].iter().collect();
        closed(&inner);
        i = j + 1;
    }
    false
}

/// `scan_turn_tags(content, line_no, role, report)`: the dataset validator's verdict on one
/// turn. `lain_role` is true for a `<|lain|>` turn, the only role tags are allowed in.
pub fn scan_turn_tags(content: &str, lain_role: bool) -> TagScan {
    let scan = std::cell::RefCell::new(TagScan::default());
    let trailing = walk_tags(content, |inner| validate_control_tag(inner, lain_role, &mut scan.borrow_mut()), || scan.borrow_mut().err("unclosed_tag"));
    let mut scan = scan.into_inner();
    if trailing {
        scan.warn("trailing_lt");
    }
    scan
}

// ---- eval_lain.py rollout audit --------------------------------------------------------------

/// The alternatives of `ASSISTANT_SLOP_RE`; `None` stands for `\d+`.
const SLOP: [(&str, &[Option<&str>]); 7] = [
    ("as an ai", &[Some("as an ai")]),
    ("certainly!", &[Some("certainly!")]),
    ("i'd be happy to", &[Some("i'd be happy to")]),
    ("here are N tips", &[Some("here are "), None, Some(" tips")]),
    ("it's important to remember", &[Some("it's important to remember")]),
    ("delve into", &[Some("delve into")]),
    ("tapestry", &[Some("tapestry")]),
];

fn is_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// The phrases of `ASSISTANT_SLOP_RE` (`\b(...)\b`, case-insensitive) found in `text`.
/// The trailing `\b` is kept as written: `certainly!` ends in a non-word character, so it
/// only matches when a word character follows the `!` directly.
pub fn slop_phrases(text: &str) -> Vec<String> {
    let c: Vec<char> = text.to_lowercase().chars().collect();
    let mut found = Vec::new();
    for (name, parts) in SLOP {
        'starts: for i in 0..c.len() {
            // leading \b: every alternative starts with a word character
            if i > 0 && is_word(c[i - 1]) {
                continue;
            }
            let mut p = i;
            for part in parts {
                match part {
                    Some(lit) => {
                        for lc in lit.chars() {
                            if p >= c.len() || c[p] != lc {
                                continue 'starts;
                            }
                            p += 1;
                        }
                    }
                    None => {
                        let d0 = p;
                        while p < c.len() && c[p].is_ascii_digit() {
                            p += 1;
                        }
                        if p == d0 {
                            continue 'starts;
                        }
                    }
                }
            }
            // trailing \b: the last matched and the next character differ in word-ness
            let last_word = is_word(c[p - 1]);
            let next_word = p < c.len() && is_word(c[p]);
            if last_word != next_word {
                found.push(name.to_string());
                break;
            }
        }
    }
    found
}

/// `re.sub(r"<[^>]+>", " ", reply)`.
fn strip_angle(reply: &str) -> String {
    let c: Vec<char> = reply.chars().collect();
    let mut out = String::with_capacity(reply.len());
    let mut i = 0;
    while i < c.len() {
        if c[i] == '<' {
            if let Some(off) = c[i + 1..].iter().position(|&x| x == '>') {
                if off >= 1 {
                    out.push(' ');
                    i += off + 2;
                    continue;
                }
            }
        }
        out.push(c[i]);
        i += 1;
    }
    out
}

/// The trivial 4-gram repetition test of `eval_lain.py`: fewer than 75 % of the reply's
/// word 4-grams are distinct.
pub fn repeats_4grams(reply: &str) -> bool {
    let stripped = strip_angle(reply).to_lowercase();
    let words: Vec<&str> = stripped.split(py_isspace).filter(|w| !w.is_empty()).collect();
    if words.len() < 4 {
        return false;
    }
    let grams: Vec<&[&str]> = words.windows(4).collect();
    let distinct: HashSet<&[&str]> = grams.iter().copied().collect();
    (distinct.len() as f64) < grams.len() as f64 * 0.75
}

/// What the N64 does with a reply.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CartridgeView {
    /// Tags `chat_memory.c` recognised and executed.
    pub tags_parsed: i32,
    /// `<mem:…>` upserts the memory refused (slur guard, empty text).
    pub upserts_refused: usize,
    /// Tag-like text left in the visible output: unrecognised or malformed tags the parser
    /// printed verbatim, including a dangling unclosed one.
    pub leaked: Vec<String>,
    /// What would be on screen.
    pub visible: String,
}

/// Runs `reply` through a fresh agent memory as model output. Control-token text is removed
/// first: the engine drops control tokens before the tag filter sees them.
pub fn cartridge_view(reply: &str, sim_tools: bool) -> CartridgeView {
    let mut text = reply.to_string();
    for lit in CONTROL_LITERALS {
        if text.contains(lit) {
            text = text.replace(lit, "");
        }
    }
    let mut mem = Memory::new(1);
    mem.sim_tools = sim_tools;
    let (visible, res) = mem.process_model_output(text.as_bytes(), text.len() + 8);
    let upserts_refused = res.events.iter().filter(|e| matches!(e, Event::Upsert { index, .. } if *index < 0)).count();
    let leaked = std::cell::RefCell::new(Vec::new());
    walk_tags(&visible, |inner| leaked.borrow_mut().push(format!("<{inner}>")), || leaked.borrow_mut().push("<unclosed".to_string()));
    CartridgeView { tags_parsed: res.tags_parsed, upserts_refused, leaked: leaked.into_inner(), visible }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ReplyAssessment {
    /// 0-based rollout index.
    pub index: usize,
    /// Line of the source record (1-based), 0 for scripted replies.
    pub line: usize,
    pub reply: String,
    /// Validator view: error codes; the reply is valid when this is empty.
    pub tag_errors: Vec<String>,
    pub tag_warnings: Vec<String>,
    pub cartridge: CartridgeView,
    /// `reply.lstrip().startswith("<mood:")`.
    pub mood_first: bool,
    pub slop: Vec<String>,
    pub repeat_loop: bool,
    /// `<|sys|>` / `<|user|>` / `<|lain|>` inside the reply.
    pub role_tokens: usize,
    /// The reply ran to `max_new_tokens` without a stop token.
    pub hit_cap: bool,
    pub generated: usize,
}

/// Assesses one reply text. `ids` are the generated token IDs when there are any (role
/// tokens are counted from them; from the text otherwise).
pub fn assess_reply(index: usize, line: usize, reply: &str, ids: Option<&[u32]>, hit_cap: bool, sim_tools: bool) -> ReplyAssessment {
    let scan = scan_turn_tags(reply, true);
    let role_tokens = match ids {
        Some(ids) => ids.iter().filter(|&&t| matches!(t, tok::SYS | tok::USER | tok::LAIN)).count(),
        None => ["<|sys|>", "<|user|>", "<|lain|>"].iter().map(|l| reply.matches(l).count()).sum(),
    };
    ReplyAssessment {
        index,
        line,
        reply: reply.to_string(),
        tag_errors: scan.errors,
        tag_warnings: scan.warnings,
        cartridge: cartridge_view(reply, sim_tools),
        mood_first: reply.trim_start_matches(py_isspace).starts_with("<mood:"),
        slop: slop_phrases(reply),
        repeat_loop: repeats_4grams(reply),
        role_tokens,
        hit_cap,
        generated: ids.map(|i| i.len()).unwrap_or(0),
    }
}

/// Where the rollouts come from.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum GateSource {
    /// A JSONL eval file: `{"text": …}` or `{"messages": [{role, content}, …]}` records,
    /// each cut at its last `<|lain|>`.
    Jsonl { path: PathBuf },
    /// Rendered records (`<|sys|>…<|end|>\n<|user|>…<|end|>\n<|lain|>…`), each cut likewise.
    Records { records: Vec<String> },
    /// Replies to assess as they are; nothing is generated and no model is needed.
    Replies { replies: Vec<String> },
}

fn d_rollouts() -> usize {
    32
}
fn d_new() -> usize {
    64
}
fn d_one() -> f32 {
    1.0
}
fn d_tag_min() -> f64 {
    99.5
}
fn d_keep() -> usize {
    8
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateSpec {
    pub source: GateSource,
    #[serde(default = "d_rollouts")]
    pub max_rollouts: usize,
    #[serde(default = "d_new")]
    pub max_new_tokens: usize,
    /// 0 = greedy, as `eval_lain.py`.
    #[serde(default)]
    pub temperature: f32,
    #[serde(default = "d_one")]
    pub top_p: f32,
    #[serde(default)]
    pub seed: u64,
    #[serde(default)]
    pub variant: VariantSpec,
    /// Treat `<tool:key=val>` as executed. Off by default: `chat_memory.c` prints it.
    #[serde(default)]
    pub sim_tools: bool,
    /// G-TAG threshold from the `eval_lain.py` docstring.
    #[serde(default = "d_tag_min")]
    pub tag_syntax_min_pct: f64,
    /// Optional thresholds; a gate without one is reported, not judged.
    #[serde(default)]
    pub mood_first_min_pct: Option<f64>,
    #[serde(default)]
    pub slop_max: Option<usize>,
    #[serde(default)]
    pub loops_max: Option<usize>,
    #[serde(default)]
    pub leaked_max: Option<usize>,
    /// Passing replies kept in `samples` (every failing one is kept).
    #[serde(default = "d_keep")]
    pub keep_samples: usize,
}

impl GateSpec {
    pub fn new(source: GateSource) -> Self {
        Self {
            source,
            max_rollouts: d_rollouts(),
            max_new_tokens: d_new(),
            temperature: 0.0,
            top_p: 1.0,
            seed: 0,
            variant: VariantSpec::default(),
            sim_tools: false,
            tag_syntax_min_pct: d_tag_min(),
            mood_first_min_pct: None,
            slop_max: None,
            loops_max: None,
            leaked_max: None,
            keep_samples: d_keep(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Verdict {
    pub gate: String,
    pub metric: String,
    pub value: f64,
    /// `None`: no threshold was set, so the gate is not judged.
    pub threshold: Option<f64>,
    pub pass: Option<bool>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CartridgeTotals {
    pub tags_parsed: i64,
    pub upserts_refused: usize,
    /// Replies with tag-like text in the visible output.
    pub leaked_replies: usize,
    pub leaked_tags: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GateReport {
    pub schema: String,
    pub model_id: Option<String>,
    pub variant: VariantSpec,
    pub rollouts: usize,
    /// Validator view (comparable with `eval_lain.py`): % of replies with no tag error.
    pub tag_syntax_pct: f64,
    pub tag_errors: BTreeMap<String, usize>,
    pub tag_warnings: BTreeMap<String, usize>,
    /// Cartridge view.
    pub cartridge: CartridgeTotals,
    pub mood_first_pct: f64,
    /// Replies with at least one slop phrase.
    pub slop_hits: usize,
    pub slop_phrases: BTreeMap<String, usize>,
    pub repeat_loops: usize,
    pub role_token_replies: usize,
    pub cap_hits: usize,
    /// Prompts cut to leave room for the reply.
    pub truncated_prompts: usize,
    /// Source records without a `<|lain|>` turn or that could not be read.
    pub skipped_records: usize,
    pub verdicts: Vec<Verdict>,
    /// Every judged gate passed.
    pub passed: bool,
    pub cancelled: bool,
    pub samples: Vec<ReplyAssessment>,
    pub seconds: f64,
}

/// Folds assessments into a report.
pub fn summarize(model_id: Option<String>, spec: &GateSpec, all: &[ReplyAssessment], truncated: usize, skipped: usize, cancelled: bool, seconds: f64) -> GateReport {
    let n = all.len();
    let pct = |k: usize| if n > 0 { 100.0 * k as f64 / n as f64 } else { 0.0 };
    let mut tag_errors = BTreeMap::new();
    let mut tag_warnings = BTreeMap::new();
    let mut slop = BTreeMap::new();
    let mut cart = CartridgeTotals::default();
    for a in all {
        for e in &a.tag_errors {
            *tag_errors.entry(e.clone()).or_insert(0) += 1;
        }
        for w in &a.tag_warnings {
            *tag_warnings.entry(w.clone()).or_insert(0) += 1;
        }
        for p in &a.slop {
            *slop.entry(p.clone()).or_insert(0) += 1;
        }
        cart.tags_parsed += a.cartridge.tags_parsed as i64;
        cart.upserts_refused += a.cartridge.upserts_refused;
        cart.leaked_tags += a.cartridge.leaked.len();
        cart.leaked_replies += !a.cartridge.leaked.is_empty() as usize;
    }
    let valid = all.iter().filter(|a| a.tag_errors.is_empty()).count();
    let mood_first = all.iter().filter(|a| a.mood_first).count();
    let slop_hits = all.iter().filter(|a| !a.slop.is_empty()).count();
    let loops = all.iter().filter(|a| a.repeat_loop).count();
    let min = |gate: &str, metric: &str, value: f64, t: Option<f64>| Verdict { gate: gate.into(), metric: metric.into(), value, threshold: t, pass: t.map(|t| value >= t) };
    let max = |gate: &str, metric: &str, value: usize, t: Option<usize>| Verdict { gate: gate.into(), metric: metric.into(), value: value as f64, threshold: t.map(|t| t as f64), pass: t.map(|t| value <= t) };
    let verdicts = vec![
        min("G-TAG", "tag_syntax_pct >=", pct(valid), Some(spec.tag_syntax_min_pct)),
        min("G-TAG", "mood_first_pct >=", pct(mood_first), spec.mood_first_min_pct),
        max("G-SLOP", "slop_hits <=", slop_hits, spec.slop_max),
        max("G-SLOP", "repeat_loops <=", loops, spec.loops_max),
        max("cartridge", "leaked_replies <=", cart.leaked_replies, spec.leaked_max),
    ];
    let passed = n > 0 && verdicts.iter().all(|v| v.pass != Some(false));
    let mut kept = 0;
    let samples = all
        .iter()
        .filter(|a| {
            let bad = !a.tag_errors.is_empty() || !a.slop.is_empty() || a.repeat_loop || !a.cartridge.leaked.is_empty() || a.role_tokens > 0;
            if bad {
                return true;
            }
            kept += 1;
            kept <= spec.keep_samples
        })
        .cloned()
        .collect();
    GateReport {
        schema: SCHEMA.to_string(),
        model_id,
        variant: spec.variant.clone(),
        rollouts: n,
        tag_syntax_pct: pct(valid),
        tag_errors,
        tag_warnings,
        cartridge: cart,
        mood_first_pct: pct(mood_first),
        slop_hits,
        slop_phrases: slop,
        repeat_loops: loops,
        role_token_replies: all.iter().filter(|a| a.role_tokens > 0).count(),
        cap_hits: all.iter().filter(|a| a.hit_cap).count(),
        truncated_prompts: truncated,
        skipped_records: skipped,
        verdicts,
        passed,
        cancelled,
        samples,
        seconds,
    }
}

impl GateReport {
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".into())
    }

    pub fn to_markdown(&self) -> String {
        let mut s = String::new();
        s.push_str(&format!("# Lain behaviour gates: {}\n\n", self.model_id.as_deref().unwrap_or("scripted replies")));
        s.push_str(&format!("{} rollouts, variant {}. Overall: **{}**{}.\n\n", self.rollouts, self.variant.label(), if self.passed { "pass" } else { "fail" }, if self.cancelled { " (cancelled early)" } else { "" }));
        s.push_str("| Gate | Metric | Value | Threshold | Verdict |\n|---|---|---:|---:|---|\n");
        for v in &self.verdicts {
            s.push_str(&format!(
                "| {} | {} | {:.2} | {} | {} |\n",
                v.gate,
                v.metric,
                v.value,
                v.threshold.map(|t| format!("{t:.2}")).unwrap_or_else(|| "—".into()),
                match v.pass {
                    Some(true) => "pass",
                    Some(false) => "FAIL",
                    None => "not judged",
                }
            ));
        }
        s.push_str(&format!(
            "\nCartridge view: {} tags executed, {} upserts refused, {} replies with tag-like text left on screen ({} pieces).\n",
            self.cartridge.tags_parsed, self.cartridge.upserts_refused, self.cartridge.leaked_replies, self.cartridge.leaked_tags
        ));
        s.push_str(&format!("Role tokens inside {} replies; {} replies hit the token cap; {} prompts truncated; {} records skipped.\n", self.role_token_replies, self.cap_hits, self.truncated_prompts, self.skipped_records));
        if !self.tag_errors.is_empty() {
            s.push_str("\n| Validator error | Count |\n|---|---:|\n");
            for (k, v) in &self.tag_errors {
                s.push_str(&format!("| `{k}` | {v} |\n"));
            }
        }
        s
    }
}

/// `render_jsonl_record` + the cut of `eval_lain.py:110-128`: the prompt up to and including
/// the last `<|lain|>`. `Ok(None)` when the record has no Lain turn.
pub fn prompt_of_record(line: &str) -> Result<Option<String>, String> {
    let v: serde_json::Value = serde_json::from_str(line).map_err(|e| format!("not JSON: {e}"))?;
    let full = if let Some(t) = v.get("text").and_then(|t| t.as_str()) {
        t.to_string()
    } else if let Some(msgs) = v.get("messages").and_then(|m| m.as_array()) {
        let mut parts = Vec::with_capacity(msgs.len());
        for m in msgs {
            let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("").to_lowercase();
            let tag = match role.as_str() {
                "system" | "sys" => "<|sys|>",
                "user" => "<|user|>",
                "lain" | "assistant" => "<|lain|>",
                other => return Err(format!("unknown role {other:?}")),
            };
            let content = m.get("content").and_then(|c| c.as_str()).ok_or("message without content")?;
            parts.push(format!("{tag}{content}<|end|>"));
        }
        parts.join("\n")
    } else {
        return Err("record has neither \"text\" nor \"messages\"".into());
    };
    Ok(cut_at_last_lain(&full))
}

fn cut_at_last_lain(full: &str) -> Option<String> {
    full.rfind("<|lain|>").map(|cut| full[..cut + "<|lain|>".len()].to_string())
}

#[derive(Debug, Clone, Copy)]
pub struct GateProgress {
    pub done: usize,
    pub total: usize,
}

/// Runs the gates. `model` may be `None` only for `GateSource::Replies`.
pub fn run(model: Option<&Arc<Model>>, tok: &Tokenizer, spec: &GateSpec, cancel: &AtomicBool, progress: &mut dyn FnMut(GateProgress)) -> Result<GateReport, String> {
    let t0 = Instant::now();
    let mut skipped = 0usize;
    // (source line, prompt text)
    let mut prompts: Vec<(usize, String)> = Vec::new();
    match &spec.source {
        GateSource::Replies { replies } => {
            let all: Vec<ReplyAssessment> = replies.iter().take(spec.max_rollouts.max(1)).enumerate().map(|(i, r)| assess_reply(i, 0, r, None, false, spec.sim_tools)).collect();
            progress(GateProgress { done: all.len(), total: all.len() });
            return Ok(summarize(None, spec, &all, 0, 0, false, t0.elapsed().as_secs_f64()));
        }
        GateSource::Records { records } => {
            for (i, r) in records.iter().enumerate() {
                match cut_at_last_lain(r) {
                    Some(p) => prompts.push((i + 1, p)),
                    None => skipped += 1,
                }
            }
        }
        GateSource::Jsonl { path } => {
            let raw = std::fs::read_to_string(path).map_err(|e| format!("reading {}: {e}", path.display()))?;
            for (i, line) in raw.lines().enumerate() {
                if line.trim().is_empty() {
                    continue;
                }
                match prompt_of_record(line.trim()) {
                    Ok(Some(p)) => prompts.push((i + 1, p)),
                    Ok(None) | Err(_) => skipped += 1,
                }
            }
        }
    }
    let model = model.ok_or("these gates generate replies and need a model")?;
    let quant = spec.variant.quant_mode()?;
    prompts.truncate(spec.max_rollouts);
    let total = prompts.len();
    let cap = model.capacity();
    let mut all = Vec::with_capacity(total);
    let mut truncated = 0usize;
    let mut cancelled = false;
    let mut sampler = Sampler::default();
    for (i, (line, prompt)) in prompts.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            cancelled = true;
            break;
        }
        let ids = tok.encode(prompt, true, false);
        let keep = cap.saturating_sub(spec.max_new_tokens).max(1);
        let fed = if ids.len() > keep {
            truncated += 1;
            &ids[ids.len() - keep..]
        } else {
            &ids[..]
        };
        let mut s = Session::new(model.clone(), quant);
        if let Some(k) = spec.variant.top_k {
            s.set_top_k(k);
        }
        s.feed(fed);
        let mut rng = Rng::new(spec.seed.wrapping_add(i as u64));
        let mut out: Vec<u32> = Vec::with_capacity(spec.max_new_tokens);
        let mut stopped = false;
        while out.len() < spec.max_new_tokens {
            if cancel.load(Ordering::Relaxed) {
                cancelled = true;
                break;
            }
            let id = if spec.temperature <= 0.0 { argmax(s.logits()) } else { sampler.sample(s.logits(), SampleParams { temperature: spec.temperature, top_p: spec.top_p }, &mut rng) };
            if id == tok::EOS || id == tok::END {
                stopped = true;
                break;
            }
            out.push(id);
            if s.remaining() == 0 {
                break;
            }
            s.step(id);
        }
        if cancelled {
            break;
        }
        let reply = tok.decode(&out);
        let hit_cap = !stopped && out.len() >= spec.max_new_tokens;
        all.push(assess_reply(i, *line, &reply, Some(&out), hit_cap, spec.sim_tools));
        progress(GateProgress { done: i + 1, total });
    }
    Ok(summarize(Some(model.id.clone()), spec, &all, truncated, skipped, cancelled, t0.elapsed().as_secs_f64()))
}
