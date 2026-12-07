//! Record validation and the Gate G-DATA reject pipeline, ported from the training tools.
//!
//! * `validate_record_text`, `validate_sys_header`, `render_record`: `validate_lain_dataset.py`
//!   (the per-turn tag rules are the port already in `chat::gates::scan_turn_tags`).
//! * `check_record`: the reject half of `teachers/filter_slop.py::filter_jsonl`, in its
//!   order and with its reject codes.
//!
//! The filter's repair pass (`_sanitize_sys_brackets`) is in `repair`; it runs first, as in
//! the training filter, unless `FilterSpec::repair` is off.
//!
//! Regexes are matched by hand (no regex crate). `\b`, `\w`, `\s` and `\d` follow Python's
//! `str` semantics for ASCII and Unicode alphanumerics; records are required to be ASCII
//! by default, so the difference cannot matter for a kept record.

use crate::chat::gates::scan_turn_tags;
use crate::tok::Tokenizer;
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const VALID_REL_TIERS: [&str; 7] = ["hostile", "wary", "stranger", "acquaint", "friend", "close", "devoted"];
const CONTROL_DELIMITERS: [&str; 6] = ["<|bos|>", "<|eos|>", "<|sys|>", "<|user|>", "<|lain|>", "<|end|>"];
const RESERVED_SPECIALS: [&str; 7] = ["<|rsv2|>", "<|rsv3|>", "<|rsv4|>", "<|rsv5|>", "<|rsv6|>", "<|rsv7|>", "<|rsv8|>"];

/// Python's `str.isspace()` for one character.
pub fn py_isspace(c: char) -> bool {
    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
}

fn py_strip(s: &str) -> &str {
    s.trim_matches(py_isspace)
}

/// `str.split()`: whitespace-separated words.
pub fn py_words(s: &str) -> Vec<&str> {
    s.split(py_isspace).filter(|w| !w.is_empty()).collect()
}

fn is_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// `_normalize_ascii_obj` (`filter_slop.py`): typographic punctuation to ASCII, in every string.
pub fn normalize_ascii(v: &mut Value) {
    match v {
        Value::String(s) => {
            if s.chars().any(|c| matches!(c, '\u{2018}' | '\u{2019}' | '\u{201c}' | '\u{201d}' | '\u{2014}' | '\u{2013}' | '\u{2026}' | '\u{a0}')) {
                let mut out = String::with_capacity(s.len());
                for c in s.chars() {
                    match c {
                        '\u{2018}' | '\u{2019}' => out.push('\''),
                        '\u{201c}' | '\u{201d}' => out.push('"'),
                        '\u{2014}' => out.push_str(" - "),
                        '\u{2013}' => out.push('-'),
                        '\u{2026}' => out.push_str("..."),
                        '\u{a0}' => out.push(' '),
                        c => out.push(c),
                    }
                }
                *s = out;
            }
        }
        Value::Array(a) => a.iter_mut().for_each(normalize_ascii),
        Value::Object(o) => o.values_mut().for_each(normalize_ascii),
        _ => {}
    }
}

fn role_of(msg: &Value) -> String {
    match msg.get("role") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Null) | None => String::new(),
        Some(other) => other.to_string(),
    }
}

/// `filter_jsonl`'s `bad_sys_bracket` test: a leading `system` message must be exactly one
/// bracketed card.
pub fn bad_sys_bracket(obj: &Value) -> bool {
    let Some(first) = obj.get("messages").and_then(|m| m.as_array()).and_then(|a| a.first()) else { return false };
    if role_of(first).to_lowercase() != "system" {
        return false;
    }
    let content = match first.get("content") {
        Some(Value::String(s)) => s.clone(),
        Some(other) => other.to_string(),
        None => String::new(),
    };
    let sc = py_strip(&content);
    !(sc.starts_with('[') && sc.ends_with(']') && sc.matches(']').count() == 1)
}

/// `render_record`: the text training sees, or the validator's error code.
pub fn render_record(obj: &Value) -> Result<String, &'static str> {
    let Some(o) = obj.as_object() else { return Err("json_type") };
    if let Some(text) = o.get("text") {
        return match text.as_str() {
            Some(s) if !py_strip(s).is_empty() => Ok(s.to_string()),
            _ => Err("empty_text"),
        };
    }
    if let Some(msgs) = o.get("messages") {
        let Some(list) = msgs.as_array().filter(|a| !a.is_empty()) else { return Err("bad_messages") };
        let mut parts = Vec::with_capacity(list.len());
        for msg in list {
            if !msg.is_object() {
                return Err("bad_message");
            }
            let role = py_strip(&role_of(msg)).to_lowercase();
            let tag = match role.as_str() {
                "system" | "sys" => "<|sys|>",
                "user" => "<|user|>",
                "lain" | "assistant" => "<|lain|>",
                _ => return Err("bad_role"),
            };
            let Some(content) = msg.get("content").and_then(|c| c.as_str()) else { return Err("bad_content") };
            parts.push(format!("{tag}{content}<|end|>"));
        }
        return Ok(parts.join("\n"));
    }
    Err("missing_field")
}

/// The fields of a `[U:…|B:tier(a,t,p,w)|M:…|E:…]` system card.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SysHeader {
    pub user: String,
    pub tier: String,
    pub aff: i64,
    pub trust: i64,
    pub play: i64,
    pub wired: Option<i64>,
    pub mem: Option<String>,
    pub ep: Option<String>,
}

fn take_int(c: &[char], i: &mut usize, signed: bool) -> Option<i64> {
    let start = *i;
    if signed && *i < c.len() && (c[*i] == '+' || c[*i] == '-') {
        *i += 1;
    }
    let d0 = *i;
    while *i < c.len() && c[*i].is_ascii_digit() {
        *i += 1;
    }
    if *i == d0 {
        *i = start;
        return None;
    }
    let s: String = c[start..*i].iter().collect();
    let t = s.strip_prefix('+').unwrap_or(&s);
    Some(t.parse::<i64>().unwrap_or(if s.starts_with('-') { i64::MIN } else { i64::MAX }))
}

fn eat(c: &[char], i: &mut usize, lit: &str) -> bool {
    let l: Vec<char> = lit.chars().collect();
    if c.len() >= *i + l.len() && c[*i..*i + l.len()] == l[..] {
        *i += l.len();
        true
    } else {
        false
    }
}

/// `SYS_HEADER_RE.fullmatch(hdr)`.
pub fn parse_sys_header(hdr: &str) -> Option<SysHeader> {
    let c: Vec<char> = hdr.chars().collect();
    let mut i = 0;
    if !eat(&c, &mut i, "[U:") {
        return None;
    }
    let u0 = i;
    while i < c.len() && c[i] != '|' && c[i] != ']' {
        i += 1;
    }
    if i == u0 {
        return None;
    }
    let user: String = c[u0..i].iter().collect();
    if !eat(&c, &mut i, "|B:") {
        return None;
    }
    let t0 = i;
    while i < c.len() && c[i].is_ascii_lowercase() {
        i += 1;
    }
    if i == t0 {
        return None;
    }
    let tier: String = c[t0..i].iter().collect();
    if !eat(&c, &mut i, "(a") {
        return None;
    }
    let aff = take_int(&c, &mut i, true)?;
    if !eat(&c, &mut i, ",t") {
        return None;
    }
    let trust = take_int(&c, &mut i, true)?;
    if !eat(&c, &mut i, ",p") {
        return None;
    }
    let play = take_int(&c, &mut i, true)?;
    let mut wired = None;
    let save = i;
    if eat(&c, &mut i, ",w") {
        match take_int(&c, &mut i, false) {
            Some(w) => wired = Some(w),
            None => i = save,
        }
    }
    if !eat(&c, &mut i, ")") {
        return None;
    }
    let mut mem = None;
    if eat(&c, &mut i, "|M:") {
        let m0 = i;
        while i < c.len() && c[i] != ']' && !(c[i] == '|' && c.get(i + 1) == Some(&'E') && c.get(i + 2) == Some(&':')) {
            i += 1;
        }
        mem = Some(c[m0..i].iter().collect());
    }
    let mut ep = None;
    if eat(&c, &mut i, "|E:") {
        let e0 = i;
        while i < c.len() && c[i] != ']' {
            i += 1;
        }
        ep = Some(c[e0..i].iter().collect());
    }
    if !eat(&c, &mut i, "]") || i != c.len() {
        return None;
    }
    Some(SysHeader { user, tier, aff, trust, play, wired, mem, ep })
}

/// `validate_sys_header`: errors for the first `[U:…]` card in a system turn, and the card.
pub fn validate_sys_header(content: &str, errors: &mut Vec<String>) -> Option<SysHeader> {
    let start = content.find("[U:")?;
    let Some(rel_end) = content[start..].find(']') else {
        errors.push("unclosed_header".into());
        return None;
    };
    let hdr = &content[start..start + rel_end + 1];
    let Some(h) = parse_sys_header(hdr) else {
        errors.push("bad_sys_header".into());
        return None;
    };
    if !VALID_REL_TIERS.contains(&h.tier.as_str()) {
        errors.push("bad_rel_tier".into());
    }
    for v in [h.aff, h.trust, h.play] {
        if !(-100..=100).contains(&v) {
            errors.push("rel_range".into());
        }
    }
    if let Some(w) = h.wired {
        if !(0..=100).contains(&w) {
            errors.push("rel_range".into());
        }
    }
    Some(h)
}

/// `DELIM_RE = <\|[^|\r\n<>]+\|>`: non-overlapping matches as (start, end) byte offsets.
fn delimiters(text: &str) -> Vec<(usize, usize)> {
    let b = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i + 1 < b.len() {
        if b[i] == b'<' && b[i + 1] == b'|' {
            let mut j = i + 2;
            while j < b.len() && !matches!(b[j], b'|' | b'\r' | b'\n' | b'<' | b'>') {
                j += 1;
            }
            if j > i + 2 && j + 1 < b.len() && b[j] == b'|' && b[j + 1] == b'>' {
                out.push((i, j + 2));
                i = j + 2;
                continue;
            }
        }
        i += 1;
    }
    out
}

/// What `validate_record_text` found, with errors and warnings in the validator's order.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TextValidation {
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
    pub token_count: usize,
    pub tokens: Vec<u32>,
    /// The card of the first system turn that carries one.
    pub header: Option<SysHeader>,
    pub lain_turns: usize,
    pub lain_turns_with_mem: usize,
    pub lain_turns_with_mood: usize,
    pub lain_turns_with_rel: usize,
    pub lain_turns_with_ep: usize,
}

/// `validate_record_text(text, line_no, max_tokens, tokenizer, report)` with a real tokenizer.
pub fn validate_record_text(text: &str, max_tokens: usize, tok: &Tokenizer) -> TextValidation {
    let mut v = TextValidation::default();
    // 1. reserved specials (the only warning the special-token census raises)
    for r in RESERVED_SPECIALS {
        for _ in text.matches(r) {
            v.warnings.push("reserved_special".into());
        }
    }
    // order of occurrence does not matter: every such warning has the same code

    // 2. delimiters and turn structure
    let matches = delimiters(text);
    if matches.is_empty() {
        v.errors.push("no_delimiters".into());
    } else {
        for &(s, e) in &matches {
            let t = &text[s..e];
            if !CONTROL_DELIMITERS.contains(&t) && !RESERVED_SPECIALS.contains(&t) {
                v.errors.push("unknown_delim".into());
            }
        }
        let mut open_role: Option<&str> = None;
        let mut content_start = 0usize;
        let (mut seen_lain, mut seen_user) = (false, false);
        for &(s, e) in &matches {
            let t = &text[s..e];
            match t {
                "<|bos|>" | "<|eos|>" => {
                    if open_role.is_some() {
                        v.errors.push("unclosed_turn".into());
                    }
                }
                "<|sys|>" | "<|user|>" | "<|lain|>" => {
                    if open_role.is_some() {
                        v.errors.push("missing_end".into());
                    }
                    open_role = Some(t);
                    content_start = e;
                    seen_lain |= t == "<|lain|>";
                    seen_user |= t == "<|user|>";
                }
                "<|end|>" => {
                    let Some(role) = open_role else {
                        v.errors.push("stray_end".into());
                        continue;
                    };
                    let body = &text[content_start..s];
                    if role == "<|sys|>" {
                        let h = validate_sys_header(body, &mut v.errors);
                        if v.header.is_none() {
                            v.header = h;
                        }
                    }
                    let scan = scan_turn_tags(body, role == "<|lain|>");
                    v.errors.extend(scan.errors.iter().cloned());
                    v.warnings.extend(scan.warnings.iter().cloned());
                    if role == "<|lain|>" {
                        v.lain_turns += 1;
                        v.lain_turns_with_mem += scan.mem as usize;
                        v.lain_turns_with_mood += scan.mood as usize;
                        v.lain_turns_with_rel += scan.rel as usize;
                        v.lain_turns_with_ep += scan.ep as usize;
                    }
                    open_role = None;
                }
                _ => {}
            }
        }
        if open_role.is_some() {
            v.errors.push("unclosed_turn".into());
        }
        if !seen_lain {
            v.errors.push("no_lain_turn".into());
        }
        if !seen_user {
            v.warnings.push("no_user_turn".into());
        }
    }
    // a truncated delimiter such as '<|lain' without '|>'
    let mut stripped = String::with_capacity(text.len());
    let mut at = 0;
    for &(s, e) in &matches {
        stripped.push_str(&text[at..s]);
        at = e;
    }
    stripped.push_str(&text[at..]);
    if stripped.contains("<|") {
        v.errors.push("malformed_delim".into());
    }

    // 3. context length, with <|bos|> and <|eos|> as training encodes it
    v.tokens = tok.encode(text, true, true);
    v.token_count = v.tokens.len();
    if v.token_count > max_tokens {
        v.errors.push("context_overflow".into());
    }
    v
}

/// `re.sub(r"<[^>]+>", " ", s)`.
fn strip_angle(s: &str) -> String {
    let c: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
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

/// Raw bodies of the `<|lain|>…<|end|>` turns (`_visible_lain_turns`' scan).
pub fn lain_bodies(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut pos = 0;
    while let Some(off) = text[pos..].find("<|lain|>") {
        let start = pos + off + "<|lain|>".len();
        let Some(end_off) = text[start..].find("<|end|>") else { break };
        out.push(&text[start..start + end_off]);
        pos = start + end_off + "<|end|>".len();
    }
    out
}

/// `_visible_lain_turns`: each Lain turn with every `<…>` replaced by a space and whitespace
/// collapsed.
pub fn visible_lain_turns(text: &str) -> Vec<String> {
    lain_bodies(text).into_iter().map(|b| py_words(&strip_angle(b)).join(" ")).collect()
}

/// One element of a hand-matched pattern.
enum P {
    /// Literal text (already lower-case).
    L(&'static str),
    /// An optional apostrophe.
    Apos,
    /// `\d+`.
    Digits,
}

/// `SLOP_PATTERNS` of `filter_slop.py`: thirteen `\b…\b` alternatives, case-insensitive.
const SLOP: [(&str, &[P]); 13] = [
    ("as an ai", &[P::L("as an ai")]),
    ("certainly!", &[P::L("certainly!")]),
    ("i'd be happy to", &[P::L("i"), P::Apos, P::L("d be happy to")]),
    ("here are N tips", &[P::L("here are "), P::Digits, P::L(" tips")]),
    ("it's important to remember", &[P::L("it"), P::Apos, P::L("s important to remember")]),
    ("delve into", &[P::L("delve into")]),
    ("tapestry of", &[P::L("tapestry of")]),
    ("a testament to", &[P::L("a testament to")]),
    ("that sounds really tough", &[P::L("that sounds really tough")]),
    ("i hear you and your feelings are valid", &[P::L("i hear you and your feelings are valid")]),
    ("let's unpack", &[P::L("let"), P::Apos, P::L("s unpack")]),
    ("navigate this", &[P::L("navigate this")]),
    ("journey of self-discovery", &[P::L("journey of self-discovery")]),
];

fn match_at(c: &[char], i: usize, parts: &[P]) -> Option<usize> {
    let mut p = i;
    for part in parts {
        match part {
            P::L(lit) => {
                for lc in lit.chars() {
                    if p >= c.len() || c[p] != lc {
                        return None;
                    }
                    p += 1;
                }
            }
            P::Apos => {
                if p < c.len() && c[p] == '\'' {
                    p += 1;
                }
            }
            P::Digits => {
                let d0 = p;
                while p < c.len() && c[p].is_ascii_digit() {
                    p += 1;
                }
                if p == d0 {
                    return None;
                }
            }
        }
    }
    Some(p)
}

/// `\b<pattern>\b` search over lower-cased text.
fn bounded_search(c: &[char], parts: &[P]) -> bool {
    for i in 0..c.len() {
        // leading \b: the pattern starts with a word character
        if i > 0 && is_word(c[i - 1]) {
            continue;
        }
        if let Some(p) = match_at(c, i, parts) {
            let last_word = is_word(c[p - 1]);
            let next_word = p < c.len() && is_word(c[p]);
            if last_word != next_word {
                return true;
            }
        }
    }
    false
}

/// The first `SLOP_PATTERNS` phrase found in a visible turn.
pub fn slop_phrase(vis: &str) -> Option<&'static str> {
    let c: Vec<char> = vis.to_lowercase().chars().collect();
    SLOP.iter().find(|(_, parts)| bounded_search(&c, parts)).map(|(name, _)| *name)
}

/// `RP_ASTERISK_RE = \*[A-Za-z][^*\n]{1,40}\*`: stage directions such as `*sighs*`.
pub fn has_rp_asterisks(vis: &str) -> bool {
    let c: Vec<char> = vis.chars().collect();
    for i in 0..c.len() {
        if c[i] != '*' || i + 1 >= c.len() || !c[i + 1].is_ascii_alphabetic() {
            continue;
        }
        // the run after the letter may not contain '*' or a newline, so the closing star is
        // the next one
        let mut j = i + 2;
        while j < c.len() && c[j] != '*' && c[j] != '\n' {
            j += 1;
        }
        let run = j - (i + 2);
        if j < c.len() && c[j] == '*' && (1..=40).contains(&run) {
            return true;
        }
    }
    false
}

/// `CHATROOM_LEAK_RE`: group-chat phrasing in a 1-on-1 link.
pub fn has_chatroom_leak(vis: &str) -> bool {
    const PHRASES: [&[P]; 5] = [&[P::L("leave the channel")], &[P::L("in this channel")], &[P::L("this chatroom")], &[P::L("everyone in chat")], &[P::L("the chatroom")]];
    let c: Vec<char> = vis.to_lowercase().chars().collect();
    PHRASES.iter().any(|p| bounded_search(&c, p))
}

/// `_has_repetition_loop`: at least 12 words and fewer than 75 % distinct word 4-grams.
pub fn has_repetition_loop(vis: &str) -> bool {
    let low = vis.to_lowercase();
    let words = py_words(&low);
    if words.len() < 12 {
        return false;
    }
    let grams: Vec<&[&str]> = words.windows(4).collect();
    let distinct: std::collections::HashSet<&[&str]> = grams.iter().copied().collect();
    (distinct.len() as f64) < grams.len() as f64 * 0.75
}

/// The options of `filter_jsonl`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FilterSpec {
    /// Token budget with `<|bos|>` and `<|eos|>` (`--max-tokens`).
    pub max_tokens: usize,
    pub min_words: usize,
    pub max_words: usize,
    pub require_mood_first: bool,
    pub english_ascii_only: bool,
    pub normalize_ascii_punct: bool,
    pub reject_rp_asterisks: bool,
    /// Run the training filter's repair pass before validating (it rewrites recoverable
    /// teacher mistakes and moves action tags to the end of a turn). Off: nothing is
    /// rewritten, and a record that pass would have fixed is rejected.
    pub repair: bool,
}

impl Default for FilterSpec {
    fn default() -> Self {
        Self { max_tokens: 512, min_words: 2, max_words: 75, require_mood_first: true, english_ascii_only: true, normalize_ascii_punct: true, reject_rp_asterisks: true, repair: true }
    }
}

/// A record that passed every per-record check.
#[derive(Debug, Clone)]
pub struct Checked {
    /// The record as it will be staged (punctuation normalised, messages cleaned).
    pub obj: Value,
    pub rendered: String,
    pub visible: Vec<String>,
    pub validation: TextValidation,
}

/// A reject: `filter_jsonl`'s reason code, and the validator's own code behind it when the
/// filter collapses several into one.
#[derive(Debug, Clone, PartialEq)]
pub struct Reject {
    pub code: String,
    pub detail: Option<String>,
}

fn reject(code: impl Into<String>) -> Reject {
    Reject { code: code.into(), detail: None }
}

/// One JSONL line through `filter_jsonl`'s per-record checks, in its order. Deduplication
/// is the caller's (it needs state).
pub fn check_record(line: &str, spec: &FilterSpec, tok: &Tokenizer) -> Result<Checked, Reject> {
    let mut obj: Value = serde_json::from_str(line).map_err(|_| reject("json_decode"))?;
    if spec.normalize_ascii_punct {
        normalize_ascii(&mut obj);
    }
    if obj.is_object() {
        crate::corpus::repair::sanitize(&mut obj, spec.repair);
        if bad_sys_bracket(&obj) {
            return Err(reject("bad_sys_bracket"));
        }
    }
    let rendered = render_record(&obj).map_err(|code| Reject { code: "render_schema".into(), detail: Some(code.into()) })?;
    let validation = validate_record_text(&rendered, spec.max_tokens, tok);
    if let Some(code) = validation.errors.first().or(validation.warnings.first()) {
        return Err(reject(format!("schema:{code}")));
    }
    let visible = visible_lain_turns(&rendered);
    if visible.is_empty() {
        return Err(reject("no_lain_prose"));
    }
    if spec.require_mood_first {
        let mut idx = 0;
        while let Some(off) = rendered[idx..].find("<|lain|>") {
            let st = idx + off;
            let after = rendered[st + 8..].trim_start_matches(py_isspace);
            if !after.starts_with("<mood:") {
                return Err(reject("mood_not_first"));
            }
            idx = st + 8;
        }
    }
    if spec.english_ascii_only && !rendered.is_ascii() {
        return Err(reject("non_ascii_or_cjk"));
    }
    for vis in &visible {
        let wc = py_words(vis).len();
        if wc < spec.min_words || wc > spec.max_words {
            return Err(reject("word_length"));
        }
        if let Some(phrase) = slop_phrase(vis) {
            return Err(Reject { code: "ai_slop".into(), detail: Some(phrase.into()) });
        }
        if spec.reject_rp_asterisks && has_rp_asterisks(vis) {
            return Err(reject("rp_asterisks"));
        }
        if has_chatroom_leak(vis) {
            return Err(reject("chatroom_leak"));
        }
        if has_repetition_loop(vis) {
            return Err(reject("repeat_loop"));
        }
    }
    Ok(Checked { obj, rendered, visible, validation })
}

/// `filter_jsonl`'s exact-duplicate key: the lower-cased visible Lain turns joined by `||`.
pub fn dedup_key(visible: &[String]) -> String {
    visible.iter().map(|v| v.to_lowercase()).collect::<Vec<_>>().join("||")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sys_header_regex() {
        let h = parse_sys_header("[U:Kirt|B:close(a+52,t+38,p+28,w68)|M:likes N64; loves synthwave|E:u:hi;l:yo]").unwrap();
        assert_eq!((h.user.as_str(), h.tier.as_str(), h.aff, h.trust, h.play, h.wired), ("Kirt", "close", 52, 38, 28, Some(68)));
        assert_eq!(h.mem.as_deref(), Some("likes N64; loves synthwave"));
        assert_eq!(h.ep.as_deref(), Some("u:hi;l:yo"));
        let h = parse_sys_header("[U:?|B:stranger(a0,t-3,p+0)]").unwrap();
        assert_eq!((h.aff, h.trust, h.wired, h.mem, h.ep), (0, -3, None, None, None));
        assert!(parse_sys_header("[U:?|B:stranger(a0,t0,p0)|E:only ep]").unwrap().mem.is_none());
        for bad in ["[U:|B:friend(a1,t1,p1)]", "[U:K|friend]", "[U:K|B:Friend(a1,t1,p1)]", "[U:K|B:friend(a1,t1)]", "[U:K|B:friend(a1,t1,p1,w+5)]", "[U:K|B:friend(a1,t1,p1)x]", "[U:K|B:friend(a1,t1,p1)|M:x]y"] {
            assert!(parse_sys_header(bad).is_none(), "{bad}");
        }
        let mut errs = Vec::new();
        validate_sys_header("[U:K|B:bestie(a+500,t0,p0,w101)]", &mut errs);
        assert_eq!(errs, ["bad_rel_tier", "rel_range", "rel_range"]);
        let mut errs = Vec::new();
        assert!(validate_sys_header("no card here", &mut errs).is_none() && errs.is_empty());
        validate_sys_header("[U:K|B:friend(a1,t1,p1)", &mut errs);
        assert_eq!(errs, ["unclosed_header"]);
    }

    #[test]
    fn filter_regexes() {
        assert_eq!(slop_phrase("Well, as an AI I cannot"), Some("as an ai"));
        assert_eq!(slop_phrase("Id be happy to help"), Some("i'd be happy to"));
        assert_eq!(slop_phrase("here are 12 tips for you"), Some("here are N tips"));
        assert_eq!(slop_phrase("a tapestry of light"), Some("tapestry of"));
        assert_eq!(slop_phrase("the tapestry is old"), None);
        assert_eq!(slop_phrase("Certainly! ok"), None, "\\b after '!' needs a word character next");
        assert_eq!(slop_phrase("certainly!ok"), Some("certainly!"));
        assert_eq!(slop_phrase("has an aim"), None);
        assert!(has_rp_asterisks("*sighs* fine") && has_rp_asterisks("ok *clutches sleeve*"));
        assert!(!has_rp_asterisks("2 * 3 * 4") && !has_rp_asterisks("*a*") && !has_rp_asterisks("*one\ntwo*"));
        assert!(has_rp_asterisks("**bold**"), "the regex finds *bold* inside");
        assert!(has_chatroom_leak("I should Leave the channel now") && !has_chatroom_leak("the chatrooms are quiet"));
        assert!(has_repetition_loop("la la la la la la la la la la la la la la"));
        assert!(!has_repetition_loop("one two three four five six seven eight nine ten eleven twelve"));
        assert_eq!(visible_lain_turns("<|user|>hi<|end|>\n<|lain|><mood:smile>  hello   there <3 you<mem:name=K><|end|>"), ["hello there"], "<[^>]+> runs from '<3' to the tag's '>'");
        assert_eq!(dedup_key(&["Hello".into(), "There".into()]), "hello||there");
    }

    #[test]
    fn render_and_clean() {
        let mut v: Value = serde_json::from_str(r#"{"messages":[{"role":"system","content":" [U:?|B:stranger(a0,t0,p0,w0)] ","tags":[]},{"role":"user","content":"hi’s"},{"role":"lain","content":" <mood:idle>ok… "},{"role":"lain"}],"id":"x"}"#).unwrap();
        normalize_ascii(&mut v);
        crate::corpus::repair::sanitize(&mut v, false);
        assert_eq!(v["messages"].as_array().unwrap().len(), 3);
        assert!(v["messages"][0].get("tags").is_none());
        assert_eq!(render_record(&v).unwrap(), "<|sys|>[U:?|B:stranger(a0,t0,p0,w0)]<|end|>\n<|user|>hi's<|end|>\n<|lain|><mood:idle>ok...<|end|>");
        assert!(!bad_sys_bracket(&v));
        let v: Value = serde_json::from_str(r#"{"messages":[{"role":"system","content":"You are Lain. [U:?|B:stranger(a0,t0,p0)]"}]}"#).unwrap();
        assert!(bad_sys_bracket(&v));
        for (json, code) in [("[1]", "json_type"), (r#"{"text":"  "}"#, "empty_text"), (r#"{"messages":[]}"#, "bad_messages"), (r#"{"messages":[1]}"#, "bad_message"), (r#"{"messages":[{"role":"bot","content":"x"}]}"#, "bad_role"), (r#"{"messages":[{"role":"user","content":1}]}"#, "bad_content"), (r#"{"x":1}"#, "missing_field")] {
            assert_eq!(render_record(&serde_json::from_str(json).unwrap()), Err(code), "{json}");
        }
    }
}
