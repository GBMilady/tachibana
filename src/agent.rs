//! Agent memory engine: a port of `SeriaLLM-Experiments-LaiN64/src/chat/chat_memory.c`
//! (the on-cartridge LNMM memory), minus the SRAM codec.
//!
//!  * identity (name, nickname) and a 4-axis relationship vector with a derived tier
//!  * up to 128 typed memories with importance / valence / pin / boot stamps
//!  * Path A: heuristic extraction from user turns (`extract_user`)
//!  * Path B: inline control tags in model output (`process_model_output`, `TagStream`):
//!    `<mem:kind:key=value>`, `<mem:name=..>`, `<mem:nick=..>`, `<mem:forget=key>`,
//!    `<rel:aff=+N,trust=+N,play=+N,wired=+N>`, `<mood:expr>`, `<ep:summary>`
//!  * top-K retrieval and the `[U:name|B:tier(a,t,p,w)|M:...|E:...]` context card
//!  * a 32-slot episodic ring
//!
//! The C works on bytes with fixed buffers; the buffer sizes, truncations and ASCII-only
//! character classes are reproduced here. `tests/agent.rs` replays a command script against
//! this port and compares it with the real C's output line for line.

use std::collections::VecDeque;
use std::fmt;

pub const MAX_ENTRIES: usize = 128;
pub const NAME_LEN: usize = 24;
pub const KEY_LEN: usize = 16;
pub const TEXT_LEN: usize = 68;
pub const MAX_EPISODES: usize = 32;
pub const EP_TEXT_LEN: usize = 42;
pub const TAG_STREAM_CAP: usize = 96;

/// The 26 `ChatExpr` names, in enum order.
pub const MOODS: [&str; 26] = [
    "idle", "blink", "thinking", "speaking_a", "speaking_b", "look_left", "look_right", "look_down", "smile", "smile_closed", "surprised", "worried", "sad",
    "crying", "wired", "smirk", "sleepy", "blush", "love", "love_intense", "love_ecstatic", "angry", "furious", "glare", "pout", "mischievous",
];

pub const FLAG_PINNED: u8 = 1;
/// Written by a model control tag.
pub const FLAG_MODEL: u8 = 2;
pub const FLAG_LOCKED: u8 = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Fact = 1,
    Like,
    Dislike,
    Episode,
    Bond,
    Note,
}

impl Kind {
    pub const ALL: [Kind; 6] = [Kind::Fact, Kind::Like, Kind::Dislike, Kind::Episode, Kind::Bond, Kind::Note];

    pub fn name(self) -> &'static str {
        match self {
            Kind::Fact => "fact",
            Kind::Like => "like",
            Kind::Dislike => "dislike",
            Kind::Episode => "episode",
            Kind::Bond => "bond",
            Kind::Note => "note",
        }
    }

    pub fn from_u8(v: u8) -> Option<Kind> {
        Kind::ALL.into_iter().find(|k| *k as u8 == v)
    }

    /// Case-insensitive kind name.
    pub fn parse(s: &str) -> Option<Kind> {
        parse_kind(s.as_bytes())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tier {
    Hostile,
    Wary,
    Stranger,
    Acquaintance,
    Friend,
    Close,
    Devoted,
}

impl Tier {
    pub fn name(self) -> &'static str {
        match self {
            Tier::Hostile => "hostile",
            Tier::Wary => "wary",
            Tier::Stranger => "stranger",
            Tier::Acquaintance => "acquaint",
            Tier::Friend => "friend",
            Tier::Close => "close",
            Tier::Devoted => "devoted",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Entry {
    pub kind: Kind,
    pub flags: u8,
    /// 1..=10
    pub importance: u8,
    /// -10..=10
    pub valence: i8,
    pub created_boot: u16,
    pub recalled_boot: u16,
    pub recall_count: u16,
    pub key: String,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Episode {
    pub turn_id: u16,
    pub boot: u16,
    pub valence: i8,
    /// 1 = extractive `u:..;l:..` snippet, 2 = model-emitted `<ep:...>` summary.
    pub flags: u8,
    pub summary: String,
}

/// One state change, for the event log.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    Name(String),
    Nick(String),
    Forget { key: String, removed: bool },
    /// `index < 0`: the upsert was rejected.
    Upsert { kind: Kind, key: String, text: String, index: i32 },
    /// The deltas passed to `adjust_rel`.
    Rel { aff: i32, trust: i32, play: i32, wired: i32 },
    Mood(usize),
    Episode(String),
    Tool { key: String, value: String },
}

impl fmt::Display for Event {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Event::Name(n) => write!(f, "name = {n}"),
            Event::Nick(n) => write!(f, "nick = {n}"),
            Event::Forget { key, removed } => write!(f, "forget {key}{}", if *removed { "" } else { " (no match)" }),
            Event::Upsert { kind, key, text, index } => write!(f, "mem {} {key} = {text}{}", kind.name(), if *index < 0 { " (rejected)" } else { "" }),
            Event::Rel { aff, trust, play, wired } => {
                let parts: Vec<String> =
                    [("aff", aff), ("trust", trust), ("play", play), ("wired", wired)].iter().filter(|(_, v)| **v != 0).map(|(n, v)| format!("{n}{:+}", **v)).collect();
                if parts.is_empty() {
                    write!(f, "rel (no change)")
                } else {
                    write!(f, "rel {}", parts.join(" "))
                }
            }
            Event::Mood(i) => write!(f, "mood {}", MOODS.get(*i).copied().unwrap_or("?")),
            Event::Episode(s) => write!(f, "ep {s}"),
            Event::Tool { key, value } => write!(f, "tool {key} = {value}"),
        }
    }
}

/// What a run of model output did (`ChatTagResult`).
#[derive(Debug, Clone, Default)]
pub struct TagResult {
    /// Memory, identity or relationship changed.
    pub modified: bool,
    /// The last `<mood:...>` parsed, as an index into `MOODS`.
    pub mood: Option<usize>,
    pub has_ep: bool,
    pub tags_parsed: i32,
    pub events: Vec<Event>,
}

#[derive(Debug, Clone, Default)]
pub struct UserExtract {
    pub changes: i32,
    pub events: Vec<Event>,
}

#[derive(Debug, Clone)]
pub struct Memory {
    pub user_name: String,
    pub user_nick: String,
    /// -100..=100
    pub affinity: i16,
    pub trust: i16,
    pub playfulness: i16,
    /// 0..=100
    pub wired_sync: u8,
    pub current_boot: u16,
    pub entries: Vec<Entry>,
    /// Oldest first, at most `MAX_EPISODES`.
    pub episodes: VecDeque<Episode>,
    pub ep_turn_seq: u16,
    /// NOT in the C: when true, `<tool:key=val>` (non-empty key and value) is consumed as a
    /// recognized tag, recorded in `tools` (replaced by key) and reported as `Event::Tool`.
    /// `chat_memory.c` has no `<tool:` case, so on the N64 today the tag prints verbatim;
    /// that is what happens here when this is false (the default).
    pub sim_tools: bool,
    pub tools: Vec<(String, String)>,
}

// ---- byte helpers (C character classes are ASCII-only) -------------------------------------

fn is_alnum(c: u8) -> bool {
    c.is_ascii_alphanumeric()
}

/// `eq_nocase_n(a, b, n)` with `n = b.len()`: `a` must hold at least that many bytes.
fn starts_nocase(a: &[u8], b: &[u8]) -> bool {
    a.len() >= b.len() && a[..b.len()].eq_ignore_ascii_case(b)
}

fn eq_nocase(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.eq_ignore_ascii_case(b)
}

fn c_str(b: &[u8]) -> &[u8] {
    match b.iter().position(|&c| c == 0) {
        Some(n) => &b[..n],
        None => b,
    }
}

fn ascii(b: Vec<u8>) -> String {
    // every cleaner below keeps 0x20..=0x7E only
    String::from_utf8(b).unwrap_or_default()
}

fn clean_into(cap: usize, src: &[u8], map_space: impl Fn(u8) -> bool, skip: impl Fn(u8) -> bool, hi: u8) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::new();
    if cap == 0 {
        return out;
    }
    let mut prev_space = true;
    for &raw in src {
        if out.len() + 1 >= cap {
            break;
        }
        let mut c = raw;
        if skip(c) {
            continue;
        }
        if map_space(c) {
            c = b' ';
        }
        if c < 0x20 || c > hi {
            continue;
        }
        if c == b' ' {
            if prev_space {
                continue;
            }
            prev_space = true;
        } else {
            prev_space = false;
        }
        out.push(c);
    }
    while out.last() == Some(&b' ') {
        out.pop();
    }
    out
}

/// `copy_clean`: printable ASCII, whitespace collapsed, at most `cap - 1` bytes.
fn copy_clean(cap: usize, src: &[u8]) -> Vec<u8> {
    clean_into(cap, src, |c| matches!(c, b'\r' | b'\n' | b'\t'), |_| false, 0x7E)
}

/// `copy_identity_clean`: also strips the card and tag delimiters, so a name cannot inject
/// `[U:...|B:...]` or `<...>`.
fn copy_identity_clean(cap: usize, src: &[u8]) -> Vec<u8> {
    clean_into(cap, src, |c| matches!(c, b'\r' | b'\n' | b'\t'), |c| matches!(c, b'|' | b'[' | b']' | b'<' | b'>' | b';'), 0x7E)
}

/// `copy_ep_snippet`: card delimiters become spaces.
fn copy_ep_snippet(cap: usize, src: &[u8]) -> Vec<u8> {
    clean_into(cap, src, |c| matches!(c, b'\r' | b'\n' | b'\t' | b'|' | b'[' | b']'), |_| false, 0x7E)
}

fn normalize_key(cap: usize, src: &[u8]) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::new();
    if cap == 0 {
        return out;
    }
    for &raw in src {
        if out.len() + 1 >= cap {
            break;
        }
        let c = raw.to_ascii_lowercase();
        if c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_' || c == b'-' {
            out.push(c);
        } else if c == b' ' && !out.is_empty() && out.last() != Some(&b'_') {
            out.push(b'_');
        }
    }
    while out.last() == Some(&b'_') {
        out.pop();
    }
    if out.is_empty() && cap > 4 {
        return b"note".to_vec();
    }
    out
}

/// `snprintf(buf, cap, "<prefix>%.<prec>s", val)`.
fn fmt_prec(prefix: &str, val: &[u8], prec: usize, cap: usize) -> Vec<u8> {
    let mut out = prefix.as_bytes().to_vec();
    out.extend_from_slice(&val[..val.len().min(prec)]);
    out.truncate(cap.saturating_sub(1));
    out
}

fn clamp_i(v: i32, lo: i32, hi: i32) -> i32 {
    v.max(lo).min(hi)
}

// ---- deterministic severe-slur guard ----------------------------------------------------------

/// Sorted FNV-1a 32-bit hashes of normalized severe hate-slur stems (copied from the C).
const SLUR_HASHES: [u32; 20] = [
    0x029F2BF9, 0x06D6111E, 0x1414E96A, 0x17760EAA, 0x36C9C3B0, 0x7BE1C03D, 0x824E0807, 0x883EEF41, 0x955B3EC5, 0xA4705559, 0xB1F8089D, 0xB5EAF25B, 0xBB7973EA,
    0xC86BE502, 0xD4A3B882, 0xD9EB56DD, 0xDBAAAA0E, 0xDC08AE09, 0xF6A4B84E, 0xF9603045,
];

fn fnv1a(s: &[u8]) -> u32 {
    let mut h: u32 = 0x811C9DC5;
    for &c in s {
        h ^= c as u32;
        h = h.wrapping_mul(0x01000193);
    }
    h
}

fn is_slur_hash(h: u32) -> bool {
    SLUR_HASHES.binary_search(&h).is_ok()
}

fn fold_leet_char(c: u8) -> u8 {
    match c {
        b'A'..=b'Z' => c - b'A' + b'a',
        b'a'..=b'z' => c,
        b'0' => b'o',
        b'1' | b'!' => b'i',
        b'3' => b'e',
        b'4' | b'@' => b'a',
        b'5' | b'$' => b's',
        b'7' => b't',
        _ => 0,
    }
}

fn fold_token(tok: &[u8]) -> Vec<u8> {
    let mut norm = Vec::new();
    for &c in tok {
        if norm.len() >= 32 {
            break;
        }
        let f = fold_leet_char(c);
        if f != 0 {
            norm.push(f);
        }
    }
    norm
}

fn check_token_slur(tok: &[u8]) -> bool {
    let n = tok.len();
    if !(3..=32).contains(&n) {
        return false;
    }
    let mut norm = fold_token(tok);
    if norm.len() >= 3 && is_slur_hash(fnv1a(&norm)) {
        return true;
    }
    // strip trailing digits before leetspeak folding (handle9000)
    let mut trim = n;
    while trim > 0 && tok[trim - 1].is_ascii_digit() {
        trim -= 1;
    }
    if trim >= 3 && trim < n {
        norm = fold_token(&tok[..trim]);
        if norm.len() >= 3 && is_slur_hash(fnv1a(&norm)) {
            return true;
        }
    }
    // collapse runs of three or more of the same letter
    let mut dedup: Vec<u8> = Vec::new();
    for &c in &norm {
        let dk = dedup.len();
        if dk >= 2 && dedup[dk - 1] == c && dedup[dk - 2] == c {
            continue;
        }
        dedup.push(c);
    }
    dedup.len() >= 3 && dedup.len() != norm.len() && is_slur_hash(fnv1a(&dedup))
}

fn contains_slur_bytes(text: &[u8]) -> bool {
    let text = c_str(text);
    if text.is_empty() {
        return false;
    }
    let is_tok = |c: u8| is_alnum(c) || c == b'@' || c == b'$' || c == b'!';
    // pass 1: per word
    let mut p = 0;
    while p < text.len() {
        while p < text.len() && !is_tok(text[p]) {
            p += 1;
        }
        let st = p;
        while p < text.len() && is_tok(text[p]) {
            p += 1;
        }
        if p > st && check_token_slur(&text[st..p]) {
            return true;
        }
    }
    // pass 2: single characters split by separators ("a.b.c", "a b c")
    let mut run: Vec<u8> = Vec::new();
    p = 0;
    while p < text.len() {
        while p < text.len() && !is_tok(text[p]) {
            p += 1;
        }
        let st = p;
        while p < text.len() && is_tok(text[p]) {
            p += 1;
        }
        if p - st == 1 {
            let f = fold_leet_char(text[st]);
            if f != 0 && run.len() < 32 {
                run.push(f);
            }
        } else {
            if run.len() >= 3 && is_slur_hash(fnv1a(&run)) {
                return true;
            }
            run.clear();
        }
    }
    run.len() >= 3 && is_slur_hash(fnv1a(&run))
}

/// Deterministic severe-slur guard (leetspeak / evasion aware); casual profanity passes.
pub fn contains_slur(text: &str) -> bool {
    contains_slur_bytes(text.as_bytes())
}

// ---- Path A helpers ---------------------------------------------------------------------------

fn valid_trailing_boundary(after: &[u8]) -> bool {
    if after.is_empty() || !is_alnum(after[0]) {
        return true;
    }
    // natural inflections (kissing, secrets, promised) but not unrelated words (database)
    const SUFFIXES: [&[u8]; 8] = [b"s", b"d", b"es", b"ed", b"ing", b"er", b"est", b"ly"];
    SUFFIXES.iter().any(|suf| starts_nocase(after, suf) && !after.get(suf.len()).map(|&c| is_alnum(c)).unwrap_or(false))
}

/// Offset just past the first word-bounded, case-insensitive match of `needle`.
fn find_phrase(hay: &[u8], needle: &[u8]) -> Option<usize> {
    let (nl, hl) = (needle.len(), hay.len());
    if nl == 0 || nl > hl {
        return None;
    }
    let need_trail = is_alnum(needle[nl - 1]);
    for i in 0..=hl - nl {
        if i > 0 && is_alnum(hay[i - 1]) {
            continue;
        }
        if need_trail && i + nl < hl && !valid_trailing_boundary(&hay[i + nl..]) {
            continue;
        }
        if hay[i..i + nl].eq_ignore_ascii_case(needle) {
            return Some(i + nl);
        }
    }
    None
}

fn extract_clause(p: &[u8], cap: usize, max_words: i32) -> Vec<u8> {
    let mut start = 0;
    while start < p.len() && matches!(p[start], b' ' | b':' | b',') {
        start += 1;
    }
    let p = &p[start..];
    let mut len = 0;
    let mut words = 0;
    let mut in_word = false;
    while len < p.len() && !matches!(p[len], b'.' | b'!' | b'?' | b'\n' | b';') {
        if p[len] == b' ' {
            if in_word {
                in_word = false;
                words += 1;
                if words >= max_words {
                    break;
                }
            }
        } else {
            in_word = true;
        }
        len += 1;
    }
    copy_clean(cap, &p[..len])
}

// ---- Path B helpers ---------------------------------------------------------------------------

fn parse_kind(s: &[u8]) -> Option<Kind> {
    Kind::ALL.into_iter().find(|k| eq_nocase(s, k.name().as_bytes()))
}

fn parse_mood_name(s: &[u8]) -> Option<usize> {
    MOODS.iter().position(|m| eq_nocase(s, m.as_bytes()))
}

/// `strtol(s, NULL, 10)`, saturating.
fn strtol(s: &[u8]) -> i64 {
    let mut i = 0;
    while i < s.len() && matches!(s[i], b' ' | b'\t' | b'\n' | 0x0B | 0x0C | b'\r') {
        i += 1;
    }
    let mut neg = false;
    if i < s.len() && (s[i] == b'+' || s[i] == b'-') {
        neg = s[i] == b'-';
        i += 1;
    }
    let mut v: i64 = 0;
    while i < s.len() && s[i].is_ascii_digit() {
        v = v.saturating_mul(10).saturating_add((s[i] - b'0') as i64);
        i += 1;
    }
    if neg {
        -v
    } else {
        v
    }
}

fn token_overlap_score(query: &[u8], text: &[u8]) -> i32 {
    if query.is_empty() || text.is_empty() {
        return 0;
    }
    let mut score = 0;
    let mut p = 0;
    while p < query.len() {
        while p < query.len() && !is_alnum(query[p]) {
            p += 1;
        }
        let start = p;
        while p < query.len() && is_alnum(query[p]) {
            p += 1;
        }
        let word = &query[start..p];
        if word.len() < 3 {
            continue; // stop words
        }
        if text.len() >= word.len() && (0..=text.len() - word.len()).any(|i| text[i..i + word.len()].eq_ignore_ascii_case(word)) {
            score += 12;
        }
    }
    score
}

impl Memory {
    pub fn new(current_boot: u16) -> Self {
        Self {
            user_name: String::new(),
            user_nick: String::new(),
            affinity: 0,
            trust: 0,
            playfulness: 0,
            wired_sync: 0,
            current_boot,
            entries: Vec::new(),
            episodes: VecDeque::new(),
            ep_turn_seq: 0,
            sim_tools: false,
            tools: Vec::new(),
        }
    }

    /// Wipes everything but the `sim_tools` switch.
    pub fn clear(&mut self, current_boot: u16) {
        let sim_tools = self.sim_tools;
        *self = Self::new(current_boot);
        self.sim_tools = sim_tools;
    }

    pub fn adjust_rel(&mut self, d_aff: i32, d_trust: i32, d_play: i32, d_wired: i32) {
        self.affinity = clamp_i(self.affinity as i32 + d_aff, -100, 100) as i16;
        self.trust = clamp_i(self.trust as i32 + d_trust, -100, 100) as i16;
        self.playfulness = clamp_i(self.playfulness as i32 + d_play, -100, 100) as i16;
        self.wired_sync = clamp_i(self.wired_sync as i32 + d_wired, 0, 100) as u8;
    }

    pub fn tier(&self) -> Tier {
        let score = self.affinity as i32 * 2 + self.trust as i32;
        if score <= -90 {
            Tier::Hostile
        } else if score <= -25 {
            Tier::Wary
        } else if score < 20 {
            Tier::Stranger
        } else if score < 60 {
            Tier::Acquaintance
        } else if score < 120 {
            Tier::Friend
        } else if score < 190 {
            Tier::Close
        } else {
            Tier::Devoted
        }
    }

    fn set_name_bytes(&mut self, name: &[u8]) -> bool {
        let clean = copy_identity_clean(NAME_LEN, c_str(name));
        if clean.is_empty() || contains_slur_bytes(&clean) {
            return false;
        }
        self.user_name = ascii(clean);
        true
    }

    fn set_nick_bytes(&mut self, nick: &[u8]) -> bool {
        let clean = copy_identity_clean(NAME_LEN, c_str(nick));
        if clean.is_empty() || contains_slur_bytes(&clean) {
            return false;
        }
        self.user_nick = ascii(clean);
        true
    }

    /// Sanitised, capped at 23 characters; an empty or slur name is ignored.
    pub fn set_name(&mut self, name: &str) {
        self.set_name_bytes(name.as_bytes());
    }

    pub fn set_nick(&mut self, nick: &str) {
        self.set_nick_bytes(nick.as_bytes());
    }

    fn evict_score(&self, e: &Entry) -> i32 {
        let age = if self.current_boot > e.recalled_boot { (self.current_boot - e.recalled_boot) as i32 } else { 0 };
        e.importance as i32 * 10 + (e.recall_count.min(20)) as i32 - age * 2
    }

    fn upsert_bytes(&mut self, kind: Kind, key: &[u8], text: &[u8], importance: i32, valence: i32, flags: u8) -> i32 {
        let (key, text) = (c_str(key), c_str(text));
        if text.is_empty() {
            return -1;
        }
        let nkey = normalize_key(KEY_LEN, if key.is_empty() { text } else { key });
        let ntxt = copy_clean(TEXT_LEN, text);
        if ntxt.is_empty() || contains_slur_bytes(&nkey) || contains_slur_bytes(&ntxt) {
            return -1;
        }
        let imp = clamp_i(importance, 1, 10) as u8;
        let val = clamp_i(valence, -10, 10) as i8;
        let (nkey, ntxt) = (ascii(nkey), ascii(ntxt));

        // 1. update in place when the same kind + key exists (unless locked)
        let boot = self.current_boot;
        for (i, e) in self.entries.iter_mut().enumerate() {
            if e.kind == kind && e.key == nkey {
                if e.flags & FLAG_LOCKED != 0 {
                    return i as i32;
                }
                e.text = ntxt;
                if imp > e.importance {
                    e.importance = imp;
                }
                e.valence = val;
                e.flags |= flags;
                e.recalled_boot = boot;
                e.recall_count = e.recall_count.saturating_add(1);
                return i as i32;
            }
        }

        // 2. append while there is room; otherwise evict the lowest-value unpinned slot
        let fresh = Entry { kind, flags, importance: imp, valence: val, created_boot: boot, recalled_boot: boot, recall_count: 1, key: nkey, text: ntxt };
        if self.entries.len() < MAX_ENTRIES {
            self.entries.push(fresh);
            return self.entries.len() as i32 - 1;
        }
        let pick = |mask: u8| -> Option<usize> {
            let mut slot = None;
            let mut worst = i32::MAX;
            for (i, e) in self.entries.iter().enumerate() {
                if e.flags & mask != 0 {
                    continue;
                }
                let score = self.evict_score(e);
                if score < worst {
                    worst = score;
                    slot = Some(i);
                }
            }
            slot
        };
        // all pinned or locked: fall back to the lowest-value pinned (non-locked) entry
        let Some(slot) = pick(FLAG_PINNED | FLAG_LOCKED).or_else(|| pick(FLAG_LOCKED)) else { return -1 };
        self.entries[slot] = fresh;
        slot as i32
    }

    /// Deduplicated upsert: updates the entry with the same kind + key, else appends, else
    /// evicts the lowest-priority unpinned entry. Returns the slot, or -1 when rejected.
    pub fn upsert(&mut self, kind: Kind, key: &str, text: &str, importance: i32, valence: i32, flags: u8) -> i32 {
        self.upsert_bytes(kind, key.as_bytes(), text.as_bytes(), importance, valence, flags)
    }

    fn upsert_event(&mut self, kind: Kind, key: &[u8], text: &[u8], importance: i32, valence: i32, flags: u8, events: &mut Vec<Event>) -> i32 {
        let index = self.upsert_bytes(kind, key, text, importance, valence, flags);
        let (k, t) = match self.entries.get(index.max(0) as usize).filter(|_| index >= 0) {
            Some(e) => (e.key.clone(), e.text.clone()),
            None => (String::from_utf8_lossy(key).into_owned(), String::from_utf8_lossy(text).into_owned()),
        };
        events.push(Event::Upsert { kind, key: k, text: t, index });
        index
    }

    fn rel_event(&mut self, a: i32, t: i32, p: i32, w: i32, events: &mut Vec<Event>) {
        self.adjust_rel(a, t, p, w);
        events.push(Event::Rel { aff: a, trust: t, play: p, wired: w });
    }

    fn forget_key_bytes(&mut self, key: &[u8]) -> bool {
        let key = c_str(key);
        if key.is_empty() {
            return false;
        }
        let nkey = ascii(normalize_key(KEY_LEN, key));
        let before = self.entries.len();
        self.entries.retain(|e| !(e.key == nkey && e.flags & FLAG_LOCKED == 0));
        self.entries.len() != before
    }

    pub fn forget_key(&mut self, key: &str) -> bool {
        self.forget_key_bytes(key.as_bytes())
    }

    pub fn delete_index(&mut self, index: usize) -> bool {
        if index >= self.entries.len() {
            return false;
        }
        self.entries.remove(index);
        true
    }

    pub fn toggle_pin(&mut self, index: usize) -> bool {
        match self.entries.get_mut(index) {
            Some(e) => {
                e.flags ^= FLAG_PINNED;
                true
            }
            None => false,
        }
    }

    /// Path A: heuristic extraction from a user turn ("my name is…", "i like…",
    /// "remember that…", flirting / trust / Wired cues).
    pub fn extract_user(&mut self, prompt: &str) -> UserExtract {
        let mut out = UserExtract::default();
        let prompt = c_str(prompt.as_bytes());
        if prompt.is_empty() {
            return out;
        }
        let ev = &mut out.events;
        let find = |needle: &str| find_phrase(prompt, needle.as_bytes());

        // severe slurs: penalise the relationship without storing the text
        if contains_slur_bytes(prompt) {
            self.rel_event(-10, -10, -4, 0, ev);
            out.changes = 1;
            return out;
        }

        // 1. user name
        if let Some(p) = find("my name is ").or_else(|| find("call me ")) {
            let val = extract_clause(&prompt[p..], NAME_LEN, 2);
            if !val.is_empty() {
                if self.set_name_bytes(&val) {
                    ev.push(Event::Name(self.user_name.clone()));
                }
                let fact = fmt_prec("user's name is ", &val, 40, TEXT_LEN);
                self.upsert_event(Kind::Fact, b"user_name", &fact, 10, 2, FLAG_PINNED, ev);
                out.changes += 1;
            }
        }

        // 2. likes / favourites
        let fav = find("my favorite ").map(|p| extract_clause(&prompt[p..], TEXT_LEN, 6)).filter(|v| !v.is_empty());
        if let Some(val) = fav {
            let fact = fmt_prec("favorite ", &val, 55, TEXT_LEN);
            self.upsert_event(Kind::Like, &val, &fact, 8, 3, 0, ev);
            self.rel_event(2, 2, 0, 0, ev);
            out.changes += 1;
        } else {
            let p = find("i really like ").or_else(|| find("i like ")).or_else(|| find("i enjoy ")).or_else(|| if find("i love you").is_none() { find("i love ") } else { None });
            let val = p.map(|p| extract_clause(&prompt[p..], TEXT_LEN, 5)).filter(|v| !v.is_empty());
            if let Some(val) = val {
                let fact = fmt_prec("likes ", &val, 58, TEXT_LEN);
                self.upsert_event(Kind::Like, &val, &fact, 7, 2, 0, ev);
                self.rel_event(1, 2, 0, 0, ev);
                out.changes += 1;
            }
        }

        // 3. dislikes; "i hate you" is about Lain, not a topic
        if find("i hate you").is_some() {
            self.rel_event(-8, -6, -4, 0, ev);
            self.upsert_event(Kind::Bond, b"conflict", b"user said they hate Lain", 7, -8, 0, ev);
            out.changes += 1;
        } else {
            let p = find("i hate ").or_else(|| find("i dislike "));
            let val = p.map(|p| extract_clause(&prompt[p..], TEXT_LEN, 5)).filter(|v| !v.is_empty());
            if let Some(val) = val {
                let fact = fmt_prec("dislikes ", &val, 55, TEXT_LEN);
                self.upsert_event(Kind::Dislike, &val, &fact, 6, -3, 0, ev);
                out.changes += 1;
            }
        }

        // 4. "remember that …" / "remember: …" / sentence-initial "remember …"
        let mut p = find("remember that ").or_else(|| find("remember:"));
        match p {
            None => {
                let s = prompt.iter().position(|&c| c != b' ' && c != b'\t').unwrap_or(prompt.len());
                let rest = &prompt[s..];
                if rest.len() >= 9 && starts_nocase(rest, b"remember ") && !rest.contains(&b'?') {
                    p = Some(s + 9);
                }
            }
            Some(at) => {
                if prompt[at..].contains(&b'?') {
                    p = None;
                }
            }
        }
        if let Some(p) = p {
            let val = extract_clause(&prompt[p..], TEXT_LEN, 10);
            if !val.is_empty() {
                self.upsert_event(Kind::Note, &val, &val, 8, 1, 0, ev);
                self.rel_event(1, 2, 0, 0, ev);
                out.changes += 1;
            }
        }

        // 5. relationship / flirting / Wired cues
        if find("i love you").is_some() || find("love you").is_some() {
            self.rel_event(8, 4, 4, 0, ev);
            self.upsert_event(Kind::Bond, b"confession", b"user told Lain they love her", 9, 9, 0, ev);
            out.changes += 1;
        } else if ["cute", "pretty", "date", "kiss", "flirt"].iter().any(|w| find(w).is_some()) {
            self.rel_event(4, 1, 5, 0, ev);
            out.changes += 1;
        }
        if ["trust", "secret", "promise"].iter().any(|w| find(w).is_some()) {
            self.rel_event(2, 5, 0, 0, ev);
            out.changes += 1;
        }
        if ["wired", "navi", "knights", "protocol", "layer"].iter().any(|w| find(w).is_some()) {
            self.rel_event(1, 1, 0, 6, ev);
            out.changes += 1;
        }
        out
    }

    /// Executes one control tag (the text between `<` and `>`). False = not a tag.
    fn apply_tag(&mut self, tag: &[u8], res: &mut TagResult) -> bool {
        let len = tag.len();
        if len > 4 && starts_nocase(tag, b"mem:") {
            let body = &tag[4..];
            let Some(eq) = body.iter().position(|&c| c == b'=') else { return false };
            let lhs = &body[..eq];
            let rbuf = copy_clean(TEXT_LEN, &body[eq + 1..]);

            if eq_nocase(lhs, b"name") {
                if self.set_name_bytes(&rbuf) {
                    res.events.push(Event::Name(self.user_name.clone()));
                }
                res.modified = true;
                return true;
            }
            if eq_nocase(lhs, b"nick") {
                if self.set_nick_bytes(&rbuf) {
                    res.events.push(Event::Nick(self.user_nick.clone()));
                }
                res.modified = true;
                return true;
            }
            if eq_nocase(lhs, b"forget") {
                let removed = self.forget_key_bytes(&rbuf);
                if removed {
                    res.modified = true;
                }
                res.events.push(Event::Forget { key: ascii(normalize_key(KEY_LEN, &rbuf)), removed });
                return true;
            }
            let mut kind = Kind::Note;
            let mut key = lhs;
            if let Some(colon) = lhs.iter().position(|&c| c == b':') {
                let Some(parsed) = parse_kind(&lhs[..colon]) else { return false };
                kind = parsed;
                key = &lhs[colon + 1..];
            }
            let kbuf = normalize_key(KEY_LEN, key);
            if self.upsert_event(kind, &kbuf, &rbuf, 7, 0, FLAG_MODEL, &mut res.events) >= 0 {
                res.modified = true;
            }
            return true;
        }

        if len > 4 && starts_nocase(tag, b"rel:") {
            let (mut da, mut dt, mut dp, mut dw) = (0, 0, 0, 0);
            for seg in tag[4..].split(|&c| c == b',') {
                let Some(eq) = seg.iter().position(|&c| c == b'=') else { continue };
                let delta = strtol(&seg[eq + 1..]).clamp(-100, 100) as i32;
                let k = &seg[..eq];
                if eq_nocase(k, b"aff") {
                    da = clamp_i(da + delta, -100, 100);
                } else if eq_nocase(k, b"trust") {
                    dt = clamp_i(dt + delta, -100, 100);
                } else if eq_nocase(k, b"play") {
                    dp = clamp_i(dp + delta, -100, 100);
                } else if eq_nocase(k, b"wired") {
                    dw = clamp_i(dw + delta, -100, 100);
                }
            }
            self.rel_event(da, dt, dp, dw, &mut res.events);
            res.modified = true;
            return true;
        }

        if len > 5 && starts_nocase(tag, b"mood:") {
            if let Some(expr) = parse_mood_name(&tag[5..]) {
                res.mood = Some(expr);
                res.events.push(Event::Mood(expr));
                return true;
            }
        }

        if len > 3 && starts_nocase(tag, b"ep:") {
            let ebuf = copy_clean(EP_TEXT_LEN, &tag[3..]);
            if !ebuf.is_empty() && self.add_episode_summary_bytes(&ebuf, 0) {
                res.modified = true;
                res.has_ep = true;
                res.events.push(Event::Episode(self.episodes.back().map(|e| e.summary.clone()).unwrap_or_default()));
                return true;
            }
            return false;
        }

        // Not in chat_memory.c: simulated tool calls.
        if self.sim_tools && len > 5 && starts_nocase(tag, b"tool:") {
            let body = &tag[5..];
            if let Some(eq) = body.iter().position(|&c| c == b'=') {
                let key = ascii(copy_clean(TEXT_LEN, &body[..eq]));
                let value = ascii(copy_clean(TEXT_LEN, &body[eq + 1..]));
                if !key.is_empty() && !value.is_empty() {
                    match self.tools.iter_mut().find(|(k, _)| *k == key) {
                        Some(slot) => slot.1 = value.clone(),
                        None => self.tools.push((key.clone(), value.clone())),
                    }
                    res.events.push(Event::Tool { key, value });
                    return true;
                }
            }
        }
        false
    }

    /// Path B on bytes: strips and executes inline tags, returning the visible bytes (at most
    /// `visible_cap - 1` of them, as the C's output buffer).
    pub fn process_model_output_raw(&mut self, raw: &[u8], visible_cap: usize) -> (Vec<u8>, TagResult) {
        let raw = c_str(raw);
        let mut res = TagResult::default();
        let mut out: Vec<u8> = Vec::new();
        let mut written = 0usize;
        let mut last_was_space = false;
        let mut p = 0;
        while p < raw.len() {
            if raw[p] == b'<' {
                if let Some(rel) = raw[p + 1..].iter().position(|&c| c == b'>') {
                    let close = p + 1 + rel;
                    if rel <= 96 && self.apply_tag(&raw[p + 1..close], &mut res) {
                        res.tags_parsed += 1;
                        p = close + 1;
                        while p < raw.len() && raw[p] == b' ' && (written == 0 || last_was_space) {
                            p += 1;
                        }
                        continue;
                    }
                }
            }
            if visible_cap > 0 {
                if written + 1 < visible_cap {
                    out.push(raw[p]);
                    written += 1;
                    last_was_space = raw[p] == b' ';
                }
            } else {
                written += 1;
                last_was_space = raw[p] == b' ';
            }
            p += 1;
        }
        // last-line fail-safe: never show a severe slur
        if visible_cap > 0 && written > 0 && contains_slur_bytes(&out) {
            out = b"..."[..3.min(visible_cap - 1)].to_vec();
        }
        (out, res)
    }

    /// Path B: strips and executes inline tags; returns the visible text.
    pub fn process_model_output(&mut self, raw: &[u8], visible_cap: usize) -> (String, TagResult) {
        let (vis, res) = self.process_model_output_raw(raw, visible_cap);
        (String::from_utf8_lossy(&vis).into_owned(), res)
    }

    /// Top-K retrieval by keyword overlap, pin, importance and recency. `touch` marks the
    /// returned entries as recalled.
    pub fn retrieve(&mut self, query: &str, max_k: usize, touch: bool) -> Vec<usize> {
        self.retrieve_bytes(c_str(query.as_bytes()), max_k, touch)
    }

    fn retrieve_bytes(&mut self, query: &[u8], max_k: usize, touch: bool) -> Vec<usize> {
        if max_k == 0 || self.entries.is_empty() {
            return Vec::new();
        }
        let kcap = max_k.min(16);
        let mut best: Vec<(i32, usize)> = Vec::with_capacity(kcap + 1);
        for (i, e) in self.entries.iter().enumerate() {
            let age = if self.current_boot > e.recalled_boot { (self.current_boot - e.recalled_boot) as i32 } else { 0 };
            let mut sc = e.importance as i32 * 2 + if e.flags & FLAG_PINNED != 0 { 10 } else { 0 } - age.min(10);
            sc += token_overlap_score(query, e.key.as_bytes()) * 2;
            sc += token_overlap_score(query, e.text.as_bytes());
            // entity boost when the entry mentions the user's name or nickname
            if !self.user_name.is_empty() && token_overlap_score(self.user_name.as_bytes(), e.text.as_bytes()) > 0 {
                sc += 6;
            }
            if !self.user_nick.is_empty() && token_overlap_score(self.user_nick.as_bytes(), e.text.as_bytes()) > 0 {
                sc += 6;
            }
            if best.len() == kcap {
                if sc <= best[kcap - 1].0 {
                    continue;
                }
                best.pop();
            }
            // insertion sort, earlier entries win ties
            let mut pos = best.len();
            while pos > 0 && sc > best[pos - 1].0 {
                pos -= 1;
            }
            best.insert(pos, (sc, i));
        }
        let out: Vec<usize> = best.into_iter().map(|(_, i)| i).collect();
        if touch {
            for &i in &out {
                let e = &mut self.entries[i];
                e.recalled_boot = self.current_boot;
                e.recall_count = e.recall_count.saturating_add(1);
            }
        }
        out
    }

    fn push_episode(&mut self, valence: i8, flags: u8, summary: Vec<u8>) {
        self.ep_turn_seq = self.ep_turn_seq.wrapping_add(1);
        self.episodes.push_back(Episode { turn_id: self.ep_turn_seq, boot: self.current_boot, valence, flags, summary: ascii(summary) });
        while self.episodes.len() > MAX_EPISODES {
            self.episodes.pop_front();
        }
    }

    fn add_episode_summary_bytes(&mut self, summary: &[u8], valence: i8) -> bool {
        let sbuf = copy_ep_snippet(EP_TEXT_LEN, c_str(summary));
        if sbuf.is_empty() {
            return false;
        }
        self.push_episode(valence, 2, sbuf);
        true
    }

    /// A model-written (`<ep:...>`) abstractive episode, at most 41 characters.
    pub fn add_episode_summary(&mut self, summary: &str, valence: i8) -> bool {
        self.add_episode_summary_bytes(summary.as_bytes(), valence)
    }

    /// An extractive `u:<user>;l:<reply>` episode from the two turns.
    pub fn add_episode(&mut self, user_turn: &str, lain_reply: &str, valence: i8) -> bool {
        let us = copy_ep_snippet(20, c_str(user_turn.as_bytes()));
        let ls = copy_ep_snippet(20, c_str(lain_reply.as_bytes()));
        if us.is_empty() && ls.is_empty() {
            return false;
        }
        let mut s: Vec<u8> = Vec::new();
        if !us.is_empty() && !ls.is_empty() {
            s.extend_from_slice(b"u:");
            s.extend_from_slice(&us[..us.len().min(16)]);
            s.extend_from_slice(b";l:");
            s.extend_from_slice(&ls[..ls.len().min(16)]);
        } else if !us.is_empty() {
            s.extend_from_slice(b"u:");
            s.extend_from_slice(&us[..us.len().min(38)]);
        } else {
            s.extend_from_slice(b"l:");
            s.extend_from_slice(&ls[..ls.len().min(38)]);
        }
        s.truncate(EP_TEXT_LEN - 1);
        self.push_episode(valence, 1, s);
        true
    }

    /// Episode by age: 0 is the newest.
    pub fn episode(&self, rev_idx: usize) -> Option<&Episode> {
        self.episodes.len().checked_sub(1 + rev_idx).and_then(|i| self.episodes.get(i))
    }

    /// `chat_memory_format_context_ex`: the prompt card, built into a `cap`-byte buffer.
    /// Verbose: `[U:name|B:tier(a+N,t+N,p+N,wN)|M:fact; fact|E:newest/best-match]`.
    /// Compact: `[U:name|tier|fact,fact|E:...]`. Empty when `cap < 8`.
    pub fn format_context(&mut self, query: &str, cap: usize, max_k: i32, compact: bool, include_episodes: bool) -> String {
        if cap < 8 {
            return String::new();
        }
        let query = c_str(query.as_bytes());
        let name = if self.user_name.is_empty() { "?" } else { &self.user_name };
        let header = if compact {
            format!("[U:{}|{}", name, self.tier().name())
        } else {
            format!("[U:{}|B:{}(a{:+},t{:+},p{:+},w{})", name, self.tier().name(), self.affinity, self.trust, self.playfulness, self.wired_sync)
        };
        // snprintf writes at most cap - 1 bytes
        let mut out: Vec<u8> = header.as_bytes()[..header.len().min(cap - 1)].to_vec();
        let mut pos = out.len();

        let got = if max_k > 0 { self.retrieve_bytes(query, max_k as usize, false) } else { Vec::new() };
        if !got.is_empty() && pos + 5 < cap {
            out.extend_from_slice(if compact { b"|" } else { b"|M:" });
            pos = out.len();
            let sep: &[u8] = if compact { b"," } else { b"; " };
            for (i, &idx) in got.iter().enumerate() {
                let txt = self.entries[idx].text.as_bytes();
                let need = txt.len() + if i > 0 { sep.len() } else { 0 } + 2;
                if pos + need >= cap {
                    break;
                }
                if i > 0 {
                    out.extend_from_slice(sep);
                }
                out.extend_from_slice(txt);
                pos = out.len();
            }
        }
        if include_episodes && !self.episodes.is_empty() && pos + 8 < cap {
            // newest episode, plus the older one that best matches the query
            let mut best_ep = 0usize;
            let mut best_sc = 0;
            for r in 1..self.episodes.len() {
                let Some(ep) = self.episode(r) else { continue };
                if ep.summary.is_empty() {
                    continue;
                }
                let sc = token_overlap_score(query, ep.summary.as_bytes());
                if sc > best_sc {
                    best_sc = sc;
                    best_ep = r;
                }
            }
            let ep0 = self.episode(0).map(|e| e.summary.clone()).unwrap_or_default();
            if !ep0.is_empty() && pos + ep0.len() + 5 < cap {
                out.extend_from_slice(b"|E:");
                out.extend_from_slice(ep0.as_bytes());
                pos = out.len();
                if best_ep > 0 {
                    let ep1 = self.episode(best_ep).map(|e| e.summary.clone()).unwrap_or_default();
                    if !ep1.is_empty() && pos + ep1.len() + 4 < cap {
                        out.push(b'/');
                        out.extend_from_slice(ep1.as_bytes());
                        pos = out.len();
                    }
                }
            }
        }
        if pos + 2 < cap {
            out.push(b']');
        } else {
            out.truncate(cap - 2);
            out.push(b']');
        }
        ascii(out)
    }
}

/// Streaming `<...>` control-tag filter (`ChatTagStream`): buffers a partial tag across
/// token boundaries so tags execute live and never flash raw `<` in the transcript.
/// Non-tag prose (`<3`, `a < b`) flushes through.
#[derive(Debug, Clone, Default)]
pub struct TagStream {
    buf: Vec<u8>,
    capturing: bool,
}

impl TagStream {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        self.buf.clear();
        self.capturing = false;
    }

    /// A `<` has been seen and its tag is still open.
    pub fn capturing(&self) -> bool {
        self.capturing
    }

    pub fn feed_raw(&mut self, mem: &mut Memory, input: &[u8]) -> (Vec<u8>, TagResult) {
        let mut agg = TagResult::default();
        let mut out: Vec<u8> = Vec::new();
        for &c in input {
            if !self.capturing {
                if c == b'<' {
                    self.capturing = true;
                    self.buf.clear();
                    self.buf.push(b'<');
                } else {
                    out.push(c);
                }
                continue;
            }
            // inside a potential <...> tag
            if c == b'<' || c == b'\n' || c == b'\r' || self.buf.len() >= TAG_STREAM_CAP - 2 {
                // not a single-line control tag: release the buffered prose
                out.append(&mut self.buf);
                if c == b'<' {
                    self.buf.push(b'<');
                    self.capturing = true;
                } else {
                    self.capturing = false;
                    out.push(c);
                }
                continue;
            }
            self.buf.push(c);
            if c == b'>' {
                let (vis, one) = mem.process_model_output_raw(&self.buf, TAG_STREAM_CAP);
                if one.tags_parsed > 0 {
                    agg.tags_parsed += one.tags_parsed;
                    agg.modified |= one.modified;
                    if one.mood.is_some() {
                        agg.mood = one.mood;
                    }
                    agg.has_ep |= one.has_ep;
                    agg.events.extend(one.events);
                    out.extend_from_slice(&vis);
                } else {
                    // unknown <...>: verbatim
                    out.extend_from_slice(&self.buf);
                }
                self.buf.clear();
                self.capturing = false;
            }
        }
        (out, agg)
    }

    /// Feeds model output bytes; returns the visible text released so far and what the
    /// completed tags did.
    pub fn feed(&mut self, mem: &mut Memory, input: &[u8]) -> (String, TagResult) {
        let (out, res) = self.feed_raw(mem, input);
        (String::from_utf8_lossy(&out).into_owned(), res)
    }

    pub fn flush_raw(&mut self) -> Vec<u8> {
        let out = if self.capturing { std::mem::take(&mut self.buf) } else { Vec::new() };
        self.reset();
        out
    }

    /// End of the reply: an unterminated `<...` is released as prose.
    pub fn flush(&mut self) -> String {
        String::from_utf8_lossy(&self.flush_raw()).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_tag_is_verbatim_by_default_like_the_c() {
        let mut m = Memory::new(1);
        let (vis, res) = m.process_model_output(b"<mood:smile>ok <tool:outfit=cyberia> done", 256);
        assert_eq!(vis, "ok <tool:outfit=cyberia> done");
        assert_eq!(res.tags_parsed, 1);
        assert!(m.tools.is_empty());
    }

    #[test]
    fn sim_tools_consumes_and_records() {
        let mut m = Memory::new(1);
        m.sim_tools = true;
        let (vis, res) = m.process_model_output(b"ok <tool:outfit=cyberia><tool:scene=signal> done <tool:bad> <tool:outfit=school>", 256);
        assert_eq!(vis, "ok done <tool:bad> ");
        assert_eq!(res.tags_parsed, 3);
        assert!(!res.modified);
        assert_eq!(m.tools, vec![("outfit".to_string(), "school".to_string()), ("scene".to_string(), "signal".to_string())]);
        assert!(res.events.contains(&Event::Tool { key: "scene".into(), value: "signal".into() }));

        // streaming, one byte at a time
        let mut ts = TagStream::new();
        let mut vis = String::new();
        for b in b"a<tool:sfx=hum>b" {
            vis.push_str(&ts.feed(&mut m, &[*b]).0);
        }
        vis.push_str(&ts.flush());
        assert_eq!(vis, "ab");
        assert!(m.tools.iter().any(|(k, v)| k == "sfx" && v == "hum"));

        m.clear(2);
        assert!(m.sim_tools && m.tools.is_empty());
    }

    #[test]
    fn events_describe_changes() {
        let mut m = Memory::new(1);
        let x = m.extract_user("my name is Alice. I like retro games.");
        assert_eq!(x.changes, 2);
        assert_eq!(x.events[0], Event::Name("Alice".into()));
        assert!(matches!(&x.events[1], Event::Upsert { kind: Kind::Fact, key, index: 0, .. } if key == "user_name"));
        assert_eq!(format!("{}", Event::Rel { aff: 7, trust: -4, play: 0, wired: 0 }), "rel aff+7 trust-4");
        assert_eq!(format!("{}", Event::Mood(17)), "mood blush");
        assert_eq!(Kind::parse("DisLike"), Some(Kind::Dislike));
        assert_eq!(Kind::from_u8(6), Some(Kind::Note));
        assert_eq!(Kind::from_u8(0), None);
    }
}
