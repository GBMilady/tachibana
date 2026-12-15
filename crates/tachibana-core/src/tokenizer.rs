//! Pure-Rust, zero-C-dependency `TextTokenizer` trait and multi-format implementations:
//! - [`crate::tok::Tokenizer`] (`LNKT v1` binary format)
//! - [`HfJsonTokenizer`] (HuggingFace `tokenizer.json`: ByteLevel BPE with GPT-2 / Llama-3 / Qwen4
//!   UTF-8 DFA pre-tokenizer, $O(N \log N)$ ID-based BPE + word cache, Metaspace BPE,
//!   SentencePiece Unigram Viterbi with compact byte prefix trie, and WordPiece)
//! - [`GgufTokenizer`] (embedded GGUF `tokenizer.ggml.*` vocabularies)

use crate::gguf::{GgufFile, GgufValue};
use crate::tok::Tokenizer as LnktTokenizer;
use anyhow::{anyhow, bail, Context, Result};
use serde_json::Value;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::path::Path;
use std::sync::RwLock;

/// Architecture-agnostic tokenizer contract for `tachibana-core`.
pub trait TextTokenizer: Send + Sync {
    fn kind(&self) -> &'static str;
    fn vocab_size(&self) -> usize;
    fn bos_id(&self) -> Option<u32>;
    fn eos_id(&self) -> Option<u32>;
    fn encode(&self, text: &str, add_bos: bool, add_eos: bool) -> Vec<u32>;
    fn decode(&self, ids: &[u32]) -> String;
    fn piece_text(&self, id: u32) -> Option<String>;
    fn is_special(&self, id: u32) -> bool;
}

impl TextTokenizer for LnktTokenizer {
    fn kind(&self) -> &'static str {
        "lnkt-v1"
    }
    fn vocab_size(&self) -> usize {
        LnktTokenizer::vocab_size(self)
    }
    fn bos_id(&self) -> Option<u32> {
        Some(self.bos)
    }
    fn eos_id(&self) -> Option<u32> {
        Some(self.eos)
    }
    fn encode(&self, text: &str, add_bos: bool, add_eos: bool) -> Vec<u32> {
        LnktTokenizer::encode(self, text, add_bos, add_eos)
    }
    fn decode(&self, ids: &[u32]) -> String {
        LnktTokenizer::decode(self, ids)
    }
    fn piece_text(&self, id: u32) -> Option<String> {
        self.pieces.get(id as usize).map(|p| String::from_utf8_lossy(&p.text).into_owned())
    }
    fn is_special(&self, id: u32) -> bool {
        LnktTokenizer::is_special(self, id)
    }
}

// ---- GPT-2 / Llama-3 / Qwen2 / Qwen4 ByteLevel unicode bijection -------------------------

fn bytes_to_unicode_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    bs.extend(b'!'..=b'~');
    bs.extend(0xA1u8..=0xACu8);
    bs.extend(0xAEu8..=0xFFu8);
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut enc = ['\0'; 256];
    let mut dec = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs) {
        let ch = char::from_u32(c).unwrap();
        enc[b as usize] = ch;
        dec.insert(ch, b);
    }
    (enc, dec)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ByteLevelStyle {
    /// GPT-2 / HF `ByteLevel(use_regex=true)` splitting.
    Gpt2,
    /// Llama-3 / Qwen2 / Qwen4 `cl100k` / 1-3 digit & case-insensitive contraction splitting.
    Cl100kLlama3,
    /// No regex split (`ByteLevel(use_regex=false)` without a `Split` pre-tokenizer).
    Raw,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PreTokMode {
    ByteLevel(ByteLevelStyle),
    Metaspace(char),
    Whitespace,
    None,
}

/// Compact byte-level prefix trie for fast $O(L)$ Unigram Viterbi lookup without per-substring hashing.
#[derive(Debug, Clone)]
struct TrieNode {
    children: Vec<(u8, u32)>,
    token_id: Option<u32>,
    score: f32,
}

impl TrieNode {
    fn new() -> Self {
        Self { children: Vec::new(), token_id: None, score: 0.0 }
    }
}

#[derive(Debug, Clone)]
struct ByteTrie {
    nodes: Vec<TrieNode>,
}

impl ByteTrie {
    fn build(id_to_token: &[String], scores: &[f32]) -> Self {
        let mut nodes = vec![TrieNode::new()];
        for (id, piece) in id_to_token.iter().enumerate() {
            if piece.is_empty() {
                continue;
            }
            let mut cur = 0usize;
            for &b in piece.as_bytes() {
                let next = match nodes[cur].children.binary_search_by_key(&b, |&(k, _)| k) {
                    Ok(idx) => nodes[cur].children[idx].1 as usize,
                    Err(idx) => {
                        let new_id = nodes.len() as u32;
                        nodes.push(TrieNode::new());
                        nodes[cur].children.insert(idx, (b, new_id));
                        new_id as usize
                    }
                };
                cur = next;
            }
            let sc = scores.get(id).copied().unwrap_or(-10.0);
            if nodes[cur].token_id.is_none() || sc > nodes[cur].score {
                nodes[cur].token_id = Some(id as u32);
                nodes[cur].score = sc;
            }
        }
        Self { nodes }
    }

    #[inline]
    fn step(&self, node: usize, byte: u8) -> Option<usize> {
        let ch = &self.nodes[node].children;
        ch.binary_search_by_key(&byte, |&(k, _)| k).ok().map(|idx| ch[idx].1 as usize)
    }
}

/// Thread-safe bounded word cache (`16,384` entries) for hot BPE chunks.
#[derive(Debug)]
struct WordCache {
    map: RwLock<HashMap<String, Vec<u32>>>,
}

impl WordCache {
    const MAX_ENTRIES: usize = 16_384;

    fn new() -> Self {
        Self { map: RwLock::new(HashMap::new()) }
    }

    #[inline]
    fn get_into(&self, key: &str, out: &mut Vec<u32>) -> bool {
        if let Ok(guard) = self.map.read() {
            if let Some(ids) = guard.get(key) {
                out.extend_from_slice(ids);
                return true;
            }
        }
        false
    }

    #[inline]
    fn insert(&self, key: &str, ids: &[u32]) {
        if key.len() > 64 {
            return;
        }
        if let Ok(mut guard) = self.map.write() {
            if guard.len() < Self::MAX_ENTRIES {
                guard.entry(key.to_string()).or_insert_with(|| ids.to_vec());
            }
        }
    }
}

impl Clone for WordCache {
    fn clone(&self) -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone)]
enum ModelAlgo {
    Bpe {
        /// `(left_id, right_id) -> (rank, merged_id)` for O(N log N) integer-ID BPE.
        pair_ranks: HashMap<(u32, u32), (u32, u32)>,
        /// Single-char -> token ID lookup avoiding per-char `String` allocations.
        char_to_id: HashMap<char, u32>,
        unk_id: Option<u32>,
    },
    Unigram {
        trie: ByteTrie,
        unk_id: u32,
    },
    WordPiece {
        continuing_prefix: String,
        unk_id: u32,
        max_input_chars: usize,
    },
}

/// Pure-Rust HuggingFace `tokenizer.json` and GGUF embedded tokenizer implementation.
#[derive(Debug, Clone)]
pub struct HfJsonTokenizer {
    kind_label: &'static str,
    id_to_token: Vec<String>,
    token_to_id: HashMap<String, u32>,
    special_ids: HashSet<u32>,
    /// Longest-first special/added token matchers `(text, id)`.
    special_matchers: Vec<(String, u32)>,
    /// Quick first-byte lookup bitset for special matchers (`256`-bit mask) so plain text skips matcher scans!
    special_first_bytes: [u64; 4],
    bos: Option<u32>,
    eos: Option<u32>,
    pre_tok: PreTokMode,
    algo: ModelAlgo,
    byte_enc: [char; 256],
    byte_dec: HashMap<char, u8>,
    byte_fallback: bool,
    byte_fallback_ids: [Option<u32>; 256],
    word_cache: WordCache,
}

fn parse_byte_fallback(tok: &str) -> Option<u8> {
    if tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
        u8::from_str_radix(&tok[3..5], 16).ok()
    } else {
        None
    }
}

fn build_special_first_bytes(matchers: &[(String, u32)]) -> [u64; 4] {
    let mut mask = [0u64; 4];
    for (s, _) in matchers {
        if let Some(&b) = s.as_bytes().first() {
            mask[(b >> 6) as usize] |= 1u64 << (b & 63);
        }
    }
    mask
}

fn build_byte_fallback_ids(token_to_id: &HashMap<String, u32>) -> [Option<u32>; 256] {
    let mut ids = [None; 256];
    for b in 0u8..=255 {
        let key = format!("<0x{b:02X}>");
        ids[b as usize] = token_to_id.get(&key).copied();
    }
    ids
}

fn build_bpe_tables(
    raw_merges: &[(String, String)],
    token_to_id: &HashMap<String, u32>,
) -> (HashMap<(u32, u32), (u32, u32)>, HashMap<char, u32>) {
    let mut pair_ranks = HashMap::with_capacity(raw_merges.len());
    let mut merged_buf = String::new();
    for (rank, (a, b)) in raw_merges.iter().enumerate() {
        let Some(&id_a) = token_to_id.get(a) else { continue };
        let Some(&id_b) = token_to_id.get(b) else { continue };
        merged_buf.clear();
        merged_buf.push_str(a);
        merged_buf.push_str(b);
        let Some(&merged_id) = token_to_id.get(&merged_buf) else { continue };
        pair_ranks.entry((id_a, id_b)).or_insert((rank as u32, merged_id));
    }
    let mut char_to_id = HashMap::new();
    for (tok, &id) in token_to_id {
        let mut it = tok.chars();
        if let (Some(ch), None) = (it.next(), it.next()) {
            char_to_id.entry(ch).or_insert(id);
        }
    }
    (pair_ranks, char_to_id)
}

fn detect_pre_tok(v: &Value) -> (PreTokMode, bool) {
    let mut mode = PreTokMode::None;
    let mut byte_fallback = false;
    let mut has_cl100k_split = false;

    let check = |node: &Value, mode: &mut PreTokMode, bf: &mut bool, cl100k: &mut bool| {
        let ty = node.get("type").and_then(Value::as_str).unwrap_or("");
        match ty {
            "Split" => {
                if let Some(pat) = node.get("pattern").and_then(|p| p.get("Regex")).and_then(Value::as_str) {
                    if pat.contains("{1,3}") || pat.contains("(?i:'s") {
                        *cl100k = true;
                    }
                }
            }
            "ByteLevel" => {
                let use_regex = node.get("use_regex").and_then(Value::as_bool).unwrap_or(true);
                let style = if *cl100k {
                    ByteLevelStyle::Cl100kLlama3
                } else if use_regex {
                    ByteLevelStyle::Gpt2
                } else {
                    ByteLevelStyle::Raw
                };
                *mode = PreTokMode::ByteLevel(style);
            }
            "Metaspace" => {
                let rep = node.get("replacement").and_then(Value::as_str).and_then(|s| s.chars().next()).unwrap_or('\u{2581}');
                *mode = PreTokMode::Metaspace(rep);
            }
            "Whitespace" | "WhitespaceSplit" | "BertPreTokenizer" => {
                if *mode == PreTokMode::None {
                    *mode = PreTokMode::Whitespace;
                }
            }
            "ByteFallback" => *bf = true,
            _ => {}
        }
    };

    if let Some(pt) = v.get("pre_tokenizer") {
        check(pt, &mut mode, &mut byte_fallback, &mut has_cl100k_split);
        if let Some(arr) = pt.get("pretokenizers").and_then(Value::as_array) {
            for sub in arr {
                check(sub, &mut mode, &mut byte_fallback, &mut has_cl100k_split);
            }
        }
    }
    if let Some(dec) = v.get("decoder") {
        // Don't clobber an already-detected ByteLevel style from pre_tokenizer when scanning decoder.
        let mut dec_mode = PreTokMode::None;
        let mut dec_cl100k = has_cl100k_split;
        check(dec, &mut dec_mode, &mut byte_fallback, &mut dec_cl100k);
        if let Some(arr) = dec.get("decoders").and_then(Value::as_array) {
            for sub in arr {
                check(sub, &mut dec_mode, &mut byte_fallback, &mut dec_cl100k);
            }
        }
        if mode == PreTokMode::None && dec_mode != PreTokMode::None {
            mode = dec_mode;
        }
    }
    (mode, byte_fallback)
}

// ---- Zero-Dependency Hand-Written UTF-8 Pre-Tokenizer DFAs -------------------------------

#[inline]
fn is_letter(c: char) -> bool {
    c.is_alphabetic()
}

#[inline]
fn is_number(c: char) -> bool {
    c.is_numeric()
}

#[inline]
fn match_contraction(rest: &str, case_insensitive: bool) -> Option<usize> {
    let bytes = rest.as_bytes();
    if bytes.len() < 2 || bytes[0] != b'\'' {
        return None;
    }
    let eq = |a: u8, b: u8| if case_insensitive { a.to_ascii_lowercase() == b } else { a == b };
    // 3-byte contractions first: 're, 've, 'll
    if bytes.len() >= 3 {
        if (eq(bytes[1], b'r') && eq(bytes[2], b'e'))
            || (eq(bytes[1], b'v') && eq(bytes[2], b'e'))
            || (eq(bytes[1], b'l') && eq(bytes[2], b'l'))
        {
            return Some(3);
        }
    }
    // 2-byte contractions: 's, 't, 'm, 'd
    if eq(bytes[1], b's') || eq(bytes[1], b't') || eq(bytes[1], b'm') || eq(bytes[1], b'd') {
        return Some(2);
    }
    None
}

/// Splits `text` using the exact GPT-2 regex DFA:
/// `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
fn split_gpt2<'a>(text: &'a str, out: &mut Vec<&'a str>) {
    let mut i = 0usize;
    let n = text.len();
    while i < n {
        let rest = &text[i..];
        // 1. English contractions
        if let Some(len) = match_contraction(rest, false) {
            out.push(&text[i..i + len]);
            i += len;
            continue;
        }
        let mut chars = rest.char_indices();
        let (_, c0) = chars.next().unwrap();

        // Check optional leading ASCII space (0x20) followed by letter / number / symbol
        let (has_sp, first_after, start_after) = if c0 == ' ' {
            match chars.next() {
                Some((off, c1)) => (true, Some(c1), off),
                None => (true, None, 1),
            }
        } else {
            (false, Some(c0), 0)
        };

        if let Some(ch) = first_after {
            // 2. ` ?\p{L}+`
            if is_letter(ch) {
                let mut end = start_after + ch.len_utf8();
                for (off, c) in rest[end..].char_indices() {
                    if !is_letter(c) {
                        end += off;
                        break;
                    }
                    if end + off + c.len_utf8() == rest.len() {
                        end = rest.len();
                        break;
                    }
                }
                if end == start_after + ch.len_utf8() {
                    // Check if entire remaining tail was letters
                    if rest[end..].chars().all(is_letter) {
                        end = rest.len();
                    }
                }
                out.push(&text[i..i + end]);
                i += end;
                continue;
            }
            // 3. ` ?\p{N}+`
            if is_number(ch) {
                let mut end = start_after + ch.len_utf8();
                for (off, c) in rest[end..].char_indices() {
                    if !is_number(c) {
                        end += off;
                        break;
                    }
                    if end + off + c.len_utf8() == rest.len() {
                        end = rest.len();
                        break;
                    }
                }
                if end == start_after + ch.len_utf8() && rest[end..].chars().all(is_number) {
                    end = rest.len();
                }
                out.push(&text[i..i + end]);
                i += end;
                continue;
            }
            // 4. ` ?[^\s\p{L}\p{N}]+`
            if !ch.is_whitespace() {
                let mut end = start_after + ch.len_utf8();
                for (off, c) in rest[end..].char_indices() {
                    if c.is_whitespace() || is_letter(c) || is_number(c) {
                        end += off;
                        break;
                    }
                    if end + off + c.len_utf8() == rest.len() {
                        end = rest.len();
                        break;
                    }
                }
                if end == start_after + ch.len_utf8()
                    && rest[end..].chars().all(|c| !c.is_whitespace() && !is_letter(c) && !is_number(c))
                {
                    end = rest.len();
                }
                out.push(&text[i..i + end]);
                i += end;
                continue;
            }
        }

        // 5 & 6. `\s+(?!\S)|\s+`
        let _ = has_sp;
        let mut ws_end = 0usize;
        let mut last_ws_start = 0usize;
        let mut ws_count = 0usize;
        let mut followed_by_non_ws = false;
        for (off, c) in rest.char_indices() {
            if c.is_whitespace() {
                last_ws_start = off;
                ws_end = off + c.len_utf8();
                ws_count += 1;
            } else {
                followed_by_non_ws = true;
                break;
            }
        }
        let take = if followed_by_non_ws && ws_count > 1 {
            last_ws_start
        } else {
            ws_end.max(c0.len_utf8())
        };
        out.push(&text[i..i + take]);
        i += take;
    }
}

/// Splits `text` using the Llama-3 / Qwen2 / Qwen4 `cl100k` UTF-8 DFA:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn split_cl100k_llama3<'a>(text: &'a str, out: &mut Vec<&'a str>) {
    let mut i = 0usize;
    let n = text.len();
    while i < n {
        let rest = &text[i..];
        // 1. Case-insensitive contractions
        if let Some(len) = match_contraction(rest, true) {
            out.push(&text[i..i + len]);
            i += len;
            continue;
        }
        let mut chars = rest.char_indices();
        let (_, c0) = chars.next().unwrap();

        // 2. `[^\r\n\p{L}\p{N}]?\p{L}+`
        if is_letter(c0) {
            let mut end = c0.len_utf8();
            for (off, c) in rest[end..].char_indices() {
                if !is_letter(c) {
                    end += off;
                    break;
                }
                if end + off + c.len_utf8() == rest.len() {
                    end = rest.len();
                    break;
                }
            }
            if end == c0.len_utf8() && rest[end..].chars().all(is_letter) {
                end = rest.len();
            }
            out.push(&text[i..i + end]);
            i += end;
            continue;
        }
        if c0 != '\r' && c0 != '\n' && !is_number(c0) {
            if let Some((off1, c1)) = chars.next() {
                if is_letter(c1) {
                    let mut end = off1 + c1.len_utf8();
                    for (off, c) in rest[end..].char_indices() {
                        if !is_letter(c) {
                            end += off;
                            break;
                        }
                        if end + off + c.len_utf8() == rest.len() {
                            end = rest.len();
                            break;
                        }
                    }
                    if end == off1 + c1.len_utf8() && rest[end..].chars().all(is_letter) {
                        end = rest.len();
                    }
                    out.push(&text[i..i + end]);
                    i += end;
                    continue;
                }
            }
        }

        // 3. `\p{N}{1,3}` (1 to 3 digits)
        if is_number(c0) {
            let mut end = c0.len_utf8();
            let mut cnt = 1usize;
            for (off, c) in rest[end..].char_indices() {
                if !is_number(c) || cnt >= 3 {
                    end += off;
                    break;
                }
                cnt += 1;
                if end + off + c.len_utf8() == rest.len() || cnt == 3 {
                    end = end + off + c.len_utf8();
                    break;
                }
            }
            out.push(&text[i..i + end]);
            i += end;
            continue;
        }

        // 4. ` ?[^\s\p{L}\p{N}]+[\r\n]*`
        let (p_start, p_char) = if c0 == ' ' {
            match rest[1..].chars().next() {
                Some(c1) if !c1.is_whitespace() && !is_letter(c1) && !is_number(c1) => (1usize, Some(c1)),
                _ => (0usize, None),
            }
        } else if !c0.is_whitespace() {
            (0usize, Some(c0))
        } else {
            (0usize, None)
        };
        if let Some(pc) = p_char {
            let mut end = p_start + pc.len_utf8();
            for (off, c) in rest[end..].char_indices() {
                if c.is_whitespace() || is_letter(c) || is_number(c) {
                    end += off;
                    break;
                }
                if end + off + c.len_utf8() == rest.len() {
                    end = rest.len();
                    break;
                }
            }
            if end == p_start + pc.len_utf8()
                && rest[end..].chars().all(|c| !c.is_whitespace() && !is_letter(c) && !is_number(c))
            {
                end = rest.len();
            }
            while end < rest.len() && matches!(rest.as_bytes()[end], b'\r' | b'\n') {
                end += 1;
            }
            out.push(&text[i..i + end]);
            i += end;
            continue;
        }

        // 5. `\s*[\r\n]+`
        let mut nl_end = 0usize;
        for (off, c) in rest.char_indices() {
            if !c.is_whitespace() {
                break;
            }
            if c == '\r' || c == '\n' {
                nl_end = off + c.len_utf8();
            }
        }
        if nl_end > 0 {
            out.push(&text[i..i + nl_end]);
            i += nl_end;
            continue;
        }

        // 6 & 7. `\s+(?!\S)|\s+`
        let mut ws_end = 0usize;
        let mut last_ws_start = 0usize;
        let mut ws_count = 0usize;
        let mut followed_by_non_ws = false;
        for (off, c) in rest.char_indices() {
            if c.is_whitespace() {
                last_ws_start = off;
                ws_end = off + c.len_utf8();
                ws_count += 1;
            } else {
                followed_by_non_ws = true;
                break;
            }
        }
        let take = if followed_by_non_ws && ws_count > 1 {
            last_ws_start
        } else {
            ws_end.max(c0.len_utf8())
        };
        out.push(&text[i..i + take]);
        i += take;
    }
}

impl HfJsonTokenizer {
    /// Loads a HuggingFace `tokenizer.json` file from disk.
    pub fn load(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let mut tok = Self::from_json_str(&raw).with_context(|| format!("parsing {}", path.display()))?;
        if let Some(dir) = path.parent() {
            let cfg_path = dir.join("tokenizer_config.json");
            if let Ok(cfg_raw) = std::fs::read_to_string(&cfg_path) {
                if let Ok(cfg) = serde_json::from_str::<Value>(&cfg_raw) {
                    let extract = |k: &str| -> Option<String> {
                        match cfg.get(k)? {
                            Value::String(s) => Some(s.clone()),
                            Value::Object(m) => m.get("content").and_then(Value::as_str).map(String::from),
                            _ => None,
                        }
                    };
                    if tok.bos.is_none() {
                        if let Some(s) = extract("bos_token") {
                            tok.bos = tok.token_to_id.get(&s).copied();
                        }
                    }
                    if tok.eos.is_none() {
                        if let Some(s) = extract("eos_token") {
                            tok.eos = tok.token_to_id.get(&s).copied();
                        }
                    }
                }
            }
        }
        Ok(tok)
    }

    /// Parses a HuggingFace `tokenizer.json` string directly (works on `wasm32` and in tests).
    pub fn from_json_str(raw: &str) -> Result<Self> {
        let v: Value = serde_json::from_str(raw)?;
        let model = v.get("model").ok_or_else(|| anyhow!("tokenizer.json missing `model`"))?;
        let model_type = model.get("type").and_then(Value::as_str).unwrap_or("BPE");
        let (pre_tok, mut byte_fallback) = detect_pre_tok(&v);
        let (byte_enc, byte_dec) = bytes_to_unicode_tables();

        const MAX_VOCAB_TABLE: usize = 4_000_000;
        let mut token_to_id: HashMap<String, u32> = HashMap::new();
        let mut max_id = 0usize;
        let mut unigram_scores: Vec<f32> = Vec::new();

        match model_type {
            "Unigram" => {
                let vocab = model.get("vocab").and_then(Value::as_array).ok_or_else(|| anyhow!("Unigram missing vocab array"))?;
                if vocab.len() > MAX_VOCAB_TABLE {
                    bail!("tokenizer vocabulary size {} exceeds maximum supported table size ({MAX_VOCAB_TABLE})", vocab.len());
                }
                max_id = vocab.len();
                unigram_scores.reserve(vocab.len());
                for (i, item) in vocab.iter().enumerate() {
                    let arr = item.as_array().ok_or_else(|| anyhow!("bad unigram vocab entry {i}"))?;
                    let piece = arr.first().and_then(Value::as_str).unwrap_or_default().to_string();
                    let score = arr.get(1).and_then(Value::as_f64).unwrap_or(-10.0) as f32;
                    token_to_id.insert(piece, i as u32);
                    unigram_scores.push(score);
                }
            }
            _ => {
                let vocab = model.get("vocab").and_then(Value::as_object).ok_or_else(|| anyhow!("{model_type} missing vocab object"))?;
                for (k, idv) in vocab {
                    let raw_id = idv.as_u64().ok_or_else(|| anyhow!("non-integer token id for {k:?}"))?;
                    if raw_id > MAX_VOCAB_TABLE as u64 {
                        bail!("tokenizer vocabulary id {raw_id} exceeds maximum supported table size ({MAX_VOCAB_TABLE})");
                    }
                    let id = raw_id as u32;
                    max_id = max_id.max(id as usize + 1);
                    token_to_id.insert(k.clone(), id);
                }
            }
        }

        let mut special_ids = HashSet::new();
        let mut special_matchers = Vec::new();
        if let Some(added) = v.get("added_tokens").and_then(Value::as_array) {
            for item in added {
                let Some(raw_id) = item.get("id").and_then(Value::as_u64) else { continue };
                if raw_id > MAX_VOCAB_TABLE as u64 {
                    bail!("tokenizer vocabulary id {raw_id} exceeds maximum supported table size ({MAX_VOCAB_TABLE})");
                }
                let id = raw_id as u32;
                let Some(content) = item.get("content").and_then(Value::as_str) else { continue };
                let is_spec = item.get("special").and_then(Value::as_bool).unwrap_or(false);
                max_id = max_id.max(id as usize + 1);
                token_to_id.entry(content.to_string()).or_insert(id);
                if is_spec {
                    special_ids.insert(id);
                }
                if !content.is_empty() {
                    special_matchers.push((content.to_string(), id));
                }
            }
        }

        if max_id > MAX_VOCAB_TABLE {
            bail!("tokenizer vocabulary id {max_id} exceeds maximum supported table size ({MAX_VOCAB_TABLE})");
        }
        let mut id_to_token = vec![String::new(); max_id];
        for (tok, &id) in &token_to_id {
            if (id as usize) < id_to_token.len() {
                id_to_token[id as usize] = tok.clone();
            }
        }
        if id_to_token.iter().any(|t| parse_byte_fallback(t).is_some()) {
            byte_fallback = true;
        }
        special_matchers.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.1.cmp(&b.1)));
        special_matchers.dedup_by(|a, b| a.0 == b.0);
        let special_first_bytes = build_special_first_bytes(&special_matchers);
        let byte_fallback_ids = build_byte_fallback_ids(&token_to_id);

        let algo = match model_type {
            "Unigram" => {
                let unk_id = model.get("unk_id").and_then(Value::as_u64).unwrap_or(0) as u32;
                let trie = ByteTrie::build(&id_to_token, &unigram_scores);
                ModelAlgo::Unigram { trie, unk_id }
            }
            "WordPiece" => {
                let continuing_prefix = model.get("continuing_subword_prefix").and_then(Value::as_str).unwrap_or("##").to_string();
                let unk_tok = model.get("unk_token").and_then(Value::as_str).unwrap_or("[UNK]");
                let unk_id = token_to_id.get(unk_tok).copied().unwrap_or(0);
                let max_input_chars = model.get("max_input_chars_per_word").and_then(Value::as_u64).unwrap_or(100) as usize;
                ModelAlgo::WordPiece { continuing_prefix, unk_id, max_input_chars }
            }
            _ => {
                let mut raw_merges = Vec::new();
                if let Some(arr) = model.get("merges").and_then(Value::as_array) {
                    raw_merges.reserve(arr.len());
                    for m in arr {
                        if let Some(s) = m.as_str() {
                            if let Some((a, b)) = s.split_once(' ') {
                                raw_merges.push((a.to_string(), b.to_string()));
                            }
                        } else if let Some(pair) = m.as_array() {
                            if pair.len() == 2 {
                                if let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str()) {
                                    raw_merges.push((a.to_string(), b.to_string()));
                                }
                            }
                        }
                    }
                }
                let (pair_ranks, char_to_id) = build_bpe_tables(&raw_merges, &token_to_id);
                let unk_id = model.get("unk_token").and_then(Value::as_str).and_then(|u| token_to_id.get(u).copied());
                ModelAlgo::Bpe { pair_ranks, char_to_id, unk_id }
            }
        };

        let bos = ["<s>", "<|begin_of_text|>", "<bos>", "<|bos|>", "[CLS]"].iter().find_map(|s| token_to_id.get(*s).copied());
        let eos = ["</s>", "<|end_of_text|>", "<|im_end|>", "<eos>", "<|eos|>", "<end_of_turn>", "[SEP]"].iter().find_map(|s| token_to_id.get(*s).copied());

        Ok(Self {
            kind_label: "hf-json",
            id_to_token,
            token_to_id,
            special_ids,
            special_matchers,
            special_first_bytes,
            bos,
            eos,
            pre_tok,
            algo,
            byte_enc,
            byte_dec,
            byte_fallback,
            byte_fallback_ids,
            word_cache: WordCache::new(),
        })
    }

    /// Constructs a pure-Rust tokenizer directly from embedded GGUF metadata (`tokenizer.ggml.*`).
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let model_name = gguf.get_str("tokenizer.ggml.model").unwrap_or("llama");
        let tok_pre = gguf.get_str("tokenizer.ggml.pre").unwrap_or("").to_ascii_lowercase();
        let tokens_val = gguf
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(GgufValue::as_array)
            .ok_or_else(|| anyhow!("GGUF missing tokenizer.ggml.tokens"))?;
        let mut id_to_token = Vec::with_capacity(tokens_val.len());
        let mut token_to_id = HashMap::with_capacity(tokens_val.len());
        for (i, v) in tokens_val.iter().enumerate() {
            let s = v.as_str().unwrap_or_default().to_string();
            token_to_id.insert(s.clone(), i as u32);
            id_to_token.push(s);
        }

        let mut special_ids = HashSet::new();
        let mut special_matchers = Vec::new();
        if let Some(types) = gguf.metadata.get("tokenizer.ggml.token_type").and_then(GgufValue::as_array) {
            for (i, t) in types.iter().enumerate() {
                if i >= id_to_token.len() {
                    break;
                }
                if matches!(t.as_u64(), Some(3 | 4)) {
                    let id = i as u32;
                    special_ids.insert(id);
                    if !id_to_token[i].is_empty() {
                        special_matchers.push((id_to_token[i].clone(), id));
                    }
                }
            }
        }
        special_matchers.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.1.cmp(&b.1)));
        let special_first_bytes = build_special_first_bytes(&special_matchers);
        let byte_fallback_ids = build_byte_fallback_ids(&token_to_id);

        let bos = gguf.get_u64("tokenizer.ggml.bos_token_id").map(|x| x as u32);
        let eos = gguf.get_u64("tokenizer.ggml.eos_token_id").map(|x| x as u32);
        let unk = gguf.get_u64("tokenizer.ggml.unknown_token_id").map(|x| x as u32);
        let (byte_enc, byte_dec) = bytes_to_unicode_tables();
        let byte_fallback = id_to_token.iter().any(|t| parse_byte_fallback(t).is_some());

        let (pre_tok, algo) = if model_name == "gpt2" || gguf.metadata.contains_key("tokenizer.ggml.merges") {
            let mut raw_merges = Vec::new();
            if let Some(arr) = gguf.metadata.get("tokenizer.ggml.merges").and_then(GgufValue::as_array) {
                raw_merges.reserve(arr.len());
                for item in arr {
                    if let Some(s) = item.as_str() {
                        if let Some((a, b)) = s.split_once(' ') {
                            raw_merges.push((a.to_string(), b.to_string()));
                        }
                    }
                }
            }
            let (pair_ranks, char_to_id) = build_bpe_tables(&raw_merges, &token_to_id);
            let pt = if model_name == "gpt2" {
                let style = if tok_pre.contains("llama3") || tok_pre.contains("qwen") || tok_pre.contains("cl100k") || tok_pre.contains("deepseek") {
                    ByteLevelStyle::Cl100kLlama3
                } else {
                    ByteLevelStyle::Gpt2
                };
                PreTokMode::ByteLevel(style)
            } else {
                PreTokMode::Metaspace('\u{2581}')
            };
            (pt, ModelAlgo::Bpe { pair_ranks, char_to_id, unk_id: unk })
        } else {
            let scores: Vec<f32> = gguf
                .metadata
                .get("tokenizer.ggml.scores")
                .and_then(GgufValue::as_array)
                .map(|arr| arr.iter().map(|v| v.as_f32().unwrap_or(-10.0)).collect())
                .unwrap_or_else(|| vec![-1.0; id_to_token.len()]);
            let trie = ByteTrie::build(&id_to_token, &scores);
            (PreTokMode::Metaspace('\u{2581}'), ModelAlgo::Unigram { trie, unk_id: unk.unwrap_or(0) })
        };

        Ok(Self {
            kind_label: "gguf",
            id_to_token,
            token_to_id,
            special_ids,
            special_matchers,
            special_first_bytes,
            bos,
            eos,
            pre_tok,
            algo,
            byte_enc,
            byte_dec,
            byte_fallback,
            byte_fallback_ids,
            word_cache: WordCache::new(),
        })
    }

    /// Runs $O(N \log N)$ integer-ID BPE merge on a single pre-tokenized chunk (with word cache).
    fn encode_bpe_chunk(
        &self,
        chunk: &str,
        pair_ranks: &HashMap<(u32, u32), (u32, u32)>,
        char_to_id: &HashMap<char, u32>,
        unk_id: Option<u32>,
        out: &mut Vec<u32>,
    ) {
        if chunk.is_empty() {
            return;
        }
        if self.word_cache.get_into(chunk, out) {
            return;
        }

        // Convert chunk characters to initial token IDs (zero String allocations).
        let mut syms: Vec<u32> = Vec::with_capacity(chunk.len());
        let mut all_known = true;
        for ch in chunk.chars() {
            if let Some(&id) = char_to_id.get(&ch) {
                syms.push(id);
            } else if self.byte_fallback {
                let mut buf = [0u8; 4];
                for &b in ch.encode_utf8(&mut buf).as_bytes() {
                    if let Some(id) = self.byte_fallback_ids[b as usize] {
                        syms.push(id);
                    } else if let Some(u) = unk_id {
                        syms.push(u);
                    }
                }
            } else if let Some(u) = unk_id {
                syms.push(u);
            } else {
                all_known = false;
            }
        }

        if syms.len() >= 2 && !pair_ranks.is_empty() {
            if syms.len() <= 32 {
                // Fast L1-resident small-word path: zero heap structures.
                loop {
                    let mut best: Option<(usize, u32, u32)> = None;
                    for i in 0..syms.len() - 1 {
                        if let Some(&(rank, merged)) = pair_ranks.get(&(syms[i], syms[i + 1])) {
                            if best.map_or(true, |(_, br, _)| rank < br) {
                                best = Some((i, rank, merged));
                            }
                        }
                    }
                    let Some((pos, _, merged)) = best else { break };
                    syms[pos] = merged;
                    syms.remove(pos + 1);
                    if syms.len() < 2 {
                        break;
                    }
                }
            } else {
                // O(N log N) intrusive doubly-linked list + min-heap for long chunks.
                let m = syms.len();
                let mut prev: Vec<i32> = (0..m).map(|i| i as i32 - 1).collect();
                let mut next: Vec<i32> = (0..m).map(|i| if i + 1 < m { (i + 1) as i32 } else { -1 }).collect();
                let mut alive = vec![true; m];
                let mut heap: BinaryHeap<Reverse<(u32, usize)>> = BinaryHeap::with_capacity(m);

                for i in 0..m - 1 {
                    if let Some(&(rank, _)) = pair_ranks.get(&(syms[i], syms[i + 1])) {
                        heap.push(Reverse((rank, i)));
                    }
                }

                while let Some(Reverse((rank, left))) = heap.pop() {
                    if !alive[left] {
                        continue;
                    }
                    let right_i = next[left];
                    if right_i < 0 {
                        continue;
                    }
                    let right = right_i as usize;
                    if !alive[right] {
                        continue;
                    }
                    let Some(&(cur_rank, merged)) = pair_ranks.get(&(syms[left], syms[right])) else { continue };
                    if cur_rank != rank {
                        continue;
                    }
                    syms[left] = merged;
                    alive[right] = false;
                    let after = next[right];
                    next[left] = after;
                    if after >= 0 {
                        prev[after as usize] = left as i32;
                    }
                    let before = prev[left];
                    if before >= 0 {
                        let b_idx = before as usize;
                        if let Some(&(r, _)) = pair_ranks.get(&(syms[b_idx], syms[left])) {
                            heap.push(Reverse((r, b_idx)));
                        }
                    }
                    if after >= 0 {
                        let a_idx = after as usize;
                        if let Some(&(r, _)) = pair_ranks.get(&(syms[left], syms[a_idx])) {
                            heap.push(Reverse((r, left)));
                        }
                    }
                }

                let mut compact = Vec::with_capacity(m);
                let mut cur = 0i32;
                while cur >= 0 {
                    let idx = cur as usize;
                    if alive[idx] {
                        compact.push(syms[idx]);
                    }
                    cur = next[idx];
                }
                syms = compact;
            }
        }

        if all_known {
            self.word_cache.insert(chunk, &syms);
        }
        out.extend_from_slice(&syms);
    }

    fn encode_segment(&self, text: &str, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        match &self.algo {
            ModelAlgo::Bpe { pair_ranks, char_to_id, unk_id } => {
                match self.pre_tok {
                    PreTokMode::ByteLevel(style) => {
                        let mut pieces: Vec<&str> = Vec::new();
                        match style {
                            ByteLevelStyle::Gpt2 => split_gpt2(text, &mut pieces),
                            ByteLevelStyle::Cl100kLlama3 => split_cl100k_llama3(text, &mut pieces),
                            ByteLevelStyle::Raw => pieces.push(text),
                        }
                        let mut mapped = String::new();
                        for piece in pieces {
                            mapped.clear();
                            mapped.reserve(piece.len());
                            for &b in piece.as_bytes() {
                                mapped.push(self.byte_enc[b as usize]);
                            }
                            self.encode_bpe_chunk(&mapped, pair_ranks, char_to_id, *unk_id, out);
                        }
                    }
                    PreTokMode::Metaspace(rep) => {
                        let mut s = String::with_capacity(text.len() + 3);
                        if !text.starts_with(rep) && !text.starts_with(' ') {
                            s.push(rep);
                        }
                        for ch in text.chars() {
                            s.push(if ch == ' ' { rep } else { ch });
                        }
                        self.encode_bpe_chunk(&s, pair_ranks, char_to_id, *unk_id, out);
                    }
                    PreTokMode::Whitespace => {
                        for w in text.split_whitespace() {
                            self.encode_bpe_chunk(w, pair_ranks, char_to_id, *unk_id, out);
                        }
                    }
                    PreTokMode::None => {
                        self.encode_bpe_chunk(text, pair_ranks, char_to_id, *unk_id, out);
                    }
                }
            }
            ModelAlgo::Unigram { trie, unk_id } => {
                let chunks: Vec<String> = match self.pre_tok {
                    PreTokMode::Metaspace(rep) => {
                        let mut norm = String::with_capacity(text.len() + 3);
                        if !text.starts_with(rep) && !text.starts_with(' ') {
                            norm.push(rep);
                        }
                        for c in text.chars() {
                            norm.push(if c == ' ' { rep } else { c });
                        }
                        let mut parts = Vec::new();
                        let mut cur = String::new();
                        for c in norm.chars() {
                            if c == rep && !cur.is_empty() {
                                parts.push(std::mem::take(&mut cur));
                            }
                            cur.push(c);
                        }
                        if !cur.is_empty() {
                            parts.push(cur);
                        }
                        parts
                    }
                    _ => vec![text.to_string()],
                };
                for norm in &chunks {
                    let bytes = norm.as_bytes();
                    let n = bytes.len();
                    if n == 0 {
                        continue;
                    }
                    let mut best_score = vec![f64::NEG_INFINITY; n + 1];
                    let mut back: Vec<(usize, u32)> = vec![(0, *unk_id); n + 1];
                    best_score[0] = 0.0;
                    for i in 0..n {
                        if !best_score[i].is_finite() || !norm.is_char_boundary(i) {
                            continue;
                        }
                        let mut matched_any = false;
                        let mut node = 0usize;
                        for j in i..n {
                            let Some(next_node) = trie.step(node, bytes[j]) else { break };
                            node = next_node;
                            let end = j + 1;
                            if let Some(id) = trie.nodes[node].token_id {
                                let sc = best_score[i] + trie.nodes[node].score as f64;
                                if sc.is_finite() {
                                    if sc > best_score[end] {
                                        best_score[end] = sc;
                                        back[end] = (i, id);
                                    }
                                    matched_any = true;
                                }
                            }
                        }
                        if !matched_any {
                            let ch = norm[i..].chars().next().unwrap();
                            let next = i + ch.len_utf8();
                            let sc = best_score[i] - 100.0;
                            if sc.is_finite() && sc > best_score[next] {
                                best_score[next] = sc;
                                back[next] = (i, *unk_id);
                            }
                        }
                    }
                    let mut rev = Vec::new();
                    let mut cur = n;
                    while cur > 0 {
                        let (prev, id) = back[cur];
                        if id == *unk_id && self.byte_fallback {
                            for &b in norm[prev..cur].as_bytes().iter().rev() {
                                rev.push(self.byte_fallback_ids[b as usize].unwrap_or(*unk_id));
                            }
                        } else {
                            rev.push(id);
                        }
                        cur = prev;
                    }
                    rev.reverse();
                    let mut prev_was_unk = false;
                    for id in rev {
                        if id == *unk_id && !self.byte_fallback {
                            if prev_was_unk {
                                continue;
                            }
                            prev_was_unk = true;
                        } else {
                            prev_was_unk = false;
                        }
                        out.push(id);
                    }
                }
            }
            ModelAlgo::WordPiece { continuing_prefix, unk_id, max_input_chars } => {
                for word in text.split_whitespace() {
                    if word.chars().count() > *max_input_chars {
                        out.push(*unk_id);
                        continue;
                    }
                    let chars: Vec<char> = word.chars().collect();
                    let mut start = 0;
                    let mut sub_ids = Vec::new();
                    let mut bad = false;
                    let mut cand = String::new();
                    while start < chars.len() {
                        let mut end = chars.len();
                        let mut found = None;
                        while start < end {
                            cand.clear();
                            if start > 0 {
                                cand.push_str(continuing_prefix);
                            }
                            for &c in &chars[start..end] {
                                cand.push(c);
                            }
                            if let Some(&id) = self.token_to_id.get(&cand) {
                                found = Some((id, end));
                                break;
                            }
                            end -= 1;
                        }
                        match found {
                            Some((id, next)) => {
                                sub_ids.push(id);
                                start = next;
                            }
                            None => {
                                bad = true;
                                break;
                            }
                        }
                    }
                    if bad {
                        out.push(*unk_id);
                    } else {
                        out.extend(sub_ids);
                    }
                }
            }
        }
    }
}

impl TextTokenizer for HfJsonTokenizer {
    fn kind(&self) -> &'static str {
        self.kind_label
    }

    fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    fn bos_id(&self) -> Option<u32> {
        self.bos
    }

    fn eos_id(&self) -> Option<u32> {
        self.eos
    }

    fn encode(&self, text: &str, add_bos: bool, add_eos: bool) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        if add_bos {
            if let Some(b) = self.bos {
                out.push(b);
            }
        }
        if self.special_matchers.is_empty() {
            self.encode_segment(text, &mut out);
        } else {
            let bytes = text.as_bytes();
            let mut pos = 0usize;
            let mut plain_start = 0usize;
            while pos < bytes.len() {
                let b = bytes[pos];
                let may_match = (self.special_first_bytes[(b >> 6) as usize] & (1u64 << (b & 63))) != 0;
                if may_match && text.is_char_boundary(pos) {
                    let rest = &text[pos..];
                    if let Some((matched, id)) = self.special_matchers.iter().find(|(m, _)| rest.starts_with(m.as_str())) {
                        if plain_start < pos {
                            self.encode_segment(&text[plain_start..pos], &mut out);
                        }
                        out.push(*id);
                        pos += matched.len();
                        plain_start = pos;
                        continue;
                    }
                }
                pos += 1;
            }
            if plain_start < text.len() {
                self.encode_segment(&text[plain_start..], &mut out);
            }
        }
        if add_eos {
            if let Some(e) = self.eos {
                out.push(e);
            }
        }
        out
    }

    fn decode(&self, ids: &[u32]) -> String {
        match self.pre_tok {
            PreTokMode::ByteLevel(_) => {
                let mut bytes = Vec::with_capacity(ids.len() * 4);
                for &id in ids {
                    let Some(tok) = self.id_to_token.get(id as usize) else { continue };
                    if self.special_ids.contains(&id) {
                        bytes.extend_from_slice(tok.as_bytes());
                    } else {
                        for ch in tok.chars() {
                            if let Some(&b) = self.byte_dec.get(&ch) {
                                bytes.push(b);
                            } else {
                                let mut buf = [0u8; 4];
                                bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                            }
                        }
                    }
                }
                String::from_utf8_lossy(&bytes).into_owned()
            }
            PreTokMode::Metaspace(rep) => {
                let mut bytes = Vec::with_capacity(ids.len() * 4);
                for &id in ids {
                    let Some(tok) = self.id_to_token.get(id as usize) else { continue };
                    if let Some(b) = parse_byte_fallback(tok) {
                        bytes.push(b);
                    } else {
                        for ch in tok.chars() {
                            if ch == rep {
                                bytes.push(b' ');
                            } else {
                                let mut buf = [0u8; 4];
                                bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                            }
                        }
                    }
                }
                let s = String::from_utf8_lossy(&bytes).into_owned();
                s.strip_prefix(' ').map(String::from).unwrap_or(s)
            }
            PreTokMode::Whitespace | PreTokMode::None => {
                let mut out = String::new();
                for &id in ids {
                    let Some(tok) = self.id_to_token.get(id as usize) else { continue };
                    if let ModelAlgo::WordPiece { continuing_prefix, .. } = &self.algo {
                        if let Some(stripped) = tok.strip_prefix(continuing_prefix.as_str()) {
                            out.push_str(stripped);
                        } else {
                            if !out.is_empty() {
                                out.push(' ');
                            }
                            out.push_str(tok);
                        }
                    } else {
                        out.push_str(tok);
                    }
                }
                out
            }
        }
    }

    fn piece_text(&self, id: u32) -> Option<String> {
        self.id_to_token.get(id as usize).cloned()
    }

    fn is_special(&self, id: u32) -> bool {
        self.special_ids.contains(&id)
    }
}

/// Auto-detects and loads an `LNKT v1` `.tok` file, a HuggingFace `tokenizer.json`, or a
/// `.gguf` container's embedded tokenizer.
pub fn load_tokenizer(path: &Path) -> Result<Box<dyn TextTokenizer>> {
    if path.is_dir() {
        let hf = path.join("tokenizer.json");
        if hf.is_file() {
            return Ok(Box::new(HfJsonTokenizer::load(&hf)?));
        }
    }
    let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("");
    match ext {
        "json" => Ok(Box::new(HfJsonTokenizer::load(path)?)),
        "gguf" => {
            let g = GgufFile::open(path)?;
            Ok(Box::new(HfJsonTokenizer::from_gguf(&g)?))
        }
        "tok" => Ok(Box::new(LnktTokenizer::load(path)?)),
        _ => {
            if let Ok(t) = LnktTokenizer::load(path) {
                return Ok(Box::new(t));
            }
            if let Ok(t) = HfJsonTokenizer::load(path) {
                return Ok(Box::new(t));
            }
            bail!("unrecognized tokenizer format at {}", path.display())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::GgufBuilder;

    #[test]
    fn hf_json_bytelevel_bpe_encodes_and_decodes_roundtrip() {
        let (enc, _) = bytes_to_unicode_tables();
        let sp = enc[b' ' as usize];
        let json = serde_json::json!({
            "added_tokens": [
                {"id": 0, "content": "<|bos|>", "special": true},
                {"id": 1, "content": "<|eos|>", "special": true}
            ],
            "pre_tokenizer": {"type": "ByteLevel"},
            "decoder": {"type": "ByteLevel"},
            "model": {
                "type": "BPE",
                "vocab": {
                    "<|bos|>": 0, "<|eos|>": 1,
                    "h": 2, "i": 3, "hi": 4,
                    format!("{sp}"): 5, "l": 6, "a": 7, "n": 8,
                    format!("{sp}l"): 9, "ai": 10, format!("{sp}lain"): 11,
                    format!("{sp}lai"): 12
                },
                "merges": [
                    "h i",
                    format!("{sp} l"),
                    "a i",
                    format!("{sp}l ai"),
                    format!("{sp}lai n")
                ]
            }
        });
        let tok = HfJsonTokenizer::from_json_str(&json.to_string()).unwrap();
        let ids = tok.encode("hi lain", true, true);
        assert_eq!(ids, vec![0, 4, 11, 1]);
        assert_eq!(tok.decode(&[4, 11]), "hi lain");
    }

    #[test]
    fn cl100k_llama3_dfa_splits_contractions_and_3_digit_runs() {
        let mut out = Vec::new();
        split_cl100k_llama3("Don't count 1234567 items!\n\nNext", &mut out);
        assert_eq!(out, vec!["Don", "'t", " count", " ", "123", "456", "7", " items", "!\n\n", "Next"]);
    }

    #[test]
    fn bpe_heap_long_chunk_matches_leftmost_rank_order() {
        let mut vocab = serde_json::Map::new();
        vocab.insert("a".into(), serde_json::json!(0));
        vocab.insert("b".into(), serde_json::json!(1));
        vocab.insert("ab".into(), serde_json::json!(2));
        vocab.insert("abab".into(), serde_json::json!(3));
        let json = serde_json::json!({
            "pre_tokenizer": {"type": "ByteLevel", "use_regex": false},
            "decoder": {"type": "ByteLevel"},
            "model": {
                "type": "BPE",
                "vocab": vocab,
                "merges": ["a b", "ab ab"]
            }
        });
        let tok = HfJsonTokenizer::from_json_str(&json.to_string()).unwrap();
        // 40 repetitions of "ab" -> 80 chars (> 32 -> exercises O(N log N) heap path) -> 20 "abab" tokens!
        let ids = tok.encode(&"ab".repeat(40), false, false);
        assert_eq!(ids, vec![3u32; 20]);
    }

    #[test]
    fn hf_json_unigram_and_wordpiece_encode_decode() {
        let uni = serde_json::json!({
            "pre_tokenizer": {"type": "Metaspace", "replacement": "\u{2581}"},
            "model": {
                "type": "Unigram",
                "unk_id": 0,
                "vocab": [
                    ["<unk>", 0.0],
                    ["\u{2581}", -5.0],
                    ["\u{2581}wired", -1.0],
                    ["w", -6.0], ["i", -6.0], ["r", -6.0], ["e", -6.0], ["d", -6.0]
                ]
            }
        });
        let utok = HfJsonTokenizer::from_json_str(&uni.to_string()).unwrap();
        assert_eq!(utok.encode("wired", false, false), vec![2]);
        assert_eq!(utok.decode(&[2]), "wired");

        let wp = serde_json::json!({
            "pre_tokenizer": {"type": "Whitespace"},
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "continuing_subword_prefix": "##",
                "vocab": {"[UNK]": 0, "play": 1, "##ing": 2}
            }
        });
        let wtok = HfJsonTokenizer::from_json_str(&wp.to_string()).unwrap();
        assert_eq!(wtok.encode("playing", false, false), vec![1, 2]);
        assert_eq!(wtok.decode(&[1, 2]), "playing");
    }

    #[test]
    fn gguf_embedded_tokenizer_roundtrips() {
        let mut b = GgufBuilder::new();
        b.add_meta("tokenizer.ggml.model", GgufValue::String("llama".into()))
            .add_meta("tokenizer.ggml.bos_token_id", GgufValue::U32(0))
            .add_meta("tokenizer.ggml.eos_token_id", GgufValue::U32(1))
            .add_meta(
                "tokenizer.ggml.tokens",
                GgufValue::Array(vec![
                    GgufValue::String("<s>".into()),
                    GgufValue::String("</s>".into()),
                    GgufValue::String("\u{2581}lain".into()),
                    GgufValue::String("\u{2581}64".into()),
                ]),
            )
            .add_meta(
                "tokenizer.ggml.scores",
                GgufValue::Array(vec![
                    GgufValue::F32(0.0),
                    GgufValue::F32(0.0),
                    GgufValue::F32(-1.0),
                    GgufValue::F32(-1.2),
                ]),
            )
            .add_meta(
                "tokenizer.ggml.token_type",
                GgufValue::Array(vec![GgufValue::U32(3), GgufValue::U32(3), GgufValue::U32(1), GgufValue::U32(1)]),
            );
        let g = GgufFile::from_bytes(b.build()).unwrap();
        let tok = HfJsonTokenizer::from_gguf(&g).unwrap();
        assert_eq!(tok.kind(), "gguf");
        assert_eq!(tok.encode("lain 64", true, true), vec![0, 2, 3, 1]);
        assert_eq!(tok.decode(&[2, 3]), "lain 64");
    }

    #[test]
    fn gguf_oob_token_type_u64_id_overflow_and_nan_unigram_scores_are_handled() {
        // 1) OOB tokenizer.ggml.token_type entries past token count must not panic
        let mut b = GgufBuilder::new();
        b.add_meta("tokenizer.ggml.model", GgufValue::String("llama".into()))
            .add_meta("tokenizer.ggml.unknown_token_id", GgufValue::U32(0))
            .add_meta(
                "tokenizer.ggml.tokens",
                GgufValue::Array(vec![
                    GgufValue::String("<unk>".into()),
                    GgufValue::String("a".into()),
                    GgufValue::String("b".into()),
                ]),
            )
            .add_meta(
                "tokenizer.ggml.scores",
                GgufValue::Array(vec![
                    GgufValue::F32(0.0),
                    GgufValue::F32(f32::NAN),
                    GgufValue::F32(-1.0),
                ]),
            )
            .add_meta(
                "tokenizer.ggml.token_type",
                GgufValue::Array(vec![
                    GgufValue::U32(2),
                    GgufValue::U32(1),
                    GgufValue::U32(1),
                    GgufValue::U32(3),
                    GgufValue::U32(4),
                ]),
            );
        let g = GgufFile::from_bytes(b.build()).unwrap();
        let tok = HfJsonTokenizer::from_gguf(&g).unwrap();
        // 2) NaN score on "a" is skipped cleanly in Unigram Viterbi -> falls back to unk(0) for 'a', matches 'b'(2)
        let ids = tok.encode("ab", false, false);
        assert_eq!(ids, vec![0, 2]);

        // 3) u64 token ID >= 2^32 in vocab or added_tokens must be rejected before narrowing `as u32`
        let overflow_vocab = serde_json::json!({
            "model": {
                "type": "BPE",
                "vocab": { "a": (1u64 << 32) }
            }
        });
        assert!(HfJsonTokenizer::from_json_str(&overflow_vocab.to_string()).is_err());

        let overflow_added = serde_json::json!({
            "added_tokens": [
                {"id": (1u64 << 32) + 1, "content": "<|boom|>", "special": true}
            ],
            "model": {
                "type": "BPE",
                "vocab": { "a": 0 }
            }
        });
        assert!(HfJsonTokenizer::from_json_str(&overflow_added.to_string()).is_err());
    }
}
