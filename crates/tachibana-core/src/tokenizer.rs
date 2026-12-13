//! Pure-Rust, zero-C-dependency `TextTokenizer` trait and multi-format implementations:
//! - [`crate::tok::Tokenizer`] (`LNKT v1` binary format)
//! - [`HfJsonTokenizer`] (HuggingFace `tokenizer.json`: ByteLevel BPE, Metaspace BPE,
//!   SentencePiece Unigram Viterbi, and WordPiece)
//! - [`GgufTokenizer`] (embedded GGUF `tokenizer.ggml.*` vocabularies)

use crate::gguf::{GgufFile, GgufValue};
use crate::tok::Tokenizer as LnktTokenizer;
use anyhow::{anyhow, bail, Context, Result};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::path::Path;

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

// ---- GPT-2 / Llama-3 / Qwen2 ByteLevel unicode bijection ---------------------------------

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
enum PreTokMode {
    ByteLevel,
    Metaspace(char),
    Whitespace,
    None,
}

#[derive(Debug, Clone)]
enum ModelAlgo {
    Bpe {
        merges: HashMap<(String, String), usize>,
        unk_id: Option<u32>,
    },
    Unigram {
        scores: Vec<f32>,
        unk_id: u32,
        max_len: usize,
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
    bos: Option<u32>,
    eos: Option<u32>,
    pre_tok: PreTokMode,
    algo: ModelAlgo,
    byte_enc: [char; 256],
    byte_dec: HashMap<char, u8>,
    byte_fallback: bool,
}

fn parse_byte_fallback(tok: &str) -> Option<u8> {
    if tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
        u8::from_str_radix(&tok[3..5], 16).ok()
    } else {
        None
    }
}

fn detect_pre_tok(v: &Value) -> (PreTokMode, bool) {
    let mut mode = PreTokMode::None;
    let mut byte_fallback = false;
    let check = |node: &Value, mode: &mut PreTokMode, bf: &mut bool| {
        let ty = node.get("type").and_then(Value::as_str).unwrap_or("");
        match ty {
            "ByteLevel" => *mode = PreTokMode::ByteLevel,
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
        check(pt, &mut mode, &mut byte_fallback);
        if let Some(arr) = pt.get("pretokenizers").and_then(Value::as_array) {
            for sub in arr {
                check(sub, &mut mode, &mut byte_fallback);
            }
        }
    }
    if let Some(dec) = v.get("decoder") {
        check(dec, &mut mode, &mut byte_fallback);
        if let Some(arr) = dec.get("decoders").and_then(Value::as_array) {
            for sub in arr {
                check(sub, &mut mode, &mut byte_fallback);
            }
        }
    }
    (mode, byte_fallback)
}

impl HfJsonTokenizer {
    /// Loads a HuggingFace `tokenizer.json` file from disk.
    pub fn load(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let mut tok = Self::from_json_str(&raw).with_context(|| format!("parsing {}", path.display()))?;
        // Read bos_token / eos_token from sibling tokenizer_config.json when present.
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

        let mut token_to_id: HashMap<String, u32> = HashMap::new();
        let mut max_id = 0usize;
        let mut unigram_scores: Vec<f32> = Vec::new();

        match model_type {
            "Unigram" => {
                let vocab = model.get("vocab").and_then(Value::as_array).ok_or_else(|| anyhow!("Unigram missing vocab array"))?;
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
                    let id = idv.as_u64().ok_or_else(|| anyhow!("non-integer token id for {k:?}"))? as u32;
                    max_id = max_id.max(id as usize + 1);
                    token_to_id.insert(k.clone(), id);
                }
            }
        }

        let mut special_ids = HashSet::new();
        let mut special_matchers = Vec::new();
        if let Some(added) = v.get("added_tokens").and_then(Value::as_array) {
            for item in added {
                let Some(id) = item.get("id").and_then(Value::as_u64).map(|x| x as u32) else { continue };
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

        const MAX_VOCAB_TABLE: usize = 4_000_000;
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

        let algo = match model_type {
            "Unigram" => {
                let unk_id = model.get("unk_id").and_then(Value::as_u64).unwrap_or(0) as u32;
                let max_len = id_to_token.iter().map(String::len).max().unwrap_or(1);
                ModelAlgo::Unigram { scores: unigram_scores, unk_id, max_len }
            }
            "WordPiece" => {
                let continuing_prefix = model.get("continuing_subword_prefix").and_then(Value::as_str).unwrap_or("##").to_string();
                let unk_tok = model.get("unk_token").and_then(Value::as_str).unwrap_or("[UNK]");
                let unk_id = token_to_id.get(unk_tok).copied().unwrap_or(0);
                let max_input_chars = model.get("max_input_chars_per_word").and_then(Value::as_u64).unwrap_or(100) as usize;
                ModelAlgo::WordPiece { continuing_prefix, unk_id, max_input_chars }
            }
            _ => {
                let mut merges = HashMap::new();
                if let Some(arr) = model.get("merges").and_then(Value::as_array) {
                    for (rank, m) in arr.iter().enumerate() {
                        if let Some(s) = m.as_str() {
                            if let Some((a, b)) = s.split_once(' ') {
                                merges.insert((a.to_string(), b.to_string()), rank);
                            }
                        } else if let Some(pair) = m.as_array() {
                            if pair.len() == 2 {
                                if let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str()) {
                                    merges.insert((a.to_string(), b.to_string()), rank);
                                }
                            }
                        }
                    }
                }
                let unk_id = model.get("unk_token").and_then(Value::as_str).and_then(|u| token_to_id.get(u).copied());
                ModelAlgo::Bpe { merges, unk_id }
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
            bos,
            eos,
            pre_tok,
            algo,
            byte_enc,
            byte_dec,
            byte_fallback,
        })
    }

    /// Constructs a pure-Rust tokenizer directly from embedded GGUF metadata (`tokenizer.ggml.*`).
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let model_name = gguf.get_str("tokenizer.ggml.model").unwrap_or("llama");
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
                // GGML token types: 1=NORMAL, 2=UNKNOWN, 3=CONTROL, 4=USER_DEFINED, 5=UNUSED, 6=BYTE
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

        let bos = gguf.get_u64("tokenizer.ggml.bos_token_id").map(|x| x as u32);
        let eos = gguf.get_u64("tokenizer.ggml.eos_token_id").map(|x| x as u32);
        let unk = gguf.get_u64("tokenizer.ggml.unknown_token_id").map(|x| x as u32);
        let (byte_enc, byte_dec) = bytes_to_unicode_tables();
        let byte_fallback = id_to_token.iter().any(|t| parse_byte_fallback(t).is_some());

        let (pre_tok, algo) = if model_name == "gpt2" || gguf.metadata.contains_key("tokenizer.ggml.merges") {
            let mut merges = HashMap::new();
            if let Some(arr) = gguf.metadata.get("tokenizer.ggml.merges").and_then(GgufValue::as_array) {
                for (rank, item) in arr.iter().enumerate() {
                    if let Some(s) = item.as_str() {
                        if let Some((a, b)) = s.split_once(' ') {
                            merges.insert((a.to_string(), b.to_string()), rank);
                        }
                    }
                }
            }
            let pt = if model_name == "gpt2" { PreTokMode::ByteLevel } else { PreTokMode::Metaspace('\u{2581}') };
            (pt, ModelAlgo::Bpe { merges, unk_id: unk })
        } else {
            let scores: Vec<f32> = gguf
                .metadata
                .get("tokenizer.ggml.scores")
                .and_then(GgufValue::as_array)
                .map(|arr| arr.iter().map(|v| v.as_f32().unwrap_or(-10.0)).collect())
                .unwrap_or_else(|| vec![-1.0; id_to_token.len()]);
            let max_len = id_to_token.iter().map(String::len).max().unwrap_or(1);
            (PreTokMode::Metaspace('\u{2581}'), ModelAlgo::Unigram { scores, unk_id: unk.unwrap_or(0), max_len })
        };

        Ok(Self {
            kind_label: "gguf",
            id_to_token,
            token_to_id,
            special_ids,
            special_matchers,
            bos,
            eos,
            pre_tok,
            algo,
            byte_enc,
            byte_dec,
            byte_fallback,
        })
    }

    fn encode_segment(&self, text: &str, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        match &self.algo {
            ModelAlgo::Bpe { merges, unk_id } => {
                let chunks = self.pre_tokenize_bpe(text);
                for chunk in chunks {
                    let mut syms: Vec<String> = chunk.chars().map(|c| c.to_string()).collect();
                    if syms.len() >= 2 {
                        loop {
                            let mut best: Option<(usize, usize)> = None;
                            for i in 0..syms.len() - 1 {
                                if let Some(&rank) = merges.get(&(syms[i].clone(), syms[i + 1].clone())) {
                                    if best.map_or(true, |(_, br)| rank < br) {
                                        best = Some((i, rank));
                                    }
                                }
                            }
                            let Some((pos, _)) = best else { break };
                            let merged = format!("{}{}", syms[pos], syms[pos + 1]);
                            syms[pos] = merged;
                            syms.remove(pos + 1);
                            if syms.len() < 2 {
                                break;
                            }
                        }
                    }
                    for sym in syms {
                        if let Some(&id) = self.token_to_id.get(&sym) {
                            out.push(id);
                        } else if self.byte_fallback {
                            for b in sym.as_bytes() {
                                let key = format!("<0x{b:02X}>");
                                if let Some(&id) = self.token_to_id.get(&key) {
                                    out.push(id);
                                } else if let Some(u) = unk_id {
                                    out.push(*u);
                                }
                            }
                        } else if let Some(u) = unk_id {
                            out.push(*u);
                        }
                    }
                }
            }
            ModelAlgo::Unigram { scores, unk_id, max_len } => {
                // HF Metaspace pre-tokenizer replaces spaces with `rep`, prepends `rep` unless
                // the text already begins with space/`rep`, and splits before each `rep` chunk.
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
                    // Viterbi dynamic programming over UTF-8 byte offsets.
                    let n = norm.len();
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
                        let limit = (i + *max_len).min(n);
                        for j in (i + 1)..=limit {
                            if !norm.is_char_boundary(j) {
                                continue;
                            }
                            let sub = &norm[i..j];
                            if let Some(&id) = self.token_to_id.get(sub) {
                                let sc = best_score[i] + scores.get(id as usize).copied().unwrap_or(-10.0) as f64;
                                if sc > best_score[j] {
                                    best_score[j] = sc;
                                    back[j] = (i, id);
                                }
                                matched_any = true;
                            }
                        }
                        if !matched_any {
                            let ch = norm[i..].chars().next().unwrap();
                            let next = i + ch.len_utf8();
                            let sc = best_score[i] - 100.0;
                            if sc > best_score[next] {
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
                            let slice = &norm[prev..cur];
                            for b in slice.as_bytes().iter().rev() {
                                let key = format!("<0x{b:02X}>");
                                rev.push(self.token_to_id.get(&key).copied().unwrap_or(*unk_id));
                            }
                        } else {
                            rev.push(id);
                        }
                        cur = prev;
                    }
                    rev.reverse();
                    // SentencePiece / HF Unigram `fuse_unk = true`: merge consecutive unknown tokens.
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
                    while start < chars.len() {
                        let mut end = chars.len();
                        let mut found = None;
                        while start < end {
                            let mut cand: String = chars[start..end].iter().collect();
                            if start > 0 {
                                cand = format!("{continuing_prefix}{cand}");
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

    fn pre_tokenize_bpe(&self, text: &str) -> Vec<String> {
        match self.pre_tok {
            PreTokMode::ByteLevel => {
                // Split into word/space-prefixed chunks (GPT-2 / Llama-3 / Qwen style) then byte-encode.
                let mut words: Vec<String> = Vec::new();
                let mut cur = String::new();
                for ch in text.chars() {
                    if ch == ' ' && !cur.is_empty() {
                        words.push(std::mem::take(&mut cur));
                    }
                    cur.push(ch);
                }
                if !cur.is_empty() {
                    words.push(cur);
                }
                words
                    .into_iter()
                    .map(|w| w.bytes().map(|b| self.byte_enc[b as usize]).collect())
                    .collect()
            }
            PreTokMode::Metaspace(rep) => {
                let mut s = String::with_capacity(text.len() + 3);
                if !text.starts_with(rep) && !text.starts_with(' ') {
                    s.push(rep);
                }
                for ch in text.chars() {
                    s.push(if ch == ' ' { rep } else { ch });
                }
                vec![s]
            }
            PreTokMode::Whitespace => text.split_whitespace().map(String::from).collect(),
            PreTokMode::None => vec![text.to_string()],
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
        let mut out = Vec::new();
        if add_bos {
            if let Some(b) = self.bos {
                out.push(b);
            }
        }
        // Match longest added/special tokens verbatim before subword splitting.
        let mut pos = 0usize;
        let mut plain_start = 0usize;
        while pos < text.len() {
            if !text.is_char_boundary(pos) {
                pos += 1;
                continue;
            }
            let rest = &text[pos..];
            if let Some((matched, id)) = self.special_matchers.iter().find(|(m, _)| rest.starts_with(m.as_str())) {
                if plain_start < pos {
                    self.encode_segment(&text[plain_start..pos], &mut out);
                }
                out.push(*id);
                pos += matched.len();
                plain_start = pos;
            } else {
                pos += rest.chars().next().map_or(1, char::len_utf8);
            }
        }
        if plain_start < text.len() {
            self.encode_segment(&text[plain_start..], &mut out);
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
            PreTokMode::ByteLevel => {
                let mut bytes = Vec::new();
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
                let mut bytes = Vec::new();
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
}
