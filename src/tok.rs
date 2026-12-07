//! LNKT v1 tokenizer: a port of `reference/make-lain-tok.py` (`load_lnkt`, `Tokenizer`),
//! with the O(L log L) heap merge of `reference/fast_tok.py`, which picks the same merges as
//! the reference's O(L^2) scan (highest score first, leftmost on ties).

use anyhow::{bail, Context, Result};
use std::collections::{BinaryHeap, HashMap};
use std::path::Path;

const HEADER_BYTES: usize = 32;
const MIN_VOCAB: u32 = 64;
const MAX_VOCAB: u32 = 65536;
const MAX_PIECE: usize = 128;
pub const FLAG_BYTE_BPE: u32 = 1 << 0;
pub const FLAG_SPM_SPACE: u32 = 1 << 1;
pub const PIECE_SPECIAL: u8 = 1 << 0;
pub const PIECE_CONTROL: u8 = 1 << 1;

pub const BOS: u32 = 0;
pub const EOS: u32 = 1;
pub const SYS: u32 = 2;
pub const USER: u32 = 3;
pub const LAIN: u32 = 4;
pub const END: u32 = 5;

#[derive(Debug, Clone)]
pub struct Piece {
    pub text: Vec<u8>,
    pub score: f32,
    pub flags: u8,
}

#[derive(Debug)]
pub struct Tokenizer {
    pub flags: u32,
    pub bos: u32,
    pub eos: u32,
    pub special_start: u32,
    pub special_count: u32,
    pub pieces: Vec<Piece>,
    lookup: HashMap<Vec<u8>, u32>,
    byte_ids: [i32; 256],
    byte_value: HashMap<u32, u8>,
    /// Text-matched specials, longest first, then by ID.
    matchers: Vec<u32>,
    match_first: [bool; 256],
    max_piece: usize,
}

fn be_u32(raw: &[u8], at: usize) -> u32 {
    u32::from_be_bytes(raw[at..at + 4].try_into().unwrap())
}

/// `<0xNN>` literal byte pieces of non-byte-BPE (legacy SentencePiece) vocabularies.
fn byte_literal(text: &[u8]) -> Option<u8> {
    if text.len() == 6 && text.starts_with(b"<0x") && text[5] == b'>' {
        let hex = std::str::from_utf8(&text[3..5]).ok()?;
        u8::from_str_radix(hex, 16).ok()
    } else {
        None
    }
}

impl Tokenizer {
    pub fn load(path: &Path) -> Result<Self> {
        let raw = std::fs::read(path).with_context(|| format!("reading tokenizer {}", path.display()))?;
        Self::from_bytes(&raw).with_context(|| format!("parsing tokenizer {}", path.display()))
    }

    pub fn from_bytes(raw: &[u8]) -> Result<Self> {
        if raw.len() < HEADER_BYTES {
            bail!("truncated LNKT header");
        }
        if &raw[0..4] != b"LNKT" || be_u32(raw, 4) != 1 {
            bail!("not an LNKT v1 file");
        }
        let vocab = be_u32(raw, 8);
        let flags = be_u32(raw, 12);
        let bos = be_u32(raw, 16);
        let eos = be_u32(raw, 20);
        let special_start = be_u32(raw, 24);
        let special_count = be_u32(raw, 28);
        if !(MIN_VOCAB..=MAX_VOCAB).contains(&vocab)
            || bos >= vocab
            || eos >= vocab
            || special_start as u64 + special_count as u64 > vocab as u64
        {
            bail!("LNKT header out of range");
        }
        let mut cursor = HEADER_BYTES;
        let mut pieces = Vec::with_capacity(vocab as usize);
        for index in 0..vocab {
            if cursor + 8 > raw.len() {
                bail!("truncated at piece {index}");
            }
            let score = f32::from_be_bytes(raw[cursor..cursor + 4].try_into().unwrap());
            let length = u16::from_be_bytes(raw[cursor + 4..cursor + 6].try_into().unwrap()) as usize;
            let mut piece_flags = raw[cursor + 6] & (PIECE_SPECIAL | PIECE_CONTROL);
            cursor += 8;
            if !score.is_finite() || length == 0 || length > MAX_PIECE || cursor + length > raw.len() {
                bail!("bad piece {index}");
            }
            if special_start <= index && index < special_start + special_count {
                piece_flags |= PIECE_SPECIAL;
            }
            pieces.push(Piece { text: raw[cursor..cursor + length].to_vec(), score, flags: piece_flags });
            cursor += length;
        }
        if raw.len() - cursor >= 16 || raw[cursor..].iter().any(|&b| b != 0) {
            bail!("unexpected trailing bytes");
        }

        let byte_bpe = flags & FLAG_BYTE_BPE != 0;
        let mut lookup: HashMap<Vec<u8>, u32> = HashMap::with_capacity(pieces.len());
        let mut byte_ids = [-1i32; 256];
        let mut byte_value = HashMap::new();
        let mut matchers = Vec::new();
        for (index, p) in pieces.iter().enumerate() {
            let index = index as u32;
            if p.flags & PIECE_SPECIAL != 0 {
                // LNKT specials are matched from text and never enter the merge lookup.
                matchers.push(index);
                continue;
            }
            let byte = if byte_bpe && p.text.len() == 1 {
                Some(p.text[0])
            } else if !byte_bpe {
                byte_literal(&p.text)
            } else {
                None
            };
            if let Some(b) = byte {
                byte_value.insert(index, b);
                if byte_ids[b as usize] < 0 {
                    byte_ids[b as usize] = index as i32;
                }
            }
            lookup.entry(p.text.clone()).or_insert(index);
        }
        matchers.sort_by_key(|&i| (std::cmp::Reverse(pieces[i as usize].text.len()), i));
        let mut match_first = [false; 256];
        for &i in &matchers {
            match_first[pieces[i as usize].text[0] as usize] = true;
        }
        let max_piece = pieces.iter().map(|p| p.text.len()).max().unwrap_or(0);
        Ok(Self {
            flags,
            bos,
            eos,
            special_start,
            special_count,
            pieces,
            lookup,
            byte_ids,
            byte_value,
            matchers,
            match_first,
            max_piece,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }

    pub fn is_special(&self, id: u32) -> bool {
        self.pieces.get(id as usize).map(|p| p.flags & PIECE_SPECIAL != 0).unwrap_or(false)
    }

    pub fn is_control(&self, id: u32) -> bool {
        self.pieces.get(id as usize).map(|p| p.flags & PIECE_CONTROL != 0).unwrap_or(false)
    }

    fn match_special(&self, data: &[u8], at: usize) -> Option<u32> {
        if !self.match_first[data[at] as usize] {
            return None;
        }
        let rest = &data[at..];
        self.matchers.iter().copied().find(|&i| rest.starts_with(&self.pieces[i as usize].text))
    }

    pub fn encode(&self, text: &str, bos: bool, eos: bool) -> Vec<u32> {
        self.encode_bytes(text.as_bytes(), bos, eos)
    }

    pub fn encode_bytes(&self, data: &[u8], bos: bool, eos: bool) -> Vec<u32> {
        // The C encoder reads a NUL-terminated string.
        let data = match data.iter().position(|&b| b == 0) {
            Some(n) => &data[..n],
            None => data,
        };
        let byte_bpe = self.flags & FLAG_BYTE_BPE != 0;
        let mut tokens = Vec::with_capacity(data.len() / 3 + 4);
        if bos {
            tokens.push(self.bos);
        }
        let mut at = 0;
        let mut span: Vec<u32> = Vec::new();
        while at < data.len() {
            if let Some(special) = self.match_special(data, at) {
                tokens.push(special);
                at += self.pieces[special as usize].text.len();
                continue;
            }
            let mut end = at + 1;
            while end < data.len() && self.match_special(data, end).is_none() {
                end += 1;
            }
            span.clear();
            if at == 0 && self.flags & FLAG_SPM_SPACE != 0 {
                if let Some(&space) = self.lookup.get(&b" "[..]) {
                    span.push(space);
                }
            }
            while at < end {
                let mut n = 1;
                if !byte_bpe && data[at] >= 0xC0 {
                    while n < 4 && at + n < end && data[at + n] & 0xC0 == 0x80 {
                        n += 1;
                    }
                }
                if let Some(&index) = self.lookup.get(&data[at..at + n]) {
                    span.push(index);
                } else {
                    for &b in &data[at..at + n] {
                        let id = self.byte_ids[b as usize];
                        if id >= 0 {
                            span.push(id as u32);
                        }
                    }
                }
                at += n;
            }
            self.merge(&mut span);
            tokens.extend_from_slice(&span);
        }
        if eos {
            tokens.push(self.eos);
        }
        tokens
    }

    fn pair(&self, left: u32, right: u32, joined: &mut Vec<u8>) -> Option<(f32, u32)> {
        let (a, b) = (&self.pieces[left as usize].text, &self.pieces[right as usize].text);
        if a.len() + b.len() > self.max_piece {
            return None;
        }
        joined.clear();
        joined.extend_from_slice(a);
        joined.extend_from_slice(b);
        let &id = self.lookup.get(joined.as_slice())?;
        let score = self.pieces[id as usize].score;
        (score > -1e10).then_some((score, id))
    }

    /// Greedy BPE: repeatedly merge the adjacent pair whose joined piece has the highest
    /// score, leftmost on ties.
    fn merge(&self, span: &mut Vec<u32>) {
        let n = span.len();
        if n < 2 {
            return;
        }
        #[derive(PartialEq)]
        struct Item {
            score: f32,
            pos: usize,
            id: u32,
            lver: u32,
            rver: u32,
        }
        impl Eq for Item {}
        impl Ord for Item {
            fn cmp(&self, other: &Self) -> std::cmp::Ordering {
                // max-heap: higher score first, then the smaller position
                self.score.total_cmp(&other.score).then(other.pos.cmp(&self.pos))
            }
        }
        impl PartialOrd for Item {
            fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
                Some(self.cmp(other))
            }
        }
        const NONE: usize = usize::MAX;
        let mut prev: Vec<usize> = (0..n).map(|i| if i == 0 { NONE } else { i - 1 }).collect();
        let mut next: Vec<usize> = (0..n).map(|i| if i + 1 < n { i + 1 } else { NONE }).collect();
        let mut ver = vec![0u32; n];
        let mut alive = vec![true; n];
        let mut heap = BinaryHeap::with_capacity(n * 2);
        let mut joined = Vec::with_capacity(2 * MAX_PIECE);
        for i in 0..n - 1 {
            if let Some((score, id)) = self.pair(span[i], span[i + 1], &mut joined) {
                heap.push(Item { score, pos: i, id, lver: 0, rver: 0 });
            }
        }
        while let Some(it) = heap.pop() {
            let u = it.pos;
            if !alive[u] {
                continue;
            }
            let v = next[u];
            if v == NONE || !alive[v] || ver[u] != it.lver || ver[v] != it.rver {
                continue;
            }
            span[u] = it.id;
            ver[u] += 1;
            alive[v] = false;
            let w = next[v];
            next[u] = w;
            if w != NONE {
                prev[w] = u;
            }
            let pu = prev[u];
            if pu != NONE {
                if let Some((score, id)) = self.pair(span[pu], span[u], &mut joined) {
                    heap.push(Item { score, pos: pu, id, lver: ver[pu], rver: ver[u] });
                }
            }
            if w != NONE {
                if let Some((score, id)) = self.pair(span[u], span[w], &mut joined) {
                    heap.push(Item { score, pos: u, id, lver: ver[u], rver: ver[w] });
                }
            }
        }
        let mut out = Vec::with_capacity(n);
        let mut i = 0;
        while i != NONE {
            out.push(span[i]);
            i = next[i];
        }
        *span = out;
    }

    /// Bytes a token contributes to the decoded text, given the token before it.
    pub fn decode_token(&self, previous: Option<u32>, token: u32) -> &[u8] {
        let Some(piece) = self.pieces.get(token as usize) else { return b"" };
        let text = &piece.text[..];
        if text.len() != 1 {
            if let Some(b) = self.byte_value.get(&token) {
                return std::slice::from_ref(b);
            }
        }
        if self.flags & FLAG_SPM_SPACE != 0 && previous == Some(self.bos) && text.first() == Some(&b' ') {
            return &text[1..];
        }
        text
    }

    pub fn decode_bytes(&self, tokens: &[u32]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut previous = None;
        for &t in tokens {
            out.extend_from_slice(self.decode_token(previous, t));
            previous = Some(t);
        }
        out
    }

    /// Lossy UTF-8 decode, as the golden vectors use (`errors="replace"`).
    pub fn decode(&self, tokens: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(tokens)).into_owned()
    }
}

/// Incremental UTF-8 assembly for streamed tokens: holds back an incomplete trailing
/// multi-byte sequence until the bytes that finish it arrive.
#[derive(Default)]
pub struct Utf8Stream {
    pending: Vec<u8>,
}

impl Utf8Stream {
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending.clear();
                    return out;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    out.push_str(std::str::from_utf8(&self.pending[..valid]).unwrap());
                    match e.error_len() {
                        Some(bad) => {
                            out.push('\u{FFFD}');
                            self.pending.drain(..valid + bad);
                        }
                        None => {
                            self.pending.drain(..valid);
                            return out;
                        }
                    }
                }
            }
        }
    }

    pub fn flush(&mut self) -> String {
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}
