//! Eval datasets: every source becomes token-id documents, so scoring never needs a
//! tokenizer. Windowing to a model's context happens at scoring time, per model.
//!
//! Sources and the training code they mirror (`Lain-Language-Model/tools/train`):
//! * built-in prompts and `.txt`: as the v1 suite (leading `<|bos|>`, consecutive windows);
//! * JSONL with `text`, `prompt` or `messages` records, rendered as `render_jsonl_record`
//!   (`train_lain.py`), with BOS / EOS, `tail` and `max_docs` options. SFT and the ablation's
//!   held-out Lain split use BOS + EOS and truncate a long record to `seq_len + 1` tokens;
//! * token shards: a directory with `manifest.json` (`val_shards`, `train_shards`) and
//!   uint16 little-endian files (`prepare_shards.py`), sampled as `ShardStreamer` does:
//!   a uniformly chosen shard, a uniform offset, `window` tokens. This is the same
//!   distribution as training's validation sampler, not the same windows (numpy's RNG is
//!   not reproduced);
//! * pre-tokenised documents in JSON.

use crate::sample::Rng;
use crate::tok::Tokenizer;
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// What to do with a document longer than the model's context.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LongDocs {
    /// Consecutive `seq_len`-token windows, each from an empty KV cache; the first token
    /// of a window is context only (the v1 suite's rule).
    Windows,
    /// Keep the first `seq_len + 1` tokens (training's rule: `ids[: seq_len + 1]`).
    Truncate,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Doc {
    pub id: String,
    pub tokens: Vec<u32>,
    /// Bytes of text each token stands for (0 for an added `<|bos|>` / `<|eos|>`), when the
    /// document came from text. Bits per byte are computed from these.
    pub token_bytes: Option<Vec<u32>>,
}

#[derive(Debug, Clone)]
pub struct Dataset {
    pub name: String,
    /// `builtin`, `text`, `jsonl`, `shards` or `tokens`.
    pub kind: String,
    pub source: String,
    pub long_docs: LongDocs,
    pub docs: Vec<Doc>,
    pub note: Option<String>,
}

impl Dataset {
    pub fn tokens(&self) -> usize {
        self.docs.iter().map(|d| d.tokens.len()).sum()
    }

    /// A dataset from documents that are already token IDs.
    pub fn from_tokens(name: &str, long_docs: LongDocs, docs: Vec<(String, Vec<u32>)>) -> Self {
        Self {
            name: name.to_string(),
            kind: "tokens".into(),
            source: "in-memory".into(),
            long_docs,
            docs: docs.into_iter().map(|(id, tokens)| Doc { id, tokens, token_bytes: None }).collect(),
            note: None,
        }
    }
}

fn d_true() -> bool {
    true
}
fn d_val() -> String {
    "val".into()
}
fn d_windows() -> usize {
    64
}
fn d_window_tokens() -> usize {
    513
}
fn d_min_tokens() -> usize {
    2
}
fn d_truncate() -> LongDocs {
    LongDocs::Truncate
}
fn d_long_windows() -> LongDocs {
    LongDocs::Windows
}

/// Where a dataset comes from. Paths may start with `~/`; a relative path is resolved
/// against the directory given to `load` (the models root).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DatasetSpec {
    /// `<root>/eval_prompts.json`.
    Builtin {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
    },
    /// One document: the whole file, leading `<|bos|>`.
    Text {
        path: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
    },
    /// One document per line: `{"text": ...}`, `{"prompt": ...}`, `{"messages": [...]}` or a
    /// bare JSON string.
    Jsonl {
        path: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
        #[serde(default = "d_true")]
        bos: bool,
        /// SFT and the ablation's Lain split add `<|eos|>`.
        #[serde(default)]
        eos: bool,
        /// Keep only the last N records (the ablation's held-out split is the last 256).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tail: Option<usize>,
        /// Keep at most N records (after `tail`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_docs: Option<usize>,
        /// Skip records shorter than this many tokens (training: 4 for SFT, 8 for the
        /// ablation's Lain split).
        #[serde(default = "d_min_tokens")]
        min_tokens: usize,
        #[serde(default = "d_truncate")]
        long_docs: LongDocs,
    },
    /// uint16 token shards with a `manifest.json`, sampled like training's `ShardStreamer`.
    Shards {
        dir: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
        /// `val` or `train`.
        #[serde(default = "d_val")]
        split: String,
        /// Number of windows to draw.
        #[serde(default = "d_windows")]
        windows: usize,
        /// Tokens per window: `seq_len + 1` gives `seq_len` scored positions.
        #[serde(default = "d_window_tokens")]
        window_tokens: usize,
        #[serde(default)]
        seed: u64,
    },
    /// `{"docs": [{"id": "...", "tokens": [..]}]}`.
    Tokens {
        path: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
        #[serde(default = "d_long_windows")]
        long_docs: LongDocs,
    },
}

fn resolve(base: Option<&Path>, p: &str) -> PathBuf {
    let path = crate::registry::expand_home(p);
    match base {
        Some(b) if path.is_relative() => b.join(path),
        _ => path,
    }
}

fn stem(p: &Path) -> String {
    p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "data".into())
}

const ROLE_MAP: [(&str, &str); 5] = [("system", "<|sys|>"), ("sys", "<|sys|>"), ("user", "<|user|>"), ("lain", "<|lain|>"), ("assistant", "<|lain|>")];

/// `render_jsonl_record` of `train_lain.py`: `text` as is; `messages` as
/// `"\n".join(f"{role}{content}<|end|>")`, skipping roles it does not know. Also accepts
/// `prompt` (the v1 suite's field) and a bare JSON string.
pub fn render_record(v: &serde_json::Value) -> Result<String> {
    if let Some(s) = v.as_str() {
        return Ok(s.to_string());
    }
    if let Some(s) = v.get("text").and_then(|x| x.as_str()) {
        return Ok(s.to_string());
    }
    if let Some(msgs) = v.get("messages").and_then(|x| x.as_array()) {
        let mut parts = Vec::new();
        for m in msgs {
            let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("").to_lowercase();
            let Some((_, tag)) = ROLE_MAP.iter().find(|(r, _)| *r == role) else { continue };
            let content = m.get("content").and_then(|c| c.as_str()).ok_or_else(|| anyhow!("message without string content"))?;
            parts.push(format!("{tag}{content}<|end|>"));
        }
        return Ok(parts.join("\n"));
    }
    if let Some(s) = v.get("prompt").and_then(|x| x.as_str()) {
        return Ok(s.to_string());
    }
    bail!("JSONL record must contain 'text', 'messages' or 'prompt'")
}

/// Encodes text and records how many bytes each token covers.
pub fn encode_doc(tok: &Tokenizer, id: String, text: &str, bos: bool, eos: bool) -> Doc {
    let body = tok.encode(text, false, false);
    let mut tokens = Vec::with_capacity(body.len() + 2);
    let mut bytes = Vec::with_capacity(body.len() + 2);
    if bos {
        tokens.push(tok.bos);
        bytes.push(0);
    }
    for &t in &body {
        tokens.push(t);
        bytes.push(tok.pieces[t as usize].text.len() as u32);
    }
    if eos {
        tokens.push(tok.eos);
        bytes.push(0);
    }
    Doc { id, tokens, token_bytes: Some(bytes) }
}

#[derive(Deserialize)]
struct ShardManifest {
    #[serde(default)]
    vocab_size: Option<usize>,
    #[serde(default)]
    train_shards: Vec<String>,
    #[serde(default)]
    val_shards: Vec<String>,
}

fn load_shard(path: &Path, vocab: Option<usize>) -> Result<Vec<u16>> {
    let raw = std::fs::read(path).with_context(|| format!("reading shard {}", path.display()))?;
    if raw.len() % 2 != 0 {
        bail!("{}: odd byte length {} (uint16 shards have an even size)", path.display(), raw.len());
    }
    let ids: Vec<u16> = raw.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
    if let Some(v) = vocab {
        if let Some((i, &t)) = ids.iter().enumerate().find(|(_, &t)| t as usize >= v) {
            bail!("{}: token id {t} at position {i} is outside the vocabulary ({v})", path.display());
        }
    }
    Ok(ids)
}

/// Draws `windows` windows of `window_tokens` tokens from a shard directory. `vocab` (the
/// tokenizer's or the model's) tightens the manifest's own `vocab_size` check when given.
pub fn load_shards(dir: &Path, split: &str, windows: usize, window_tokens: usize, seed: u64, vocab: Option<usize>, name: Option<&str>) -> Result<Dataset> {
    let mpath = dir.join("manifest.json");
    let manifest: ShardManifest = serde_json::from_str(&std::fs::read_to_string(&mpath).with_context(|| format!("no shard manifest at {}", mpath.display()))?)
        .with_context(|| format!("parsing {}", mpath.display()))?;
    let files = match split {
        "train" => &manifest.train_shards,
        "val" => &manifest.val_shards,
        other => bail!("shard split must be 'val' or 'train', got {other:?}"),
    };
    if files.is_empty() {
        bail!("no {split} shards listed in {}", mpath.display());
    }
    if window_tokens < 2 {
        bail!("window_tokens must be at least 2");
    }
    let vocab = match (vocab, manifest.vocab_size) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    let shards: Vec<Vec<u16>> = files.iter().map(|f| load_shard(&dir.join(f), vocab)).collect::<Result<_>>()?;
    let mut rng = Rng::new(seed);
    let pick = |rng: &mut Rng, n: usize| ((rng.next_u64() >> 11) as u128 * n as u128 >> 53) as usize;
    let mut docs = Vec::with_capacity(windows);
    for w in 0..windows {
        let s = pick(&mut rng, shards.len());
        let arr = &shards[s];
        // ShardStreamer: a shard no longer than the window is used whole (training zero-pads
        // it; padding is left out here, it would only add scored <|bos|> targets)
        let (off, len) = if arr.len() <= window_tokens { (0, arr.len()) } else { (pick(&mut rng, arr.len() - window_tokens), window_tokens) };
        if len < 2 {
            bail!("shard {} holds fewer than 2 tokens", files[s]);
        }
        docs.push(Doc { id: format!("{}@{off}#{w}", files[s], ), tokens: arr[off..off + len].iter().map(|&t| t as u32).collect(), token_bytes: None });
    }
    Ok(Dataset {
        name: name.map(str::to_string).unwrap_or_else(|| format!("shards:{split}")),
        kind: "shards".into(),
        source: dir.display().to_string(),
        long_docs: LongDocs::Truncate,
        docs,
        note: Some(format!("{windows} windows of {window_tokens} tokens at seeded offsets (seed {seed}): the same distribution as training's validation sampler, not the same windows")),
    })
}

/// Fills token byte counts from a tokenizer for a dataset that has none (shards, tokens).
pub fn attach_token_bytes(ds: &mut Dataset, tok: &Tokenizer) {
    for d in ds.docs.iter_mut().filter(|d| d.token_bytes.is_none()) {
        if d.tokens.iter().all(|&t| (t as usize) < tok.vocab_size()) {
            d.token_bytes = Some(d.tokens.iter().map(|&t| if t == tok.bos || t == tok.eos { 0 } else { tok.pieces[t as usize].text.len() as u32 }).collect());
        }
    }
}

#[derive(Deserialize)]
struct TokenDoc {
    #[serde(default)]
    id: Option<String>,
    tokens: Vec<u32>,
}

#[derive(Deserialize)]
struct TokenFile {
    docs: Vec<TokenDoc>,
}

/// Loads one dataset. `base` resolves relative paths (and `eval_prompts.json`); `tok` is
/// needed for the text sources only.
pub fn load(spec: &DatasetSpec, base: Option<&Path>, tok: Option<&Tokenizer>) -> Result<Dataset> {
    let need_tok = || tok.ok_or_else(|| anyhow!("this dataset is text and needs a tokenizer"));
    match spec {
        DatasetSpec::Builtin { name } => {
            let root = base.ok_or_else(|| anyhow!("the built-in prompts need the models root"))?;
            let prompts = super::load_builtin(root)?;
            let tok = need_tok()?;
            Ok(Dataset {
                name: name.clone().unwrap_or_else(|| "builtin".into()),
                kind: "builtin".into(),
                source: "eval_prompts.json".into(),
                long_docs: LongDocs::Windows,
                docs: prompts.iter().map(|p| encode_doc(tok, p.id.clone(), &p.text, true, false)).collect(),
                note: None,
            })
        }
        DatasetSpec::Text { path, name } => {
            let p = resolve(base, path);
            let text = std::fs::read_to_string(&p).with_context(|| format!("reading {}", p.display()))?;
            if text.is_empty() {
                bail!("{}: empty", p.display());
            }
            Ok(Dataset {
                name: name.clone().unwrap_or_else(|| stem(&p)),
                kind: "text".into(),
                source: p.display().to_string(),
                long_docs: LongDocs::Windows,
                docs: vec![encode_doc(need_tok()?, stem(&p), &text, true, false)],
                note: None,
            })
        }
        DatasetSpec::Jsonl { path, name, bos, eos, tail, max_docs, min_tokens, long_docs } => {
            let p = resolve(base, path);
            let raw = std::fs::read_to_string(&p).with_context(|| format!("reading {}", p.display()))?;
            let tok = need_tok()?;
            let fname = p.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            let lines: Vec<(usize, &str)> = raw.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()).collect();
            let start = tail.map(|t| lines.len().saturating_sub(t)).unwrap_or(0);
            let mut docs = Vec::new();
            for &(n, line) in &lines[start..] {
                if max_docs.map(|m| docs.len() >= m).unwrap_or(false) {
                    break;
                }
                let v: serde_json::Value = serde_json::from_str(line).with_context(|| format!("{fname}:{}: not JSON", n + 1))?;
                let text = render_record(&v).with_context(|| format!("{fname}:{}", n + 1))?;
                let id = v.get("id").and_then(|x| x.as_str()).map(str::to_string).unwrap_or_else(|| format!("{}:{}", stem(&p), n + 1));
                let doc = encode_doc(tok, id, &text, *bos, *eos);
                if doc.tokens.len() >= (*min_tokens).max(2) {
                    docs.push(doc);
                }
            }
            if docs.is_empty() {
                bail!("{fname}: no usable records");
            }
            Ok(Dataset { name: name.clone().unwrap_or_else(|| stem(&p)), kind: "jsonl".into(), source: p.display().to_string(), long_docs: *long_docs, docs, note: None })
        }
        DatasetSpec::Shards { dir, name, split, windows, window_tokens, seed } => {
            let mut ds = load_shards(&resolve(base, dir), split, *windows, *window_tokens, *seed, tok.map(|t| t.vocab_size()), name.as_deref())?;
            if let Some(t) = tok {
                attach_token_bytes(&mut ds, t);
            }
            Ok(ds)
        }
        DatasetSpec::Tokens { path, name, long_docs } => {
            let p = resolve(base, path);
            let f: TokenFile = serde_json::from_str(&std::fs::read_to_string(&p).with_context(|| format!("reading {}", p.display()))?).with_context(|| format!("parsing {}", p.display()))?;
            let docs: Vec<Doc> = f.docs.into_iter().enumerate().filter(|(_, d)| d.tokens.len() >= 2).map(|(i, d)| Doc { id: d.id.unwrap_or_else(|| format!("doc{i}")), tokens: d.tokens, token_bytes: None }).collect();
            if docs.is_empty() {
                bail!("{}: no documents with at least 2 tokens", p.display());
            }
            let mut ds = Dataset { name: name.clone().unwrap_or_else(|| stem(&p)), kind: "tokens".into(), source: p.display().to_string(), long_docs: *long_docs, docs, note: None };
            if let Some(t) = tok {
                attach_token_bytes(&mut ds, t);
            }
            Ok(ds)
        }
    }
}
