//! Teacher-forced soft targets: for every position of a corpus, the teacher's top-k token
//! IDs and log-probabilities at a temperature, the log-probability of the token that
//! actually follows, and the entropy of the distribution. One file per teacher; several
//! teachers over the same corpus share the document index and positions exactly.
//!
//! The training side reads these files: `train_lain.py --soft-targets <dump>` (training
//! repo, `tools/train`: `SoftTargets`, `SoftTargetSet`, `open_soft_targets`, with
//! `--soft-targets-weights` and `--soft-targets-tail {rest,uniform}`) distils from a dump in
//! the `distill` stage in place of a live teacher run inside the training loop. The listed
//! rows are exact; what a dump leaves out is the mass outside the top k, so dump at the
//! trainer's distillation temperature with the largest k that fits (see `docs/bulk.md`).
//!
//! `LNST` v1, little-endian, every section padded to 8 bytes:
//!
//! ```text
//! 0   "LNST"            4   u32 version = 1     8   u32 k           12  u32 vocab
//! 16  f32 temperature   20  u32 meta_len        24  u64 n_docs      32  u64 n_positions
//! 40  u64 data_offset   48  meta JSON (UTF-8)
//! data_offset:
//!   doc_index   n_docs x { u64 first_position, u32 n_positions, u32 n_tokens }
//!   input_ids   u16[n_positions]        token at the position
//!   target_ids  u16[n_positions]        token that follows it
//!   target_lp   f32[n_positions]        log p_T(target)
//!   entropy     f32[n_positions]        nats, of p_T
//!   topk_ids    u16[n_positions * k]    descending probability
//!   topk_lp     f32[n_positions * k]    log p_T
//! ```
//!
//! `p_T = softmax(logits / temperature)`. A document longer than the window is cut as the
//! dataset says (`long_docs`): consecutive `window`-token windows, each from an empty KV
//! cache and each giving `len - 1` positions, or truncation to `window + 1` tokens.
//!
//! The meta block names the tokenizer the IDs belong to: `tokenizer_sha256` is the SHA-256
//! of the LNKT `.tok` file's bytes, lowercase hex, which is what `train_lain.py` computes
//! from `--tokenizer` and compares (`SoftTargetSet`). The key is optional inside v1: it is
//! left out when the writer has no tokenizer file to hash, and dumps written before it
//! existed do not have it. Both readers then check the vocabulary size only.

use super::{provenance, resolve_sides, sha256_file, sha256_hex, worker_count, write_atomic, BulkModel, Grid, ModelProvenance, Side, SideSpec};
use crate::blas::exp_inplace;
use crate::eval::data::{Dataset, DatasetSpec, LongDocs};
use crate::model::Session;
use crate::tok::Tokenizer;
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

pub const SCHEMA: &str = "lain-eval/soft-targets/v1";
pub const VERSION: u32 = 1;
const HEADER: usize = 48;

fn d_k() -> usize {
    256
}
fn d_temperature() -> f32 {
    1.5
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SoftSpec {
    pub dataset: DatasetSpec,
    /// One file per teacher, aligned.
    pub teachers: Vec<SideSpec>,
    #[serde(default = "d_k")]
    pub k: usize,
    #[serde(default = "d_temperature")]
    pub temperature: f32,
    /// Input tokens per KV window; default: the smallest teacher context.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<usize>,
    /// Worker threads; 0 = one per core. No ceiling.
    #[serde(default)]
    pub workers: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
}

/// What a dump will hold, known before any model runs.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SoftEstimate {
    pub docs: usize,
    pub tokens: usize,
    pub positions: u64,
    pub teachers: usize,
    pub bytes_per_teacher: u64,
    pub bytes_total: u64,
}

/// The tokenizer of a models root, relative to it (where `ops::Ctx` loads it from).
const ROOT_TOKENIZER: &str = "tokenizers/lain16k.tok";
/// The meta key naming the tokenizer of a dump.
pub const TOKENIZER_KEY: &str = "tokenizer_sha256";

/// SHA-256 of a tokenizer file's bytes, lowercase hex: the value of `tokenizer_sha256` in
/// the meta block, and what `train_lain.py` computes from its `--tokenizer` file.
pub fn tokenizer_sha256(tok_file: &Path) -> Result<String> {
    Ok(sha256_file(tok_file)?.0)
}

fn same_tokenizer(a: &Tokenizer, b: &Tokenizer) -> bool {
    (a.flags, a.bos, a.eos, a.special_start, a.special_count, a.pieces.len()) == (b.flags, b.bos, b.eos, b.special_start, b.special_count, b.pieces.len())
        && a.pieces.iter().zip(&b.pieces).all(|(x, y)| x.text == y.text && x.score.to_bits() == y.score.to_bits() && x.flags == y.flags)
}

/// The hash to record for `tok` when it is the tokenizer of the models root `base`:
/// `<base>/tokenizers/lain16k.tok` is hashed only if it parses to exactly `tok` (a hash of
/// some other file would be worse than none). `None` when there is no such file, no
/// tokenizer, or the two differ.
pub fn root_tokenizer_sha256(base: Option<&Path>, tok: Option<&Tokenizer>) -> Option<String> {
    let raw = std::fs::read(base?.join(ROOT_TOKENIZER)).ok()?;
    let on_disk = Tokenizer::from_bytes(&raw).ok()?;
    same_tokenizer(&on_disk, tok?).then(|| sha256_hex(&raw))
}

fn pad8(n: u64) -> u64 {
    n.div_ceil(8) * 8
}

/// Scored positions of one document.
pub fn doc_positions(tokens: usize, window: usize, long_docs: LongDocs) -> usize {
    match long_docs {
        LongDocs::Truncate => tokens.min(window + 1).saturating_sub(1),
        LongDocs::Windows => (0..tokens).step_by(window).map(|s| (tokens - s).min(window) - 1).sum(),
    }
}

fn doc_windows(tokens: &[u32], window: usize, long_docs: LongDocs) -> Vec<&[u32]> {
    match long_docs {
        LongDocs::Truncate => vec![&tokens[..tokens.len().min(window + 1)]],
        LongDocs::Windows => tokens.chunks(window).collect(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Offsets {
    data: u64,
    input_ids: u64,
    target_ids: u64,
    target_lp: u64,
    entropy: u64,
    topk_ids: u64,
    topk_lp: u64,
    end: u64,
}

impl Offsets {
    fn new(meta_len: u64, n_docs: u64, n_pos: u64, k: u64) -> Self {
        let data = HEADER as u64 + pad8(meta_len);
        let input_ids = data + n_docs * 16;
        let target_ids = input_ids + pad8(n_pos * 2);
        let target_lp = target_ids + pad8(n_pos * 2);
        let entropy = target_lp + pad8(n_pos * 4);
        let topk_ids = entropy + pad8(n_pos * 4);
        let topk_lp = topk_ids + pad8(n_pos * k * 2);
        let end = topk_lp + pad8(n_pos * k * 4);
        Self { data, input_ids, target_ids, target_lp, entropy, topk_ids, topk_lp, end }
    }
}

/// Size of a dump for `ds`. The meta block (which lists the document IDs) is counted
/// exactly when `meta_len` is known and estimated otherwise.
pub fn estimate(ds: &Dataset, window: usize, k: usize, teachers: usize) -> SoftEstimate {
    let positions: u64 = ds.docs.iter().map(|d| doc_positions(d.tokens.len(), window, ds.long_docs) as u64).sum();
    let meta_guess: u64 = 400 + ds.docs.iter().map(|d| d.id.len() as u64 + 3).sum::<u64>();
    let per = Offsets::new(meta_guess, ds.docs.len() as u64, positions, k as u64).end;
    SoftEstimate { docs: ds.docs.len(), tokens: ds.tokens(), positions, teachers, bytes_per_teacher: per, bytes_total: per * teachers as u64 }
}

#[derive(Default)]
pub struct SoftScratch {
    probs: Vec<f32>,
    idx: Vec<u32>,
}

/// One position: fills the top-k IDs and log-probabilities of `softmax(logits /
/// temperature)` (descending, ties by lower ID) and returns `(log p(target), entropy)`.
pub fn soft_row(logits: &[f32], temperature: f32, target: u32, sc: &mut SoftScratch, ids: &mut [u16], lps: &mut [f32]) -> (f32, f32) {
    let k = ids.len();
    let inv_t = 1.0 / temperature;
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) * inv_t;
    sc.probs.clear();
    sc.probs.extend(logits.iter().map(|&l| l * inv_t - m));
    exp_inplace(&mut sc.probs);
    let z: f64 = sc.probs.iter().map(|&p| p as f64).sum();
    let log_z = m as f64 + z.ln();
    let e: f64 = sc.probs.iter().zip(logits).map(|(&p, &l)| p as f64 * (l * inv_t) as f64).sum::<f64>() / z;
    let entropy = (log_z - e).max(0.0) as f32;
    let n = logits.len();
    sc.idx.clear();
    sc.idx.extend(0..n as u32);
    let by = |a: &u32, b: &u32| logits[*b as usize].total_cmp(&logits[*a as usize]).then(a.cmp(b));
    if k < n {
        sc.idx.select_nth_unstable_by(k - 1, by);
    }
    sc.idx[..k.min(n)].sort_unstable_by(by);
    for j in 0..k {
        let i = sc.idx[j.min(n - 1)] as usize;
        ids[j] = i as u16;
        lps[j] = ((logits[i] * inv_t) as f64 - log_z) as f32;
    }
    (((logits[target as usize] * inv_t) as f64 - log_z) as f32, entropy)
}

struct Plan {
    window: usize,
    first: Vec<u64>,
    npos: Vec<u32>,
    n_pos: u64,
}

struct Target {
    label: String,
    file: PathBuf,
    part: PathBuf,
    done_log: PathBuf,
    head: Vec<u8>,
    off: Offsets,
    done: HashSet<usize>,
    complete: bool,
    handle: Option<std::fs::File>,
    log: Option<std::fs::File>,
}

struct DocOut {
    teacher: usize,
    doc: usize,
    input_ids: Vec<u16>,
    target_ids: Vec<u16>,
    target_lp: Vec<f32>,
    entropy: Vec<f32>,
    topk_ids: Vec<u16>,
    topk_lp: Vec<f32>,
}

fn le16(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn le32f(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn sanitize(label: &str) -> String {
    label.chars().map(|c| if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_') { c } else { '_' }).collect()
}

#[derive(Debug, Clone, Serialize)]
pub struct SoftFileInfo {
    pub teacher: String,
    pub file: PathBuf,
    pub bytes: u64,
}

#[derive(Debug, Clone, Default)]
pub struct SoftProgress {
    /// (teacher, document) pairs written, earlier invocations included.
    pub docs_done: usize,
    pub docs_total: usize,
    /// Positions computed by this invocation.
    pub positions_done: u64,
    pub positions_total: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct SoftReport {
    pub schema: &'static str,
    pub out_dir: PathBuf,
    /// `done` or `cancelled`.
    pub state: String,
    pub estimate: SoftEstimate,
    pub window: usize,
    pub files: Vec<SoftFileInfo>,
    pub positions_done: u64,
    pub workers: usize,
    pub seconds: f64,
    pub positions_per_s: f64,
    pub manifest: PathBuf,
    /// The `tokenizer_sha256` written into every file's meta block; absent when the files
    /// do not name their tokenizer.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokenizer_sha256: Option<String>,
}

#[derive(Serialize)]
struct SoftManifest<'a> {
    schema: &'static str,
    tool: String,
    state: &'a str,
    label: &'a Option<String>,
    spec: &'a SoftSpec,
    window: usize,
    dataset: Value,
    estimate: &'a SoftEstimate,
    teachers: Vec<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tokenizer_sha256: Option<&'a str>,
    updated_utc: String,
}

/// Loads the dataset of the spec and dumps every teacher over it. `base` is the models
/// root: it resolves relative dataset paths, and its tokenizer file is hashed into the
/// files' meta block when it is the tokenizer given (`root_tokenizer_sha256`).
pub fn run_soft(models: &[BulkModel], tok: Option<&Tokenizer>, base: Option<&Path>, spec: &SoftSpec, out_dir: &Path, cancel: &AtomicBool, progress: &mut dyn FnMut(&SoftProgress)) -> Result<SoftReport> {
    let ds = crate::eval::data::load(&spec.dataset, base, tok)?;
    let tok_sha = root_tokenizer_sha256(base, tok);
    run_soft_tok(models, &ds, spec, tok_sha.as_deref(), out_dir, cancel, progress)
}

/// Dumps every teacher over a dataset that is already loaded (`spec.dataset` is then only
/// recorded). The first `progress` call comes before any model runs and carries the totals.
/// No tokenizer is known here, so the files carry no `tokenizer_sha256`: use `run_soft_tok`
/// to name it.
pub fn run_soft_on(models: &[BulkModel], ds: &Dataset, spec: &SoftSpec, out_dir: &Path, cancel: &AtomicBool, progress: &mut dyn FnMut(&SoftProgress)) -> Result<SoftReport> {
    run_soft_tok(models, ds, spec, None, out_dir, cancel, progress)
}

/// `run_soft_on`, with the tokenizer the token IDs belong to: `tokenizer_sha256` is the
/// SHA-256 of its `.tok` file (`tokenizer_sha256(path)`), written into every file's meta
/// block and the manifest. It is part of a run's identity: files in `out_dir` that name
/// another tokenizer (or none) are refused, not resumed.
pub fn run_soft_tok(models: &[BulkModel], ds: &Dataset, spec: &SoftSpec, tokenizer_sha256: Option<&str>, out_dir: &Path, cancel: &AtomicBool, progress: &mut dyn FnMut(&SoftProgress)) -> Result<SoftReport> {
    if spec.teachers.is_empty() {
        bail!("no teachers");
    }
    if let Some(h) = tokenizer_sha256 {
        // the trainer compares this string with `hashlib.sha256(...).hexdigest()` as is
        if h.len() != 64 || !h.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
            bail!("tokenizer_sha256 must be 64 lowercase hex digits, got {h:?}");
        }
    }
    if !(spec.temperature > 0.0) {
        bail!("temperature must be positive");
    }
    let grid = Grid { sides: spec.teachers.clone(), ..Grid::default() };
    let sides = resolve_sides(models, &grid)?;
    let vocab = sides[0].model.cfg.vocab_size;
    if sides.iter().any(|s| s.model.cfg.vocab_size != vocab) {
        bail!("teachers have different vocabularies; soft targets need one");
    }
    if vocab > 65536 {
        bail!("vocabulary {vocab} does not fit the u16 IDs of LNST v1");
    }
    if spec.k == 0 || spec.k > vocab {
        bail!("k must be 1..={vocab}");
    }
    let min_cap = sides.iter().map(|s| s.model.capacity()).min().unwrap();
    let window = spec.window.unwrap_or(min_cap);
    if window < 2 || window > min_cap {
        bail!("window {window} outside 2..={min_cap} (the smallest teacher context)");
    }
    if ds.docs.is_empty() {
        bail!("dataset {} is empty", ds.name);
    }
    if let Some(d) = ds.docs.iter().find(|d| d.tokens.iter().any(|&t| t as usize >= vocab)) {
        bail!("document {} has a token ID outside the {vocab}-token vocabulary", d.id);
    }
    let mut plan = Plan { window, first: Vec::with_capacity(ds.docs.len()), npos: Vec::with_capacity(ds.docs.len()), n_pos: 0 };
    for d in &ds.docs {
        let n = doc_positions(d.tokens.len(), window, ds.long_docs);
        plan.first.push(plan.n_pos);
        plan.npos.push(n as u32);
        plan.n_pos += n as u64;
    }
    // A directory that already holds somebody else's manifest.json (a models root, a bulk
    // run) is not ours to write into: this run's manifest would replace it.
    let existing = out_dir.join("manifest.json");
    if existing.is_file() {
        let schema = std::fs::read_to_string(&existing).ok().and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok()).and_then(|v| v.get("schema").and_then(|x| x.as_str()).map(str::to_string));
        if schema.as_deref() != Some(SCHEMA) {
            bail!("{} already holds a manifest.json that is not a soft-target run's (a models root, or another tool's output); use a directory of its own as out_dir", out_dir.display());
        }
    }
    std::fs::create_dir_all(out_dir).with_context(|| format!("creating {}", out_dir.display()))?;
    let k = spec.k;
    let prov = provenance(models, &sides);

    // One target file per teacher. The head (header + meta + document index) is fully
    // determined by the run, so it doubles as the identity check on resume.
    let mut targets: Vec<Target> = Vec::with_capacity(sides.len());
    for (t, side) in sides.iter().enumerate() {
        let mp: Option<&ModelProvenance> = prov.iter().find(|p| p.id == side.spec.model);
        let mut meta = serde_json::json!({
            "schema": SCHEMA,
            "teacher": side.label,
            "model": side.spec.model,
            "variant": side.spec.variant,
            "weights_sha256": mp.and_then(|p| p.weights_sha256.clone()),
            "k": k,
            "temperature": spec.temperature,
            "vocab": vocab,
            "window": window,
            "long_docs": ds.long_docs,
            "dataset": { "name": ds.name, "kind": ds.kind, "docs": ds.docs.len(), "tokens": ds.tokens() },
            "doc_ids": ds.docs.iter().map(|d| d.id.as_str()).collect::<Vec<_>>(),
        });
        // optional inside v1: without a hash the block is exactly what it was before the key existed
        if let Some(h) = tokenizer_sha256 {
            meta[TOKENIZER_KEY] = Value::from(h);
        }
        let meta_bytes = serde_json::to_vec(&meta)?;
        let off = Offsets::new(meta_bytes.len() as u64, ds.docs.len() as u64, plan.n_pos, k as u64);
        let mut head = Vec::with_capacity(off.input_ids as usize);
        head.extend_from_slice(b"LNST");
        head.extend_from_slice(&VERSION.to_le_bytes());
        head.extend_from_slice(&(k as u32).to_le_bytes());
        head.extend_from_slice(&(vocab as u32).to_le_bytes());
        head.extend_from_slice(&spec.temperature.to_le_bytes());
        head.extend_from_slice(&(meta_bytes.len() as u32).to_le_bytes());
        head.extend_from_slice(&(ds.docs.len() as u64).to_le_bytes());
        head.extend_from_slice(&plan.n_pos.to_le_bytes());
        head.extend_from_slice(&off.data.to_le_bytes());
        head.extend_from_slice(&meta_bytes);
        head.resize(off.data as usize, 0);
        for (d, doc) in ds.docs.iter().enumerate() {
            head.extend_from_slice(&plan.first[d].to_le_bytes());
            head.extend_from_slice(&plan.npos[d].to_le_bytes());
            head.extend_from_slice(&(doc.tokens.len() as u32).to_le_bytes());
        }
        let file = out_dir.join(format!("soft-{t:02}-{}.lnst", sanitize(&side.label)));
        let part = file.with_extension("lnst.part");
        let done_log = file.with_extension("lnst.done");
        let mut tg = Target { label: side.label.clone(), file: file.clone(), part: part.clone(), done_log: done_log.clone(), head, off, done: HashSet::new(), complete: false, handle: None, log: None };
        let same_head = |p: &Path| -> Result<bool> {
            let mut f = std::fs::File::open(p)?;
            let mut buf = vec![0u8; tg.head.len()];
            Ok(f.read_exact(&mut buf).is_ok() && buf == tg.head && f.metadata()?.len() == off.end)
        };
        let (file_ok, part_ok) = (if file.is_file() { Some(same_head(&file)?) } else { None }, if part.is_file() { Some(same_head(&part)?) } else { None });
        if let Some(ok) = file_ok {
            if !ok {
                bail!("{} belongs to a different soft-target run; use an empty out_dir", file.display());
            }
            tg.complete = true;
        } else {
            if let Some(ok) = part_ok {
                if !ok {
                    bail!("{} belongs to a different soft-target run; use an empty out_dir", part.display());
                }
                if let Ok(text) = std::fs::read_to_string(&done_log) {
                    // a torn last line (no newline) is not trusted
                    let whole = text.rfind('\n').map(|i| &text[..i]).unwrap_or("");
                    tg.done = whole.lines().filter_map(|l| l.trim().parse::<usize>().ok()).filter(|&d| d < ds.docs.len()).collect();
                }
            } else {
                let mut f = std::fs::File::create(&part).with_context(|| format!("creating {}", part.display()))?;
                f.set_len(off.end)?;
                f.write_all(&tg.head)?;
                f.flush()?;
                let _ = std::fs::remove_file(&done_log);
            }
            tg.handle = Some(std::fs::OpenOptions::new().read(true).write(true).open(&part)?);
            tg.log = Some(std::fs::OpenOptions::new().create(true).append(true).open(&done_log)?);
        }
        targets.push(tg);
    }

    let est = {
        let per = targets[0].off.end;
        SoftEstimate { docs: ds.docs.len(), tokens: ds.tokens(), positions: plan.n_pos, teachers: sides.len(), bytes_per_teacher: per, bytes_total: targets.iter().map(|t| t.off.end).sum() }
    };
    let manifest_path = out_dir.join("manifest.json");
    let write_manifest = |state: &str, targets: &[Target]| -> Result<()> {
        let teachers: Vec<Value> = sides
            .iter()
            .zip(targets)
            .map(|(s, t)| {
                let mp = prov.iter().find(|p| p.id == s.spec.model);
                serde_json::json!({ "teacher": s.label, "model": s.spec.model, "variant": s.spec.variant, "file": t.file.file_name().map(|f| f.to_string_lossy().into_owned()), "bytes": t.off.end, "weights": mp })
            })
            .collect();
        let m = SoftManifest {
            schema: SCHEMA,
            tool: format!("tachibana {}", env!("CARGO_PKG_VERSION")),
            state,
            label: &spec.label,
            spec,
            window,
            dataset: serde_json::json!({ "name": ds.name, "kind": ds.kind, "source": ds.source, "long_docs": ds.long_docs, "docs": ds.docs.len(), "tokens": ds.tokens() }),
            estimate: &est,
            teachers,
            tokenizer_sha256,
            updated_utc: crate::eval::utc_now().0,
        };
        write_atomic(&manifest_path, serde_json::to_string_pretty(&m)?.as_bytes())
    };
    write_manifest("running", &targets)?;

    // work units: (teacher, document), skipping what is on disk
    let units: Vec<(usize, usize)> = targets.iter().enumerate().filter(|(_, t)| !t.complete).flat_map(|(t, tg)| (0..ds.docs.len()).filter(|d| !tg.done.contains(d)).map(move |d| (t, d))).collect();
    let docs_total = ds.docs.len() * sides.len();
    let mut docs_done = docs_total - units.len();
    let mut positions_done = 0u64;
    progress(&SoftProgress { docs_done, docs_total, positions_done: 0, positions_total: plan.n_pos * sides.len() as u64 });

    let t0 = Instant::now();
    let workers = worker_count(spec.workers);
    let next = AtomicUsize::new(0);
    let mut io_err: Option<anyhow::Error> = None;
    if !units.is_empty() {
        let (tx, rx) = std::sync::mpsc::channel::<DocOut>();
        std::thread::scope(|scope| {
            for _ in 0..workers.min(units.len()) {
                let tx = tx.clone();
                let (units, next, sides, plan, temperature) = (&units, &next, &sides, &plan, spec.temperature);
                scope.spawn(move || {
                    let mut sessions: HashMap<usize, Session> = HashMap::new();
                    let mut sc = SoftScratch::default();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= units.len() || cancel.load(Ordering::Relaxed) {
                            break;
                        }
                        let (t, d) = units[i];
                        let Some(out) = soft_doc(&sides[t], t, d, &ds.docs[d].tokens, plan, ds.long_docs, k, temperature, &mut sessions, &mut sc, cancel) else { break };
                        if tx.send(out).is_err() {
                            break;
                        }
                    }
                });
            }
            drop(tx);
            for out in rx {
                if io_err.is_some() {
                    continue;
                }
                let tg = &mut targets[out.teacher];
                let res = (|| -> Result<()> {
                    let f = tg.handle.as_mut().ok_or_else(|| anyhow!("target closed"))?;
                    let p = plan.first[out.doc];
                    for (base, stride, bytes) in [
                        (tg.off.input_ids, 2u64, le16(&out.input_ids)),
                        (tg.off.target_ids, 2, le16(&out.target_ids)),
                        (tg.off.target_lp, 4, le32f(&out.target_lp)),
                        (tg.off.entropy, 4, le32f(&out.entropy)),
                        (tg.off.topk_ids, 2 * k as u64, le16(&out.topk_ids)),
                        (tg.off.topk_lp, 4 * k as u64, le32f(&out.topk_lp)),
                    ] {
                        f.seek(SeekFrom::Start(base + p * stride))?;
                        f.write_all(&bytes)?;
                    }
                    f.flush()?;
                    let log = tg.log.as_mut().ok_or_else(|| anyhow!("target closed"))?;
                    log.write_all(format!("{}\n", out.doc).as_bytes())?;
                    log.flush()?;
                    Ok(())
                })();
                if let Err(e) = res {
                    io_err = Some(e.context(format!("writing {}", tg.part.display())));
                    cancel.store(true, Ordering::Relaxed);
                    continue;
                }
                tg.done.insert(out.doc);
                docs_done += 1;
                positions_done += out.input_ids.len() as u64;
                if tg.done.len() == ds.docs.len() {
                    tg.handle = None;
                    tg.log = None;
                    if let Err(e) = std::fs::rename(&tg.part, &tg.file) {
                        io_err = Some(anyhow!("closing {}: {e}", tg.part.display()));
                        cancel.store(true, Ordering::Relaxed);
                        continue;
                    }
                    let _ = std::fs::remove_file(&tg.done_log);
                    tg.complete = true;
                }
                progress(&SoftProgress { docs_done, docs_total, positions_done, positions_total: plan.n_pos * sides.len() as u64 });
            }
        });
    }
    if let Some(e) = io_err {
        return Err(e);
    }
    let all = targets.iter().all(|t| t.complete);
    if !all && !cancel.load(Ordering::Relaxed) {
        bail!("soft-target run stopped early without a cancel request");
    }
    let state = if all { "done" } else { "cancelled" };
    write_manifest(state, &targets)?;
    let seconds = t0.elapsed().as_secs_f64();
    Ok(SoftReport {
        schema: SCHEMA,
        out_dir: out_dir.to_path_buf(),
        state: state.into(),
        files: targets.iter().map(|t| SoftFileInfo { teacher: t.label.clone(), file: if t.complete { t.file.clone() } else { t.part.clone() }, bytes: t.off.end }).collect(),
        estimate: est,
        window,
        positions_done,
        workers,
        seconds,
        positions_per_s: if seconds > 0.0 { positions_done as f64 / seconds } else { 0.0 },
        manifest: manifest_path,
        tokenizer_sha256: tokenizer_sha256.map(str::to_string),
    })
}

#[allow(clippy::too_many_arguments)]
fn soft_doc(side: &Side, teacher: usize, doc: usize, tokens: &[u32], plan: &Plan, long_docs: LongDocs, k: usize, temperature: f32, sessions: &mut HashMap<usize, Session>, sc: &mut SoftScratch, cancel: &AtomicBool) -> Option<DocOut> {
    let n = plan.npos[doc] as usize;
    let mut out = DocOut { teacher, doc, input_ids: Vec::with_capacity(n), target_ids: Vec::with_capacity(n), target_lp: Vec::with_capacity(n), entropy: Vec::with_capacity(n), topk_ids: vec![0; n * k], topk_lp: vec![0.0; n * k] };
    let s = sessions.entry(teacher).or_insert_with(|| {
        let mut s = Session::new(side.model.clone(), side.quant);
        if let Some(k) = side.top_k {
            s.set_top_k(k);
        }
        s
    });
    let mut p = 0;
    for w in doc_windows(tokens, plan.window, long_docs) {
        if w.len() < 2 {
            continue;
        }
        s.reset();
        for t in 0..w.len() - 1 {
            if cancel.load(Ordering::Relaxed) {
                return None;
            }
            let logits = s.step(w[t]);
            let (lp, h) = soft_row(logits, temperature, w[t + 1], sc, &mut out.topk_ids[p * k..(p + 1) * k], &mut out.topk_lp[p * k..(p + 1) * k]);
            out.input_ids.push(w[t] as u16);
            out.target_ids.push(w[t + 1] as u16);
            out.target_lp.push(lp);
            out.entropy.push(h);
            p += 1;
        }
    }
    debug_assert_eq!(p, n);
    Some(out)
}

// ---- reader -------------------------------------------------------------------------------

/// A soft-target file in memory.
pub struct SoftFile {
    pub k: usize,
    pub vocab: usize,
    pub temperature: f32,
    pub n_docs: usize,
    pub n_positions: usize,
    /// The meta block: teacher, model, variant, window, dataset, `doc_ids`, and
    /// `tokenizer_sha256` when the writer recorded it.
    pub meta: Value,
    bytes: Vec<u8>,
    off: Offsets,
}

/// One document's slice of a file.
#[derive(Debug, Clone, PartialEq)]
pub struct SoftDoc {
    pub first_position: usize,
    pub n_positions: usize,
    pub n_tokens: usize,
}

/// One position, decoded.
#[derive(Debug, Clone, PartialEq)]
pub struct SoftPosition {
    pub input_id: u16,
    pub target_id: u16,
    pub target_lp: f32,
    pub entropy: f32,
    pub topk_ids: Vec<u16>,
    pub topk_lp: Vec<f32>,
}

impl SoftFile {
    pub fn open(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        Self::from_bytes(bytes).with_context(|| format!("{}", path.display()))
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        if bytes.len() < HEADER || &bytes[..4] != b"LNST" {
            bail!("not an LNST file");
        }
        let u32_at = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        let u64_at = |o: usize| u64::from_le_bytes(bytes[o..o + 8].try_into().unwrap());
        if u32_at(4) != VERSION {
            bail!("LNST version {} (this reader knows {VERSION})", u32_at(4));
        }
        let (k, vocab, meta_len) = (u32_at(8) as usize, u32_at(12) as usize, u32_at(20) as usize);
        let temperature = f32::from_le_bytes(bytes[16..20].try_into().unwrap());
        let (n_docs, n_positions) = (u64_at(24) as usize, u64_at(32) as usize);
        let off = Offsets::new(meta_len as u64, n_docs as u64, n_positions as u64, k as u64);
        if u64_at(40) != off.data || bytes.len() as u64 != off.end {
            bail!("LNST file is truncated or its header is inconsistent");
        }
        let meta = serde_json::from_slice(&bytes[HEADER..HEADER + meta_len]).context("LNST meta block")?;
        Ok(Self { k, vocab, temperature, n_docs, n_positions, meta, bytes, off })
    }

    /// `open`, then `check_tokenizer`: for a reader about to use the token IDs with the
    /// tokenizer in `tok_file`.
    pub fn open_for(path: &Path, tok_file: &Path) -> Result<Self> {
        let f = Self::open(path)?;
        f.check_tokenizer(tok_file).with_context(|| format!("{}", path.display()))?;
        Ok(f)
    }

    /// The tokenizer the dump was made with: SHA-256 of its `.tok` file, lowercase hex.
    /// `None` for a dump that does not say (written before the key existed, or without a
    /// tokenizer file to hash).
    pub fn tokenizer_sha256(&self) -> Option<&str> {
        self.meta.get(TOKENIZER_KEY).and_then(Value::as_str).filter(|s| !s.is_empty())
    }

    /// Refuses a dump that names another tokenizer than the one whose file hashes to
    /// `have` (`tokenizer_sha256(path)`). A dump that names none passes: there is nothing
    /// to compare. The same rule, on the same strings, as `SoftTargetSet` in `train_lain.py`.
    pub fn check_tokenizer_sha256(&self, have: &str) -> Result<()> {
        self.check_named(have, "the tokenizer in use", "its token IDs name other pieces")
    }

    fn check_named(&self, have: &str, who: &str, why: &str) -> Result<()> {
        match self.tokenizer_sha256() {
            Some(made) if made != have => bail!("dump was made with tokenizer {}, {who} is {}: {why}", made.get(..12).unwrap_or(made), have.get(..12).unwrap_or(have)),
            _ => Ok(()),
        }
    }

    /// Refuses a dump that does not belong to the tokenizer in `tok_file`: another
    /// vocabulary size, or (when the dump names its tokenizer) another file. A dump
    /// without `tokenizer_sha256` is checked on the vocabulary size only.
    pub fn check_tokenizer(&self, tok_file: &Path) -> Result<()> {
        let raw = std::fs::read(tok_file).with_context(|| format!("reading tokenizer {}", tok_file.display()))?;
        let tok = Tokenizer::from_bytes(&raw).with_context(|| format!("parsing tokenizer {}", tok_file.display()))?;
        if tok.vocab_size() != self.vocab {
            bail!("dump vocabulary {} does not match the {}-piece tokenizer {}", self.vocab, tok.vocab_size(), tok_file.display());
        }
        // the sizes were just compared, so only here can the message say they agree
        self.check_named(&sha256_hex(&raw), &tok_file.display().to_string(), &format!("the vocabulary size ({}) is the same but the token IDs name other pieces", self.vocab))
    }

    pub fn doc_ids(&self) -> Vec<String> {
        self.meta.get("doc_ids").and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default()
    }

    pub fn doc(&self, d: usize) -> SoftDoc {
        let o = self.off.data as usize + d * 16;
        SoftDoc {
            first_position: u64::from_le_bytes(self.bytes[o..o + 8].try_into().unwrap()) as usize,
            n_positions: u32::from_le_bytes(self.bytes[o + 8..o + 12].try_into().unwrap()) as usize,
            n_tokens: u32::from_le_bytes(self.bytes[o + 12..o + 16].try_into().unwrap()) as usize,
        }
    }

    fn u16s(&self, base: u64, first: usize, n: usize) -> Vec<u16> {
        let o = base as usize + first * 2;
        self.bytes[o..o + n * 2].chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect()
    }

    fn f32s(&self, base: u64, first: usize, n: usize) -> Vec<f32> {
        let o = base as usize + first * 4;
        self.bytes[o..o + n * 4].chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
    }

    /// Input token IDs of positions `first .. first + n`.
    pub fn input_ids(&self, first: usize, n: usize) -> Vec<u16> {
        self.u16s(self.off.input_ids, first, n)
    }

    pub fn target_ids(&self, first: usize, n: usize) -> Vec<u16> {
        self.u16s(self.off.target_ids, first, n)
    }

    pub fn target_lp(&self, first: usize, n: usize) -> Vec<f32> {
        self.f32s(self.off.target_lp, first, n)
    }

    pub fn entropy(&self, first: usize, n: usize) -> Vec<f32> {
        self.f32s(self.off.entropy, first, n)
    }

    pub fn position(&self, p: usize) -> SoftPosition {
        SoftPosition {
            input_id: self.input_ids(p, 1)[0],
            target_id: self.target_ids(p, 1)[0],
            target_lp: self.target_lp(p, 1)[0],
            entropy: self.entropy(p, 1)[0],
            topk_ids: self.u16s(self.off.topk_ids, p * self.k, self.k),
            topk_lp: self.f32s(self.off.topk_lp, p * self.k, self.k),
        }
    }

    /// The bytes before the per-position sections (header, meta, document index): equal
    /// between two teachers over the same corpus except for the meta block.
    pub fn doc_index_bytes(&self) -> &[u8] {
        &self.bytes[self.off.data as usize..self.off.input_ids as usize]
    }

    pub fn sha256(path: &Path) -> Result<String> {
        Ok(sha256_file(path)?.0)
    }
}
