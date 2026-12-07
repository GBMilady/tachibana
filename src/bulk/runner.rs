//! Bulk runner: the generation grid over a prompt file of any size, written as resumable
//! JSONL shards.
//!
//! Layout of `out_dir`:
//!
//! ```text
//! manifest.json            spec, provenance, counts, state (write-then-rename)
//! shard-00000.jsonl        `shard_records` cells each, in cell order
//! shard-00001.jsonl.part   the shard being filled; renamed when complete
//! ```
//!
//! Cells are ordered prompt-major: `((prompt * sides + side) * samplings + sampling) *
//! seeds + seed`. Workers compute whole (prompt, side) units in any order; one writer
//! appends cells strictly in cell order, so what is on disk is always a prefix of the run.
//! A rerun on the same `out_dir` checks that the run is the same one, skips the prefix
//! and continues: an interrupted and resumed run equals an uninterrupted one byte for byte.
//!
//! Output formats:
//! * `cells` (default): one self-describing record per cell, for analysis.
//! * `corpus`: teacher rollouts in the record shapes the training tools read.
//!   `messages` and `chat` prompts become `{"messages": [..., {"role": "lain", "content":
//!   <completion>}], "meta": {...}}`; raw prompts become `{"text": <prompt + completion>,
//!   "meta": {...}}`. Both are what `render_jsonl_record` (`train_lain.py:176-183`),
//!   `iter_documents` (`prepare_shards.py:55-72`), `render_record`
//!   (`validate_lain_dataset.py:216-253`) and `merge_corpus.py:74` accept; they ignore
//!   `meta`. A `messages` record deliberately has no top-level `text`, which those readers
//!   would prefer over `messages`.

use super::prompts::{load_prompts, Msg, Prompt, PromptSource, Template};
use super::{cell_seed, parse_stop, provenance, resolve_sides, sha256_file, sha256_hex, worker_count, write_atomic, BulkModel, Grid, ModelProvenance, Side, VariantSpec};
use crate::model::Session;
use crate::sample::{Rng, Sampler};
use crate::tok::{Tokenizer, Utf8Stream};
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

pub const SCHEMA: &str = "lain-eval/bulk/v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputFormat {
    Cells,
    Corpus,
}

fn d_format() -> OutputFormat {
    OutputFormat::Cells
}
fn d_shard_records() -> usize {
    1000
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BulkSpec {
    pub prompts: PromptSource,
    #[serde(flatten)]
    pub grid: Grid,
    #[serde(default = "d_format")]
    pub format: OutputFormat,
    /// `cells` format only: add `token_ids` and `logprobs` per record.
    #[serde(default)]
    pub per_token: bool,
    #[serde(default = "d_shard_records")]
    pub shard_records: usize,
    /// Base seed; every cell's seed is derived from it and the cell's key.
    #[serde(default)]
    pub seed: u64,
    /// Worker threads; 0 = one per core. No ceiling. Not part of the run's identity.
    #[serde(default)]
    pub workers: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
}

/// What the runner needs besides the spec.
pub struct BulkCtx<'a> {
    pub models: &'a [BulkModel],
    pub tok: &'a Tokenizer,
    /// Hashed for the manifest when given.
    pub tok_path: Option<&'a Path>,
    /// Resolves a relative prompt path.
    pub base: Option<&'a Path>,
}

/// One record of the `cells` format.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CellRecord {
    /// `prompt id|side|sampling|seed index`.
    pub key: String,
    pub id: String,
    pub side: String,
    pub model: String,
    pub variant: VariantSpec,
    pub temperature: f32,
    pub top_p: f32,
    pub seed_index: u64,
    /// The seed actually used (derived).
    pub seed: u64,
    pub template: Template,
    pub prompt: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<String>,
    pub completion: String,
    /// `token:<id>`, `max_tokens` or `context_full`.
    pub stop: String,
    pub prompt_tokens: usize,
    pub dropped: usize,
    pub n_tokens: usize,
    pub mean_logprob: f64,
    pub mean_entropy: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_ids: Option<Vec<u32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<Vec<f32>>,
}

#[derive(Debug, Clone, Serialize)]
struct CorpusMeta<'a> {
    source: &'static str,
    key: &'a str,
    id: &'a str,
    model: &'a str,
    variant: &'a VariantSpec,
    temperature: f32,
    top_p: f32,
    seed: u64,
    stop: &'a str,
    n_tokens: usize,
    mean_logprob: f64,
}

#[derive(Serialize)]
struct CorpusMessages<'a> {
    messages: Vec<Msg>,
    meta: CorpusMeta<'a>,
}

#[derive(Serialize)]
struct CorpusText<'a> {
    text: String,
    meta: CorpusMeta<'a>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShardInfo {
    pub file: String,
    pub cells: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromptsInfo {
    pub count: usize,
    pub source: String,
    /// SHA-256 over the prompt IDs and token IDs.
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Manifest {
    pub schema: String,
    pub tool: String,
    /// Identity of the run: spec (without `workers` / `label`), prompts, sides, weights.
    pub run_id: String,
    /// `running`, `done` or `cancelled`.
    pub state: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    pub spec: Value,
    pub sides: Vec<String>,
    pub models: Vec<ModelProvenance>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer_sha256: Option<String>,
    pub prompts: PromptsInfo,
    pub cells_total: usize,
    pub cells_done: usize,
    pub shard_records: usize,
    pub shards: Vec<ShardInfo>,
    /// Summed over every invocation that worked on this directory.
    pub tokens_generated: u64,
    pub updated_utc: String,
}

#[derive(Debug, Clone, Default)]
pub struct BulkProgress {
    pub cells_done: usize,
    pub cells_total: usize,
    pub shards_done: usize,
    /// Generated by this invocation.
    pub tokens_generated: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct BulkReport {
    pub schema: &'static str,
    pub out_dir: PathBuf,
    /// `done` or `cancelled`.
    pub state: String,
    pub cells_total: usize,
    pub cells_done: usize,
    /// Cells already on disk when this invocation started.
    pub cells_resumed: usize,
    pub shards: Vec<ShardInfo>,
    pub tokens_generated: u64,
    pub workers: usize,
    pub seconds: f64,
    pub tok_per_s: f64,
    pub manifest: PathBuf,
}

fn shard_name(k: usize) -> String {
    format!("shard-{k:05}.jsonl")
}

struct Layout {
    prompts: usize,
    sides: usize,
    samplings: usize,
    seeds: usize,
    shard: usize,
}

impl Layout {
    fn per_unit(&self) -> usize {
        self.samplings * self.seeds
    }
    fn total(&self) -> usize {
        self.prompts * self.sides * self.per_unit()
    }
    fn shards(&self) -> usize {
        self.total().div_ceil(self.shard)
    }
    fn shard_cells(&self, k: usize) -> usize {
        (self.total() - k * self.shard).min(self.shard)
    }
}

/// Counts the cells already on disk, repairing a torn last line of the open shard.
fn scan_existing(out_dir: &Path, lay: &Layout) -> Result<usize> {
    let mut done = 0;
    for k in 0..lay.shards() {
        let full = out_dir.join(shard_name(k));
        let part = out_dir.join(format!("{}.part", shard_name(k)));
        if full.is_file() {
            done += lay.shard_cells(k);
            continue;
        }
        if part.is_file() {
            let bytes = std::fs::read(&part)?;
            let (mut good, mut lines) = (0usize, 0usize);
            for line in bytes.split_inclusive(|&b| b == b'\n') {
                if line.last() != Some(&b'\n') || serde_json::from_slice::<Value>(line).is_err() {
                    break;
                }
                good += line.len();
                lines += 1;
            }
            if good != bytes.len() {
                let f = std::fs::OpenOptions::new().write(true).open(&part)?;
                f.set_len(good as u64)?;
            }
            if lines >= lay.shard_cells(k) {
                // complete but never renamed (interrupted between the flush and the rename)
                std::fs::rename(&part, &full)?;
                done += lay.shard_cells(k);
                continue;
            }
            done += lines;
        }
        break;
    }
    Ok(done)
}

struct Writer<'a> {
    out_dir: &'a Path,
    lay: &'a Layout,
    next_cell: usize,
    file: Option<std::io::BufWriter<std::fs::File>>,
}

impl Writer<'_> {
    fn write(&mut self, line: &str) -> Result<()> {
        let k = self.next_cell / self.lay.shard;
        let part = self.out_dir.join(format!("{}.part", shard_name(k)));
        if self.file.is_none() {
            let f = std::fs::OpenOptions::new().create(true).append(true).open(&part).with_context(|| format!("opening {}", part.display()))?;
            self.file = Some(std::io::BufWriter::new(f));
        }
        let f = self.file.as_mut().unwrap();
        f.write_all(line.as_bytes())?;
        f.write_all(b"\n")?;
        self.next_cell += 1;
        if self.next_cell % self.lay.shard == 0 || self.next_cell == self.lay.total() {
            f.flush()?;
            self.file = None;
            std::fs::rename(&part, self.out_dir.join(shard_name(k))).with_context(|| format!("closing {}", part.display()))?;
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        if let Some(f) = self.file.as_mut() {
            f.flush()?;
        }
        Ok(())
    }
}

struct WorkerSession {
    session: Session,
    /// The prompt tokens currently at the head of the KV cache.
    primed: Vec<u32>,
}

struct CellOut {
    cell: usize,
    line: String,
    tokens: usize,
}

struct Job<'a> {
    prompts: &'a [Prompt],
    sides: &'a [Side],
    spec: &'a BulkSpec,
    stop: &'a [u32],
    tok: &'a Tokenizer,
    lay: &'a Layout,
    cancel: &'a AtomicBool,
}

fn run_unit(job: &Job, sessions: &mut HashMap<usize, WorkerSession>, sampler: &mut Sampler, unit: usize) -> Option<Vec<CellOut>> {
    let (p, s) = (unit / job.lay.sides, unit % job.lay.sides);
    let (prompt, side) = (&job.prompts[p], &job.sides[s]);
    let ws = sessions.entry(s).or_insert_with(|| {
        let mut session = Session::new(side.model.clone(), side.quant);
        if let Some(k) = side.top_k {
            session.set_top_k(k);
        }
        WorkerSession { session, primed: Vec::new() }
    });
    let cap = ws.session.capacity();
    let dropped = prompt.tokens.len().saturating_sub(cap - 1);
    let ptoks = &prompt.tokens[dropped..];
    let grid = &job.spec.grid;
    let mut out = Vec::with_capacity(job.lay.per_unit());
    for (gi, g) in grid.sampling.iter().enumerate() {
        for (ri, &seed_index) in grid.seeds.iter().enumerate() {
            if job.cancel.load(Ordering::Relaxed) {
                return None;
            }
            // The same prompt again (another seed or sampling setting): keep its KV and
            // redo only the last prompt step, which restores the prompt-end logits.
            if ws.primed == ptoks && ws.session.pos() >= ptoks.len() {
                ws.session.truncate(ptoks.len() - 1);
                ws.session.step(ptoks[ptoks.len() - 1]);
            } else {
                ws.session.reset();
                ws.session.feed(ptoks);
                ws.primed = ptoks.to_vec();
            }
            let key = format!("{}|{}|{}|{}", prompt.id, side.label, g.label(), seed_index);
            let seed = cell_seed(job.spec.seed, &key);
            let mut rng = Rng::new(seed);
            let mut ids: Vec<u32> = Vec::new();
            let mut lps: Vec<f32> = Vec::new();
            let (mut sum_lp, mut sum_h) = (0f64, 0f64);
            let stop = loop {
                if ids.len() >= grid.max_tokens {
                    break "max_tokens".to_string();
                }
                let id = sampler.sample(ws.session.logits(), g.params(), &mut rng);
                if job.stop.contains(&id) {
                    break format!("token:{id}");
                }
                let stat = sampler.stat(ws.session.logits(), id);
                ids.push(id);
                lps.push(stat.logprob);
                sum_lp += stat.logprob as f64;
                sum_h += stat.entropy as f64;
                if ws.session.remaining() == 0 {
                    break "context_full".to_string();
                }
                ws.session.step(id);
            };
            let mut utf8 = Utf8Stream::default();
            let mut completion = String::new();
            for &id in &ids {
                completion.push_str(&utf8.push(job.tok.decode_token(None, id)));
            }
            completion.push_str(&utf8.flush());
            let n = ids.len();
            let (mean_lp, mean_h) = if n > 0 { (sum_lp / n as f64, sum_h / n as f64) } else { (0.0, 0.0) };
            let line = match job.spec.format {
                OutputFormat::Cells => serde_json::to_string(&CellRecord {
                    key: key.clone(),
                    id: prompt.id.clone(),
                    side: side.label.clone(),
                    model: side.spec.model.clone(),
                    variant: side.spec.variant.clone(),
                    temperature: g.temperature,
                    top_p: g.top_p,
                    seed_index,
                    seed,
                    template: prompt.template,
                    prompt: prompt.text.clone(),
                    reference: prompt.reference.clone(),
                    completion,
                    stop,
                    prompt_tokens: ptoks.len(),
                    dropped,
                    n_tokens: n,
                    mean_logprob: mean_lp,
                    mean_entropy: mean_h,
                    token_ids: job.spec.per_token.then(|| ids.clone()),
                    logprobs: job.spec.per_token.then(|| lps.clone()),
                }),
                OutputFormat::Corpus => {
                    let meta = CorpusMeta { source: "lain-eval-tui bulk", key: &key, id: &prompt.id, model: &side.spec.model, variant: &side.spec.variant, temperature: g.temperature, top_p: g.top_p, seed, stop: &stop, n_tokens: n, mean_logprob: mean_lp };
                    match &prompt.messages {
                        Some(context) => {
                            let mut messages = context.clone();
                            messages.push(Msg { role: "lain".into(), content: completion });
                            serde_json::to_string(&CorpusMessages { messages, meta })
                        }
                        None => serde_json::to_string(&CorpusText { text: format!("{}{}", prompt.text, completion), meta }),
                    }
                }
            }
            .expect("record serializes");
            let cell = (unit * grid.sampling.len() + gi) * grid.seeds.len() + ri;
            out.push(CellOut { cell, line, tokens: n });
        }
    }
    Some(out)
}

fn spec_identity(spec: &BulkSpec) -> Value {
    let mut v = serde_json::to_value(spec).expect("spec serializes");
    if let Some(o) = v.as_object_mut() {
        o.remove("workers");
        o.remove("label");
    }
    v
}

/// Loads the prompt file and runs the grid.
pub fn run_bulk(ctx: &BulkCtx, spec: &BulkSpec, out_dir: &Path, cancel: &AtomicBool, progress: &mut dyn FnMut(&BulkProgress)) -> Result<BulkReport> {
    let prompts = load_prompts(&spec.prompts, ctx.base, ctx.tok)?;
    run_bulk_on(ctx, &prompts, spec, out_dir, cancel, progress)
}

/// Runs the grid over prompts that are already loaded (`spec.prompts` is then only recorded).
pub fn run_bulk_on(ctx: &BulkCtx, prompts: &[Prompt], spec: &BulkSpec, out_dir: &Path, cancel: &AtomicBool, progress: &mut dyn FnMut(&BulkProgress)) -> Result<BulkReport> {
    if spec.shard_records == 0 {
        bail!("shard_records must be at least 1");
    }
    if spec.grid.seeds.is_empty() || spec.grid.sampling.is_empty() {
        bail!("the grid needs at least one seed and one sampling setting");
    }
    if prompts.is_empty() {
        bail!("no prompts");
    }
    let sides = resolve_sides(ctx.models, &spec.grid)?;
    let stop = parse_stop(&spec.grid.stop)?;
    let lay = Layout { prompts: prompts.len(), sides: sides.len(), samplings: spec.grid.sampling.len(), seeds: spec.grid.seeds.len(), shard: spec.shard_records };
    std::fs::create_dir_all(out_dir).with_context(|| format!("creating {}", out_dir.display()))?;

    // identity of the run
    let mut digest = Vec::new();
    for p in prompts {
        digest.extend_from_slice(p.id.as_bytes());
        digest.push(0);
        for t in &p.tokens {
            digest.extend_from_slice(&t.to_le_bytes());
        }
        digest.push(0xff);
    }
    let prompts_info = PromptsInfo { count: prompts.len(), source: spec.prompts.path.clone(), sha256: sha256_hex(&digest) };
    let models = provenance(ctx.models, &sides);
    let tokenizer_sha256 = ctx.tok_path.and_then(|p| sha256_file(p).ok()).map(|h| h.0);
    let side_labels: Vec<String> = sides.iter().map(|s| s.label.clone()).collect();
    let identity = serde_json::json!({ "spec": spec_identity(spec), "prompts": prompts_info.sha256, "sides": side_labels, "models": models, "tokenizer": tokenizer_sha256 });
    let run_id = sha256_hex(serde_json::to_string(&identity)?.as_bytes());

    let manifest_path = out_dir.join("manifest.json");
    let mut tokens_before = 0u64;
    if manifest_path.is_file() {
        let old: Manifest = serde_json::from_str(&std::fs::read_to_string(&manifest_path)?).with_context(|| format!("parsing {}", manifest_path.display()))?;
        if old.run_id != run_id {
            bail!("{} holds a different bulk run (spec, prompts, sides or weights differ); use an empty out_dir", out_dir.display());
        }
        tokens_before = old.tokens_generated;
    } else if std::fs::read_dir(out_dir)?.flatten().any(|e| e.file_name().to_string_lossy().starts_with("shard-")) {
        bail!("{} has shards but no manifest.json; use an empty out_dir", out_dir.display());
    }
    let resumed = scan_existing(out_dir, &lay)?;
    let workers = worker_count(spec.workers);

    let shard_list = |cells_done: usize| -> Vec<ShardInfo> {
        (0..lay.shards()).filter(|&k| (k + 1) * lay.shard <= cells_done || (cells_done == lay.total() && k * lay.shard < cells_done)).map(|k| ShardInfo { file: shard_name(k), cells: lay.shard_cells(k) }).collect()
    };
    let write_manifest = |state: &str, cells_done: usize, tokens: u64| -> Result<()> {
        let m = Manifest {
            schema: SCHEMA.into(),
            tool: format!("lain-eval-tui {}", env!("CARGO_PKG_VERSION")),
            run_id: run_id.clone(),
            state: state.into(),
            label: spec.label.clone(),
            spec: serde_json::to_value(spec)?,
            sides: side_labels.clone(),
            models: models.clone(),
            tokenizer_sha256: tokenizer_sha256.clone(),
            prompts: prompts_info.clone(),
            cells_total: lay.total(),
            cells_done,
            shard_records: lay.shard,
            shards: shard_list(cells_done),
            tokens_generated: tokens,
            updated_utc: crate::eval::utc_now().0,
        };
        write_atomic(&manifest_path, serde_json::to_string_pretty(&m)?.as_bytes())
    };
    write_manifest(if resumed == lay.total() { "done" } else { "running" }, resumed, tokens_before)?;

    let t0 = Instant::now();
    let mut writer = Writer { out_dir, lay: &lay, next_cell: resumed, file: None };
    let mut tokens_now = 0u64;
    let first_unit = resumed / lay.per_unit();
    let n_units = lay.prompts * lay.sides;
    let next = AtomicUsize::new(first_unit);
    let job = Job { prompts, sides: &sides, spec, stop: &stop, tok: ctx.tok, lay: &lay, cancel };
    progress(&BulkProgress { cells_done: resumed, cells_total: lay.total(), shards_done: resumed / lay.shard, tokens_generated: 0 });

    let mut write_err: Option<anyhow::Error> = None;
    if first_unit < n_units {
        let (tx, rx) = std::sync::mpsc::channel::<(usize, Vec<CellOut>)>();
        std::thread::scope(|scope| {
            for _ in 0..workers.min(n_units - first_unit) {
                let tx = tx.clone();
                let (job, next) = (&job, &next);
                scope.spawn(move || {
                    let mut sessions: HashMap<usize, WorkerSession> = HashMap::new();
                    let mut sampler = Sampler::default();
                    loop {
                        if job.cancel.load(Ordering::Relaxed) {
                            break;
                        }
                        let unit = next.fetch_add(1, Ordering::Relaxed);
                        if unit >= n_units {
                            break;
                        }
                        match run_unit(job, &mut sessions, &mut sampler, unit) {
                            Some(cells) => {
                                if tx.send((unit, cells)).is_err() {
                                    break;
                                }
                            }
                            None => break,
                        }
                    }
                });
            }
            drop(tx);
            // the single writer: units arrive in any order and leave in cell order
            let mut waiting: BTreeMap<usize, Vec<CellOut>> = BTreeMap::new();
            let mut want = first_unit;
            for (unit, cells) in rx {
                waiting.insert(unit, cells);
                while let Some(cells) = waiting.remove(&want) {
                    for c in cells {
                        if c.cell < writer.next_cell {
                            continue; // already on disk from an earlier invocation
                        }
                        tokens_now += c.tokens as u64;
                        if write_err.is_none() {
                            if let Err(e) = writer.write(&c.line) {
                                write_err = Some(e);
                                cancel.store(true, Ordering::Relaxed);
                            }
                        }
                    }
                    want += 1;
                    progress(&BulkProgress { cells_done: writer.next_cell, cells_total: lay.total(), shards_done: writer.next_cell / lay.shard, tokens_generated: tokens_now });
                }
            }
        });
    }
    if let Some(e) = write_err {
        return Err(e.context(format!("writing shards in {}", out_dir.display())));
    }
    writer.flush()?;
    let cells_done = writer.next_cell;
    drop(writer);
    let state = if cells_done == lay.total() { "done" } else { "cancelled" };
    if state == "cancelled" && !cancel.load(Ordering::Relaxed) {
        return Err(anyhow!("bulk run stopped at {cells_done} of {} cells without a cancel request", lay.total()));
    }
    write_manifest(state, cells_done, tokens_before + tokens_now)?;
    let seconds = t0.elapsed().as_secs_f64();
    Ok(BulkReport {
        schema: SCHEMA,
        out_dir: out_dir.to_path_buf(),
        state: state.into(),
        cells_total: lay.total(),
        cells_done,
        cells_resumed: resumed,
        shards: shard_list(cells_done),
        tokens_generated: tokens_now,
        workers,
        seconds,
        tok_per_s: if seconds > 0.0 { tokens_now as f64 / seconds } else { 0.0 },
        manifest: manifest_path,
    })
}

pub fn read_manifest(out_dir: &Path) -> Result<Manifest> {
    let p = out_dir.join("manifest.json");
    serde_json::from_str(&std::fs::read_to_string(&p).with_context(|| format!("reading {}", p.display()))?).with_context(|| format!("parsing {}", p.display()))
}

/// Every record written so far, in cell order (closed shards, then the open one).
pub fn read_lines(out_dir: &Path) -> Result<Vec<Value>> {
    let mut out = Vec::new();
    for k in 0.. {
        let full = out_dir.join(shard_name(k));
        let part = out_dir.join(format!("{}.part", shard_name(k)));
        let (path, last) = if full.is_file() {
            (full, false)
        } else if part.is_file() {
            (part, true)
        } else {
            break;
        };
        let text = std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            out.push(serde_json::from_str(line).with_context(|| format!("{}: not JSON", path.display()))?);
        }
        if last {
            break;
        }
    }
    Ok(out)
}

/// The records of a `cells`-format run.
pub fn read_cells(out_dir: &Path) -> Result<Vec<CellRecord>> {
    read_lines(out_dir)?.into_iter().map(|v| serde_json::from_value(v).map_err(|e| anyhow!("not a cells-format record: {e}"))).collect()
}
