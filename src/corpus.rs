//! Cart-LoRA corpus stager: raw dialogue JSONL in, per-bank staged train / val corpora out.
//!
//! What the training side defines (ported; `docs/corpus.md` cites file and line):
//!
//! * a LoRA corpus is one JSONL of `messages` / `text` dialogues per bank, which
//!   `train_lain.py --stage lora --bank <id> --data <files>` reads whole through
//!   `build_sft_examples`; the bank a record belongs to is decided when it is generated
//!   (`raw/lora_<bank>_raw.jsonl`), not by routing;
//! * Gate G-DATA, `teachers/filter_slop.py::filter_jsonl`: strict validation
//!   (`validate_lain_dataset.py`), mood-first, ASCII-only, visible word band, slop phrases,
//!   stage directions, chat-room phrasing, 4-gram loops, exact duplicates (`validate`),
//!   after its repair pass (`repair`);
//! * the cartridge's turn-level bank router, `lain_lora_score` (`route`).
//!
//! What is this tool's design: routing undeclared records with the cartridge's router,
//! reporting how often the cartridge would pick the bank a record is staged for,
//! near-duplicate removal, scoring records with base models, the train / val split, caps
//! and balancing, and the staged directory layout.

pub mod dedupe;
pub mod repair;
pub mod route;
pub mod validate;

use crate::eval::data::{Doc, LongDocs};
use crate::eval::score::score_doc;
use crate::model::{Model, QuantMode, Session};
use crate::sample::Sampler;
use crate::tok::Tokenizer;
use route::{Bank, Routed};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;
use validate::{check_record, dedup_key, lain_bodies, py_words, Checked, FilterSpec};

pub const SCHEMA: &str = "lain-eval/corpus-stage/v1";
/// Pseudo-bank for records no bank claims, when `route.keep_unrouted` is set.
pub const UNROUTED: &str = "_unrouted";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InputSpec {
    pub path: PathBuf,
    /// The bank every record of this file is for. Left out: taken from a
    /// `lora_<bank>_raw.jsonl` / `lora/<bank>.jsonl` file name, then from the record.
    #[serde(default)]
    pub bank: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RouteMode {
    /// Only declared banks (file or record); an undeclared record is unroutable.
    Declared,
    /// Ignore declarations; every record goes where the cartridge's router sends it.
    Auto,
    /// Declared when present, the cartridge's router otherwise.
    DeclaredThenAuto,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RouteText {
    /// The last user turn: the prompt of the turn the adapter would answer.
    LastUser,
    /// Every user turn, joined by spaces.
    AllUser,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Ambiguous {
    /// Stage for the first highest-scoring bank, as the cartridge would, and list it.
    First,
    /// Reject with `ambiguous_route`.
    Reject,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RouteSpec {
    pub mode: RouteMode,
    pub text: RouteText,
    pub bank_from_filename: bool,
    /// Read a `bank` (bank id) or `domain_tag` / `domain` field of the record.
    pub record_field: bool,
    pub ambiguous: Ambiguous,
    /// A winner whose lead over the runner-up is below this is ambiguous (1 = ties only).
    pub min_margin: i32,
    /// Stage unroutable records under `_unrouted/` instead of rejecting them.
    pub keep_unrouted: bool,
    /// Route among these bank ids only (as if only they were on the cartridge).
    pub banks: Option<Vec<String>>,
}

impl Default for RouteSpec {
    fn default() -> Self {
        Self { mode: RouteMode::DeclaredThenAuto, text: RouteText::LastUser, bank_from_filename: true, record_field: true, ambiguous: Ambiguous::First, min_margin: 1, keep_unrouted: false, banks: None }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DedupeSpec {
    /// The training filter's exact duplicate rule, per bank.
    pub exact: bool,
    /// Jaccard threshold for near-duplicates; `None` turns it off.
    pub near_threshold: Option<f64>,
    /// Words per shingle.
    pub shingle: usize,
}

impl Default for DedupeSpec {
    fn default() -> Self {
        Self { exact: true, near_threshold: Some(0.85), shingle: 3 }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SplitSpec {
    /// Share of each bank held out as `val.jsonl`.
    pub val_fraction: f64,
    pub seed: u64,
}

impl Default for SplitSpec {
    fn default() -> Self {
        Self { val_fraction: 0.05, seed: 0 }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CapSpec {
    pub max_per_bank: Option<usize>,
    /// Cap every bank at the size of the smallest non-empty one.
    pub balance: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ScoreSpec {
    /// Score in FP32 instead of N64-QAT.
    pub fp32: bool,
    pub top_k: Option<usize>,
    /// Weight on action-token targets in the Lain-turn CE (SFT trains with 1.5).
    pub action_weight: f64,
    /// Worker threads; 0 = one per core.
    pub threads: usize,
    /// Records below this per-bank CE quantile are `score_low` (too easy).
    pub low_quantile: Option<f64>,
    /// Records above this per-bank CE quantile are `score_high` (too hard / off-distribution).
    pub high_quantile: Option<f64>,
    /// Drop flagged records instead of only reporting them.
    pub filter: bool,
    /// Which model's CE the quantiles use.
    pub filter_model: usize,
}

impl Default for ScoreSpec {
    fn default() -> Self {
        Self { fp32: false, top_k: None, action_weight: 1.0, threads: 0, low_quantile: None, high_quantile: None, filter: false, filter_model: 0 }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StageSpec {
    pub inputs: Vec<InputSpec>,
    /// The training repo's `lora_registry.json`.
    pub registry: PathBuf,
    /// Where the staged corpus goes; not needed for a dry run.
    #[serde(default)]
    pub out_dir: Option<PathBuf>,
    /// Compute everything, write nothing.
    #[serde(default)]
    pub dry_run: bool,
    #[serde(default)]
    pub filter: FilterSpec,
    #[serde(default)]
    pub route: RouteSpec,
    #[serde(default)]
    pub dedupe: DedupeSpec,
    #[serde(default)]
    pub split: SplitSpec,
    #[serde(default)]
    pub caps: CapSpec,
    /// Score kept records with the models passed to `run`.
    #[serde(default)]
    pub score: Option<ScoreSpec>,
}

impl StageSpec {
    pub fn new(inputs: Vec<InputSpec>, registry: PathBuf) -> Self {
        Self { inputs, registry, out_dir: None, dry_run: false, filter: FilterSpec::default(), route: RouteSpec::default(), dedupe: DedupeSpec::default(), split: SplitSpec::default(), caps: CapSpec::default(), score: None }
    }
}

/// Count, extremes and a fixed-bucket histogram of a length.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Dist {
    pub n: usize,
    pub min: f64,
    pub p50: f64,
    pub p95: f64,
    pub max: f64,
    pub mean: f64,
    /// (upper bound, count); the last bound is the maximum seen.
    pub hist: Vec<(u64, usize)>,
}

fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let pos = (q.clamp(0.0, 1.0) * (sorted.len() - 1) as f64).round() as usize;
    sorted[pos]
}

fn dist(values: &[f64], bounds: &[u64]) -> Dist {
    if values.is_empty() {
        return Dist::default();
    }
    let mut s = values.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let mut hist: Vec<(u64, usize)> = Vec::new();
    let mut lo = 0usize;
    for &b in bounds {
        let hi = s.partition_point(|&v| v <= b as f64);
        hist.push((b, hi - lo));
        lo = hi;
    }
    if lo < s.len() {
        hist.push((s[s.len() - 1].ceil() as u64, s.len() - lo));
    }
    Dist { n: s.len(), min: s[0], p50: quantile(&s, 0.5), p95: quantile(&s, 0.95), max: s[s.len() - 1], mean: s.iter().sum::<f64>() / s.len() as f64, hist }
}

/// Per-record Lain-turn CE of one model over one bank.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ScoreDist {
    pub model: String,
    pub n: usize,
    pub mean: f64,
    pub min: f64,
    pub p05: f64,
    pub p25: f64,
    pub p50: f64,
    pub p75: f64,
    pub p95: f64,
    pub max: f64,
    /// Mean of (this model's CE - the first model's CE) over the same records.
    pub mean_delta_vs_first: f64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BankReport {
    pub id: String,
    pub name: String,
    pub domain_tag: String,
    /// No prompt can select this bank in AUTO mode on the cartridge.
    pub manual_only: bool,
    /// Records that reached this bank by declaration / by the router.
    pub declared: usize,
    pub auto: usize,
    pub duplicates: usize,
    pub near_duplicates: usize,
    pub score_low: usize,
    pub score_high: usize,
    pub capped: usize,
    pub staged: usize,
    pub train: usize,
    pub val: usize,
    /// Share of staged records whose prompt the cartridge's AUTO router would send here.
    pub runtime_agreement: Option<f64>,
    pub tiers: BTreeMap<String, usize>,
    pub val_tiers: BTreeMap<String, usize>,
    pub moods: BTreeMap<String, usize>,
    /// `mem:<verb>`, `rel`, `ep`, `tool`: Lain turns carrying each.
    pub tags: BTreeMap<String, usize>,
    pub lain_turns: usize,
    pub lain_words: Dist,
    pub tokens: Dist,
    pub scores: Vec<ScoreDist>,
    /// IDs flagged by the score quantiles (at most 200 listed).
    pub flagged: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InputReport {
    pub path: String,
    pub declared_bank: Option<String>,
    pub records: usize,
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RouteNote {
    pub id: String,
    pub bank: Option<String>,
    pub best_score: i32,
    pub runner_up_score: i32,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Totals {
    pub records: usize,
    pub rejected: usize,
    pub staged: usize,
    pub train: usize,
    pub val: usize,
    pub ambiguous: usize,
    pub unroutable: usize,
    /// Declared records the cartridge's router would send to a different bank (or none).
    pub declared_mismatch: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StageReport {
    pub schema: String,
    pub tool: String,
    pub generated_utc: String,
    pub dry_run: bool,
    pub cancelled: bool,
    pub seconds: f64,
    pub spec: StageSpec,
    pub registry_sha256: String,
    pub registry_banks: usize,
    pub tokenizer_vocab: usize,
    pub models: Vec<String>,
    pub inputs: Vec<InputReport>,
    pub totals: Totals,
    pub reject_codes: BTreeMap<String, usize>,
    pub banks: Vec<BankReport>,
    /// At most 200 of each are listed; `totals` has the counts.
    pub ambiguous: Vec<RouteNote>,
    pub unroutable: Vec<RouteNote>,
    /// Files written, relative to `out_dir` (empty for a dry run).
    pub artifacts: Vec<String>,
}

impl StageReport {
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".into())
    }
    pub fn bank(&self, id: &str) -> Option<&BankReport> {
        self.banks.iter().find(|b| b.id == id)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct StageProgress {
    pub phase: &'static str,
    pub done: usize,
    pub total: usize,
}

/// One record's fate, for callers that want it record by record (tests, a UI).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecordOutcome {
    pub id: String,
    pub source: usize,
    pub line: usize,
    /// `None` when staged; otherwise the reject code.
    pub code: Option<String>,
    pub detail: Option<String>,
    pub bank: Option<String>,
    /// `train` or `val` when staged.
    pub split: Option<String>,
    /// Lain-turn CE per model, when scored.
    pub scores: Vec<Option<f64>>,
}

struct Rec {
    src: usize,
    line: usize,
    id: String,
    raw: String,
    checked: Option<Checked>,
    bank: Option<usize>,
    declared: Option<usize>,
    auto: Option<Routed>,
    key: String,
    tier: String,
    code: Option<String>,
    detail: Option<String>,
    scores: Vec<Option<f64>>,
    val: bool,
    hash: u64,
}

impl Rec {
    fn alive(&self) -> bool {
        self.code.is_none()
    }
    fn kill(&mut self, code: &str, detail: Option<String>) {
        self.code = Some(code.into());
        self.detail = detail;
    }
}

/// `lora_<bank>_raw.jsonl` (a wave's raw file) or `lora/<bank>.jsonl` (merge_corpus output).
fn bank_from_filename(path: &Path) -> Option<String> {
    let name = path.file_name()?.to_str()?;
    if let Some(rest) = name.strip_prefix("lora_") {
        if let Some(bank) = rest.strip_suffix("_raw.jsonl") {
            return Some(bank.to_string());
        }
    }
    let parent = path.parent()?.file_name()?.to_str()?;
    if parent == "lora" {
        return name.strip_suffix(".jsonl").map(str::to_string);
    }
    None
}

fn user_text(rendered: &str, which: RouteText) -> String {
    let mut turns = Vec::new();
    let mut pos = 0;
    while let Some(off) = rendered[pos..].find("<|user|>") {
        let start = pos + off + "<|user|>".len();
        let end = rendered[start..].find("<|end|>").map(|e| start + e).unwrap_or(rendered.len());
        turns.push(&rendered[start..end]);
        pos = end;
    }
    match which {
        RouteText::LastUser => turns.last().copied().unwrap_or("").to_string(),
        RouteText::AllUser => turns.join(" "),
    }
}

/// Mood names, memory verbs and tag kinds in one Lain turn, as `merge_corpus.py::_audit_file`
/// counts them.
fn tally_tags(body: &str, moods: &mut BTreeMap<String, usize>, tags: &mut BTreeMap<String, usize>) {
    let b = body.as_bytes();
    let mut i = 0;
    while let Some(off) = body[i..].find("<mood:") {
        let s = i + off + 6;
        let mut e = s;
        while e < b.len() && (b[e].is_ascii_lowercase() || b[e].is_ascii_digit() || b[e] == b'_') {
            e += 1;
        }
        if e > s && e < b.len() && b[e] == b'>' {
            *moods.entry(body[s..e].to_string()).or_default() += 1;
        }
        i = s;
    }
    let mut i = 0;
    while let Some(off) = body[i..].find("<mem:") {
        let s = i + off + 5;
        let mut e = s;
        while e < b.len() && b[e].is_ascii_lowercase() {
            e += 1;
        }
        if e > s && e < b.len() && (b[e] == b':' || b[e] == b'=') {
            *tags.entry(format!("mem:{}", &body[s..e])).or_default() += 1;
        }
        i = s;
    }
    for (needle, name) in [("<rel:", "rel"), ("<ep:", "ep"), ("<tool:", "tool")] {
        if body.contains(needle) {
            *tags.entry(name.to_string()).or_default() += 1;
        }
    }
}

fn write_atomic(path: &Path, data: &[u8]) -> Result<(), String> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("creating {}: {e}", dir.display()))?;
    }
    let tmp = path.with_extension(format!("{}.tmp", path.extension().and_then(|e| e.to_str()).unwrap_or("out")));
    std::fs::write(&tmp, data).map_err(|e| format!("writing {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("renaming {}: {e}", tmp.display()))
}

/// Lain-turn CE of every (model, record) pair, on `threads` workers. `out[m][r]` is `None`
/// for a record with no Lain target or when cancelled.
fn score_records(models: &[(String, Arc<Model>)], docs: &[Doc], spec: &ScoreSpec, cancel: &AtomicBool, progress: &mut dyn FnMut(StageProgress)) -> Result<Vec<Vec<Option<f64>>>, String> {
    for (label, m) in models {
        if let Some(d) = docs.iter().find(|d| d.tokens.iter().any(|&t| t as usize >= m.cfg.vocab_size)) {
            return Err(format!("record {} has a token outside the vocabulary of {label}", d.id));
        }
    }
    let total = models.len() * docs.len();
    let mut out = vec![vec![None; docs.len()]; models.len()];
    if total == 0 {
        return Ok(out);
    }
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let threads = if spec.threads == 0 { cores } else { spec.threads }.clamp(1, total);
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let quant = if spec.fp32 { QuantMode::FP32 } else { QuantMode::N64 };
    let results: Vec<Vec<(usize, Option<f64>)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    let mut sessions: Vec<Option<(Session, Sampler)>> = (0..models.len()).map(|_| None).collect();
                    let mut mine = Vec::new();
                    loop {
                        let task = next.fetch_add(1, Ordering::Relaxed);
                        if task >= total || cancel.load(Ordering::Relaxed) {
                            break;
                        }
                        let (m, r) = (task / docs.len(), task % docs.len());
                        let (session, sampler) = sessions[m].get_or_insert_with(|| {
                            let mut s = Session::new(models[m].1.clone(), quant);
                            if let Some(k) = spec.top_k {
                                s.set_top_k(k);
                            }
                            (s, Sampler::default())
                        });
                        let ce = score_doc(session, sampler, &docs[r], LongDocs::Truncate, spec.action_weight, cancel).and_then(|d| (d.lain_weight > 0.0).then(|| d.lain_nll / d.lain_weight));
                        mine.push((task, ce));
                        done.fetch_add(1, Ordering::Relaxed);
                    }
                    mine
                })
            })
            .collect();
        // the progress callback is not Send: report from this thread while the workers run
        loop {
            let d = done.load(Ordering::Relaxed);
            progress(StageProgress { phase: "score", done: d, total });
            if handles.iter().all(|h| h.is_finished()) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(40));
        }
        handles.into_iter().map(|h| h.join().expect("score worker panicked")).collect()
    });
    for (task, ce) in results.into_iter().flatten() {
        out[task / docs.len()][task % docs.len()] = ce;
    }
    Ok(out)
}

/// Stages a corpus. `models` (any number, scored in parallel) are used only when
/// `spec.score` is set. Returns the report and every record's outcome; nothing is written
/// for a dry run or when cancelled.
pub fn run_detailed(spec: &StageSpec, tok: &Tokenizer, models: &[(String, Arc<Model>)], cancel: &AtomicBool, progress: &mut dyn FnMut(StageProgress)) -> Result<(StageReport, Vec<RecordOutcome>), String> {
    let t0 = Instant::now();
    if spec.inputs.is_empty() {
        return Err("no input files".into());
    }
    if !spec.dry_run && spec.out_dir.is_none() {
        return Err("out_dir is required unless dry_run is set".into());
    }
    if !(0.0..1.0).contains(&spec.split.val_fraction) {
        return Err("split.val_fraction must be in [0, 1)".into());
    }
    if spec.score.is_some() && models.is_empty() {
        return Err("score is set but no models were given".into());
    }
    let registry_raw = std::fs::read(&spec.registry).map_err(|e| format!("reading {}: {e}", spec.registry.display()))?;
    let mut banks: Vec<Bank> = route::load_registry(&spec.registry)?;
    if let Some(only) = &spec.route.banks {
        for id in only {
            if !banks.iter().any(|b| &b.id == id) {
                return Err(format!("route.banks: no bank {id:?} in the registry"));
            }
        }
        banks.retain(|b| only.contains(&b.id));
    }
    let bank_index = |id: &str| banks.iter().position(|b| b.id == id);
    let unrouted = banks.len(); // pseudo-bank index

    // ---- read, validate, filter ------------------------------------------------------------
    let mut recs: Vec<Rec> = Vec::new();
    let mut inputs = Vec::new();
    let mut file_bank: Vec<Option<String>> = Vec::new();
    for (si, inp) in spec.inputs.iter().enumerate() {
        let raw = std::fs::read(&inp.path).map_err(|e| format!("reading {}: {e}", inp.path.display()))?;
        let text = String::from_utf8_lossy(&raw);
        let declared = inp.bank.clone().or_else(|| if spec.route.bank_from_filename { bank_from_filename(&inp.path) } else { None });
        let stem = inp.path.file_stem().and_then(|s| s.to_str()).unwrap_or("input").to_string();
        let mut n = 0;
        for (li, line) in text.lines().enumerate() {
            let s = line.trim_matches(validate::py_isspace);
            if s.is_empty() {
                continue;
            }
            n += 1;
            recs.push(Rec {
                src: si,
                line: li + 1,
                id: format!("{stem}:{}", li + 1),
                raw: s.to_string(),
                checked: None,
                bank: None,
                declared: None,
                auto: None,
                key: String::new(),
                tier: "none".into(),
                code: None,
                detail: None,
                scores: Vec::new(),
                val: false,
                hash: 0,
            });
        }
        inputs.push(InputReport { path: inp.path.display().to_string(), declared_bank: declared.clone(), records: n, sha256: crate::hash::sha256_hex(&raw) });
        file_bank.push(declared);
    }
    let total = recs.len();
    for (i, r) in recs.iter_mut().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            // nothing is written for a cancelled run; unvisited records are marked as such
            r.kill("cancelled", None);
            continue;
        }
        if i % 256 == 0 {
            progress(StageProgress { phase: "validate", done: i, total });
        }
        match check_record(&r.raw, &spec.filter, tok) {
            Ok(c) => {
                if let Some(id) = c.obj.get("id").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
                    r.id = id.to_string();
                }
                r.key = dedup_key(&c.visible);
                r.hash = dedupe::stable_hash(&format!("{}\u{1f}{}", r.key, c.rendered), spec.split.seed);
                if let Some(h) = &c.validation.header {
                    r.tier = h.tier.clone();
                }
                r.checked = Some(c);
            }
            Err(rej) => r.kill(&rej.code, rej.detail),
        }
    }
    progress(StageProgress { phase: "validate", done: total, total });

    // ---- route -----------------------------------------------------------------------------
    let (mut ambiguous, mut unroutable) = (Vec::new(), Vec::new());
    let mut totals = Totals { records: total, ..Default::default() };
    for r in recs.iter_mut().filter(|r| r.alive()) {
        let c = r.checked.as_ref().unwrap();
        let (aff, wired) = match &c.validation.header {
            Some(h) => (h.aff.clamp(-100, 100) as i32, h.wired.unwrap_or(0).clamp(0, 100) as i32),
            None => (0, 0),
        };
        let routed = route::route(&banks, &user_text(&c.rendered, spec.route.text), aff, wired);
        // declaration: the input file, then the record
        let mut declared_id = file_bank[r.src].clone();
        let mut domain_ambiguous = false;
        if declared_id.is_none() && spec.route.record_field {
            if let Some(b) = c.obj.get("bank").and_then(|v| v.as_str()) {
                declared_id = Some(b.to_string());
            } else if let Some(d) = c.obj.get("domain_tag").or_else(|| c.obj.get("domain")).and_then(|v| v.as_str()) {
                let hits: Vec<&Bank> = banks.iter().filter(|b| b.domain_tag == d).collect();
                match hits.len() {
                    1 => declared_id = Some(hits[0].id.clone()),
                    0 => declared_id = Some(format!("domain:{d}")),
                    _ => domain_ambiguous = true, // several banks share the tag: not a declaration
                }
            }
        }
        if spec.route.mode == RouteMode::Auto {
            declared_id = None;
        }
        if let Some(id) = &declared_id {
            match bank_index(id) {
                Some(b) => {
                    r.declared = Some(b);
                    r.bank = Some(b);
                    if routed.best != Some(b) {
                        totals.declared_mismatch += 1;
                    }
                }
                None => {
                    r.auto = Some(routed);
                    r.kill("unknown_bank", Some(id.clone()));
                    continue;
                }
            }
        } else if spec.route.mode != RouteMode::Declared {
            let lead = routed.best_score - routed.runner_up_score;
            match routed.best {
                Some(b) => {
                    if routed.tied > 1 || lead < spec.route.min_margin || domain_ambiguous {
                        totals.ambiguous += 1;
                        if ambiguous.len() < 200 {
                            ambiguous.push(RouteNote { id: r.id.clone(), bank: Some(banks[b].id.clone()), best_score: routed.best_score, runner_up_score: routed.runner_up_score });
                        }
                        if spec.route.ambiguous == Ambiguous::Reject {
                            r.auto = Some(routed);
                            r.kill("ambiguous_route", None);
                            continue;
                        }
                    }
                    r.bank = Some(b);
                }
                None => {}
            }
        }
        if r.bank.is_none() {
            totals.unroutable += 1;
            if unroutable.len() < 200 {
                unroutable.push(RouteNote { id: r.id.clone(), bank: None, best_score: routed.best_score, runner_up_score: routed.runner_up_score });
            }
            if spec.route.keep_unrouted {
                r.bank = Some(unrouted);
            } else {
                r.auto = Some(routed);
                r.kill("unroutable", None);
                continue;
            }
        }
        r.auto = Some(routed);
    }

    // ---- dedupe, per bank, in input order ----------------------------------------------------
    let n_banks = banks.len() + 1;
    let members = |recs: &[Rec], b: usize| -> Vec<usize> { recs.iter().enumerate().filter(|(_, r)| r.alive() && r.bank == Some(b)).map(|(i, _)| i).collect() };
    let mut dup = vec![(0usize, 0usize); n_banks];
    for b in 0..n_banks {
        if spec.dedupe.exact {
            let mut seen: HashSet<String> = HashSet::new();
            for i in members(&recs, b) {
                if !seen.insert(recs[i].key.clone()) {
                    recs[i].kill("duplicate", None);
                    dup[b].0 += 1;
                }
            }
        }
        if let Some(thr) = spec.dedupe.near_threshold {
            let idx = members(&recs, b);
            let texts: Vec<String> = idx.iter().map(|&i| recs[i].checked.as_ref().unwrap().visible.join(" ")).collect();
            let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
            for (k, hit) in dedupe::near_duplicates(&refs, spec.dedupe.shingle, thr).into_iter().enumerate() {
                if let Some((first, sim)) = hit {
                    let detail = format!("jaccard {sim:.3} with {}", recs[idx[first]].id);
                    recs[idx[k]].kill("near_duplicate", Some(detail));
                    dup[b].1 += 1;
                }
            }
        }
    }

    // ---- score -------------------------------------------------------------------------------
    let mut flagged: Vec<Vec<String>> = vec![Vec::new(); n_banks];
    let mut score_counts = vec![(0usize, 0usize); n_banks];
    if let Some(sc) = &spec.score {
        if sc.filter_model >= models.len() {
            return Err(format!("score.filter_model {} but only {} models", sc.filter_model, models.len()));
        }
        let live: Vec<usize> = recs.iter().enumerate().filter(|(_, r)| r.alive()).map(|(i, _)| i).collect();
        let docs: Vec<Doc> = live.iter().map(|&i| Doc { id: recs[i].id.clone(), tokens: recs[i].checked.as_ref().unwrap().validation.tokens.clone(), token_bytes: None }).collect();
        let scores = score_records(models, &docs, sc, cancel, progress)?;
        for (k, &i) in live.iter().enumerate() {
            recs[i].scores = scores.iter().map(|m| m[k]).collect();
        }
        for b in 0..n_banks {
            let idx = members(&recs, b);
            let mut ces: Vec<f64> = idx.iter().filter_map(|&i| recs[i].scores[sc.filter_model]).collect();
            if ces.is_empty() {
                continue;
            }
            ces.sort_by(|a, b| a.total_cmp(b));
            let lo = sc.low_quantile.map(|q| quantile(&ces, q));
            let hi = sc.high_quantile.map(|q| quantile(&ces, q));
            for i in idx {
                let Some(ce) = recs[i].scores[sc.filter_model] else { continue };
                let code = if lo.map(|l| ce < l).unwrap_or(false) {
                    Some("score_low")
                } else if hi.map(|h| ce > h).unwrap_or(false) {
                    Some("score_high")
                } else {
                    None
                };
                if let Some(code) = code {
                    if code == "score_low" {
                        score_counts[b].0 += 1;
                    } else {
                        score_counts[b].1 += 1;
                    }
                    if flagged[b].len() < 200 {
                        flagged[b].push(recs[i].id.clone());
                    }
                    if sc.filter {
                        recs[i].kill(code, Some(format!("lain CE {ce:.4}")));
                    }
                }
            }
        }
    }

    // ---- caps and balance ----------------------------------------------------------------------
    let mut capped = vec![0usize; n_banks];
    let mut cap = spec.caps.max_per_bank;
    if spec.caps.balance {
        let smallest = (0..banks.len()).map(|b| members(&recs, b).len()).filter(|&n| n > 0).min();
        cap = match (cap, smallest) {
            (Some(c), Some(s)) => Some(c.min(s)),
            (None, s) => s,
            (c, None) => c,
        };
    }
    if let Some(cap) = cap {
        for (b, n_capped) in capped.iter_mut().enumerate() {
            let mut idx = members(&recs, b);
            if idx.len() > cap {
                idx.sort_by_key(|&i| (recs[i].hash, i));
                for &i in &idx[cap..] {
                    recs[i].kill("capped", None);
                    *n_capped += 1;
                }
            }
        }
    }

    // ---- stratified split: by bond tier, largest remainder ---------------------------------------
    for b in 0..n_banks {
        let idx = members(&recs, b);
        let n = idx.len();
        if n < 2 || spec.split.val_fraction <= 0.0 {
            continue;
        }
        let want = ((n as f64 * spec.split.val_fraction).round() as usize).clamp(1, n - 1);
        let mut strata: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for &i in &idx {
            strata.entry(recs[i].tier.clone()).or_default().push(i);
        }
        let mut alloc: Vec<(String, usize, f64)> = strata.iter().map(|(t, v)| {
            let exact = v.len() as f64 * want as f64 / n as f64;
            (t.clone(), exact.floor() as usize, exact - exact.floor())
        }).collect();
        let mut left = want - alloc.iter().map(|a| a.1).sum::<usize>();
        let mut order: Vec<usize> = (0..alloc.len()).collect();
        order.sort_by(|&x, &y| alloc[y].2.total_cmp(&alloc[x].2).then(alloc[x].0.cmp(&alloc[y].0)));
        for &o in &order {
            if left == 0 {
                break;
            }
            if alloc[o].1 < strata[&alloc[o].0].len() {
                alloc[o].1 += 1;
                left -= 1;
            }
        }
        for (tier, take, _) in alloc {
            let mut v = strata[&tier].clone();
            v.sort_by_key(|&i| (recs[i].hash, i));
            for &i in v.iter().take(take) {
                recs[i].val = true;
            }
        }
    }

    // ---- statistics ----------------------------------------------------------------------------------
    let cancelled = cancel.load(Ordering::Relaxed);
    let mut reject_codes: BTreeMap<String, usize> = BTreeMap::new();
    for r in recs.iter().filter(|r| !r.alive()) {
        *reject_codes.entry(r.code.clone().unwrap()).or_default() += 1;
    }
    let mut bank_reports = Vec::new();
    for b in 0..n_banks {
        let idx = members(&recs, b);
        let routed_here = recs.iter().filter(|r| r.bank == Some(b)).count();
        if b == unrouted && routed_here == 0 {
            continue;
        }
        let mut rep = BankReport {
            id: if b == unrouted { UNROUTED.into() } else { banks[b].id.clone() },
            name: if b == unrouted { "no bank".into() } else { banks[b].name.clone() },
            domain_tag: if b == unrouted { String::new() } else { banks[b].domain_tag.clone() },
            manual_only: b != unrouted && banks[b].manual_only(),
            declared: recs.iter().filter(|r| r.declared == Some(b)).count(),
            duplicates: dup[b].0,
            near_duplicates: dup[b].1,
            score_low: score_counts[b].0,
            score_high: score_counts[b].1,
            capped: capped[b],
            staged: idx.len(),
            flagged: flagged[b].clone(),
            ..Default::default()
        };
        rep.auto = routed_here - rep.declared;
        rep.val = idx.iter().filter(|&&i| recs[i].val).count();
        rep.train = rep.staged - rep.val;
        if b != unrouted && !idx.is_empty() {
            let agree = idx.iter().filter(|&&i| recs[i].auto.as_ref().map(|a| a.best == Some(b)).unwrap_or(false)).count();
            rep.runtime_agreement = Some(agree as f64 / idx.len() as f64);
        }
        let (mut words, mut toks) = (Vec::new(), Vec::new());
        for &i in &idx {
            let c = recs[i].checked.as_ref().unwrap();
            *rep.tiers.entry(recs[i].tier.clone()).or_default() += 1;
            if recs[i].val {
                *rep.val_tiers.entry(recs[i].tier.clone()).or_default() += 1;
            }
            toks.push(c.validation.token_count as f64);
            for v in &c.visible {
                words.push(py_words(v).len() as f64);
            }
            for body in lain_bodies(&c.rendered) {
                rep.lain_turns += 1;
                tally_tags(body, &mut rep.moods, &mut rep.tags);
            }
        }
        rep.lain_words = dist(&words, &[5, 10, 20, 30, 45, 65, 75]);
        rep.tokens = dist(&toks, &[64, 128, 192, 256, 384, 512]);
        if spec.score.is_some() {
            for (m, (label, _)) in models.iter().enumerate() {
                let pairs: Vec<(f64, Option<f64>)> = idx.iter().filter_map(|&i| recs[i].scores.get(m).copied().flatten().map(|ce| (ce, recs[i].scores.first().copied().flatten()))).collect();
                if pairs.is_empty() {
                    continue;
                }
                let mut ces: Vec<f64> = pairs.iter().map(|p| p.0).collect();
                ces.sort_by(|a, b| a.total_cmp(b));
                let deltas: Vec<f64> = pairs.iter().filter_map(|(ce, first)| first.map(|f| ce - f)).collect();
                rep.scores.push(ScoreDist {
                    model: label.clone(),
                    n: ces.len(),
                    mean: ces.iter().sum::<f64>() / ces.len() as f64,
                    min: ces[0],
                    p05: quantile(&ces, 0.05),
                    p25: quantile(&ces, 0.25),
                    p50: quantile(&ces, 0.5),
                    p75: quantile(&ces, 0.75),
                    p95: quantile(&ces, 0.95),
                    max: ces[ces.len() - 1],
                    mean_delta_vs_first: if deltas.is_empty() { 0.0 } else { deltas.iter().sum::<f64>() / deltas.len() as f64 },
                });
            }
        }
        totals.staged += rep.staged;
        totals.train += rep.train;
        totals.val += rep.val;
        bank_reports.push(rep);
    }
    totals.rejected = recs.iter().filter(|r| !r.alive()).count();

    let mut report = StageReport {
        schema: SCHEMA.into(),
        tool: format!("lain-eval-tui {}", env!("CARGO_PKG_VERSION")),
        generated_utc: crate::eval::utc_now().0,
        dry_run: spec.dry_run,
        cancelled,
        seconds: 0.0,
        spec: spec.clone(),
        registry_sha256: crate::hash::sha256_hex(&registry_raw),
        registry_banks: banks.len(),
        tokenizer_vocab: tok.vocab_size(),
        models: models.iter().map(|(l, m)| format!("{l} ({})", m.id)).collect(),
        inputs,
        totals,
        reject_codes,
        banks: bank_reports,
        ambiguous,
        unroutable,
        artifacts: Vec::new(),
    };

    // ---- write ---------------------------------------------------------------------------------------
    if !spec.dry_run && !cancelled {
        let out = spec.out_dir.as_ref().unwrap();
        let line_of = |r: &Rec| serde_json::to_string(&r.checked.as_ref().unwrap().obj).unwrap_or_default();
        for b in 0..n_banks {
            let idx = members(&recs, b);
            if idx.is_empty() {
                continue;
            }
            let name = if b == unrouted { UNROUTED } else { banks[b].id.as_str() };
            for (file, want_val) in [("train.jsonl", false), ("val.jsonl", true)] {
                let mut body = String::new();
                for &i in idx.iter().filter(|&&i| recs[i].val == want_val) {
                    body.push_str(&line_of(&recs[i]));
                    body.push('\n');
                }
                write_atomic(&out.join(name).join(file), body.as_bytes())?;
                report.artifacts.push(format!("{name}/{file}"));
            }
        }
        let mut rej = String::new();
        for r in recs.iter().filter(|r| !r.alive()) {
            let v = serde_json::json!({
                "source": spec.inputs[r.src].path.display().to_string(),
                "line": r.line,
                "id": r.id,
                "code": r.code,
                "detail": r.detail,
                "bank": r.bank.map(|b| if b == unrouted { UNROUTED.to_string() } else { banks[b].id.clone() }),
                "raw": r.raw,
            });
            rej.push_str(&v.to_string());
            rej.push('\n');
        }
        write_atomic(&out.join("rejects.jsonl"), rej.as_bytes())?;
        report.artifacts.push("rejects.jsonl".into());
        report.artifacts.push("manifest.json".into());
        report.seconds = t0.elapsed().as_secs_f64();
        write_atomic(&out.join("manifest.json"), report.to_json().as_bytes())?;
    }
    report.seconds = t0.elapsed().as_secs_f64();

    let outcomes = recs
        .iter()
        .map(|r| RecordOutcome {
            id: r.id.clone(),
            source: r.src,
            line: r.line,
            code: r.code.clone(),
            detail: r.detail.clone(),
            bank: r.bank.map(|b| if b == unrouted { UNROUTED.to_string() } else { banks[b].id.clone() }),
            split: r.alive().then(|| if r.val { "val".to_string() } else { "train".to_string() }),
            scores: r.scores.clone(),
        })
        .collect();
    Ok((report, outcomes))
}

/// Stages a corpus and returns the report (see `run_detailed`).
pub fn run(spec: &StageSpec, tok: &Tokenizer, models: &[(String, Arc<Model>)], cancel: &AtomicBool, progress: &mut dyn FnMut(StageProgress)) -> Result<StageReport, String> {
    run_detailed(spec, tok, models, cancel, progress).map(|(r, _)| r)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filename_declares_the_bank() {
        assert_eq!(bank_from_filename(Path::new("wave1/raw/lora_lain_wired_raw.jsonl")).as_deref(), Some("lain_wired"));
        assert_eq!(bank_from_filename(Path::new("corpus/lora/tech.jsonl")).as_deref(), Some("tech"));
        assert_eq!(bank_from_filename(Path::new("raw/sft_raw.jsonl")), None);
        assert_eq!(bank_from_filename(Path::new("mixed.jsonl")), None);
    }

    #[test]
    fn route_text_and_tag_tally() {
        let t = "<|sys|>[U:?|B:stranger(a0,t0,p0)]<|end|>\n<|user|>first<|end|>\n<|lain|><mood:smile>a<|end|>\n<|user|>second one<|end|>\n<|lain|><mood:blush>b<mem:like:n64=x><mem:name=K><rel:aff=+1><ep:s><|end|>";
        assert_eq!(user_text(t, RouteText::LastUser), "second one");
        assert_eq!(user_text(t, RouteText::AllUser), "first second one");
        let (mut moods, mut tags) = (BTreeMap::new(), BTreeMap::new());
        for b in lain_bodies(t) {
            tally_tags(b, &mut moods, &mut tags);
        }
        assert_eq!(moods, BTreeMap::from([("smile".to_string(), 1), ("blush".to_string(), 1)]));
        assert_eq!(tags, BTreeMap::from([("mem:like".to_string(), 1), ("mem:name".to_string(), 1), ("rel".to_string(), 1), ("ep".to_string(), 1)]));
    }

    #[test]
    fn dist_buckets() {
        let d = dist(&[1.0, 5.0, 6.0, 80.0], &[5, 10, 75]);
        assert_eq!((d.n, d.min, d.max), (4, 1.0, 80.0));
        assert_eq!(d.hist, vec![(5, 2), (10, 1), (75, 0), (80, 1)]);
        assert_eq!(dist(&[], &[5]).n, 0);
    }
}
