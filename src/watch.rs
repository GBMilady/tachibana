//! Checkpoint watcher (wave 3, X2): a gate verdict on every new export during a training
//! run, with nobody at the keyboard.
//!
//! The watcher polls one or more directories for exported model directories. An export is
//! picked up only when it is complete: `config.json` parses, `model.safetensors` has a
//! header that parses and exactly the size the header implies, and neither file has been
//! modified within the settle interval. A half-written export is reported as pending and
//! looked at again on the next poll.
//!
//! Each new export runs a configured list of gate steps, each giving pass / fail and
//! numbers:
//!
//! * `verify`: the export's own `golden_check.json` (PyTorch reference logits);
//! * `suite`: the eval suite v2 on the configured datasets, with the QAT-vs-FP32 gate;
//! * `regression`: this export's suite report against the previous export's or a
//!   baseline's (`eval::compare`), with a threshold in nats;
//! * `chat_gates`: the behaviour gates of `chat::gates` (tag syntax, mood-first, …);
//! * `diff`: `modeldiff` against the previous export or the baseline.
//!
//! One record per export is appended to a JSONL ledger. The ledger is the state: an export
//! already in it (same directory, same weights and config hashes) is not run again unless
//! forced, so the watcher can be stopped and restarted at any point. Every artifact,
//! the ledger included, is written to a temporary file and renamed into place. A torn or
//! unparsable ledger line is skipped on read and dropped on the next append.
//!
//! Exports must be model directories (`config.json` + `model.safetensors`); the tool
//! cannot read `.pt` checkpoints.

use crate::chat::gates::{self, GateSpec};
use crate::eval::compare::{self, CompareSpec};
use crate::eval::data::Dataset;
use crate::eval::suite::{self, SuiteSpec};
use crate::golden;
use crate::model::Model;
use crate::modeldiff::{self, BehaviourSpec, DiffSpec};
use crate::registry::{self, Entry, Support};
use crate::tok::Tokenizer;
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

pub const SCHEMA: &str = "lain-eval/watch/v1";
pub const RECORD_SCHEMA: &str = "lain-eval/watch-record/v1";

fn d_settle() -> u64 {
    2000
}
fn d_poll() -> u64 {
    5000
}
fn d_true() -> bool {
    true
}
fn d_mae() -> f64 {
    golden::MAE_TOL
}
fn d_max() -> f64 {
    golden::MAX_TOL
}
fn d_threshold() -> f64 {
    0.01
}

/// What a comparing step compares with.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Against {
    /// The export recorded just before this one.
    #[default]
    Previous,
    /// The export named by `WatchSpec::baseline`.
    Baseline,
}

/// Which suite row is the export's headline CE.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Headline {
    /// Dataset name; left out, the first dataset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dataset: Option<String>,
    /// Variant label (`N64-QAT`, `FP32`, `N64-QAT k=2`); left out, `N64-QAT`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variant: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum StepSpec {
    /// The export's `golden_check.json`: fp32, qat_sim, and fp32_k2 / fp32_k4 when present.
    Verify {
        #[serde(default = "d_mae")]
        mae_tol: f64,
        #[serde(default = "d_max")]
        max_tol: f64,
        /// Fail (instead of skip) when the export has no `golden_check.json`.
        #[serde(default)]
        required: bool,
    },
    /// Eval suite v2. Fails when a QAT gate fails (unless `require_qat_gate` is off) or the
    /// headline CE exceeds `max_ce`.
    Suite {
        spec: SuiteSpec,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_ce: Option<f64>,
        #[serde(default = "d_true")]
        require_qat_gate: bool,
        #[serde(default)]
        headline: Headline,
    },
    /// This export's suite report against the reference's. Needs a `suite` step before it.
    Regression {
        #[serde(default)]
        against: Against,
        /// A row regressed when its CE rose by more than this many nats.
        #[serde(default = "d_threshold")]
        threshold: f64,
    },
    /// `chat::gates` rollouts. Needs `WatchSpec::tokenizer` matching the model's vocabulary.
    ChatGates { spec: GateSpec },
    /// `modeldiff` of the reference against this export.
    Diff {
        #[serde(default)]
        against: Against,
        /// Probe documents for the behavioural part.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        behaviour: Option<BehaviourSpec>,
        /// With no `behaviour`: this many 64-token pseudo-random documents (0 = weights only).
        #[serde(default)]
        synthetic_docs: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_levels_changed_pct: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_kl: Option<f64>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WatchSpec {
    /// Directories to watch. Each is either an export itself or a parent whose immediate
    /// subdirectories are exports.
    pub dirs: Vec<String>,
    /// The JSONL ledger (one record per export).
    pub ledger: String,
    /// Where per-export artifacts go; default: the ledger path with extension `artifacts`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifacts_dir: Option<String>,
    /// An export is ready when its files have not changed for this long.
    #[serde(default = "d_settle")]
    pub settle_ms: u64,
    #[serde(default = "d_poll")]
    pub poll_ms: u64,
    /// Process what is ready now and return.
    #[serde(default)]
    pub once: bool,
    /// Run exports again even when the ledger has them (once per run).
    #[serde(default)]
    pub force: bool,
    /// Stop after this many exports have been processed in this run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_exports: Option<usize>,
    /// A baseline export, evaluated first when the ledger does not have it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline: Option<String>,
    /// LNKT tokenizer for text datasets and the chat gates.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer: Option<String>,
    /// Base directory for relative dataset paths (the models root).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data_base: Option<String>,
    pub steps: Vec<StepSpec>,
}

impl WatchSpec {
    pub fn new(dirs: Vec<String>, ledger: impl Into<String>, steps: Vec<StepSpec>) -> Self {
        Self { dirs, ledger: ledger.into(), artifacts_dir: None, settle_ms: d_settle(), poll_ms: d_poll(), once: false, force: false, max_exports: None, baseline: None, tokenizer: None, data_base: None, steps }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepStatus {
    Pass,
    Fail,
    /// The step did not apply (no golden file, no reference export, no tokenizer).
    Skipped,
    /// The step could not run.
    Error,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepResult {
    pub step: String,
    pub status: StepStatus,
    pub message: String,
    pub numbers: BTreeMap<String, f64>,
    /// File this step wrote, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact: Option<String>,
}

impl StepResult {
    pub fn new(step: &str, status: StepStatus, message: impl Into<String>) -> Self {
        Self { step: step.to_string(), status, message: message.into(), numbers: BTreeMap::new(), artifact: None }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Pass,
    Fail,
    Error,
}

/// One line of the ledger.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Record {
    pub schema: String,
    /// Identity of the export: directory plus weight and config hashes.
    pub key: String,
    /// The export's directory name (unique among siblings; what trends and messages use).
    pub id: String,
    /// The model ID from the export's `config.json`.
    pub model_id: String,
    pub dir: String,
    /// `export` or `baseline`.
    pub role: String,
    /// 1-based position in the ledger when written.
    pub seq: usize,
    pub weights_sha256: String,
    pub weights_bytes: u64,
    pub config_sha256: String,
    pub seen_utc: String,
    pub status: Status,
    pub steps: Vec<StepResult>,
    /// Every step's numbers, flat.
    pub metrics: BTreeMap<String, f64>,
    /// Key of the export the comparing steps used as "previous".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifacts: Option<String>,
    pub seconds: f64,
    pub tool: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PendingExport {
    pub dir: String,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrendPoint {
    pub id: String,
    pub seq: usize,
    pub value: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Trend {
    pub metric: String,
    /// `lower` or `higher`: which way is better.
    pub better: String,
    /// One point per export, in arrival order.
    pub points: Vec<TrendPoint>,
    pub best: TrendPoint,
    pub last: TrendPoint,
    /// Exports whose value was worse than the one before it.
    pub worse_than_previous: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Trends {
    pub exports: usize,
    pub passed: usize,
    pub failed: Vec<String>,
    pub errors: Vec<String>,
    /// Exports whose `regression` step failed.
    pub regressions: Vec<String>,
    pub metrics: Vec<Trend>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WatchProgress {
    pub export: String,
    pub step: String,
    pub done: usize,
    pub total: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WatchReport {
    pub schema: String,
    pub tool: String,
    pub generated_utc: String,
    pub ledger: String,
    pub artifacts_dir: String,
    /// Records written by this run.
    pub processed: Vec<Record>,
    /// Ready exports the ledger already had.
    pub already_known: usize,
    /// Exports seen but not evaluated at the last poll: not complete yet, or (under
    /// `run_admitted`) waiting for memory.
    pub pending: Vec<PendingExport>,
    /// Ledger lines that did not parse (a torn write); skipped.
    pub bad_ledger_lines: usize,
    pub polls: usize,
    pub cancelled: bool,
    pub trends: Trends,
    pub seconds: f64,
}

// ---- files -------------------------------------------------------------------------------

/// Writes `bytes` to a temporary file beside `path` and renames it into place.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
    }
    let name = path.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "file".into());
    let tmp = path.with_file_name(format!(".{name}.tmp-{}", std::process::id()));
    std::fs::write(&tmp, bytes).with_context(|| format!("writing {}", tmp.display()))?;
    std::fs::rename(&tmp, path).with_context(|| format!("renaming {} to {}", tmp.display(), path.display()))?;
    Ok(())
}

/// The ledger's records and the number of lines that did not parse.
pub fn read_ledger(path: &Path) -> Result<(Vec<Record>, usize)> {
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok((Vec::new(), 0)),
        Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
    };
    let mut out = Vec::new();
    let mut bad = 0;
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        match serde_json::from_str::<Record>(line) {
            Ok(r) => out.push(r),
            Err(_) => bad += 1,
        }
    }
    Ok((out, bad))
}

fn write_ledger(path: &Path, records: &[Record]) -> Result<()> {
    let mut text = String::new();
    for r in records {
        text.push_str(&serde_json::to_string(r)?);
        text.push('\n');
    }
    write_atomic(path, text.as_bytes())
}

/// Whether an export directory is complete and settled.
#[derive(Debug, Clone, PartialEq)]
pub enum Readiness {
    Ready,
    Pending(String),
}

fn age(path: &Path, now: SystemTime) -> Option<Duration> {
    let m = std::fs::metadata(path).ok()?.modified().ok()?;
    Some(now.duration_since(m).unwrap_or(Duration::ZERO))
}

/// Total size a safetensors file must have according to its own header.
fn safetensors_expected_len(path: &Path) -> Result<u64> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let len = f.metadata()?.len();
    let mut n8 = [0u8; 8];
    f.read_exact(&mut n8).map_err(|_| anyhow!("shorter than its 8-byte header length"))?;
    let n = u64::from_le_bytes(n8);
    if n == 0 || n > 100 << 20 || 8 + n > len {
        bail!("header length {n} does not fit the {len}-byte file");
    }
    let mut buf = vec![0u8; n as usize];
    f.read_exact(&mut buf).map_err(|_| anyhow!("header is cut short"))?;
    let v: Value = serde_json::from_slice(&buf).map_err(|e| anyhow!("header is not JSON: {e}"))?;
    let obj = v.as_object().ok_or_else(|| anyhow!("header is not an object"))?;
    let mut end = 0u64;
    let mut tensors = 0;
    for (k, t) in obj {
        if k == "__metadata__" {
            continue;
        }
        let e = t.get("data_offsets").and_then(|o| o.as_array()).and_then(|a| a.get(1)).and_then(|x| x.as_u64()).ok_or_else(|| anyhow!("tensor {k} has no data_offsets"))?;
        end = end.max(e);
        tensors += 1;
    }
    if tensors == 0 {
        bail!("header lists no tensors");
    }
    Ok(8 + n + end)
}

/// Checks that `dir` holds a complete export that has not changed for `settle`.
pub fn readiness(dir: &Path, settle: Duration, now: SystemTime) -> Readiness {
    let cfg = dir.join("config.json");
    let st = dir.join("model.safetensors");
    if !cfg.is_file() {
        return Readiness::Pending("config.json missing".into());
    }
    if !st.is_file() {
        return Readiness::Pending("model.safetensors missing".into());
    }
    match std::fs::read_to_string(&cfg).ok().and_then(|s| serde_json::from_str::<Value>(&s).ok()) {
        Some(v) if v.get("model_config").map(|m| m.is_object()).unwrap_or(false) => {}
        Some(_) => return Readiness::Pending("config.json has no model_config".into()),
        None => return Readiness::Pending("config.json does not parse yet".into()),
    }
    let len = std::fs::metadata(&st).map(|m| m.len()).unwrap_or(0);
    match safetensors_expected_len(&st) {
        Ok(want) if want == len => {}
        Ok(want) => return Readiness::Pending(format!("model.safetensors is {len} bytes, its header says {want}")),
        Err(e) => return Readiness::Pending(format!("model.safetensors: {e}")),
    }
    // Settling is measured from the most recent change to either file or to the directory
    // itself. File modification times survive `cp -p`, `rsync -a` and macOS `fs::copy`, so
    // on their own they would call a copy that landed a moment ago hours old; creating or
    // renaming a file inside the directory moves the directory's own time.
    let mut newest: Option<(Duration, String)> = None;
    for p in [&cfg, &st] {
        match age(p, now) {
            Some(a) => {
                if newest.as_ref().map(|(b, _)| a < *b).unwrap_or(true) {
                    newest = Some((a, p.file_name().unwrap_or_default().to_string_lossy().into_owned()));
                }
            }
            None => return Readiness::Pending("modification time unreadable".into()),
        }
    }
    if let Ok(m) = std::fs::metadata(dir) {
        for t in [m.modified().ok(), m.created().ok()].into_iter().flatten() {
            let a = now.duration_since(t).unwrap_or(Duration::ZERO);
            if newest.as_ref().map(|(b, _)| a < *b).unwrap_or(true) {
                newest = Some((a, "the directory".into()));
            }
        }
    }
    if let Some((a, what)) = newest {
        if a < settle {
            return Readiness::Pending(format!("settling: {what} changed {} ms ago (settle {} ms)", a.as_millis(), settle.as_millis()));
        }
    }
    Readiness::Ready
}

/// When an export directory arrived: its creation time where the filesystem records one
/// (file modification times survive `cp -p` and `rsync -a`, so they say when the weights
/// were written, not when they got here), else its modification time.
fn arrival(dir: &Path) -> Option<SystemTime> {
    let m = std::fs::metadata(dir).ok()?;
    m.created().or_else(|_| m.modified()).ok()
}

/// Export directories under the watched directories, by name.
pub fn discover(dirs: &[PathBuf]) -> Vec<PathBuf> {
    let is_export = |d: &Path| d.join("config.json").is_file() || d.join("model.safetensors").is_file();
    let mut out = Vec::new();
    for d in dirs {
        if is_export(d) {
            out.push(d.clone());
            continue;
        }
        let mut kids: Vec<PathBuf> = std::fs::read_dir(d)
            .map(|rd| rd.flatten().map(|e| e.path()).filter(|p| p.is_dir() && !p.file_name().map(|n| n.to_string_lossy().starts_with('.')).unwrap_or(true) && is_export(p)).collect())
            .unwrap_or_default();
        kids.sort();
        out.extend(kids);
    }
    out
}

// ---- gate steps --------------------------------------------------------------------------

/// What a gate step gets to work with.
pub struct StepCx<'a> {
    pub entry: &'a Entry,
    pub model: &'a Arc<Model>,
    /// This export's artifact directory.
    pub artifacts: &'a Path,
    /// The export recorded before this one, and the baseline, when the ledger has them.
    pub previous: Option<&'a Record>,
    pub baseline: Option<&'a Record>,
    pub tokenizer: Option<&'a Tokenizer>,
    pub data_base: Option<&'a Path>,
    /// Datasets already loaded in this run, by suite spec.
    pub datasets: &'a mut HashMap<String, Arc<Vec<Dataset>>>,
    /// Set by the suite step: this export's suite report file, for the regression step.
    pub suite_report: Option<PathBuf>,
    pub cancel: &'a AtomicBool,
    pub progress: &'a mut dyn FnMut(&str, usize, usize),
}

impl<'a> StepCx<'a> {
    fn reference(&self, against: Against) -> Option<&'a Record> {
        match against {
            Against::Previous => self.previous,
            Against::Baseline => self.baseline,
        }
    }
}

/// One gate: runs against an export and returns a verdict with numbers. Returning `None`
/// means the run was cancelled; nothing is recorded for the export.
pub trait GateStep {
    fn name(&self) -> String;
    fn run(&self, cx: &mut StepCx<'_>) -> Option<StepResult>;
}

fn step_error(name: &str, e: impl std::fmt::Display) -> Option<StepResult> {
    Some(StepResult::new(name, StepStatus::Error, format!("{e}")))
}

fn write_artifact(cx: &StepCx<'_>, file: &str, text: &str) -> Result<String> {
    let p = cx.artifacts.join(file);
    write_atomic(&p, text.as_bytes())?;
    Ok(p.display().to_string())
}

/// The `suite.json` a record's suite step wrote.
fn suite_artifact(r: &Record) -> Option<PathBuf> {
    r.steps.iter().find(|s| s.step == "suite").and_then(|s| s.artifact.as_ref()).map(PathBuf::from).filter(|p| p.is_file())
}

impl GateStep for StepSpec {
    fn name(&self) -> String {
        match self {
            StepSpec::Verify { .. } => "verify",
            StepSpec::Suite { .. } => "suite",
            StepSpec::Regression { .. } => "regression",
            StepSpec::ChatGates { .. } => "chat_gates",
            StepSpec::Diff { .. } => "diff",
        }
        .to_string()
    }

    fn run(&self, cx: &mut StepCx<'_>) -> Option<StepResult> {
        let name = self.name();
        match self {
            StepSpec::Verify { mae_tol, max_tol, required } => {
                let path = cx.entry.dir.join(golden::FILE);
                let g: Value = match std::fs::read_to_string(&path).ok().and_then(|s| serde_json::from_str(&s).ok()) {
                    Some(g) => g,
                    None => {
                        let status = if *required { StepStatus::Fail } else { StepStatus::Skipped };
                        return Some(StepResult::new(&name, status, "no readable golden_check.json in the export"));
                    }
                };
                let plan = golden::plan(&g);
                let mut r = StepResult::new(&name, StepStatus::Pass, String::new());
                let mut failures = Vec::new();
                let mut detail = Vec::new();
                for (i, (variant, quant, k)) in plan.iter().enumerate() {
                    if cx.cancel.load(Ordering::Relaxed) {
                        return None;
                    }
                    (cx.progress)(&name, i, plan.len());
                    let Some(entry) = g.get(*variant) else {
                        failures.push(format!("{variant}: missing from golden_check.json"));
                        continue;
                    };
                    // the comparison of the `verify` op, at this step's tolerances
                    match golden::check(cx.model, entry, *quant, *k, golden::Tolerances { mae: *mae_tol, max: *max_tol }) {
                        Ok(c) => {
                            let fail: Vec<String> = c.failures.iter().map(golden::Failure::terse).collect();
                            r.numbers.insert(format!("verify/{variant}/top8_mae"), c.top8_mae);
                            r.numbers.insert(format!("verify/{variant}/max_err"), c.max_err);
                            detail.push(json!({"variant": variant, "top8_mae": c.top8_mae, "max_err": c.max_err, "pass": fail.is_empty(), "failures": fail}));
                            failures.extend(fail.into_iter().map(|f| format!("{variant}: {f}")));
                        }
                        Err(e) => failures.push(format!("{variant}: {e}")),
                    }
                }
                r.numbers.insert("verify/failures".into(), failures.len() as f64);
                if !failures.is_empty() {
                    r.status = StepStatus::Fail;
                    r.message = failures.join("; ");
                } else {
                    r.message = format!("{} variants within tolerance", plan.len());
                }
                r.artifact = write_artifact(cx, "verify.json", &serde_json::to_string_pretty(&json!({"mae_tol": mae_tol, "max_tol": max_tol, "variants": detail})).unwrap_or_default()).ok();
                Some(r)
            }
            StepSpec::Suite { spec, max_ce, require_qat_gate, headline } => {
                let mut spec = spec.clone();
                // per-document sums let the regression step run a paired test
                spec.keep_per_doc = true;
                let key = serde_json::to_string(&spec.datasets).unwrap_or_default();
                let datasets = match cx.datasets.get(&key) {
                    Some(d) => d.clone(),
                    None => match suite::load_datasets(&spec, cx.data_base, cx.tokenizer) {
                        Ok(d) => {
                            let d = Arc::new(d);
                            cx.datasets.insert(key, d.clone());
                            d
                        }
                        Err(e) => return step_error(&name, format!("loading datasets: {e:#}")),
                    },
                };
                if datasets.is_empty() {
                    return step_error(&name, "the suite spec lists no datasets");
                }
                let models = [(cx.entry.clone(), cx.model.clone())];
                let progress = &mut *cx.progress;
                let report = match suite::try_run(&models, &datasets, &spec, cx.cancel, &mut |p| progress("suite", p.tokens_done, p.tokens_total)) {
                    Ok(Some(r)) => r,
                    Ok(None) => return None,
                    Err(e) => return step_error(&name, format!("{e:#}")),
                };
                let mut r = StepResult::new(&name, StepStatus::Pass, String::new());
                for row in &report.rows {
                    r.numbers.insert(format!("ce/{}/{}", row.dataset, row.variant), row.ce);
                    r.numbers.insert(format!("acc1/{}/{}", row.dataset, row.variant), row.acc1);
                }
                let want_variant = headline.variant.as_deref().unwrap_or("N64-QAT");
                let want_dataset = headline.dataset.clone().or_else(|| report.datasets.first().map(|d| d.name.clone())).unwrap_or_default();
                let head = report.rows.iter().find(|x| x.dataset == want_dataset && x.variant == want_variant).or_else(|| report.rows.iter().find(|x| x.dataset == want_dataset)).or_else(|| report.rows.first());
                let mut problems = Vec::new();
                if let Some(h) = head {
                    r.numbers.insert("ce".into(), h.ce);
                    r.message = format!("CE {:.4} on {} ({}), {} targets", h.ce, h.dataset, h.variant, h.tokens);
                    if let Some(limit) = max_ce {
                        if !(h.ce <= *limit) {
                            problems.push(format!("headline CE {:.4} above the limit {limit:.4}", h.ce));
                        }
                    }
                }
                for q in &report.qat {
                    let k = q.top_k.map(|k| format!(" k={k}")).unwrap_or_default();
                    r.numbers.insert(format!("qat_delta_pct/{}{k}", q.dataset), q.ppl_delta_pct);
                    if *require_qat_gate && !q.gate_pass {
                        problems.push(format!("QAT gate on {}{k}: PPL {:+.2} % against FP32 (limit {:.1} %)", q.dataset, q.ppl_delta_pct, q.gate_pct));
                    }
                }
                if !problems.is_empty() {
                    r.status = StepStatus::Fail;
                    r.message = format!("{}; {}", r.message, problems.join("; "));
                }
                let _ = write_artifact(cx, "suite.md", &report.to_markdown());
                match write_artifact(cx, "suite.json", &report.to_json()) {
                    Ok(p) => {
                        cx.suite_report = Some(PathBuf::from(&p));
                        r.artifact = Some(p);
                    }
                    Err(e) => return step_error(&name, format!("{e:#}")),
                }
                Some(r)
            }
            StepSpec::Regression { against, threshold } => {
                let Some(mine) = cx.suite_report.clone() else {
                    return Some(StepResult::new(&name, StepStatus::Skipped, "no suite report for this export (put a `suite` step before `regression`)"));
                };
                let Some(reference) = cx.reference(*against) else {
                    return Some(StepResult::new(&name, StepStatus::Skipped, format!("no {against:?} export to compare with").to_lowercase()));
                };
                let Some(theirs) = suite_artifact(reference) else {
                    return Some(StepResult::new(&name, StepStatus::Skipped, format!("{} has no suite report on disk", reference.id)));
                };
                // the two exports have different IDs; compare them as one model over time
                let load = |p: &Path| -> Result<Value> {
                    let mut v: Value = serde_json::from_str(&std::fs::read_to_string(p).with_context(|| format!("reading {}", p.display()))?)?;
                    if let Some(rows) = v.get_mut("rows").and_then(|r| r.as_array_mut()) {
                        for row in rows {
                            row["model_id"] = json!("export");
                        }
                    }
                    Ok(v)
                };
                let report = match (load(&theirs), load(&mine)) {
                    (Ok(a), Ok(b)) => match compare::compare(&a, &b, &CompareSpec { threshold: *threshold, ..Default::default() }) {
                        Ok(r) => r,
                        Err(e) => return step_error(&name, format!("{e:#}")),
                    },
                    (Err(e), _) | (_, Err(e)) => return step_error(&name, format!("{e:#}")),
                };
                let mut r = StepResult::new(&name, StepStatus::Pass, String::new());
                let worst = report.rows.iter().max_by(|x, y| x.delta.total_cmp(&y.delta));
                r.numbers.insert("regression/rows".into(), report.rows.len() as f64);
                r.numbers.insert("regression/regressed_rows".into(), report.rows.iter().filter(|x| x.regressed).count() as f64);
                if let Some(w) = worst {
                    r.numbers.insert("regression/max_delta".into(), w.delta);
                    r.message = format!("against {}: largest CE change {:+.4} nats on {} ({}), threshold {threshold}", reference.id, w.delta, w.dataset, w.variant);
                } else {
                    r.status = StepStatus::Skipped;
                    r.message = format!("against {}: the two suite reports share no row", reference.id);
                }
                if report.regressed {
                    r.status = StepStatus::Fail;
                }
                r.artifact = write_artifact(cx, "regression.json", &report.to_json()).ok();
                Some(r)
            }
            StepSpec::ChatGates { spec } => {
                let Some(tok) = cx.tokenizer else {
                    return Some(StepResult::new(&name, StepStatus::Skipped, "no tokenizer configured"));
                };
                if tok.vocab_size() != cx.model.cfg.vocab_size {
                    return Some(StepResult::new(&name, StepStatus::Skipped, format!("the tokenizer has {} tokens, the model {}", tok.vocab_size(), cx.model.cfg.vocab_size)));
                }
                let progress = &mut *cx.progress;
                let report = match gates::run(Some(cx.model), tok, spec, cx.cancel, &mut |p| progress("chat_gates", p.done, p.total)) {
                    Ok(r) => r,
                    Err(e) => return step_error(&name, e),
                };
                if report.cancelled {
                    return None;
                }
                let mut r = StepResult::new(&name, if report.passed { StepStatus::Pass } else { StepStatus::Fail }, String::new());
                r.numbers.insert("gates/tag_syntax_pct".into(), report.tag_syntax_pct);
                r.numbers.insert("gates/mood_first_pct".into(), report.mood_first_pct);
                r.numbers.insert("gates/slop_hits".into(), report.slop_hits as f64);
                r.numbers.insert("gates/repeat_loops".into(), report.repeat_loops as f64);
                r.numbers.insert("gates/role_token_replies".into(), report.role_token_replies as f64);
                r.numbers.insert("gates/cap_hits".into(), report.cap_hits as f64);
                r.numbers.insert("gates/leaked_replies".into(), report.cartridge.leaked_replies as f64);
                r.numbers.insert("gates/rollouts".into(), report.rollouts as f64);
                let failed: Vec<String> = report.verdicts.iter().filter(|v| v.pass == Some(false)).map(|v| format!("{} ({} {:.2})", v.gate, v.metric, v.value)).collect();
                r.message = if failed.is_empty() {
                    format!("{} rollouts: tag syntax {:.1} %, mood-first {:.1} %", report.rollouts, report.tag_syntax_pct, report.mood_first_pct)
                } else {
                    format!("{} rollouts; failed: {}", report.rollouts, failed.join(", "))
                };
                r.artifact = write_artifact(cx, "gates.json", &report.to_json()).ok();
                Some(r)
            }
            StepSpec::Diff { against, behaviour, synthetic_docs, max_levels_changed_pct, max_kl } => {
                let Some(reference) = cx.reference(*against) else {
                    return Some(StepResult::new(&name, StepStatus::Skipped, format!("no {against:?} export to compare with").to_lowercase()));
                };
                let ref_dir = PathBuf::from(&reference.dir);
                if !ref_dir.join("model.safetensors").is_file() {
                    return Some(StepResult::new(&name, StepStatus::Skipped, format!("{} is no longer on disk", reference.dir)));
                }
                let mut spec = DiffSpec::new(reference.dir.clone(), vec![cx.entry.dir.display().to_string()]);
                spec.behaviour = behaviour.clone().or_else(|| (*synthetic_docs > 0).then(|| BehaviourSpec::new(modeldiff::synthetic_probe(cx.model.cfg.vocab_size, *synthetic_docs, 64, 0))));
                let progress = &mut *cx.progress;
                // the export under test is already loaded: the diff uses that model and
                // loads only the reference
                let loaded = [(cx.entry.dir.clone(), cx.model.clone())];
                let report = match modeldiff::run_with(&spec, &loaded, cx.cancel, &mut |p| progress("diff", p.done, p.total)) {
                    Ok(Some(r)) => r,
                    Ok(None) => return None,
                    Err(e) => return step_error(&name, format!("{e:#}")),
                };
                let Some(pair) = report.pairs.first() else { return step_error(&name, "empty diff") };
                let mut r = StepResult::new(&name, StepStatus::Pass, String::new());
                r.numbers.insert("diff/total_rel_l2".into(), pair.total_rel_l2);
                r.numbers.insert("diff/tensors_changed".into(), pair.tensors.iter().filter(|t| t.delta.changed > 0).count() as f64);
                r.numbers.insert("diff/config_changes".into(), pair.config.len() as f64);
                r.numbers.insert("diff/levels_changed_pct".into(), pair.quant.levels_changed_pct);
                let mut problems = Vec::new();
                let mut msg = format!("against {}: relative L2 change {:.3e}, {:.3} % of quantized weights changed level", reference.id, pair.total_rel_l2, pair.quant.levels_changed_pct);
                if let Some(limit) = max_levels_changed_pct {
                    if pair.quant.levels_changed_pct > *limit {
                        problems.push(format!("levels changed above {limit} %"));
                    }
                }
                if let Some(b) = &pair.behaviour {
                    r.numbers.insert("diff/kl".into(), b.kl_ab);
                    r.numbers.insert("diff/top1_agree_pct".into(), b.top1_agree_pct);
                    msg.push_str(&format!(", KL {:.4} nats, same argmax {:.1} %", b.kl_ab, b.top1_agree_pct));
                    if let Some(site) = b.residual.as_ref().and_then(|x| x.first_divergent.as_ref()) {
                        msg.push_str(&format!(", diverging from {site}"));
                    }
                    if let Some(limit) = max_kl {
                        if b.kl_ab > *limit {
                            problems.push(format!("KL above {limit}"));
                        }
                    }
                }
                if !problems.is_empty() {
                    r.status = StepStatus::Fail;
                    msg = format!("{msg}; {}", problems.join("; "));
                }
                r.message = msg;
                r.artifact = write_artifact(cx, "diff.json", &report.to_json()).ok();
                Some(r)
            }
        }
    }
}

// ---- what the watcher keeps in memory ------------------------------------------------------

/// What the watcher keeps in memory while it runs its steps on one export. It loads
/// exports itself, one at a time, not through the ops layer's model cache, so this is
/// memory of its own, on top of any copy of the same model a caller has loaded. From
/// `config.json`, the safetensors headers and the file sizes; no weight is read.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct WatchCost {
    /// The export the numbers are for. `None`: there was no export to look at.
    pub export: Option<String>,
    /// The loaded export under test: both weight sets.
    pub model_bytes: u64,
    /// Its weight file while the loader reads it.
    pub file_bytes: u64,
    /// Sessions the steps run at a time: one for `verify` and `chat_gates`, one per worker
    /// thread for `suite`.
    pub sessions: usize,
    /// One of them.
    pub session_bytes: u64,
    /// Worker threads at most (the `suite` step's; 1 otherwise).
    pub threads: usize,
    /// The `diff` step: the reference export as `modeldiff` reads and loads it, the file of
    /// the export under test (its loaded model is the watcher's), and the probe sessions.
    /// `None` without a `diff` step, and when there is nothing to compare with.
    pub diff: Option<modeldiff::DiffCost>,
}

impl WatchCost {
    pub fn total_bytes(&self) -> u64 {
        self.model_bytes + self.file_bytes + self.sessions as u64 * self.session_bytes + self.diff.as_ref().map(|d| d.total_bytes()).unwrap_or(0)
    }
}

/// Worker threads the steps run at most: the `suite` step's (0 there means one per core),
/// 1 otherwise. Known from the spec alone.
pub fn step_threads(steps: &[StepSpec]) -> usize {
    step_needs(steps).1
}

/// (sessions at a time, worker threads, the flags of the costliest `diff` step).
fn step_needs(steps: &[StepSpec]) -> (usize, usize, Option<DiffSpec>) {
    let (mut sessions, mut threads) = (0usize, 1usize);
    let mut diff: Option<DiffSpec> = None;
    for step in steps {
        match step {
            StepSpec::Verify { .. } | StepSpec::ChatGates { .. } => sessions = sessions.max(1),
            StepSpec::Suite { spec, .. } => {
                let t = if spec.threads > 0 { spec.threads } else { std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1) };
                sessions = sessions.max(t);
                threads = threads.max(t);
            }
            StepSpec::Regression { .. } => {}
            StepSpec::Diff { behaviour, synthetic_docs, .. } => {
                // with a behavioural probe when any diff step has one
                let d = diff.get_or_insert_with(|| DiffSpec::new("", Vec::new()));
                if behaviour.is_some() || *synthetic_docs > 0 {
                    d.behaviour = Some(BehaviourSpec::new(Vec::new()));
                }
            }
        }
    }
    (sessions, threads, diff)
}

/// What the watcher holds while it runs `steps` on the export in `dir`. `references` are
/// the exports a `diff` step may compare it with (the costliest is counted; with none, the
/// step is skipped and holds nothing). `None` when the export's files cannot be read.
pub fn export_cost(steps: &[StepSpec], dir: &Path, references: &[PathBuf]) -> Option<WatchCost> {
    let est = crate::resources::estimate_model(dir).ok()?;
    let (sessions, threads, diff) = step_needs(steps);
    let session_bytes = registry::inspect_dir(dir, None).cfg.map(|cfg| crate::resources::estimate_session(&cfg, cfg.seq_len.max(1)).total_bytes).unwrap_or(0);
    let diff = diff.as_ref().and_then(|d| {
        let reference = references.iter().filter_map(|r| modeldiff::export_cost(r, d, false)).max_by_key(|c| c.held_bytes() + c.open_bytes)?;
        // the watcher hands its loaded model in: the diff keeps the file of this export only
        let other = modeldiff::export_cost(dir, d, true);
        let open_bytes = reference.open_bytes + other.as_ref().map(|o| o.open_bytes).unwrap_or(0);
        Some(modeldiff::DiffCost { base: Some(reference), other, open_bytes })
    });
    Some(WatchCost { export: Some(est.id), model_bytes: est.resident_bytes, file_bytes: est.file_bytes, sessions, session_bytes, threads, diff })
}

/// What a watcher running `spec` would hold for the costliest export it can see now: the
/// watched directories and the baseline, with those and the exports the ledger names as
/// references of a `diff` step (an export counts as a reference for itself: the next export
/// of its size will be compared with it). A preview: the watcher itself asks export by
/// export (`run_admitted`), with the reference it will really use, so the first export of
/// a run, which has nothing to be compared with, asks for less than this.
pub fn cost(spec: &WatchSpec) -> WatchCost {
    let dirs: Vec<PathBuf> = spec.dirs.iter().map(|d| registry::expand_home(d)).collect();
    let mut exports = discover(&dirs);
    if let Some(b) = &spec.baseline {
        let b = registry::expand_home(b);
        if !exports.contains(&b) {
            exports.push(b);
        }
    }
    let mut references = exports.clone();
    if let Ok((records, _)) = read_ledger(&registry::expand_home(&spec.ledger)) {
        for r in records {
            let dir = PathBuf::from(&r.dir);
            if !references.contains(&dir) {
                references.push(dir);
            }
        }
    }
    exports
        .iter()
        .filter_map(|dir| export_cost(&spec.steps, dir, &references))
        .max_by_key(|c| c.total_bytes())
        .unwrap_or(WatchCost { threads: step_threads(&spec.steps), ..Default::default() })
}

/// Asked by `run_admitted` before an export is loaded, with what the watcher will hold for
/// it. `Ok(hold)`: go ahead; `hold` is dropped when the export's steps have ended (the ops
/// layer puts its memory-governor reservations in it). `Err`: the export is not loaded.
pub type Admit<'a> = dyn FnMut(&WatchCost) -> Result<Box<dyn std::any::Any>> + 'a;

// ---- trends ------------------------------------------------------------------------------

fn lower_is_better(metric: &str) -> bool {
    !(metric.starts_with("acc1") || metric.contains("tag_syntax_pct") || metric.contains("mood_first_pct") || metric.contains("top1_agree_pct") || metric.ends_with("/rollouts") || metric.ends_with("/rows"))
}

/// Trends over a ledger: one point per export (its latest record), in arrival order.
pub fn trends(records: &[Record]) -> Trends {
    // latest record per key, at the position of its first appearance
    let mut order: Vec<&str> = Vec::new();
    let mut latest: HashMap<&str, &Record> = HashMap::new();
    for r in records {
        if latest.insert(r.key.as_str(), r).is_none() {
            order.push(r.key.as_str());
        }
    }
    let recs: Vec<&Record> = order.iter().map(|k| latest[k]).collect();
    let mut t = Trends { exports: recs.len(), ..Default::default() };
    let mut names: Vec<&String> = recs.iter().flat_map(|r| r.metrics.keys()).collect();
    names.sort();
    names.dedup();
    for r in &recs {
        match r.status {
            Status::Pass => t.passed += 1,
            Status::Fail => t.failed.push(r.id.clone()),
            Status::Error => t.errors.push(r.id.clone()),
        }
        if r.steps.iter().any(|s| s.step == "regression" && s.status == StepStatus::Fail) {
            t.regressions.push(r.id.clone());
        }
    }
    for name in names {
        let lower = lower_is_better(name);
        let points: Vec<TrendPoint> = recs.iter().filter_map(|r| r.metrics.get(name).filter(|v| v.is_finite()).map(|&value| TrendPoint { id: r.id.clone(), seq: r.seq, value })).collect();
        let Some(last) = points.last().cloned() else { continue };
        let better = |a: f64, b: f64| if lower { a < b } else { a > b };
        let best = points.iter().fold(points[0].clone(), |best, p| if better(p.value, best.value) { p.clone() } else { best });
        let worse_than_previous = points.windows(2).filter(|w| better(w[0].value, w[1].value) && (w[0].value - w[1].value).abs() > 1e-9).map(|w| w[1].id.clone()).collect();
        t.metrics.push(Trend { metric: name.clone(), better: if lower { "lower" } else { "higher" }.into(), points, best, last, worse_than_previous });
    }
    t
}

// ---- the watcher -------------------------------------------------------------------------

/// How one export came out of `Runner::process`.
enum Processed {
    Done(Record),
    Cancelled,
    /// The admission hook said no: nothing was loaded and nothing recorded.
    Refused(anyhow::Error),
}

struct Runner<'a> {
    steps: &'a [Box<dyn GateStep + 'a>],
    /// The steps as the spec has them and the admission hook, when the run is admitted
    /// export by export (`run_admitted`).
    admit: Option<(&'a [StepSpec], &'a mut Admit<'a>)>,
    ledger: PathBuf,
    artifacts: PathBuf,
    records: Vec<Record>,
    tokenizer: Option<Tokenizer>,
    data_base: Option<PathBuf>,
    datasets: HashMap<String, Arc<Vec<Dataset>>>,
    cancel: &'a AtomicBool,
}

fn safe_name(id: &str) -> String {
    let s: String = id.chars().map(|c| if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') { c } else { '_' }).collect();
    if s.is_empty() {
        "export".into()
    } else {
        s
    }
}

impl Runner<'_> {
    fn identity(dir: &Path) -> Result<(String, String, u64, String)> {
        // streamed (`hash::hash_file`): the watcher hashes every export it sees, before it
        // is known whether the export will be loaded at all
        let hash = |name: &str| {
            let path = dir.join(name);
            crate::hash::hash_file(&path).with_context(|| format!("reading {}", path.display()))
        };
        let crate::hash::FileHash { sha256: w, bytes } = hash("model.safetensors")?;
        let c = hash("config.json")?.sha256;
        Ok((format!("{}#{}{}", dir.display(), &w[..16], &c[..8]), w, bytes, c))
    }

    /// Runs every step on one export and appends its record.
    fn process(&mut self, dir: &Path, role: &str, progress: &mut dyn FnMut(WatchProgress)) -> Result<Processed> {
        let t0 = Instant::now();
        let (key, weights_sha256, weights_bytes, config_sha256) = Self::identity(dir)?;
        let entry = registry::inspect_dir(dir, None);
        let seq = self.records.len() + 1;
        let dir_name = dir.file_name().map(|n| n.to_string_lossy().into_owned()).filter(|n| !n.is_empty()).unwrap_or_else(|| entry.id.clone());
        let artifacts = self.artifacts.join(format!("{seq:04}-{}", safe_name(&dir_name)));
        let previous_idx = self.records.iter().rposition(|r| r.key != key && r.status != Status::Error);
        let baseline_idx = self.records.iter().rposition(|r| r.role == "baseline" && r.key != key);
        let mut steps_out = Vec::new();
        let mut hard_error = None;
        if let Support::Unsupported(why) = &entry.support {
            hard_error = Some(format!("unsupported export: {why}"));
        }
        // ask before anything is loaded: the export itself and, for a `diff` step, the
        // reference it will be compared with. Held until the steps have ended.
        let mut _admitted = None;
        if let (None, Some((spec_steps, admit))) = (&hard_error, self.admit.as_mut()) {
            let references: Vec<PathBuf> = [previous_idx, baseline_idx].into_iter().flatten().map(|i| PathBuf::from(&self.records[i].dir)).collect();
            if let Some(cost) = export_cost(spec_steps, dir, &references) {
                match admit(&cost) {
                    Ok(hold) => _admitted = Some(hold),
                    Err(e) => return Ok(Processed::Refused(e)),
                }
            }
        }
        let model = if hard_error.is_none() {
            match Model::load(dir) {
                Ok(m) => Some(Arc::new(m)),
                Err(e) => {
                    hard_error = Some(format!("the engine could not load it: {e:#}"));
                    None
                }
            }
        } else {
            None
        };
        if let Some(model) = &model {
            let id = dir_name.clone();
            let mut cx = StepCx {
                entry: &entry,
                model,
                artifacts: &artifacts,
                previous: previous_idx.map(|i| &self.records[i]),
                baseline: baseline_idx.map(|i| &self.records[i]),
                tokenizer: self.tokenizer.as_ref(),
                data_base: self.data_base.as_deref(),
                datasets: &mut self.datasets,
                suite_report: None,
                cancel: self.cancel,
                progress: &mut |step, done, total| progress(WatchProgress { export: id.clone(), step: step.to_string(), done, total }),
            };
            for step in self.steps {
                if self.cancel.load(Ordering::Relaxed) {
                    return Ok(Processed::Cancelled);
                }
                match step.run(&mut cx) {
                    Some(r) => steps_out.push(r),
                    None => return Ok(Processed::Cancelled),
                }
            }
        }
        if let Some(e) = hard_error {
            steps_out.push(StepResult::new("load", StepStatus::Error, e));
        }
        let status = if steps_out.iter().any(|s| s.status == StepStatus::Error) {
            Status::Error
        } else if steps_out.iter().any(|s| s.status == StepStatus::Fail) {
            Status::Fail
        } else {
            Status::Pass
        };
        let mut metrics = BTreeMap::new();
        for s in &steps_out {
            metrics.extend(s.numbers.iter().map(|(k, v)| (k.clone(), *v)));
        }
        let record = Record {
            schema: RECORD_SCHEMA.into(),
            key,
            id: dir_name,
            model_id: entry.id.clone(),
            dir: dir.display().to_string(),
            role: role.to_string(),
            seq,
            weights_sha256,
            weights_bytes,
            config_sha256,
            seen_utc: crate::eval::utc_now().0,
            status,
            steps: steps_out,
            metrics,
            previous: previous_idx.map(|i| self.records[i].key.clone()),
            artifacts: Some(artifacts.display().to_string()),
            seconds: t0.elapsed().as_secs_f64(),
            tool: format!("lain-eval-tui {}", env!("CARGO_PKG_VERSION")),
        };
        write_atomic(&artifacts.join("record.json"), serde_json::to_string_pretty(&record)?.as_bytes())?;
        self.records.push(record.clone());
        write_ledger(&self.ledger, &self.records)?;
        Ok(Processed::Done(record))
    }
}

/// Runs the watcher with the steps of the spec.
pub fn run(spec: &WatchSpec, cancel: &AtomicBool, progress: &mut dyn FnMut(WatchProgress)) -> Result<WatchReport> {
    let steps: Vec<Box<dyn GateStep>> = spec.steps.iter().cloned().map(|s| Box::new(s) as Box<dyn GateStep>).collect();
    run_inner(spec, &steps, None, cancel, progress)
}

/// As `run`, asking `admit` before each export is loaded (see `Admit`), with what the
/// watcher will hold for it (`export_cost`, against the reference its `diff` step will
/// use). When `admit` says no:
///
/// * the baseline, or any export of a `once` run: the run ends with that error (what was
///   processed before is in the ledger);
/// * otherwise the export waits: it is listed under `pending` with the reason and asked
///   for again at the next poll. Exports are evaluated in arrival order, so the ones
///   after it wait too.
pub fn run_admitted(spec: &WatchSpec, cancel: &AtomicBool, progress: &mut dyn FnMut(WatchProgress), admit: &mut Admit<'_>) -> Result<WatchReport> {
    let steps: Vec<Box<dyn GateStep>> = spec.steps.iter().cloned().map(|s| Box::new(s) as Box<dyn GateStep>).collect();
    run_inner(spec, &steps, Some((&spec.steps, admit)), cancel, progress)
}

/// Runs the watcher with caller-supplied gate steps (`spec.steps` is ignored).
pub fn run_with(spec: &WatchSpec, steps: &[Box<dyn GateStep + '_>], cancel: &AtomicBool, progress: &mut dyn FnMut(WatchProgress)) -> Result<WatchReport> {
    run_inner(spec, steps, None, cancel, progress)
}

fn run_inner<'a>(spec: &WatchSpec, steps: &'a [Box<dyn GateStep + 'a>], admit: Option<(&'a [StepSpec], &'a mut Admit<'a>)>, cancel: &'a AtomicBool, progress: &mut dyn FnMut(WatchProgress)) -> Result<WatchReport> {
    let t0 = Instant::now();
    if spec.dirs.is_empty() {
        bail!("no directories to watch");
    }
    let ledger = registry::expand_home(&spec.ledger);
    let artifacts = spec.artifacts_dir.as_deref().map(registry::expand_home).unwrap_or_else(|| ledger.with_extension("artifacts"));
    let (records, bad_ledger_lines) = read_ledger(&ledger)?;
    let tokenizer = match &spec.tokenizer {
        Some(p) => Some(Tokenizer::load(&registry::expand_home(p))?),
        None => None,
    };
    let dirs: Vec<PathBuf> = spec.dirs.iter().map(|d| registry::expand_home(d)).collect();
    let baseline_dir = spec.baseline.as_deref().map(registry::expand_home);
    let settle = Duration::from_millis(spec.settle_ms);
    let mut runner = Runner { steps, admit, ledger: ledger.clone(), artifacts: artifacts.clone(), records, tokenizer, data_base: spec.data_base.as_deref().map(registry::expand_home), datasets: HashMap::new(), cancel };
    let mut processed = Vec::new();
    let mut pending: Vec<PendingExport> = Vec::new();
    let mut known: HashSet<String> = HashSet::new();
    let mut forced: HashSet<String> = HashSet::new();
    // (len, mtime) of the weights at the time a directory's key was computed
    let mut seen: HashMap<PathBuf, (u64, Option<SystemTime>, String)> = HashMap::new();
    let mut cancelled = false;
    let mut polls = 0usize;

    // the baseline first, so the first export already has something to compare with
    if let Some(b) = &baseline_dir {
        match readiness(b, settle, SystemTime::now()) {
            Readiness::Ready => {
                let key = Runner::identity(b)?.0;
                if !runner.records.iter().any(|r| r.key == key) {
                    match runner.process(b, "baseline", progress)? {
                        Processed::Done(r) => processed.push(r),
                        Processed::Cancelled => cancelled = true,
                        // nothing can be compared without it
                        Processed::Refused(e) => return Err(e),
                    }
                }
            }
            Readiness::Pending(why) => bail!("baseline {} is not a complete export: {why}", b.display()),
        }
    }

    'outer: while !cancelled {
        polls += 1;
        pending.clear();
        let now = SystemTime::now();
        let mut ready: Vec<(Option<SystemTime>, PathBuf)> = Vec::new();
        for dir in discover(&dirs) {
            if baseline_dir.as_deref() == Some(dir.as_path()) {
                continue;
            }
            match readiness(&dir, settle, now) {
                Readiness::Ready => ready.push((arrival(&dir), dir)),
                Readiness::Pending(reason) => pending.push(PendingExport { dir: dir.display().to_string(), reason }),
            }
        }
        // arrival order: when the directory appeared here, then by path
        ready.sort();
        for (_, dir) in ready {
            if cancel.load(Ordering::Relaxed) {
                cancelled = true;
                break 'outer;
            }
            let meta = std::fs::metadata(dir.join("model.safetensors")).ok();
            let (len, mtime) = (meta.as_ref().map(|m| m.len()).unwrap_or(0), meta.and_then(|m| m.modified().ok()));
            let key = match seen.get(&dir) {
                Some((l, m, k)) if *l == len && *m == mtime => k.clone(),
                _ => {
                    let k = Runner::identity(&dir)?.0;
                    seen.insert(dir.clone(), (len, mtime, k.clone()));
                    k
                }
            };
            let in_ledger = runner.records.iter().any(|r| r.key == key);
            if in_ledger && !(spec.force && !forced.contains(&key)) {
                known.insert(key);
                continue;
            }
            forced.insert(key.clone());
            match runner.process(&dir, "export", progress)? {
                Processed::Done(r) => processed.push(r),
                Processed::Cancelled => {
                    cancelled = true;
                    break 'outer;
                }
                Processed::Refused(e) if spec.once => return Err(e),
                Processed::Refused(e) => {
                    // it waits, and so do the exports after it: asked again at the next poll
                    forced.remove(&key);
                    progress(WatchProgress { export: dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(), step: "waiting for memory".into(), done: 0, total: 1 });
                    pending.push(PendingExport { dir: dir.display().to_string(), reason: format!("waiting for memory: {e}") });
                    break;
                }
            }
            if spec.max_exports.map(|m| processed.len() >= m).unwrap_or(false) {
                break 'outer;
            }
        }
        if spec.once {
            break;
        }
        let until = Instant::now() + Duration::from_millis(spec.poll_ms);
        while Instant::now() < until {
            if cancel.load(Ordering::Relaxed) {
                cancelled = true;
                break 'outer;
            }
            std::thread::sleep(Duration::from_millis(20.min(spec.poll_ms.max(1))));
        }
    }
    cancelled |= cancel.load(Ordering::Relaxed) && !spec.once;
    Ok(WatchReport {
        schema: SCHEMA.into(),
        tool: format!("lain-eval-tui {}", env!("CARGO_PKG_VERSION")),
        generated_utc: crate::eval::utc_now().0,
        ledger: ledger.display().to_string(),
        artifacts_dir: artifacts.display().to_string(),
        processed,
        already_known: known.len(),
        pending,
        bad_ledger_lines,
        polls,
        cancelled,
        trends: trends(&runner.records),
        seconds: t0.elapsed().as_secs_f64(),
    })
}

/// Trends of a ledger file.
pub fn summarize(ledger: &Path) -> Result<Trends> {
    Ok(trends(&read_ledger(ledger)?.0))
}

impl WatchReport {
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".into())
    }

    pub fn to_markdown(&self) -> String {
        let mut s = format!("# Checkpoint watch\n\nLedger `{}`: {} exports, {} passed, {} failed, {} errors.\n", self.ledger, self.trends.exports, self.trends.passed, self.trends.failed.len(), self.trends.errors.len());
        if !self.trends.regressions.is_empty() {
            s.push_str(&format!("\nRegressions: {}.\n", self.trends.regressions.join(", ")));
        }
        if !self.processed.is_empty() {
            s.push_str("\n| export | status | steps |\n|---|---|---|\n");
            for r in &self.processed {
                let steps: Vec<String> = r.steps.iter().map(|x| format!("{} {:?}", x.step, x.status).to_lowercase()).collect();
                s.push_str(&format!("| {} | {:?} | {} |\n", r.id, r.status, steps.join(", ")));
            }
        }
        for p in &self.pending {
            s.push_str(&format!("\n- pending `{}`: {}\n", p.dir, p.reason));
        }
        if let Some(t) = self.trends.metrics.iter().find(|t| t.metric == "ce") {
            s.push_str(&format!("\nHeadline CE: last {:.4} ({}), best {:.4} ({}).\n", t.last.value, t.last.id, t.best.value, t.best.id));
        }
        s
    }
}
