//! Eval suite v2: models x variants x datasets, scored on several threads, with bootstrap
//! intervals, the signed QAT delta and paired model comparisons.
//!
//! A work unit is one document under one variant. Each worker owns a `Session` over the
//! shared model; results are merged in document order, so a report is the same for one
//! thread and for many (timing fields aside).

use super::data::{Dataset, DatasetSpec};
use super::score::{score_doc, scored_targets, DocScore, Mask, BUCKETS};
use super::stats::{bootstrap_ratio, paired_bootstrap, BootstrapSpec, PairedDelta};
use super::{default_variants, utc_now, Variant};
use crate::model::{Model, QuantMode, Session, Stats};
use crate::registry::Entry;
use crate::sample::Sampler;
use crate::tok::Tokenizer;
use anyhow::{anyhow, bail, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::Arc;
use std::time::Instant;

pub const SCHEMA: &str = "lain-eval/suite/v2";

/// `{"quant": "fp32" | "n64", "top_k": 2}`; `top_k` only for MoE models.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VariantSpec {
    pub quant: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<usize>,
}

impl VariantSpec {
    pub fn to_variant(&self) -> Result<Variant> {
        let quant = crate::variant::parse_quant(&self.quant, crate::variant::Accept::AnyCase).map_err(|e| anyhow!(e))?;
        Ok(Variant { quant, top_k: self.top_k })
    }
}

fn d_mask() -> Mask {
    Mask::All
}
fn d_one() -> f64 {
    1.0
}
fn d_gate() -> f64 {
    3.0
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Gates {
    /// G-QAT of `eval_lain.py`: `ppl_n64 <= ppl_fp32 * (1 + pct / 100)`.
    #[serde(default = "d_gate")]
    pub qat_ppl_delta_pct: f64,
}

impl Default for Gates {
    fn default() -> Self {
        Self { qat_ppl_delta_pct: d_gate() }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SuiteSpec {
    /// Where the datasets come from (`load_datasets`). May be empty when the caller passes
    /// datasets it built itself.
    #[serde(default)]
    pub datasets: Vec<DatasetSpec>,
    /// `None`: each model's default variants (FP32, N64-QAT, and N64-QAT at k=2 / k=4 for a
    /// MoE). A `top_k` variant is skipped for a model that is not a MoE.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variants: Option<Vec<VariantSpec>>,
    /// The targets the headline `ce` of a row is taken over. Both the all-token and the
    /// Lain-turn CE are always reported.
    #[serde(default = "d_mask")]
    pub mask: Mask,
    /// Weight of action-token targets (IDs 10..=24) in the Lain-turn CE. SFT trains with
    /// 1.5; `eval_lain.py` evaluates with 1.0.
    #[serde(default = "d_one")]
    pub action_weight: f64,
    /// Worker threads; 0 = one per available core.
    #[serde(default)]
    pub threads: usize,
    #[serde(default)]
    pub bootstrap: BootstrapSpec,
    #[serde(default)]
    pub gates: Gates,
    /// Keep per-document sums in the report, so two report files can be compared with a
    /// paired test later.
    #[serde(default)]
    pub keep_per_doc: bool,
}

impl Default for SuiteSpec {
    fn default() -> Self {
        Self { datasets: Vec::new(), variants: None, mask: Mask::All, action_weight: 1.0, threads: 0, bootstrap: BootstrapSpec::default(), gates: Gates::default(), keep_per_doc: false }
    }
}

/// Loads every dataset of a spec. `base` is the models root.
pub fn load_datasets(spec: &SuiteSpec, base: Option<&Path>, tok: Option<&Tokenizer>) -> Result<Vec<Dataset>> {
    spec.datasets.iter().map(|d| super::data::load(d, base, tok)).collect()
}

#[derive(Debug, Clone)]
pub struct SuiteProgress {
    pub model_id: String,
    pub variant: String,
    pub dataset: String,
    pub docs_done: usize,
    pub docs_total: usize,
    /// Scored targets over the whole run.
    pub tokens_done: usize,
    pub tokens_total: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bucket {
    pub ce: Option<f64>,
    pub tokens: u64,
}

/// `eval_lain_val_ce` buckets. `total` is the all-token CE.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Buckets {
    pub total: f64,
    pub plain: Bucket,
    pub post_special: Bucket,
    pub special: Bucket,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DatasetInfo {
    pub name: String,
    pub kind: String,
    pub source: String,
    pub long_docs: super::data::LongDocs,
    pub docs: usize,
    pub tokens: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SuiteRow {
    pub model_id: String,
    pub display_name: String,
    pub family: String,
    /// `FP32`, `N64-QAT`, `N64-QAT k=2`: the labels of the v1 report.
    pub variant: String,
    pub quant: String,
    /// MoE experts active per token in this run (`null` for dense models).
    pub top_k: Option<usize>,
    pub dataset: String,
    /// Mean NLL in nats over the masked targets (`spec.mask`).
    pub ce: f64,
    /// Bootstrap interval for `ce`, resampling documents.
    pub ci95: [f64; 2],
    pub ppl: f64,
    /// Bits per byte of the scored text, from real byte counts (`null` without them).
    pub bpb: Option<f64>,
    /// Share of all scored targets that were the model's argmax.
    pub acc1: f64,
    /// Targets behind `ce`.
    pub tokens: u64,
    pub docs: usize,
    pub windows: u64,
    /// All-token CE and the number of scored targets.
    pub all_ce: f64,
    pub all_tokens: u64,
    /// Lain-turn CE (`sum(w * nll) / sum(w)`); `null` when the dataset has no Lain turn.
    pub lain_ce: Option<f64>,
    pub lain_tokens: u64,
    pub buckets: Buckets,
    pub relu2_active_pct: Option<f64>,
    pub relu2_active_pct_by_layer: Vec<Option<f64>>,
    pub block_active_pct: Option<f64>,
    pub expert_load: Option<Vec<u64>>,
    pub expert_share_min: Option<f64>,
    pub expert_share_max: Option<f64>,
    pub n64_tps: Option<f64>,
    pub rdram_mb: Option<f64>,
    /// The model's training-time `val_ce` from its metadata, for reference.
    pub train_val_ce: Option<f64>,
    /// `[numerator, denominator]` of `ce` per document (`spec.keep_per_doc`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_doc: Option<Vec<[f64; 2]>>,
    /// Timing: scoring rate on this machine, all threads together.
    pub mac_tps: f64,
    pub seconds: f64,
}

/// The G-QAT comparison of one model on one dataset: N64-QAT against FP32.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QatDelta {
    pub model_id: String,
    pub dataset: String,
    pub top_k: Option<usize>,
    pub ppl_fp32: f64,
    pub ppl_n64: f64,
    /// Signed: `100 * (ppl_n64 - ppl_fp32) / ppl_fp32`.
    pub ppl_delta_pct: f64,
    pub gate_pct: f64,
    pub gate_pass: bool,
    /// `ce_n64 - ce_fp32` with a paired bootstrap interval over documents.
    pub ce_delta: PairedDelta,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Two models on the same documents under the same variant.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelPair {
    pub dataset: String,
    pub variant: String,
    pub a: String,
    pub b: String,
    /// `ce(b) - ce(a)`: negative means `b` is better.
    pub ce_delta: PairedDelta,
    /// `a`, `b` or `none` (the interval includes zero).
    pub better: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SuiteReport {
    pub schema: String,
    pub tool: String,
    pub generated_utc: String,
    pub spec: SuiteSpec,
    pub datasets: Vec<DatasetInfo>,
    pub rows: Vec<SuiteRow>,
    pub qat: Vec<QatDelta>,
    pub model_pairs: Vec<ModelPair>,
    pub method: Vec<String>,
    /// Timing.
    pub threads: usize,
    pub seconds: f64,
}

fn threads_for(spec: &SuiteSpec) -> usize {
    if spec.threads > 0 {
        spec.threads
    } else {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
    }
}

/// Scores every document of one dataset under one variant, in parallel. `None` when cancelled.
fn score_dataset(model: &Arc<Model>, variant: Variant, ds: &Dataset, action_weight: f64, threads: usize, cancel: &AtomicBool, mut on_doc: impl FnMut(usize, usize)) -> Option<Vec<DocScore>> {
    let n = ds.docs.len();
    let cap = model.capacity();
    let next = AtomicUsize::new(0);
    let mut out: Vec<Option<DocScore>> = (0..n).map(|_| None).collect();
    let workers = threads.clamp(1, n.max(1));
    let (tx, rx) = mpsc::channel::<(usize, Option<DocScore>)>();
    std::thread::scope(|scope| {
        for _ in 0..workers {
            let tx = tx.clone();
            let next = &next;
            scope.spawn(move || {
                let mut session = Session::new(model.clone(), variant.quant);
                if let Some(k) = variant.top_k {
                    session.set_top_k(k);
                }
                let mut sampler = Sampler::default();
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= n || cancel.load(Ordering::Relaxed) {
                        break;
                    }
                    let r = score_doc(&mut session, &mut sampler, &ds.docs[i], ds.long_docs, action_weight, cancel);
                    let stop = r.is_none();
                    if tx.send((i, r)).is_err() || stop {
                        break;
                    }
                }
            });
        }
        drop(tx);
        let mut done = 0;
        for (i, r) in rx {
            if let Some(score) = r {
                done += 1;
                on_doc(done, scored_targets(ds.docs[i].tokens.len(), cap, ds.long_docs));
                out[i] = Some(score);
            }
        }
    });
    if cancel.load(Ordering::Relaxed) || out.iter().any(|o| o.is_none()) {
        return None;
    }
    Some(out.into_iter().map(|o| o.unwrap()).collect())
}

struct Scored {
    row: SuiteRow,
    /// `(numerator, denominator)` of the headline CE per document.
    per_doc: Vec<(f64, f64)>,
    quant: QuantMode,
    requested_top_k: Option<usize>,
}

fn aggregate(entry: &Entry, model: &Model, variant: Variant, ds: &Dataset, scores: &[DocScore], spec: &SuiteSpec, seconds: f64) -> Scored {
    let mut stats = Stats::default();
    let (mut nll, mut tokens, mut lain_nll, mut lain_w, mut lain_tokens, mut top1, mut windows) = (0f64, 0u64, 0f64, 0f64, 0u64, 0u64, 0u64);
    let (mut b_nll, mut b_n) = ([0f64; 3], [0u64; 3]);
    let mut bytes: Option<u64> = Some(0);
    let mut per_doc = Vec::with_capacity(scores.len());
    for s in scores {
        nll += s.nll;
        tokens += s.tokens;
        lain_nll += s.lain_nll;
        lain_w += s.lain_weight;
        lain_tokens += s.lain_tokens;
        top1 += s.top1;
        windows += s.windows as u64;
        for k in 0..3 {
            b_nll[k] += s.bucket_nll[k];
            b_n[k] += s.bucket_n[k];
        }
        bytes = match (bytes, s.bytes) {
            (Some(a), Some(b)) => Some(a + b),
            _ => None,
        };
        stats.merge(&s.stats);
        per_doc.push(match spec.mask {
            Mask::All => (s.nll, s.tokens as f64),
            Mask::LainTurns => (s.lain_nll, s.lain_weight),
        });
    }
    let div = |a: f64, b: f64| if b > 0.0 { a / b } else { f64::NAN };
    let all_ce = div(nll, tokens as f64);
    let lain_ce = (lain_w > 0.0).then(|| lain_nll / lain_w);
    let (ce, ce_tokens) = match spec.mask {
        Mask::All => (all_ce, tokens),
        Mask::LainTurns => (lain_ce.unwrap_or(f64::NAN), lain_tokens),
    };
    let bucket = |k: usize| Bucket { ce: (b_n[k] > 0).then(|| b_nll[k] / b_n[k] as f64), tokens: b_n[k] };
    debug_assert_eq!(BUCKETS, ["special", "post_special", "plain"]);
    let moe = model.cfg.is_moe();
    let (mut share_min, mut share_max) = (None, None);
    if moe {
        let (mut lo, mut hi) = (f64::INFINITY, 0f64);
        for layer in &stats.expert_counts {
            let tot: u64 = layer.iter().sum();
            if tot == 0 {
                continue;
            }
            for &c in layer {
                let sh = c as f64 / tot as f64;
                lo = lo.min(sh);
                hi = hi.max(sh);
            }
        }
        if lo.is_finite() {
            share_min = Some(lo);
            share_max = Some(hi);
        }
    }
    let steps: u64 = tokens;
    let row = SuiteRow {
        model_id: model.id.clone(),
        display_name: entry.display_name.clone(),
        family: entry.family.clone(),
        variant: variant.label(),
        quant: variant.quant.label().to_string(),
        top_k: moe.then(|| variant.top_k.unwrap_or(model.native_top_k()).clamp(1, model.cfg.n_experts.max(1))),
        dataset: ds.name.clone(),
        ce,
        ci95: bootstrap_ratio(&per_doc, &spec.bootstrap),
        ppl: ce.exp(),
        // bits per byte over everything that was scored, whatever the headline mask
        bpb: bytes.filter(|b| *b > 0).map(|b| nll / std::f64::consts::LN_2 / b as f64),
        acc1: div(top1 as f64, tokens as f64),
        tokens: ce_tokens,
        docs: scores.len(),
        windows,
        all_ce,
        all_tokens: tokens,
        lain_ce,
        lain_tokens,
        buckets: Buckets { total: all_ce, special: bucket(0), post_special: bucket(1), plain: bucket(2) },
        relu2_active_pct: stats.relu_active_frac().map(|f| f * 100.0),
        relu2_active_pct_by_layer: (0..model.cfg.n_layers).map(|i| if i < stats.relu_total.len() { stats.relu_active_frac_layer(i).map(|f| f * 100.0) } else { None }).collect(),
        block_active_pct: stats.block_active_frac().map(|f| f * 100.0),
        expert_load: stats.expert_load(),
        expert_share_min: share_min,
        expert_share_max: share_max,
        n64_tps: entry.n64_tps,
        rdram_mb: entry.rdram_mb,
        train_val_ce: entry.val_ce,
        per_doc: spec.keep_per_doc.then(|| per_doc.iter().map(|&(a, b)| [a, b]).collect()),
        mac_tps: if seconds > 0.0 { steps as f64 / seconds } else { 0.0 },
        seconds,
    };
    Scored { row, per_doc, quant: variant.quant, requested_top_k: variant.top_k }
}

/// Runs the suite over datasets of token-id documents (see `load_datasets`). Returns `None`
/// when cancelled. A dataset a model cannot score (a token outside its vocabulary, no
/// document of two tokens) is a caller error and panics here: call `check` first, or use
/// `try_run`, when the data is not known to fit.
pub fn run(models: &[(Entry, Arc<Model>)], datasets: &[Dataset], spec: &SuiteSpec, cancel: &AtomicBool, progress: &mut dyn FnMut(SuiteProgress)) -> Option<SuiteReport> {
    match try_run(models, datasets, spec, cancel, progress) {
        Ok(r) => r,
        Err(e) => panic!("eval suite: {e:#}"),
    }
}

/// The variants a model runs under for a spec.
pub fn variants_for(model: &Model, spec: &SuiteSpec) -> Result<Vec<Variant>> {
    match &spec.variants {
        None => Ok(default_variants(model)),
        Some(list) => {
            let mut out: Vec<Variant> = Vec::new();
            for v in list {
                let v = v.to_variant()?;
                if v.top_k.is_some() && !model.cfg.is_moe() {
                    continue;
                }
                if let Some(k) = v.top_k {
                    if k == 0 || k > model.cfg.n_experts {
                        bail!("{}: top_k {k} is outside 1..={}", model.id, model.cfg.n_experts);
                    }
                }
                if !out.contains(&v) {
                    out.push(v);
                }
            }
            Ok(out)
        }
    }
}

/// Checks that every model can score every dataset (token IDs inside its vocabulary, at
/// least one scored target).
pub fn check(models: &[(Entry, Arc<Model>)], datasets: &[Dataset]) -> Result<()> {
    for ds in datasets {
        if ds.docs.is_empty() {
            bail!("dataset {:?} has no documents", ds.name);
        }
        let max_id = ds.docs.iter().flat_map(|d| d.tokens.iter().copied()).max().unwrap_or(0) as usize;
        for (_, m) in models {
            if max_id >= m.cfg.vocab_size {
                bail!("dataset {:?} has token id {max_id}, outside the {}-token vocabulary of {}", ds.name, m.cfg.vocab_size, m.id);
            }
            if ds.docs.iter().all(|d| scored_targets(d.tokens.len(), m.capacity(), ds.long_docs) == 0) {
                bail!("dataset {:?} has no document of at least 2 tokens", ds.name);
            }
        }
    }
    Ok(())
}

/// As `run`, with data problems as errors.
pub fn try_run(models: &[(Entry, Arc<Model>)], datasets: &[Dataset], spec: &SuiteSpec, cancel: &AtomicBool, progress: &mut dyn FnMut(SuiteProgress)) -> Result<Option<SuiteReport>> {
    check(models, datasets)?;
    let threads = threads_for(spec);
    let t_start = Instant::now();
    let mut tokens_total = 0usize;
    for (_, model) in models {
        tokens_total += model_targets(model, datasets, spec)?;
    }
    let mut base = 0usize;
    let mut parts: Vec<ModelScores> = Vec::new();
    for (entry, model) in models {
        let part = score_model(entry, model, datasets, spec, threads, cancel, &mut |mut p| {
            p.tokens_done += base;
            p.tokens_total = tokens_total;
            progress(p);
        })?;
        let Some(part) = part else { return Ok(None) };
        base += part.targets;
        parts.push(part);
    }
    Ok(Some(assemble(parts, datasets, spec, t_start.elapsed().as_secs_f64())))
}

/// What one model scored: its rows, in variant then dataset order, with the per-document
/// sums the paired comparisons of `assemble` need. Made by `score_model`.
pub struct ModelScores {
    scored: Vec<Scored>,
    /// Scored targets over all its rows (the model's share of `SuiteProgress::tokens_total`).
    targets: usize,
}

impl ModelScores {
    /// Scored targets over all the model's rows.
    pub fn targets(&self) -> usize {
        self.targets
    }
}

/// Scored targets one model contributes: every dataset under every variant it runs.
pub fn model_targets(model: &Model, datasets: &[Dataset], spec: &SuiteSpec) -> Result<usize> {
    let variants = variants_for(model, spec)?;
    let per_variant: usize = datasets.iter().map(|ds| ds.docs.iter().map(|d| scored_targets(d.tokens.len(), model.capacity(), ds.long_docs)).sum::<usize>()).sum();
    Ok(per_variant * variants.len())
}

/// Scores one model under every variant on every dataset, with `threads` workers (the
/// numbers do not depend on it). `Ok(None)` when cancelled. Progress counts this model
/// only: `tokens_done` of `tokens_total = model_targets`. Call `check` first.
///
/// `try_run` is `score_model` per model, in order, then `assemble`. A caller that scores
/// several models at once calls `score_model` from its own threads and hands the parts to
/// `assemble` in model order: the report is the one `try_run` gives, timing aside.
pub fn score_model(entry: &Entry, model: &Arc<Model>, datasets: &[Dataset], spec: &SuiteSpec, threads: usize, cancel: &AtomicBool, progress: &mut dyn FnMut(SuiteProgress)) -> Result<Option<ModelScores>> {
    let variants = variants_for(model, spec)?;
    let tokens_total = model_targets(model, datasets, spec)?;
    let threads = threads.max(1);
    let mut tokens_done = 0usize;
    let mut scored: Vec<Scored> = Vec::new();
    for &variant in &variants {
        for ds in datasets {
            let t0 = Instant::now();
            let label = variant.label();
            let docs_total = ds.docs.len();
            let res = score_dataset(model, variant, ds, spec.action_weight, threads, cancel, |docs_done, targets| {
                tokens_done += targets;
                progress(SuiteProgress { model_id: model.id.clone(), variant: label.clone(), dataset: ds.name.clone(), docs_done, docs_total, tokens_done, tokens_total });
            });
            let Some(scores) = res else { return Ok(None) };
            scored.push(aggregate(entry, model, variant, ds, &scores, spec, t0.elapsed().as_secs_f64()));
        }
    }
    Ok(Some(ModelScores { scored, targets: tokens_total }))
}

/// The report over the parts of `score_model`, one per model, in model order: the rows,
/// the G-QAT deltas and every pair of models. `seconds` is the wall time of the whole run.
pub fn assemble(parts: Vec<ModelScores>, datasets: &[Dataset], spec: &SuiteSpec, seconds: f64) -> SuiteReport {
    let threads = threads_for(spec);
    let scored: Vec<Scored> = parts.into_iter().flat_map(|p| p.scored).collect();

    // G-QAT: N64-QAT against FP32 at the same top-k, per model and dataset
    let mut qat = Vec::new();
    for fp in scored.iter().filter(|s| s.quant == QuantMode::FP32) {
        for n64 in scored.iter().filter(|s| s.quant == QuantMode::N64 && s.row.model_id == fp.row.model_id && s.row.dataset == fp.row.dataset && s.requested_top_k == fp.requested_top_k) {
            let Some(ce_delta) = paired_bootstrap(&fp.per_doc, &n64.per_doc, &spec.bootstrap) else { continue };
            let pct = 100.0 * (n64.row.ppl - fp.row.ppl) / fp.row.ppl;
            qat.push(QatDelta {
                model_id: fp.row.model_id.clone(),
                dataset: fp.row.dataset.clone(),
                top_k: fp.row.top_k,
                ppl_fp32: fp.row.ppl,
                ppl_n64: n64.row.ppl,
                ppl_delta_pct: pct,
                gate_pct: spec.gates.qat_ppl_delta_pct,
                gate_pass: pct <= spec.gates.qat_ppl_delta_pct,
                ce_delta,
                note: (pct < 0.0).then(|| "FP32 is the worse side: these weights were trained under QAT, so the gate passes without saying anything about quantization loss".to_string()),
            });
        }
    }

    // every pair of models on the same documents under the same variant
    let mut model_pairs = Vec::new();
    for (i, a) in scored.iter().enumerate() {
        for b in scored.iter().skip(i + 1) {
            if a.row.model_id == b.row.model_id || a.row.dataset != b.row.dataset || a.row.variant != b.row.variant {
                continue;
            }
            // the same scored targets on both sides, or the pairing means nothing
            if a.per_doc.len() != b.per_doc.len() || a.per_doc.iter().zip(&b.per_doc).any(|(x, y)| x.1 != y.1) {
                continue;
            }
            let Some(ce_delta) = paired_bootstrap(&a.per_doc, &b.per_doc, &spec.bootstrap) else { continue };
            let better = if !ce_delta.significant {
                "none"
            } else if ce_delta.delta < 0.0 {
                "b"
            } else {
                "a"
            };
            model_pairs.push(ModelPair { dataset: a.row.dataset.clone(), variant: a.row.variant.clone(), a: a.row.model_id.clone(), b: b.row.model_id.clone(), ce_delta, better: better.to_string() });
        }
    }

    let mask_note = match spec.mask {
        Mask::All => "ce: mean NLL in nats over every scored target (teacher-forced, f64 over f32 logits); ppl = exp(ce).".to_string(),
        Mask::LainTurns => format!("ce: Lain turns only, as build_sft_examples masks them (from the position after <|lain|> through <|end|>), action-token targets weighted {}; sum(w * nll) / sum(w).", spec.action_weight),
    };
    SuiteReport {
        schema: SCHEMA.to_string(),
        tool: format!("lain-eval-tui {}", env!("CARGO_PKG_VERSION")),
        generated_utc: utc_now().0,
        spec: spec.clone(),
        datasets: datasets.iter().map(|d| DatasetInfo { name: d.name.clone(), kind: d.kind.clone(), source: d.source.clone(), long_docs: d.long_docs, docs: d.docs.len(), tokens: d.tokens(), note: d.note.clone() }).collect(),
        rows: scored.into_iter().map(|s| s.row).collect(),
        qat,
        model_pairs,
        method: vec![
            mask_note,
            "all_ce and buckets (special: target ID < 32; post_special: input ID < 32; plain: neither) follow eval_lain_val_ce of ablate_codesign.py; lain_ce follows build_sft_examples of train_lain.py.".into(),
            "Long documents: `truncate` keeps the first seq_len + 1 tokens (training's rule); `windows` scores consecutive seq_len-token windows from an empty KV cache, the first token of each being context only.".into(),
            format!("ci95: percentile bootstrap over documents, {} resamples, seed {}. Deltas between variants or models are paired: the same documents are drawn for both sides.", spec.bootstrap.resamples, spec.bootstrap.seed),
            "qat.ppl_delta_pct is signed, 100 * (ppl_n64 - ppl_fp32) / ppl_fp32. A negative value means FP32 is worse, which is expected for weights trained under QAT.".into(),
            "bpb: NLL in bits over the bytes of the scored text. acc1: share of targets that were the argmax.".into(),
            "Shard datasets draw windows from the same distribution as training's validation sampler, not the same windows, so val CE here is comparable with training's val_ce but not identical to it.".into(),
        ],
        threads,
        seconds,
    }
}

fn fnum(x: Option<f64>, d: usize) -> String {
    match x {
        Some(v) if v.is_finite() => format!("{v:.d$}"),
        _ => "—".into(),
    }
}

impl SuiteReport {
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".into())
    }

    /// The report as JSON without the fields that depend on the clock or the thread count,
    /// for comparing two runs.
    pub fn without_timing(&self) -> serde_json::Value {
        let mut v = serde_json::to_value(self).unwrap_or(serde_json::Value::Null);
        if let Some(o) = v.as_object_mut() {
            o.remove("generated_utc");
            o.remove("seconds");
            o.remove("threads");
            if let Some(spec) = o.get_mut("spec").and_then(|s| s.as_object_mut()) {
                spec.remove("threads");
            }
            if let Some(rows) = o.get_mut("rows").and_then(|r| r.as_array_mut()) {
                for r in rows.iter_mut().filter_map(|r| r.as_object_mut()) {
                    r.remove("seconds");
                    r.remove("mac_tps");
                }
            }
        }
        v
    }

    /// Rows under training's key names (`ablate_codesign.py`: `val_ce`, `val_ppl`, `val_bpb`,
    /// `lain_val_ce`, `lain_buckets`), one per model and variant: `val_*` from the first
    /// shard dataset, `lain_*` from the first JSONL dataset.
    pub fn training_rows(&self) -> Vec<serde_json::Value> {
        let kind_of = |name: &str| self.datasets.iter().find(|d| d.name == name).map(|d| d.kind.clone()).unwrap_or_default();
        let mut keys: Vec<(String, String)> = Vec::new();
        for r in &self.rows {
            let k = (r.model_id.clone(), r.variant.clone());
            if !keys.contains(&k) {
                keys.push(k);
            }
        }
        let r4 = |x: f64| (x * 1e4).round() / 1e4;
        keys.into_iter()
            .map(|(model, variant)| {
                let pick = |kind: &str| self.rows.iter().find(|r| r.model_id == model && r.variant == variant && kind_of(&r.dataset) == kind);
                let mut o = serde_json::Map::new();
                o.insert("label".into(), model.clone().into());
                o.insert("variant".into(), variant.clone().into());
                if let Some(v) = pick("shards") {
                    o.insert("val_ce".into(), r4(v.all_ce).into());
                    o.insert("val_ppl".into(), ((v.all_ce.min(20.0).exp() * 100.0).round() / 100.0).into());
                    o.insert("val_bpb".into(), v.bpb.map(r4).map(serde_json::Value::from).unwrap_or(serde_json::Value::Null));
                }
                if let Some(l) = pick("jsonl") {
                    let b = |x: &Bucket| x.ce.map(r4).unwrap_or(0.0);
                    o.insert("lain_val_ce".into(), r4(l.all_ce).into());
                    o.insert("lain_buckets".into(), serde_json::json!({"total": r4(l.buckets.total), "plain": b(&l.buckets.plain), "post_special": b(&l.buckets.post_special), "special": b(&l.buckets.special)}));
                }
                serde_json::Value::Object(o)
            })
            .collect()
    }

    pub fn to_markdown(&self) -> String {
        let mut s = String::new();
        s.push_str("# Lain64 eval suite report\n\n");
        s.push_str(&format!("Generated {} by {} (`{}`). {} rows, {} threads, {:.1} s.\n", self.generated_utc, self.tool, self.schema, self.rows.len(), self.threads, self.seconds));
        s.push_str("\n## Datasets\n\n| Name | Kind | Docs | Tokens | Long docs | Source |\n|---|---|---:|---:|---|---|\n");
        for d in &self.datasets {
            s.push_str(&format!("| {} | {} | {} | {} | {} | {} |\n", d.name, d.kind, d.docs, d.tokens, serde_json::to_value(d.long_docs).ok().and_then(|v| v.as_str().map(str::to_string)).unwrap_or_default(), d.source));
        }
        for d in self.datasets.iter().filter(|d| d.note.is_some()) {
            s.push_str(&format!("\n{}: {}\n", d.name, d.note.as_deref().unwrap_or("")));
        }
        for d in &self.datasets {
            s.push_str(&format!("\n## {}\n\n", d.name));
            s.push_str("| Model | Variant | CE | 95 % CI | PPL | bpb | acc@1 | Tokens | Lain CE | plain | post-special | special | ReLU² act % | Train val CE |\n");
            s.push_str("|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
            for r in self.rows.iter().filter(|r| r.dataset == d.name) {
                s.push_str(&format!(
                    "| {} | {} | {:.4} | [{:.4}, {:.4}] | {:.2} | {} | {:.3} | {} | {} | {} | {} | {} | {} | {} |\n",
                    r.model_id,
                    r.variant,
                    r.ce,
                    r.ci95[0],
                    r.ci95[1],
                    r.ppl,
                    fnum(r.bpb, 4),
                    r.acc1,
                    r.tokens,
                    fnum(r.lain_ce, 4),
                    fnum(r.buckets.plain.ce, 4),
                    fnum(r.buckets.post_special.ce, 4),
                    fnum(r.buckets.special.ce, 4),
                    fnum(r.relu2_active_pct, 2),
                    fnum(r.train_val_ce, 4)
                ));
            }
        }
        if !self.qat.is_empty() {
            s.push_str("\n## QAT delta (N64-QAT against FP32)\n\n| Model | Dataset | PPL FP32 | PPL N64 | Δ PPL % | Gate | Δ CE | 95 % CI | Note |\n|---|---|---:|---:|---:|---|---:|---|---|\n");
            for q in &self.qat {
                s.push_str(&format!(
                    "| {} | {} | {:.2} | {:.2} | {:+.2} | {} (≤ {:.1} %) | {:+.4} | [{:+.4}, {:+.4}] | {} |\n",
                    q.model_id,
                    q.dataset,
                    q.ppl_fp32,
                    q.ppl_n64,
                    q.ppl_delta_pct,
                    if q.gate_pass { "pass" } else { "FAIL" },
                    q.gate_pct,
                    q.ce_delta.delta,
                    q.ce_delta.ci95[0],
                    q.ce_delta.ci95[1],
                    q.note.as_deref().unwrap_or("")
                ));
            }
        }
        if !self.model_pairs.is_empty() {
            s.push_str("\n## Model pairs (paired on the same documents)\n\n| Dataset | Variant | A | B | CE(B) − CE(A) | 95 % CI | Better |\n|---|---|---|---|---:|---|---|\n");
            for p in &self.model_pairs {
                let better = match p.better.as_str() {
                    "a" => p.a.as_str(),
                    "b" => p.b.as_str(),
                    _ => "not separated",
                };
                s.push_str(&format!("| {} | {} | {} | {} | {:+.4} | [{:+.4}, {:+.4}] | {} |\n", p.dataset, p.variant, p.a, p.b, p.ce_delta.delta, p.ce_delta.ci95[0], p.ce_delta.ci95[1], better));
            }
        }
        s.push_str("\n## Method\n\n");
        for m in &self.method {
            s.push_str(&format!("- {m}\n"));
        }
        s
    }
}
