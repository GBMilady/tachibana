//! Precision / quant suite (wave 3, Q1): which quantized component costs how many nats,
//! what each alternative precision would cost, what the INT8 KV cache costs, and whether a
//! model passes training's QAT gate, with intervals, on the eval suite's datasets.
//!
//! * `roles`: the component map (which tensors each `QuantPlan` switch covers, their
//!   quantizers, bits per weight, N64 bytes) and a port of training's hot-RDRAM estimate.
//! * `matrix`: the component ablation matrix. All off, all on, each component alone on
//!   (leave-one-in) and all on except each component (leave-one-out), every variant on the
//!   same documents, with paired signed deltas.
//! * `whatif`: post-training requantization of one role at a time
//!   (`Model::requantized`), everything else at the trained plan.
//! * `kv`: the four corners of weights x KV, with CE by context-position bucket.
//! * `report`: the three joined, the G-QAT gate as training computes it, MoE health under
//!   each plan, and a row export with training's key names.
//!
//! Any number of models go into one run. Work is cut into (model, plan, document) units and
//! handed to a pool of workers, so several models and plans are in flight at once; results
//! are merged in a fixed order, which makes a report identical for 1 thread and N.
//!
//! Scoring is `eval::score::score_doc` on `Session::with_plan`: the same masks, buckets and
//! long-document rules as the eval suite, and the same two weight sets every `Lin` already
//! holds, so the ablation matrix allocates no weights. Only `whatif` builds a model, one at
//! a time. Library code here never prints.
//!
//! Nothing here is compared with the PyTorch reference while it runs. Every scored row
//! carries `reference` (`RefCheck`): what the crate's tests compare with the reference for
//! the kind of path the row ran on. Every report lists under `reference_notes` (`RefNote`)
//! the numbers that are not one scored path and are self-consistency only (deltas,
//! intervals, the gate under QAT, byte counts). `docs/precision.md` has the table.

pub mod kv;
pub mod matrix;
pub mod policy;
pub mod report;
pub mod roles;
pub mod whatif;

use crate::eval::data::Dataset;
use crate::eval::score::{score_doc, scored_targets, DocScore, Mask};
use crate::eval::stats::{bootstrap_ratio, paired_bootstrap, BootstrapSpec, PairedDelta};
use crate::model::{Model, QuantPlan, Session, Stats};
use crate::sample::Sampler;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};

/// MoE expert-share bounds of `moe_health_report` (`lain_model.py`): healthy when every
/// expert of every layer takes between 3 % and 30 % of the selections.
pub const MOE_MIN_SHARE: f64 = 0.03;
pub const MOE_MAX_SHARE: f64 = 0.30;

/// A signed, paired difference in nats: `b - a` on the same documents.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Delta {
    pub nats: f64,
    pub ci95: [f64; 2],
    /// The interval excludes zero.
    pub significant: bool,
}

impl From<PairedDelta> for Delta {
    fn from(d: PairedDelta) -> Self {
        Delta { nats: d.delta, ci95: d.ci95, significant: d.significant }
    }
}

/// What the crate's tests compare with the PyTorch reference for the kind of path a report
/// row was computed on. It describes the test suite, not the run: nothing is compared with
/// PyTorch while a report is produced, and the comparisons are made on fixture models, so
/// a label never says that the row's own number was verified. Every value is one of the
/// fixed words below; a report read back from before the field existed says `not_stated`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct RefCheck {
    /// The weights the row ran on against the reference's quantizers: `bit_identical`
    /// (SHA-256 of every quantized tensor), or `not_quantized` (the plan reads the FP32
    /// weights only).
    pub weights: String,
    /// The logits of this kind of path against the reference's: `strict` (every compared
    /// position inside MAE 1e-4, max 1e-3), `prefix_exact` (strict at the first position,
    /// bounded after it: a rounding level can flip on a 1-ulp difference), or `none`.
    pub logits: String,
    /// The models that comparison is made on: `tiny` (the tiny random-init fixtures only),
    /// `tiny_and_real` (those and the real exports), or `none`.
    pub logits_on: String,
    /// A score of this kind of path against a number the training code computed:
    /// `training_metrics_on_tiny` (the CE metrics, on one tiny model) or `none`.
    pub scores: String,
}

impl Default for RefCheck {
    fn default() -> Self {
        Self::all(Self::NOT_STATED)
    }
}

impl RefCheck {
    pub const BIT_IDENTICAL: &'static str = "bit_identical";
    pub const NOT_QUANTIZED: &'static str = "not_quantized";
    pub const STRICT: &'static str = "strict";
    pub const PREFIX_EXACT: &'static str = "prefix_exact";
    pub const TINY: &'static str = "tiny";
    pub const TINY_AND_REAL: &'static str = "tiny_and_real";
    pub const TRAINING_METRICS: &'static str = "training_metrics_on_tiny";
    pub const NONE: &'static str = "none";
    /// Nothing was computed for the row (a skipped what-if candidate).
    pub const NOT_RUN: &'static str = "not_run";
    /// The report does not say (it was written before the field existed).
    pub const NOT_STATED: &'static str = "not_stated";

    fn all(word: &str) -> Self {
        Self { weights: word.into(), logits: word.into(), logits_on: word.into(), scores: word.into() }
    }

    /// A row for which nothing was computed.
    pub fn not_run() -> Self {
        Self::all(Self::NOT_RUN)
    }

    /// A what-if row: one role requantized after training and scored. The requantized
    /// weights are bit-identical to `fake_quant_weight_ste` with the same arguments
    /// (`whatif_weights_match_the_reference` in `tests/precision.rs`, on the tiny models);
    /// the forward pass under them was never compared with PyTorch, so no score has a
    /// counterpart.
    pub fn requantized() -> Self {
        Self { weights: Self::BIT_IDENTICAL.into(), ..Self::all(Self::NONE) }
    }

    /// A row scored on the model's trained weights under `plan`, with `top_k` routed
    /// experts when it is set. Never call it for a requantized model: its weights are not
    /// the trained ones, and `requantized` is its label.
    ///
    /// The reference logits that exist, and so the plans that are labelled as compared:
    /// * FP32 and N64-QAT: every model's `golden_check.json`, `tests/fixtures/real` and
    ///   `tests/fixtures/tiny` (`tests/parity.rs`), also at MoE top-k 1, 2 and 4;
    /// * one component alone, N64-QAT without one component, and every weight role but one:
    ///   six tiny models, 12 tokens, at the model's own top-k
    ///   (`isolated_roles_match_the_reference_logits` in `tests/precision.rs`).
    ///
    /// Any other plan, and an isolated plan at another top-k, has none. The comparison is
    /// strict when neither activations nor the KV cache are rounded and prefix-exact when
    /// one of them is. Only FP32 scores were compared with the training code
    /// (`fp32_scores_match_the_training_code`, on `tests/fixtures/eval`).
    pub fn of_plan(model: &Model, plan: QuantPlan, top_k: Option<usize>) -> Self {
        const WEIGHT_ROLES: [&str; 5] = ["emb", "attn", "ffn", "anchor_shared", "router"];
        let weights_on = WEIGHT_ROLES.iter().any(|r| plan.get(r) == Some(true));
        let all_weights = WEIGHT_ROLES.iter().fold(QuantPlan::FP32, |p, r| p.with(r, true).unwrap_or(p));
        let corner = plan == QuantPlan::FP32 || plan == QuantPlan::N64;
        let isolated = QuantPlan::COMPONENTS.iter().any(|c| QuantPlan::only(c) == Some(plan) || QuantPlan::without(c) == Some(plan)) || WEIGHT_ROLES.iter().any(|c| all_weights.with(c, false) == Some(plan));
        // a top-k other than the model's own; dense models have none
        let other_k = top_k.filter(|&k| model.cfg.is_moe() && k != model.native_top_k());
        let on = match other_k {
            None if corner => Self::TINY_AND_REAL,
            None if isolated => Self::TINY,
            Some(k) if corner && [1, 2, 4].contains(&k) => Self::TINY_AND_REAL,
            _ => Self::NONE,
        };
        let logits = match on {
            Self::NONE => Self::NONE,
            _ if plan.act_bf8 || plan.kv_int8 => Self::PREFIX_EXACT,
            _ => Self::STRICT,
        };
        Self {
            weights: if weights_on { Self::BIT_IDENTICAL } else { Self::NOT_QUANTIZED }.into(),
            logits: logits.into(),
            logits_on: on.into(),
            scores: if plan == QuantPlan::FP32 && other_k.is_none() { Self::TRAINING_METRICS } else { Self::NONE }.into(),
        }
    }

    /// One line for a markdown table.
    pub fn short(&self) -> String {
        format!("weights {} · logits {}{} · scores {}", self.weights, self.logits, if [Self::TINY, Self::TINY_AND_REAL].contains(&self.logits_on.as_str()) { format!(" ({})", self.logits_on) } else { String::new() }, self.scores)
    }
}

/// What stands behind a group of report fields that are not one scored path: deltas,
/// intervals, the gate, byte counts. A report lists these under `reference_notes`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RefNote {
    /// The report fields the note is about.
    pub fields: String,
    /// `reference` (compared with PyTorch or the training code in the tests), `partial`
    /// (one part is, the note says which), `self_consistency` (tested as identities in Rust
    /// only), or `per_row` (each row carries its own `reference`).
    pub check: String,
    pub note: String,
}

impl RefNote {
    pub const REFERENCE: &'static str = "reference";
    pub const PARTIAL: &'static str = "partial";
    pub const SELF_CONSISTENCY: &'static str = "self_consistency";
    pub const PER_ROW: &'static str = "per_row";

    pub(crate) fn new(fields: &str, check: &str, note: &str) -> Self {
        Self { fields: fields.into(), check: check.into(), note: note.into() }
    }

    /// The words of a row's `reference`, for the rows named by `fields`.
    pub(crate) fn legend(fields: &str, more: &str) -> Self {
        let mut note = String::from("What the crate's tests compare with the PyTorch reference for the kind of path the row ran on. Nothing is compared during a run and the comparisons are on fixture models, so this is not a statement that the row's own number was verified. weights: bit_identical = the quantized tensors equal the reference quantizers' output bit for bit (SHA-256; the tiny models, and the trained weights of the real exports); not_quantized = the plan reads the FP32 weights. logits: strict = every compared position inside MAE 1e-4 and max 1e-3; prefix_exact = strict at the first position and bounded after it, because a rounding level can flip on a 1-ulp difference; none = never compared. logits_on: tiny = the tiny random-init fixture models only; tiny_and_real = also the real exports (golden_check.json, tests/fixtures/real). scores: training_metrics_on_tiny = the CE metrics equal the training code's on one tiny model; none = no score on this kind of path has a PyTorch counterpart. not_run = nothing was computed.");
        if !more.is_empty() {
            note.push(' ');
            note.push_str(more);
        }
        Self::new(fields, Self::PER_ROW, &note)
    }

    /// Deltas and their intervals: arithmetic on scored rows.
    pub(crate) fn deltas(fields: &str, test: &str) -> Self {
        Self::new(fields, Self::SELF_CONSISTENCY, &format!("Differences of scored rows with a paired percentile bootstrap, computed here and tested as identities in Rust ({test}). No delta or interval was compared with PyTorch; a delta stands on the weaker `reference` of its two rows."))
    }

    /// The component map and its storage figures, for role rows under `prefix`.
    pub(crate) fn roles(prefix: &str) -> [Self; 2] {
        [
            Self::new(&format!("{prefix}: role, present, quantizer, mixed, tensors, weights"), Self::REFERENCE, "The component of every weight tensor and its trained quantizer equal the reference's module roles on the tiny models (tests/precision.rs role_map_matches_the_reference)."),
            Self::new(&format!("{prefix}: bits_per_weight, bytes"), Self::SELF_CONSISTENCY, "bits_per_weight are the figures of training's estimate_hot_rdram_mib held as constants (unit test bits_per_weight_match_training_figures); bytes is arithmetic on them, and for kv_int8 the formula of chat::n64_kv_bytes. Neither was compared with an export or with the reference."),
        ]
    }

    /// Training's G-QAT gate, for gate rows under `fields`.
    pub(crate) fn gate(fields: &str) -> Self {
        Self::new(fields, Self::PARTIAL, "ppl_fp32: the FP32 Lain-turn CE equals log(compute_eval_ppl) of eval_lain.py on one tiny model (tests/precision.rs fp32_scores_match_the_training_code). ppl_n64, ppl_delta_pct, ci95_pct and verdict have no training counterpart: the gate was never compared with eval_lain.py under QAT. as_training says the mask and action weight are training's, not that the value was checked.")
    }
}

/// `reference_notes` as a markdown list.
pub(crate) fn notes_markdown(notes: &[RefNote]) -> String {
    if notes.is_empty() {
        return String::new();
    }
    let mut s = String::from("\nReference checks (what the tests compare with PyTorch; nothing is compared during a run):\n\n");
    for n in notes {
        s.push_str(&format!("- `{}` ({}): {}\n", n.fields, n.check, n.note));
    }
    s
}

/// Progress of a precision run, in scored targets.
#[derive(Debug, Clone, Serialize)]
pub struct PrecisionProgress {
    /// `matrix`, `whatif` or `kv`.
    pub stage: String,
    pub model_id: String,
    /// The plan or candidate being scored.
    pub label: String,
    pub tokens_done: usize,
    pub tokens_total: usize,
}

/// Expert-selection health of one scored plan (`moe_health_report`'s bounds, measured on
/// the eval documents rather than on training's running average).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MoeHealth {
    pub top_k: usize,
    pub min_share: f64,
    pub max_share: f64,
    pub healthy: bool,
}

/// One scored (model, plan, dataset): the numbers a row of any precision table is built from.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanRow {
    pub plan: QuantPlan,
    pub label: String,
    /// Headline CE over the spec's mask, nats.
    pub ce: f64,
    pub ci95: [f64; 2],
    pub ppl: f64,
    pub tokens: u64,
    pub docs: usize,
    /// Every target, whatever the mask.
    pub all_ce: f64,
    /// Lain turns only (`build_sft_examples`), when the dataset has any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lain_ce: Option<f64>,
    /// `special`, `post_special`, `plain`, as `eval_lain_val_ce`.
    pub buckets: [Option<f64>; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bpb: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moe_health: Option<MoeHealth>,
    /// What the tests compare with the PyTorch reference for this plan. Set by the table
    /// that emits the row.
    #[serde(default)]
    pub reference: RefCheck,
}

/// One scoring job: a model under a plan over a dataset.
pub(crate) struct Group<'a> {
    pub model: Arc<Model>,
    pub plan: QuantPlan,
    pub top_k: Option<usize>,
    pub dataset: &'a Dataset,
}

impl Group<'_> {
    pub fn targets(&self) -> usize {
        let cap = self.model.capacity();
        self.dataset.docs.iter().map(|d| scored_targets(d.tokens.len(), cap, self.dataset.long_docs)).sum()
    }
}

pub(crate) fn threads_for(threads: usize) -> usize {
    if threads > 0 {
        threads
    } else {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
    }
}

/// Scores every document of every group on a shared pool of workers. Units are (group,
/// document) in order; a worker keeps one session and rebuilds it when its next unit
/// belongs to another group, so with enough threads several models and plans run at once.
/// `on_doc(group, targets)` is called as documents finish. `None` when cancelled.
pub(crate) fn score_groups(groups: &[Group], action_weight: f64, threads: usize, cancel: &AtomicBool, on_doc: &mut dyn FnMut(usize, usize)) -> Option<Vec<Vec<DocScore>>> {
    let units: Vec<(usize, usize)> = groups.iter().enumerate().flat_map(|(g, grp)| (0..grp.dataset.docs.len()).map(move |d| (g, d))).collect();
    let n = units.len();
    let mut out: Vec<Vec<Option<DocScore>>> = groups.iter().map(|g| (0..g.dataset.docs.len()).map(|_| None).collect()).collect();
    let next = AtomicUsize::new(0);
    let workers = threads_for(threads).clamp(1, n.max(1));
    let (tx, rx) = mpsc::channel::<(usize, Option<DocScore>)>();
    std::thread::scope(|scope| {
        for _ in 0..workers {
            let tx = tx.clone();
            let (next, units) = (&next, &units);
            scope.spawn(move || {
                let mut current: Option<(usize, Session)> = None;
                let mut sampler = Sampler::default();
                loop {
                    let u = next.fetch_add(1, Ordering::Relaxed);
                    if u >= n || cancel.load(Ordering::Relaxed) {
                        break;
                    }
                    let (g, d) = units[u];
                    let grp = &groups[g];
                    if current.as_ref().map(|c| c.0) != Some(g) {
                        let mut s = Session::with_plan(grp.model.clone(), grp.plan, grp.model.capacity());
                        if let Some(k) = grp.top_k {
                            s.set_top_k(k);
                        }
                        current = Some((g, s));
                    }
                    let session = &mut current.as_mut().unwrap().1;
                    let r = score_doc(session, &mut sampler, &grp.dataset.docs[d], grp.dataset.long_docs, action_weight, cancel);
                    let stop = r.is_none();
                    if tx.send((u, r)).is_err() || stop {
                        break;
                    }
                }
            });
        }
        drop(tx);
        for (u, r) in rx {
            if let Some(score) = r {
                let (g, d) = units[u];
                let grp = &groups[g];
                on_doc(g, scored_targets(grp.dataset.docs[d].tokens.len(), grp.model.capacity(), grp.dataset.long_docs));
                out[g][d] = Some(score);
            }
        }
    });
    if cancel.load(Ordering::Relaxed) || out.iter().any(|g| g.iter().any(|o| o.is_none())) {
        return None;
    }
    Some(out.into_iter().map(|g| g.into_iter().map(|o| o.unwrap()).collect()).collect())
}

/// Document scores of one group, pooled.
pub(crate) struct Pooled {
    /// `(numerator, denominator)` of the headline CE per document.
    pub per_doc: Vec<(f64, f64)>,
    /// The same for the Lain-turn mask (weighted NLL, weight sum).
    pub lain_per_doc: Vec<(f64, f64)>,
    /// And for every target.
    pub all_per_doc: Vec<(f64, f64)>,
    pub row: PlanRow,
}

pub(crate) fn pool(model: &Model, plan: QuantPlan, top_k: Option<usize>, scores: &[DocScore], mask: Mask, bootstrap: &BootstrapSpec) -> Pooled {
    let mut stats = Stats::default();
    let (mut nll, mut tokens, mut lain_nll, mut lain_w, mut lain_tokens) = (0f64, 0u64, 0f64, 0f64, 0u64);
    let (mut b_nll, mut b_n) = ([0f64; 3], [0u64; 3]);
    let mut bytes: Option<u64> = Some(0);
    let (mut per_doc, mut lain_per_doc, mut all_per_doc) = (Vec::new(), Vec::new(), Vec::new());
    for s in scores {
        nll += s.nll;
        tokens += s.tokens;
        lain_nll += s.lain_nll;
        lain_w += s.lain_weight;
        lain_tokens += s.lain_tokens;
        for k in 0..3 {
            b_nll[k] += s.bucket_nll[k];
            b_n[k] += s.bucket_n[k];
        }
        bytes = match (bytes, s.bytes) {
            (Some(a), Some(b)) => Some(a + b),
            _ => None,
        };
        stats.merge(&s.stats);
        all_per_doc.push((s.nll, s.tokens as f64));
        lain_per_doc.push((s.lain_nll, s.lain_weight));
        per_doc.push(match mask {
            Mask::All => (s.nll, s.tokens as f64),
            Mask::LainTurns => (s.lain_nll, s.lain_weight),
        });
    }
    let div = |a: f64, b: f64| if b > 0.0 { a / b } else { f64::NAN };
    let all_ce = div(nll, tokens as f64);
    let lain_ce = (lain_w > 0.0).then(|| lain_nll / lain_w);
    let (ce, ce_tokens) = match mask {
        Mask::All => (all_ce, tokens),
        Mask::LainTurns => (lain_ce.unwrap_or(f64::NAN), lain_tokens),
    };
    let moe_health = model.cfg.is_moe().then(|| {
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
        let (lo, hi) = if lo.is_finite() { (lo, hi) } else { (0.0, 0.0) };
        MoeHealth { top_k: top_k.unwrap_or(model.native_top_k()).clamp(1, model.cfg.n_experts.max(1)), min_share: lo, max_share: hi, healthy: lo >= MOE_MIN_SHARE && hi <= MOE_MAX_SHARE }
    });
    let row = PlanRow {
        plan,
        label: plan.label(),
        ce,
        ci95: bootstrap_ratio(&per_doc, bootstrap),
        ppl: ce.exp(),
        tokens: ce_tokens,
        docs: scores.len(),
        all_ce,
        lain_ce,
        buckets: [0, 1, 2].map(|k| (b_n[k] > 0).then(|| b_nll[k] / b_n[k] as f64)),
        bpb: bytes.filter(|b| *b > 0).map(|b| nll / std::f64::consts::LN_2 / b as f64),
        moe_health,
        // the caller knows whether these are the trained weights; a what-if model is not
        reference: RefCheck::default(),
    };
    Pooled { per_doc, lain_per_doc, all_per_doc, row }
}

/// `b - a`, paired over documents. `None` when the two sides did not score the same targets.
pub(crate) fn paired(a: &[(f64, f64)], b: &[(f64, f64)], bootstrap: &BootstrapSpec) -> Option<Delta> {
    if a.len() != b.len() || a.iter().zip(b).any(|(x, y)| x.1 != y.1) {
        return None;
    }
    paired_bootstrap(a, b, bootstrap).map(Delta::from)
}

/// A report as JSON with every timing field removed, for comparing runs.
pub(crate) fn strip_timing(mut v: serde_json::Value) -> serde_json::Value {
    fn walk(v: &mut serde_json::Value) {
        match v {
            serde_json::Value::Object(m) => {
                for k in ["seconds", "generated_utc", "threads", "mac_tps"] {
                    m.remove(k);
                }
                for x in m.values_mut() {
                    walk(x);
                }
            }
            serde_json::Value::Array(a) => a.iter_mut().for_each(walk),
            _ => {}
        }
    }
    walk(&mut v);
    v
}

pub(crate) fn fnum(x: Option<f64>, d: usize) -> String {
    match x {
        Some(v) if v.is_finite() => format!("{v:.d$}"),
        _ => "—".into(),
    }
}

pub(crate) fn signed(x: f64, d: usize) -> String {
    if x.is_finite() {
        format!("{x:+.d$}")
    } else {
        "—".into()
    }
}
