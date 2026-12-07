//! Ops over the batch tools: the eval suite v2 and run comparison (`eval::suite`,
//! `eval::compare`), the precision suite (`precision`), the prompt matrix, bulk runner and
//! soft-target dump (`bulk`), the model diff (`modeldiff`) and the checkpoint watcher
//! (`watch`). Each wraps the library entry point; see `lab` for the argument convention.

use super::lab::{self, done, or_cancelled, p_datasets, p_models, p_out_dir, p_str, schema, Lab};
use super::schema::{self as sc, Obj};
use super::{bad, guard, Ctx, JobCtl};
use crate::bulk::{self, BulkModel};
use crate::eval::{compare as run_compare, suite};
use crate::model::Model;
use crate::registry::Entry;
use crate::resources::{self, Kind, Plan};
use crate::{modeldiff, precision, watch};
use anyhow::{Context, Result};
use serde_json::{json, Value};
use std::sync::Arc;

fn entries_of(models: &[(Entry, Arc<Model>)]) -> Vec<&Entry> {
    models.iter().map(|(e, _)| e).collect()
}

// ---- schemas of the library specs (shared with the watcher's steps) ------------------------

const THREADS: &str = "Worker threads. 0 or left out: the cores divided among the jobs running now. Results do not depend on it.";
const MASK: &str = "The targets the headline CE of a row is taken over: every scored target, or Lain turns only (as build_sft_examples masks them). Both are always reported.";
const ACTION_WEIGHT: &str = "Weight of action-token targets (IDs 10..=24) in the Lain-turn CE. SFT trains with 1.5; eval_lain.py evaluates with 1.0.";

fn mask() -> Value {
    sc::one_of(&["all", "lain_turns"], MASK)
}

/// `eval::suite::SuiteSpec`.
pub fn suite_spec() -> Obj {
    let o = Obj::of::<suite::SuiteSpec>(json!({}));
    let (boot, gates) = (o.default_of("bootstrap"), o.default_of("gates"));
    o.p("datasets", sc::array(sc::dataset(), "Where the documents come from. Empty or left out: the root's eval_prompts.json."))
        .raw("variants", sc::array(sc::variant_spec("One variant.", None), "The variants every model runs under. Left out: each model's defaults (FP32, N64-QAT, and N64-QAT at k=2 / k=4 for a MoE). A variant with top_k is skipped for a dense model."))
        .p("mask", mask())
        .p("action_weight", sc::number(ACTION_WEIGHT))
        .p("threads", sc::uint(THREADS))
        .p("bootstrap", sc::bootstrap(&boot))
        .p("gates", Obj::with_defaults(&gates).describe("Gate thresholds.").p("qat_ppl_delta_pct", sc::number("G-QAT of eval_lain.py: ppl_n64 <= ppl_fp32 * (1 + pct / 100).")).build())
        .p("keep_per_doc", sc::boolean("Keep per-document sums in the report, so two report files can be compared with a paired test later (suite_compare)."))
}

/// `precision::matrix::MatrixSpec`.
fn precision_matrix_spec(defaults: Option<&Value>) -> Obj {
    let o = match defaults {
        Some(d) => Obj::with_defaults(d),
        None => Obj::of::<precision::matrix::MatrixSpec>(json!({})),
    };
    let boot = o.default_of("bootstrap");
    o.p("mask", mask())
        .p("action_weight", sc::number("Weight on action-token targets inside Lain turns. The G-QAT gate is training's only at 1.0."))
        .p("leave_one_in", sc::boolean("Run each quantized component alone on."))
        .p("leave_one_out", sc::boolean("Run all on except each component."))
        .p("top_k", sc::array(json!({"type": "integer", "minimum": 1}), "MoE top-k values to cross the matrix with; empty: the model's own. Ignored by dense models."))
        .p("per_layer", sc::boolean("A role x layer grid. Not available: it needs a per-layer plan in the engine."))
        .p("qat_ppl_delta_pct", sc::number("G-QAT threshold: 100 * (ppl_n64 - ppl_fp32) / ppl_fp32 <= this."))
        .p("threads", sc::uint(THREADS))
        .p("bootstrap", sc::bootstrap(&boot))
}

/// `precision::whatif::WhatIfSpec`.
fn precision_whatif_spec(defaults: Option<&Value>) -> Obj {
    let o = match defaults {
        Some(d) => Obj::with_defaults(d),
        None => Obj::of::<precision::whatif::WhatIfSpec>(json!({})),
    };
    let boot = o.default_of("bootstrap");
    o.raw("roles", sc::strings("Weight roles to vary (see probe_sites: `roles`). Left out: all of them."))
        .raw("quantizers", sc::array(json!({"type": "string", "enum": ["FP", "Q4-g32", "Q4-g64", "P4-g64", "T3-g64", "T3-row/col", "T3-head"]}), "Quantizers to try. Left out: every one that applies to the role. Each candidate requantizes one role: the extra weight set is reserved with the memory governor."))
        .p("mask", mask())
        .p("action_weight", sc::number(ACTION_WEIGHT))
        .raw("top_k", json!({"type": "integer", "minimum": 1, "description": "MoE top-k (default: the model's own)."}))
        .p("threads", sc::uint(THREADS))
        .p("bootstrap", sc::bootstrap(&boot))
}

/// `precision::kv::KvSpec`.
fn precision_kv_spec(defaults: Option<&Value>) -> Obj {
    let o = match defaults {
        Some(d) => Obj::with_defaults(d),
        None => Obj::of::<precision::kv::KvSpec>(json!({})),
    };
    let boot = o.default_of("bootstrap");
    o.p("mask", mask()).p("action_weight", sc::number(ACTION_WEIGHT)).raw("top_k", json!({"type": "integer", "minimum": 1, "description": "MoE top-k (default: the model's own)."})).p("threads", sc::uint(THREADS)).p("bootstrap", sc::bootstrap(&boot))
}

/// The fields of `bulk::Grid` (flattened into the matrix and bulk specs).
fn grid(o: Obj) -> Obj {
    o.p("models", sc::strings("Model IDs to cross with `variants`. Empty (and no `sides`): every model the op was given in `models`."))
        .p("variants", sc::array(sc::variant_spec("One variant.", Some("n64")), "Variants crossed with `models`. A variant with top_k is skipped for a dense model."))
        .p("sides", sc::array(Obj::new().raw("model", sc::string("A model ID.")).raw("variant", sc::variant_spec("Its variant (default N64-QAT at the model's own top-k).", Some("n64"))).req(&["model"]).build(), "Extra explicit {model, variant} sides, kept as written (the same side twice is allowed)."))
        .p("seeds", sc::array(json!({"type": "integer", "minimum": 0}), "Seed indices. In the matrix they are the seeds themselves (one seed for every side); in the bulk runner each cell's seed is derived from them and the cell's key."))
        .p("sampling", sc::array(Obj::new().raw("temperature", json!({"type": "number", "default": 0.7, "description": "<= 0 is greedy."})).raw("top_p", json!({"type": "number", "default": 0.9, "description": "Nucleus mass."})).build(), "Sampling settings; every one is run."))
        .p("max_tokens", sc::uint("New tokens at most per cell."))
        .p("stop", sc::one_of(&["eos+end", "eos", "eos+end+roles", "none"], "Stop tokens."))
}

/// The fields of `bulk::prompts::PromptOptions` (flattened).
fn prompt_options(o: Obj) -> Obj {
    o.p("cut_at_last_lain", sc::boolean("For raw text that already contains <|lain|>: cut at the last one and keep the rest as the reference (as eval_lain.py). `messages` records are always cut."))
        .p("chat_ctx", sc::uint("Context cap used to compose `chat` records (their card and history budget)."))
        .raw("max_prompts", sc::uint("Keep at most this many prompts."))
}

/// `modeldiff::BehaviourSpec`. `docs` is required by the type; the op fills it from
/// `probe_dataset` when that is given.
pub fn behaviour_spec(docs_note: &str) -> Value {
    Obj::of::<modeldiff::BehaviourSpec>(json!({"docs": []}))
        .describe("How the two models are run for the behavioural diff. Left out: structure and weights only.")
        .raw("docs", sc::array(Obj::new().raw("id", sc::string("Document ID.")).raw("tokens", sc::tokens("Token IDs.")).req(&["id", "tokens"]).build(), docs_note))
        .p("quant", sc::one_of(&["n64", "fp32"], "The mode both sides run in."))
        .raw("top_k", json!({"type": "integer", "minimum": 1, "description": "MoE experts per token for both sides; left out, each model uses its own."}))
        .p("max_tokens", sc::uint("Longest prefix of a document that is run (also capped by both models' seq_len)."))
        .p("diverge_threshold", sc::number("The first layer whose mean relative residual distance exceeds this is reported as where the two models start to disagree."))
        .p("worst_docs", sc::uint("How many of the most divergent documents to list."))
        .req(&["docs"])
        .build()
}

/// One step of the watcher (`watch::StepSpec`), tagged by `kind`.
fn watch_step() -> Value {
    let of = |kind: &str| Obj::of::<watch::StepSpec>(json!({"kind": kind}));
    let against = || sc::one_of(&["previous", "baseline"], "What to compare with: the export recorded just before this one, or spec.baseline.");
    sc::any_of(
        "A gate step (docs/watch.md, `StepSpec`), tagged by `kind`. Steps run in order on every new export.",
        vec![
            sc::variant(
                "kind",
                "verify",
                "The export's golden_check.json: fp32, qat_sim, and fp32_k2 / fp32_k4 when present.",
                of("verify").p("mae_tol", sc::number("Top-8 logit mean absolute error allowed.")).p("max_tol", sc::number("Largest logit error allowed.")).p("required", sc::boolean("Fail (instead of skip) when the export has no golden_check.json.")),
            ),
            sc::variant(
                "kind",
                "suite",
                "Eval suite v2. Fails when a QAT gate fails (unless require_qat_gate is off) or the headline CE exceeds max_ce.",
                Obj::of::<watch::StepSpec>(json!({"kind": "suite", "spec": {}}))
                    .raw("spec", suite_spec().describe("The suite to run (`SuiteSpec`, as the `suite` op's spec).").build())
                    .raw("max_ce", sc::number("Fail when the headline CE is above this."))
                    .p("require_qat_gate", sc::boolean("Fail when a G-QAT gate fails."))
                    .raw("headline", Obj::new().describe("Which suite row is the export's headline CE.").raw("dataset", sc::string("Dataset name (default: the first dataset).")).raw("variant", sc::string("Variant label: N64-QAT, FP32, N64-QAT k=2, ... (default N64-QAT).")).build())
                    .req(&["spec"]),
            ),
            sc::variant("kind", "regression", "This export's suite report against the reference's. Needs a `suite` step before it.", of("regression").p("against", against()).p("threshold", sc::number("A row regressed when its CE rose by more than this many nats."))),
            sc::variant(
                "kind",
                "chat_gates",
                "chat::gates rollouts (G-TAG and friends). Needs spec.tokenizer to match the model's vocabulary.",
                Obj::new().raw("spec", super::chat_lab_ops::gate_spec().describe("The gates to run (`GateSpec`, as the `gates` op's spec).").build()).req(&["spec"]),
            ),
            sc::variant(
                "kind",
                "diff",
                "modeldiff of the reference against this export.",
                of("diff")
                    .p("against", against())
                    .raw("behaviour", behaviour_spec("Probe documents for the behavioural part."))
                    .p("synthetic_docs", sc::uint("With no `behaviour`: this many 64-token pseudo-random documents (0: weights only)."))
                    .raw("max_levels_changed_pct", sc::number("Fail when more than this % of quantization levels changed."))
                    .raw("max_kl", sc::number("Fail when the behavioural KL exceeds this.")),
            ),
        ],
    )
}

fn p_out_optional() -> (&'static str, Value) {
    p_out_dir("Optional: writes <out_dir>/<job_id>/result.json. Nothing is written without it.")
}

// ---- eval suite v2 -------------------------------------------------------------------------

pub fn suite_schema() -> Value {
    schema(
        &[
            p_models(),
            sc::spec("docs/eval-suite.md, `SuiteSpec`", suite_spec()),
            ("parallel_models", json!({"type": "integer", "minimum": 1, "default": 1, "description": "Models loaded and scored at once; any number, held back only by the memory governor. spec.threads is shared out among them (at least one scoring thread per model). The report is the serial one, in the same order, timing aside."})),
            p_out_optional(),
        ],
        &[],
    )
}

pub fn suite_op(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let mut l = Lab::new("suite", a, &["models", "spec", "out_dir", "parallel_models"])?;
    let mut sv = l.spec_value()?;
    lab::default_threads(ctx, &mut sv, "threads");
    let mut spec: suite::SuiteSpec = lab::parse_spec("suite", sv)?;
    if spec.datasets.is_empty() {
        spec.datasets.push(crate::eval::data::DatasetSpec::Builtin { name: None });
    }
    let out_dir = l.out_dir()?;
    let parallel = l.uint("parallel_models")?.unwrap_or(1).max(1) as usize;
    let refs = l.model_refs()?;
    if parallel > 1 {
        let entries = ctx.select(&refs)?;
        if entries.len() > 1 {
            let datasets = suite::load_datasets(&spec, Some(&ctx.root), Some(&ctx.tok))?;
            let report = suite_across_models(ctx, ctl, &entries, &datasets, &spec, parallel)?;
            return done(ctx, ctl, "suite", &report, &entries.iter().collect::<Vec<_>>(), out_dir.as_ref());
        }
    }
    let models = lab::load_models_parallel(ctx, &refs, parallel)?;
    let datasets = suite::load_datasets(&spec, Some(&ctx.root), Some(&ctx.tok))?;
    let report = or_cancelled(suite::try_run(&models, &datasets, &spec, &ctl.cancel, &mut |p| {
        ctl.set_total(p.tokens_total);
        ctl.progress(p.tokens_done, &format!("{} {} {}", p.model_id, p.variant, p.dataset));
    })?)?;
    done(ctx, ctl, "suite", &report, &entries_of(&models), out_dir.as_ref())
}

/// The eval suite with up to `parallel` models loaded and scored at once: each worker takes
/// the next model, loads it through the governor, scores it (`suite::score_model`) and lets
/// it go. The thread setting is shared out (`spec.threads / workers` scoring threads per
/// model, at least one), so with `spec.threads` given the job runs no more threads than
/// it reserved. The parts are put together in model order (`suite::assemble`): the report
/// is the serial one.
fn suite_across_models(ctx: &Ctx, ctl: &JobCtl, entries: &[Entry], datasets: &[crate::eval::data::Dataset], spec: &suite::SuiteSpec, parallel: usize) -> Result<suite::SuiteReport> {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Mutex;
    let t0 = std::time::Instant::now();
    let workers = parallel.min(entries.len()).max(1);
    let threads = (spec.threads / workers).max(1);
    let (ov, prepaid) = (guard::current(), guard::prepaid());
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let (done_targets, total_targets) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let slots: Vec<Mutex<Option<Result<Option<suite::ModelScores>>>>> = entries.iter().map(|_| Mutex::new(None)).collect();
    let warnings = Mutex::new(Vec::new());
    let one = |e: &Entry| -> Result<Option<suite::ModelScores>> {
        let model = ctx.load(e)?;
        suite::check(&[(e.clone(), model.clone())], datasets)?;
        let targets = suite::model_targets(&model, datasets, spec)?;
        ctl.set_total(total_targets.fetch_add(targets, Ordering::SeqCst) + targets);
        let mut seen = 0usize;
        suite::score_model(e, &model, datasets, spec, threads, &ctl.cancel, &mut |p| {
            let all = done_targets.fetch_add(p.tokens_done - seen, Ordering::SeqCst) + p.tokens_done - seen;
            seen = p.tokens_done;
            ctl.set_total(total_targets.load(Ordering::SeqCst));
            ctl.progress(all, &format!("{} {} {}", p.model_id, p.variant, p.dataset));
        })
    };
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                // the worker runs under the op's overrides, like the op's own thread
                let _frame = guard::enter(ov.clone(), prepaid);
                loop {
                    if failed.load(Ordering::SeqCst) || ctl.cancelled() {
                        break;
                    }
                    let i = next.fetch_add(1, Ordering::SeqCst);
                    let Some(e) = entries.get(i) else { break };
                    let r = one(e);
                    if !matches!(r, Ok(Some(_))) {
                        failed.store(true, Ordering::SeqCst);
                    }
                    *slots[i].lock().unwrap() = Some(r);
                }
                warnings.lock().unwrap().extend(guard::take_warnings());
            });
        }
    });
    guard::add_warnings(warnings.into_inner().unwrap());
    ctl.check()?;
    // the first failure in model order, as the serial run would report it
    let mut parts = Vec::new();
    let mut missing = false;
    for slot in slots {
        match slot.into_inner().unwrap() {
            Some(Ok(Some(part))) => parts.push(part),
            Some(Ok(None)) => return Err(anyhow::Error::new(super::Cancelled)),
            Some(Err(e)) => return Err(e),
            None => missing = true,
        }
    }
    if missing {
        return Err(anyhow::anyhow!("suite: a model was not scored"));
    }
    Ok(suite::assemble(parts, datasets, spec, t0.elapsed().as_secs_f64()))
}

pub fn suite_compare_schema() -> Value {
    let o = Obj::of::<run_compare::CompareSpec>(json!({}));
    let boot = o.default_of("bootstrap");
    let report = |d: &str| json!({"type": ["string", "object"], "description": d});
    schema(
        &[
            ("a", report("The baseline run: a path to a suite result (a `suite` result.json or a bare SuiteReport), or the report object itself (the `report` of a `suite` result, or the whole result).")),
            ("b", report("The candidate run, likewise.")),
            sc::spec("docs/eval-suite.md, `CompareSpec`", o.p("threshold", sc::number("A row regressed when its CE rose by more than this many nats (B against A) and, where an interval exists, the interval lies above zero.")).p("bootstrap", sc::bootstrap(&boot))),
        ],
        &["a", "b"],
    )
}

fn suite_report_of(op: &str, side: &str, v: Option<Value>) -> Result<Value> {
    let v = match v {
        Some(Value::String(path)) => {
            let p = crate::registry::expand_home(&path);
            serde_json::from_str(&std::fs::read_to_string(&p).with_context(|| format!("reading {}", p.display()))?).with_context(|| format!("parsing {}", p.display()))?
        }
        Some(v @ Value::Object(_)) => v,
        _ => return Err(bad(format!("{op}: {side} must be a path or a report object"))),
    };
    // a `suite` op result wraps the library report
    Ok(match v.get("report") {
        Some(r) if r.get("schema").is_some() && v.get("schema").and_then(|s| s.as_str()).map(|s| s.starts_with("lain-eval/suite/v1")).unwrap_or(false) => r.clone(),
        _ => v,
    })
}

pub fn suite_compare(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let mut l = Lab::new("suite_compare", a, &["a", "b", "spec"])?;
    let spec: run_compare::CompareSpec = l.spec()?;
    let ra = suite_report_of("suite_compare", "a", l.take("a"))?;
    let rb = suite_report_of("suite_compare", "b", l.take("b"))?;
    let report = run_compare::compare(&ra, &rb, &spec)?;
    Ok(ctx.finish("suite_compare", json!({"report": report}), &[]))
}

// ---- precision suite ------------------------------------------------------------------------

fn precision_props(doc: &str, body: Obj) -> Value {
    schema(&[p_models(), p_datasets(), sc::spec(doc, body), p_out_optional()], &[])
}

pub fn precision_matrix_schema() -> Value {
    precision_props("docs/precision.md, `MatrixSpec`", precision_matrix_spec(None))
}

pub fn precision_whatif_schema() -> Value {
    precision_props("docs/precision.md, `WhatIfSpec`", precision_whatif_spec(None))
}

pub fn precision_kv_schema() -> Value {
    precision_props("docs/precision.md, `KvSpec`", precision_kv_spec(None))
}

pub fn precision_report_schema() -> Value {
    // the parts the library runs by default, each with its own defaults
    let o = Obj::of::<precision::report::PrecisionSpec>(json!({}));
    let (m, w, k) = (o.default_of("matrix"), o.default_of("whatif"), o.default_of("kv"));
    let part = |body: Obj, what: &str, on: bool| sc::nullable(body.describe(&format!("{what} {}", if on { "Runs by default; null skips it." } else { "Left out or null: skipped." })).build());
    precision_props(
        "docs/precision.md, `PrecisionSpec`",
        o.describe("Which tables to run; a missing one is skipped.")
            .raw("matrix", part(precision_matrix_spec(m.is_object().then_some(&m)), "The ablation matrix (`MatrixSpec`, as precision_matrix).", m.is_object()))
            .raw("whatif", part(precision_whatif_spec(w.is_object().then_some(&w)), "What-if requantization (`WhatIfSpec`, as precision_whatif).", w.is_object()))
            .raw("kv", part(precision_kv_spec(k.is_object().then_some(&k)), "KV-cache precision (`KvSpec`, as precision_kv).", k.is_object())),
    )
}

fn precision_progress(ctl: &JobCtl) -> impl FnMut(precision::PrecisionProgress) + '_ {
    move |p| {
        ctl.set_total(p.tokens_total);
        ctl.progress(p.tokens_done, &format!("{} {} {}", p.stage, p.model_id, p.label));
    }
}

/// The what-if runs hold one requantized weight set per model beyond the two every model
/// already has: booked as `Kind::WhatIf`, so `resources` shows it under `what_if`.
pub fn whatif_hold(ctx: &Ctx, models: &[(Entry, Arc<Model>)]) -> Result<Vec<resources::Reservation>> {
    let mut plan = Plan::new("what-if weight sets");
    for (e, m) in models {
        plan = plan.item(Kind::WhatIf, format!("{} what-if weights", e.id), precision::whatif::extra_bytes(m) as u64);
    }
    guard::admit(ctx, &plan, &guard::current())
}

pub fn precision_matrix(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let mut l = Lab::new("precision_matrix", a, &["models", "datasets", "spec", "out_dir"])?;
    let mut sv = l.spec_value()?;
    lab::default_threads(ctx, &mut sv, "threads");
    let spec: precision::matrix::MatrixSpec = lab::parse_spec("precision_matrix", sv)?;
    let out_dir = l.out_dir()?;
    let datasets = l.datasets(ctx)?;
    let models = l.models(ctx)?;
    let report = or_cancelled(precision::matrix::run(&models, &datasets, &spec, &ctl.cancel, &mut precision_progress(ctl))?)?;
    done(ctx, ctl, "precision_matrix", &report, &entries_of(&models), out_dir.as_ref())
}

pub fn precision_whatif(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let mut l = Lab::new("precision_whatif", a, &["models", "datasets", "spec", "out_dir"])?;
    let mut sv = l.spec_value()?;
    lab::default_threads(ctx, &mut sv, "threads");
    let spec: precision::whatif::WhatIfSpec = lab::parse_spec("precision_whatif", sv)?;
    let out_dir = l.out_dir()?;
    let datasets = l.datasets(ctx)?;
    let models = l.models(ctx)?;
    let _extra = whatif_hold(ctx, &models)?;
    let report = or_cancelled(precision::whatif::run(&models, &datasets, &spec, &ctl.cancel, &mut precision_progress(ctl))?)?;
    done(ctx, ctl, "precision_whatif", &report, &entries_of(&models), out_dir.as_ref())
}

pub fn precision_kv(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let mut l = Lab::new("precision_kv", a, &["models", "datasets", "spec", "out_dir"])?;
    let mut sv = l.spec_value()?;
    lab::default_threads(ctx, &mut sv, "threads");
    let spec: precision::kv::KvSpec = lab::parse_spec("precision_kv", sv)?;
    let out_dir = l.out_dir()?;
    let datasets = l.datasets(ctx)?;
    let models = l.models(ctx)?;
    let report = or_cancelled(precision::kv::run(&models, &datasets, &spec, &ctl.cancel, &mut precision_progress(ctl))?)?;
    done(ctx, ctl, "precision_kv", &report, &entries_of(&models), out_dir.as_ref())
}

pub fn precision_report(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let mut l = Lab::new("precision_report", a, &["models", "datasets", "spec", "out_dir"])?;
    let mut sv = l.spec_value()?;
    for part in ["matrix", "whatif", "kv"] {
        if sv.get(part).map(|p| p.is_object()).unwrap_or(false) {
            lab::default_threads(ctx, &mut sv[part], "threads");
        }
    }
    let spec: precision::report::PrecisionSpec = lab::parse_spec("precision_report", sv)?;
    let out_dir = l.out_dir()?;
    let datasets = l.datasets(ctx)?;
    let models = l.models(ctx)?;
    let _extra = if spec.whatif.is_some() { whatif_hold(ctx, &models)? } else { Vec::new() };
    let report = or_cancelled(precision::report::run(&models, &datasets, &spec, &ctl.cancel, &mut precision_progress(ctl))?)?;
    done(ctx, ctl, "precision_report", &report, &entries_of(&models), out_dir.as_ref())
}

// ---- bulk: prompt matrix, bulk runner, soft targets --------------------------------------------

/// The models a bulk spec runs: `models` when given, else the ones the spec names (grid
/// `models`, `sides`, `teachers`), else every runnable model. A bulk spec names models by
/// ID, so each is handed to the library under its ID.
fn bulk_models(ctx: &Ctx, l: &mut Lab, spec: &Value) -> Result<(Vec<Entry>, Vec<BulkModel>)> {
    let mut refs = l.model_refs()?;
    if refs.is_empty() {
        let mut push = |s: Option<&str>| {
            if let Some(s) = s {
                if !refs.iter().any(|r| r == s) {
                    refs.push(s.to_string());
                }
            }
        };
        for m in spec.get("models").and_then(|m| m.as_array()).into_iter().flatten() {
            push(m.as_str());
        }
        for key in ["sides", "teachers"] {
            for s in spec.get(key).and_then(|m| m.as_array()).into_iter().flatten() {
                push(s.get("model").and_then(|m| m.as_str()));
            }
        }
    }
    let loaded = lab::load_models(ctx, &refs)?;
    let models = loaded.iter().map(|(e, m)| BulkModel { id: e.id.clone(), model: m.clone(), weights_path: Some(e.dir.join("model.safetensors")) }).collect();
    Ok((loaded.into_iter().map(|(e, _)| e).collect(), models))
}

pub fn prompt_matrix_schema() -> Value {
    let o = Obj::of::<bulk::matrix::MatrixSpec>(json!({"prompts": []}));
    let body = prompt_options(grid(o.raw("prompts", sc::array(json!({"type": ["string", "object"]}), "Prompt records (docs/bulk.md): a string (raw text), {\"text\": ...}, {\"prompt\": ...}, {\"messages\": [{\"role\", \"content\"}, ...]} or a chat record."))))
        .p("per_token", sc::boolean("Include every token with its log-probability, entropy and rank."))
        .req(&["prompts"]);
    schema(&[p_models(), sc::spec("docs/bulk.md, `bulk::matrix::MatrixSpec`", body), p_out_optional()], &["spec"])
}

pub fn prompt_matrix(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let mut l = Lab::new("prompt_matrix", a, &["models", "spec", "out_dir"])?;
    let sv = l.spec_value()?;
    let out_dir = l.out_dir()?;
    let (entries, models) = bulk_models(ctx, &mut l, &sv)?;
    let spec: bulk::matrix::MatrixSpec = lab::parse_spec("prompt_matrix", sv)?;
    let report = or_cancelled(bulk::matrix::run_matrix(&models, &ctx.tok, &spec, &ctl.cancel, &mut |d, t| {
        ctl.set_total(t);
        ctl.progress(d, "cells");
    })?)?;
    done(ctx, ctl, "prompt_matrix", &report, &entries.iter().collect::<Vec<_>>(), out_dir.as_ref())
}

pub fn bulk_run_schema() -> Value {
    let o = Obj::of::<bulk::runner::BulkSpec>(json!({"prompts": {"path": ""}}));
    let source = prompt_options(Obj::of::<bulk::prompts::PromptSource>(json!({"path": ""})).describe("The prompt file.").raw("path", sc::string("A .jsonl (one record per line), .json (an array, or {\"prompts\": [...]}) or .txt (one raw prompt per line) file. ~/ expands; a relative path resolves against the models root."))).req(&["path"]).build();
    let body = grid(o.raw("prompts", source))
        .p("format", sc::one_of(&["cells", "corpus"], "cells: analysis records, one per cell. corpus: training-ready records (teacher rollouts) the training tools read."))
        .p("per_token", sc::boolean("`cells` format only: add token_ids and logprobs per record."))
        .p("shard_records", sc::uint("Records per shard file."))
        .p("seed", sc::uint("Base seed; every cell's seed is derived from it and the cell's key."))
        .p("workers", sc::uint("Worker threads. 0 or left out: the cores divided among the jobs running now. Not part of the run's identity: the shards are byte-identical at any count."))
        .raw("label", sc::string("Free text kept in the manifest."))
        .req(&["prompts"]);
    schema(&[p_models(), sc::spec("docs/bulk.md, `BulkSpec`", body), p_out_dir("Required. The run directory itself (shards + manifest.json): calling again with the same spec and out_dir resumes.")], &["spec", "out_dir"])
}

pub fn bulk_run(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let mut l = Lab::new("bulk_run", a, &["models", "spec", "out_dir"])?;
    let mut sv = l.spec_value()?;
    lab::default_threads(ctx, &mut sv, "workers");
    let out_dir = l.need_out_dir("the run's shards and manifest.json are written there")?;
    let (entries, models) = bulk_models(ctx, &mut l, &sv)?;
    let spec: bulk::runner::BulkSpec = lab::parse_spec("bulk_run", sv)?;
    let tok_path = ctx.root.join("tokenizers").join("lain16k.tok");
    let bctx = bulk::runner::BulkCtx { models: &models, tok: &ctx.tok, tok_path: Some(&tok_path), base: Some(&ctx.root) };
    let report = bulk::runner::run_bulk(&bctx, &spec, &out_dir, &ctl.cancel, &mut |p| {
        ctl.set_total(p.cells_total);
        ctl.progress(p.cells_done, "cells");
    })?;
    done(ctx, ctl, "bulk_run", &report, &entries.iter().collect::<Vec<_>>(), None)
}

pub fn distill_dump_schema() -> Value {
    let o = Obj::of::<bulk::soft::SoftSpec>(json!({"dataset": {"kind": "builtin"}, "teachers": []}));
    let body = o
        .raw("dataset", sc::dataset())
        .raw("teachers", sc::array(Obj::new().raw("model", sc::string("A model ID.")).raw("variant", sc::variant_spec("Its variant (default N64-QAT at the model's own top-k).", Some("n64"))).req(&["model"]).build(), "The teachers: one soft-target file each, aligned on the same documents and positions."))
        .p("k", json!({"type": "integer", "minimum": 1, "description": "Top-k token IDs and log-probabilities kept per position. What a dump leaves out is the mass outside the top k."}))
        .p("temperature", json!({"type": "number", "exclusiveMinimum": 0, "description": "The distillation temperature: p_T = softmax(logits / temperature). Dump at the temperature the trainer distils at."}))
        .raw("window", sc::uint("Input tokens per KV window (default: the smallest teacher context)."))
        .p("workers", sc::uint(THREADS))
        .raw("label", sc::string("Free text kept in the manifest."))
        .req(&["dataset", "teachers"]);
    schema(&[p_models(), sc::spec("docs/bulk.md (soft targets), `SoftSpec`", body), p_out_dir("Required. One soft-target file per teacher plus a manifest; calling again resumes.")], &["spec", "out_dir"])
}

pub fn distill_dump(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let mut l = Lab::new("distill_dump", a, &["models", "spec", "out_dir"])?;
    let mut sv = l.spec_value()?;
    lab::default_threads(ctx, &mut sv, "workers");
    let out_dir = l.need_out_dir("the soft-target files are written there")?;
    let (entries, models) = bulk_models(ctx, &mut l, &sv)?;
    let spec: bulk::soft::SoftSpec = lab::parse_spec("distill_dump", sv)?;
    let report = bulk::soft::run_soft(&models, Some(&ctx.tok), Some(&ctx.root), &spec, &out_dir, &ctl.cancel, &mut |p| {
        ctl.set_total(p.docs_total);
        ctl.progress(p.docs_done, "documents");
    })?;
    done(ctx, ctl, "distill_dump", &report, &entries.iter().collect::<Vec<_>>(), None)
}

// ---- model diff ---------------------------------------------------------------------------------

/// The plan items for what `modeldiff` keeps: the exports it reads and loads itself. They
/// are copies of its own, so they are not keyed by the model directory: a model that is
/// also in the cache is counted a second time, because it is in memory a second time.
fn diff_items(mut plan: Plan, what: &str, cost: &modeldiff::DiffCost) -> Plan {
    for e in cost.base.iter().chain(&cost.other) {
        for (kind, label, bytes) in [
            (Kind::Model, "its own loaded copy", e.model_bytes),
            (Kind::Other, "weight file as read", e.file_bytes),
            (Kind::Session, "behaviour probe session", e.session_bytes),
            (Kind::Capture, "behaviour probe activations", e.capture_bytes),
            (Kind::Other, "tensor being compared", e.scratch_bytes),
        ] {
            if bytes > 0 {
                plan = plan.item(kind, format!("{what}: {}, {label}", e.id), bytes);
            }
        }
    }
    if cost.open_bytes > 0 {
        plan = plan.item(Kind::Other, format!("{what}: file buffers while the exports are opened"), cost.open_bytes);
    }
    plan
}

/// What a `model_diff` call will hold (`guard::plan_for`): the base and the costliest of
/// the others, as `modeldiff::cost` counts them, and the one thread it runs on. A
/// reference that does not resolve is left out (the op itself reports it).
pub fn model_diff_plan(ctx: &Ctx, arguments: &Value) -> Plan {
    let plan = Plan::new("model_diff job").threads(1);
    let Some(sv) = arguments.get("spec") else { return plan };
    let dir = |v: &Value| v.as_str().and_then(|r| ctx.resolve(r).ok()).map(|e| e.dir.display().to_string());
    let Some(base) = sv.get("base").and_then(dir) else { return plan };
    let others = sv.get("others").and_then(|o| o.as_array()).map(|o| o.iter().filter_map(dir).collect()).unwrap_or_default();
    let mut spec = modeldiff::DiffSpec::new(base, others);
    let flag = |key: &str| sv.get(key).and_then(|v| v.as_bool()).unwrap_or(true);
    spec.weights = flag("weights");
    spec.quant = flag("quant");
    // only whether there is a probe matters to the cost, not its documents
    let probe = sv.get("behaviour").map(|b| b.is_object()).unwrap_or(false) || arguments.get("probe_dataset").map(|d| !d.is_null()).unwrap_or(false);
    spec.behaviour = probe.then(|| modeldiff::BehaviourSpec::new(Vec::new()));
    diff_items(plan, "model_diff", &modeldiff::cost(&spec, &[]))
}

pub fn model_diff_schema() -> Value {
    let o = Obj::of::<modeldiff::DiffSpec>(json!({"base": "", "others": []}));
    let body = o
        .raw("base", sc::string("The base: a model ID, or an export directory with config.json and model.safetensors."))
        .raw("others", sc::strings("Model IDs or export directories compared against the base, one pair each."))
        .p("weights", sc::boolean("Per-tensor FP32 statistics (reads both weight files)."))
        .p("quant", sc::boolean("Statistics on the N64 weight set and the quantization grid (loads both models)."))
        .raw("behaviour", behaviour_spec("Probe documents as token IDs. Required here unless `probe_dataset` is given, which fills them."))
        .p("top", sc::uint("Length of the ranked \"what changed most\" list."))
        .req(&["base", "others"]);
    let mut probe = sc::dataset();
    probe["description"] = json!("Optional: one dataset (docs/eval-suite.md, `DatasetSpec`) tokenized here and used as spec.behaviour.docs, so the behaviour probe can be given as text.");
    schema(&[sc::spec("docs/modeldiff.md, `DiffSpec`", body), ("probe_dataset", probe), p_out_optional()], &["spec"])
}

pub fn model_diff(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let mut l = Lab::new("model_diff", a, &["spec", "probe_dataset", "out_dir"])?;
    let mut sv = l.spec_value()?;
    let out_dir = l.out_dir()?;
    // IDs become export directories; the library reads the files itself
    let mut entries: Vec<Entry> = Vec::new();
    let mut to_dir = |v: &Value| -> Result<Value> {
        let r = v.as_str().ok_or_else(|| bad("model_diff: spec.base and spec.others are model IDs or directories"))?;
        let e = ctx.resolve(r)?;
        let d = json!(e.dir.display().to_string());
        entries.push(e);
        Ok(d)
    };
    let base = to_dir(sv.get("base").ok_or_else(|| bad("model_diff: spec.base is required"))?)?;
    let others: Vec<Value> = sv.get("others").and_then(|o| o.as_array()).ok_or_else(|| bad("model_diff: spec.others (array) is required"))?.iter().map(&mut to_dir).collect::<Result<_>>()?;
    sv["base"] = base;
    sv["others"] = Value::Array(others);
    if let Some(ds) = l.typed::<crate::eval::data::DatasetSpec>("probe_dataset")? {
        let ds = crate::eval::data::load(&ds, Some(&ctx.root), Some(&ctx.tok))?;
        if !sv.get("behaviour").map(|b| b.is_object()).unwrap_or(false) {
            sv["behaviour"] = json!({});
        }
        sv["behaviour"]["docs"] = serde_json::to_value(modeldiff::probe_docs_from(&ds))?;
    }
    let spec: modeldiff::DiffSpec = lab::parse_spec("model_diff", sv)?;
    let report = or_cancelled(modeldiff::run(&spec, &ctl.cancel, &mut |p| {
        ctl.set_total(p.total.max(1));
        ctl.progress(p.done, &format!("{} pair {}/{}", p.stage, p.pair + 1, p.pairs));
    })?)?;
    done(ctx, ctl, "model_diff", &report, &entries.iter().collect::<Vec<_>>(), out_dir.as_ref())
}

// ---- checkpoint watcher -------------------------------------------------------------------------

pub fn watch_schema() -> Value {
    let o = Obj::of::<watch::WatchSpec>(json!({"dirs": [], "ledger": "", "steps": []}));
    let body = o
        .describe("Required unless `summarize` is given.")
        .raw("dirs", sc::strings("Directories to watch. Each is an export itself or a parent whose immediate subdirectories are exports."))
        .raw("ledger", sc::string("The JSONL ledger: one record is appended per export."))
        .raw("artifacts_dir", sc::string("Where per-export artifacts go (default: the ledger path with extension `artifacts`)."))
        .p("settle_ms", sc::uint("An export is ready when its files have not changed for this long."))
        .p("poll_ms", sc::uint("How often the directories are scanned."))
        .p("once", sc::boolean("Process what is ready now and return. Without it the job runs until cancelled."))
        .p("force", sc::boolean("Run exports again even when the ledger has them (once per run)."))
        .raw("max_exports", sc::uint("Stop after this many exports have been processed in this run."))
        .raw("baseline", sc::string("A baseline export, evaluated first when the ledger does not have it."))
        .raw("tokenizer", sc::string("LNKT tokenizer for text datasets and the chat gates (default: the root's)."))
        .raw("data_base", sc::string("Base directory for relative dataset paths (default: the models root)."))
        .raw("steps", sc::array(watch_step(), "The gate steps, run in order on every new export."))
        .req(&["dirs", "ledger", "steps"]);
    schema(&[sc::spec("docs/watch.md, `WatchSpec`", body), p_str("summarize", "Instead of watching: a ledger path whose trends are returned (no model is loaded, `spec` is not needed).")], &[])
}

/// The watcher's spec with the defaults only the ops layer knows (the root's tokenizer and
/// the root as the base of relative dataset paths).
fn watch_spec(ctx: &Ctx, mut sv: Value) -> Result<watch::WatchSpec> {
    if sv.get("tokenizer").map(|t| t.is_null()).unwrap_or(true) {
        sv["tokenizer"] = json!(ctx.root.join("tokenizers").join("lain16k.tok").display().to_string());
    }
    if sv.get("data_base").map(|t| t.is_null()).unwrap_or(true) {
        sv["data_base"] = json!(ctx.root.display().to_string());
    }
    lab::parse_spec("watch", sv)
}

/// The plan items for what the watcher holds while it runs its steps on one export
/// (`watch::WatchCost`): its own loaded copy, the file while it is loaded, the step
/// sessions, and what a `diff` step adds. Unkeyed, like `diff_items`: the watcher does not
/// use the model cache.
fn export_items(mut plan: Plan, cost: &watch::WatchCost) -> Plan {
    let Some(id) = &cost.export else { return plan };
    plan = plan.item(Kind::Model, format!("watch: {id} under test, its own loaded copy"), cost.model_bytes);
    plan = plan.item(Kind::Other, format!("watch: {id}, weight file while it is loaded"), cost.file_bytes);
    if cost.session_bytes > 0 {
        for i in 0..cost.sessions {
            plan = plan.item(Kind::Session, format!("watch: {id} step session #{}", i + 1), cost.session_bytes);
        }
    }
    match &cost.diff {
        Some(diff) => diff_items(plan, "watch diff", diff),
        None => plan,
    }
}

fn watch_spec_of(ctx: &Ctx, arguments: &Value) -> Option<watch::WatchSpec> {
    if arguments.get("summarize").map(|s| !s.is_null()).unwrap_or(false) {
        return None;
    }
    arguments.get("spec").filter(|s| s.is_object()).and_then(|sv| watch_spec(ctx, sv.clone()).ok())
}

/// What a `watch` job holds from start to end (`guard::plan_for`): its worker threads (the
/// `suite` step's; one otherwise). The exports are not in it: the watcher is idle between
/// exports, and may be started before the first one exists, so it asks for each export's
/// memory when it is about to load it (`watch_op`), and gives it back when the export's
/// steps have ended. `summarize` loads nothing.
pub fn watch_job_plan(ctx: &Ctx, arguments: &Value) -> Plan {
    let threads = watch_spec_of(ctx, arguments).map(|spec| watch::step_threads(&spec.steps)).unwrap_or(1);
    Plan::new("watch job").threads(threads.max(1))
}

/// For `resources_preflight`: the job's plan with what the watcher would ask for the
/// costliest export it can see now (`watch::cost`).
pub fn watch_preview(ctx: &Ctx, arguments: &Value) -> Plan {
    let plan = watch_job_plan(ctx, arguments);
    match watch_spec_of(ctx, arguments) {
        Some(spec) => export_items(plan, &watch::cost(&spec)),
        None => plan,
    }
}

pub fn watch_op(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let mut l = Lab::new("watch", a, &["spec", "summarize"])?;
    if let Some(ledger) = l.string("summarize")? {
        let trends = watch::summarize(&crate::registry::expand_home(&ledger))?;
        return Ok(ctx.finish("watch", json!({"trends": trends, "ledger": ledger}), &[]));
    }
    let spec = watch_spec(ctx, l.spec_value()?)?;
    // the watcher loads exports itself, one at a time: each is admitted by the governor
    // before it is loaded, under the overrides in force for this op, and its reservation
    // is held until its steps have ended. A refusal ends a `once` run with the refusal;
    // otherwise the export waits for memory and is asked for again at the next poll.
    let mut admit = |cost: &watch::WatchCost| -> Result<Box<dyn std::any::Any>> {
        let plan = export_items(Plan::new(format!("watch: {}", cost.export.as_deref().unwrap_or("export"))), cost);
        Ok(Box::new(guard::admit(ctx, &plan, &guard::current())?))
    };
    let mut progress = |p: watch::WatchProgress| {
        ctl.set_total(p.total.max(1));
        ctl.progress(p.done, &format!("{} {}", p.export, p.step));
    };
    let report = watch::run_admitted(&spec, &ctl.cancel, &mut progress, &mut admit)?;
    Ok(ctx.finish("watch", json!({"report": report}), &[]))
}
