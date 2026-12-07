//! Checkpoint watcher (`lain_eval::watch`) on the tiny fixture models, staged into a temp
//! directory the way a training run would drop exports. Nothing is written outside the
//! system temp directory.

use lain_eval::model::{Model, QuantMode, Session};
use lain_eval::watch::{self, GateStep, Readiness, Record, Status, StepCx, StepResult, StepStatus, WatchSpec};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn source() -> PathBuf {
    fixtures().join("root_tiny/models/tiny-dense")
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("lain-eval-watch-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Rewrites one F32 tensor of a safetensors file in place.
fn edit_tensor(path: &Path, name: &str, f: impl Fn(usize, f32) -> f32) {
    let mut bytes = std::fs::read(path).unwrap();
    let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&bytes[8..8 + n]).unwrap();
    let off = header[name]["data_offsets"].as_array().unwrap_or_else(|| panic!("no tensor {name}"));
    let (start, end) = (8 + n + off[0].as_u64().unwrap() as usize, 8 + n + off[1].as_u64().unwrap() as usize);
    for (i, c) in bytes[start..end].chunks_exact_mut(4).enumerate() {
        let v = f32::from_le_bytes(c.try_into().unwrap());
        c.copy_from_slice(&f(i, v).to_le_bytes());
    }
    std::fs::write(path, bytes).unwrap();
}

/// A complete export in `dir`; `worse` flips the sign of the final norm, which turns the
/// model's most likely tokens into its least likely ones.
fn export(dir: &Path, worse: bool) {
    std::fs::create_dir_all(dir).unwrap();
    // written, not copied: `fs::copy` keeps the fixture's modification time on some systems
    for f in ["config.json", "model.safetensors"] {
        std::fs::write(dir.join(f), std::fs::read(source().join(f)).unwrap()).unwrap();
    }
    if worse {
        edit_tensor(&dir.join("model.safetensors"), "final_norm.weight", |_, v| -v);
    }
}

/// Documents the fixture model itself finds likely (its own greedy continuations), so a
/// damaged copy scores clearly worse on them. Returns the dataset file.
fn probe_dataset(dir: &Path) -> PathBuf {
    let model = Arc::new(Model::load(&source()).unwrap());
    let mut docs = Vec::new();
    for d in 0..8u32 {
        let mut s = Session::new(model.clone(), QuantMode::N64);
        let mut tokens = vec![40 + d * 37];
        for _ in 0..40 {
            let logits = s.step(*tokens.last().unwrap());
            let mut best = 0usize;
            for (i, &v) in logits.iter().enumerate() {
                if v > logits[best] {
                    best = i;
                }
            }
            tokens.push(best as u32);
        }
        docs.push(json!({"id": format!("greedy-{d}"), "tokens": tokens}));
    }
    let p = dir.join("probe.json");
    std::fs::write(&p, serde_json::to_string(&json!({"docs": docs})).unwrap()).unwrap();
    p
}

/// A watch spec with the usual steps: suite, regression against the previous export, diff.
fn spec(watch_dir: &Path, work: &Path, dataset: &Path) -> WatchSpec {
    serde_json::from_value(json!({
        "dirs": [watch_dir],
        "ledger": work.join("index.jsonl"),
        "settle_ms": 0,
        "poll_ms": 30,
        "once": true,
        "steps": [
            {"kind": "suite", "spec": {"datasets": [{"kind": "tokens", "path": dataset, "name": "probe"}], "threads": 2}, "require_qat_gate": false},
            {"kind": "regression", "threshold": 0.05},
            {"kind": "diff", "synthetic_docs": 2}
        ]
    }))
    .unwrap()
}

fn run(spec: &WatchSpec) -> watch::WatchReport {
    watch::run(spec, &AtomicBool::new(false), &mut |_| {}).unwrap()
}

fn step<'a>(r: &'a Record, name: &str) -> &'a StepResult {
    r.steps.iter().find(|s| s.step == name).unwrap_or_else(|| panic!("no step {name} in {:?}", r.steps))
}

fn ledger(work: &Path) -> Vec<Record> {
    watch::read_ledger(&work.join("index.jsonl")).unwrap().0
}

#[test]
fn readiness_never_accepts_a_half_written_export() {
    let d = tmp("ready");
    let e = d.join("step-1");
    std::fs::create_dir_all(&e).unwrap();
    let now = || SystemTime::now() + Duration::from_secs(1);
    let pending = |e: &Path| match watch::readiness(e, Duration::ZERO, now()) {
        Readiness::Pending(why) => why,
        Readiness::Ready => panic!("accepted an incomplete export"),
    };
    assert!(pending(&e).contains("config.json missing"));
    std::fs::write(e.join("config.json"), "{ \"id\": \"x\", \"model_con").unwrap();
    assert!(pending(&e).contains("model.safetensors missing"));
    let full = std::fs::read(source().join("model.safetensors")).unwrap();
    std::fs::write(e.join("model.safetensors"), &full[..4]).unwrap();
    assert!(pending(&e).contains("does not parse yet"), "torn config first");
    std::fs::copy(source().join("config.json"), e.join("config.json")).unwrap();
    assert!(pending(&e).contains("header"), "4 bytes of weights");
    std::fs::write(e.join("model.safetensors"), &full[..full.len() / 2]).unwrap();
    let why = pending(&e);
    assert!(why.contains("its header says") && why.contains(&full.len().to_string()), "{why}");
    let mut longer = full.clone();
    longer.extend_from_slice(&[0u8; 16]);
    std::fs::write(e.join("model.safetensors"), &longer).unwrap();
    assert!(pending(&e).contains("its header says"), "trailing bytes are not a finished file either");
    std::fs::write(e.join("model.safetensors"), &full).unwrap();
    assert_eq!(watch::readiness(&e, Duration::ZERO, now()), Readiness::Ready);
    // a file changed inside the settle interval is still settling
    match watch::readiness(&e, Duration::from_secs(3600), SystemTime::now()) {
        Readiness::Pending(why) => assert!(why.starts_with("settling"), "{why}"),
        Readiness::Ready => panic!("ignored the settle interval"),
    }
    // discovery: children of a watched directory, or the directory itself
    assert_eq!(watch::discover(&[d.clone()]), vec![e.clone()]);
    assert_eq!(watch::discover(&[e.clone()]), vec![e.clone()]);
    std::fs::create_dir_all(d.join(".hidden")).unwrap();
    std::fs::create_dir_all(d.join("not-an-export")).unwrap();
    assert_eq!(watch::discover(&[d.clone()]).len(), 1);
    let _ = std::fs::remove_dir_all(&d);
}

/// The life of a run: half-written, complete, a second export, a worse one, a rerun, a
/// torn ledger, an interrupted evaluation, and a forced rerun.
#[test]
fn exports_are_evaluated_once_compared_and_regressions_flagged() {
    let d = tmp("run");
    let (watch_dir, work) = (d.join("exports"), d.join("work"));
    std::fs::create_dir_all(&watch_dir).unwrap();
    std::fs::create_dir_all(&work).unwrap();
    let ws = spec(&watch_dir, &work, &probe_dataset(&work));

    // nothing there yet
    let r = run(&ws);
    assert!(r.processed.is_empty() && r.pending.is_empty() && r.polls == 1);
    assert!(!work.join("index.jsonl").exists(), "no ledger until there is a record");

    // a half-written export is seen, reported as pending, and not evaluated
    let e1 = watch_dir.join("step-0001");
    std::fs::create_dir_all(&e1).unwrap();
    std::fs::copy(source().join("config.json"), e1.join("config.json")).unwrap();
    let full = std::fs::read(source().join("model.safetensors")).unwrap();
    std::fs::write(e1.join("model.safetensors"), &full[..full.len() / 3]).unwrap();
    let r = run(&ws);
    assert!(r.processed.is_empty());
    assert_eq!(r.pending.len(), 1);
    assert!(r.pending[0].reason.contains("its header says"), "{}", r.pending[0].reason);
    assert!(ledger(&work).is_empty());

    // complete: evaluated once
    std::fs::write(e1.join("model.safetensors"), &full).unwrap();
    let r = run(&ws);
    assert_eq!(r.processed.len(), 1);
    let rec = &r.processed[0];
    assert_eq!((rec.id.as_str(), rec.model_id.as_str(), rec.role.as_str(), rec.seq), ("step-0001", "tiny-dense", "export", 1));
    assert_eq!(rec.status, Status::Pass, "{:?}", rec.steps);
    assert_eq!(step(rec, "suite").status, StepStatus::Pass);
    assert_eq!(step(rec, "regression").status, StepStatus::Skipped, "nothing to compare the first export with");
    assert_eq!(step(rec, "diff").status, StepStatus::Skipped);
    let ce1 = rec.metrics["ce"];
    assert!(ce1 > 0.0 && ce1 < 6.0, "the model scores its own greedy text below uniform (ln 512 = 6.24): {ce1}");
    assert!(rec.metrics.contains_key("ce/probe/N64-QAT") && rec.metrics.contains_key("ce/probe/FP32"));
    assert!(rec.metrics.keys().any(|k| k.starts_with("qat_delta_pct/")));
    assert!(rec.previous.is_none() && rec.weights_sha256.len() == 64);
    let art = PathBuf::from(rec.artifacts.as_ref().unwrap());
    for f in ["record.json", "suite.json", "suite.md"] {
        assert!(art.join(f).is_file(), "{f}");
    }
    assert!(art.starts_with(&work), "artifacts stay beside the ledger");
    assert_eq!(ledger(&work).len(), 1);
    assert!(!std::fs::read_dir(&work).unwrap().flatten().any(|e| e.file_name().to_string_lossy().contains(".tmp-")), "no temp file left behind");

    // a rerun does nothing
    let r = run(&ws);
    assert!(r.processed.is_empty());
    assert_eq!(r.already_known, 1);
    assert_eq!(ledger(&work).len(), 1);

    // a second export, identical weights: compared with the first, no regression
    std::thread::sleep(Duration::from_millis(20));
    export(&watch_dir.join("step-0002"), false);
    let r = run(&ws);
    assert_eq!(r.processed.len(), 1);
    let rec = &r.processed[0];
    assert_eq!((rec.id.as_str(), rec.status), ("step-0002", Status::Pass));
    assert_eq!(rec.previous.as_deref(), Some(ledger(&work)[0].key.as_str()));
    let reg = step(rec, "regression");
    assert_eq!(reg.status, StepStatus::Pass, "{}", reg.message);
    assert!(reg.numbers["regression/max_delta"].abs() < 1e-12, "{reg:?}");
    assert_eq!(reg.numbers["regression/rows"], 2.0);
    let diff = step(rec, "diff");
    assert_eq!(diff.status, StepStatus::Pass);
    assert_eq!((diff.numbers["diff/total_rel_l2"], diff.numbers["diff/tensors_changed"], diff.numbers["diff/kl"]), (0.0, 0.0, 0.0));
    assert_eq!(diff.numbers["diff/top1_agree_pct"], 100.0);

    // a deliberately worse export is flagged
    std::thread::sleep(Duration::from_millis(20));
    export(&watch_dir.join("step-0003"), true);
    let r = run(&ws);
    assert_eq!(r.processed.len(), 1);
    let bad = &r.processed[0];
    assert_eq!((bad.id.as_str(), bad.status), ("step-0003", Status::Fail));
    let reg = step(bad, "regression");
    assert_eq!(reg.status, StepStatus::Fail, "{}", reg.message);
    assert!(reg.numbers["regression/max_delta"] > 1.0 && reg.numbers["regression/regressed_rows"] >= 1.0, "{reg:?}");
    assert!(reg.message.contains("step-0002"), "{}", reg.message);
    assert!(bad.metrics["ce"] > ce1 + 1.0);
    let diff = step(bad, "diff");
    assert_eq!(diff.numbers["diff/tensors_changed"], 1.0, "only final_norm changed");
    assert!(diff.numbers["diff/kl"] > 0.0 && diff.message.contains("diverging"), "{}", diff.message);
    assert!(PathBuf::from(bad.artifacts.as_ref().unwrap()).join("regression.json").is_file());
    // trends over the ledger
    let t = &r.trends;
    assert_eq!((t.exports, t.passed), (3, 2));
    assert_eq!(t.failed, vec!["step-0003"]);
    assert_eq!(t.regressions, vec!["step-0003"]);
    let ce = t.metrics.iter().find(|m| m.metric == "ce").unwrap();
    assert_eq!(ce.better, "lower");
    assert_eq!(ce.points.iter().map(|p| p.id.as_str()).collect::<Vec<_>>(), ["step-0001", "step-0002", "step-0003"]);
    assert_eq!(ce.best.id, "step-0001");
    assert_eq!(ce.last.id, "step-0003");
    assert_eq!(ce.worse_than_previous, vec!["step-0003"]);
    assert!(r.to_markdown().contains("Regressions: step-0003"));
    assert_eq!(watch::summarize(&work.join("index.jsonl")).unwrap(), r.trends);

    // an interrupted append: a torn last line is skipped and nothing is rerun
    let path = work.join("index.jsonl");
    let mut text = std::fs::read_to_string(&path).unwrap();
    text.push_str("{\"schema\":\"lain-eval/watch-rec");
    std::fs::write(&path, &text).unwrap();
    let r = run(&ws);
    assert_eq!((r.bad_ledger_lines, r.processed.len(), r.already_known), (1, 0, 3));
    assert_eq!(ledger(&work).len(), 3);

    // an interrupted evaluation: artifacts on disk but no ledger line means "not done"
    std::thread::sleep(Duration::from_millis(20));
    export(&watch_dir.join("step-0004"), false);
    std::fs::create_dir_all(work.join("index.artifacts/0004-step-0004")).unwrap();
    std::fs::write(work.join("index.artifacts/0004-step-0004/suite.json"), "{ torn").unwrap();
    let r = run(&ws);
    assert_eq!(r.processed.len(), 1);
    let rec = &r.processed[0];
    assert_eq!(rec.id, "step-0004");
    // the previous export is the failed one; this one is better than it, so no regression
    assert_eq!(step(rec, "regression").status, StepStatus::Pass);
    assert!(step(rec, "regression").numbers["regression/max_delta"] < -1.0);
    assert_eq!(watch::read_ledger(&path).unwrap(), (ledger(&work), 0), "the torn line was dropped by the append");
    assert_eq!(ledger(&work).len(), 4);

    // a changed export in the same directory is a new export
    edit_tensor(&watch_dir.join("step-0004/model.safetensors"), "final_norm.weight", |_, v| v * 1.01);
    let r = run(&ws);
    assert_eq!(r.processed.len(), 1);
    assert_eq!(r.processed[0].id, "step-0004");
    assert_eq!(r.trends.exports, 5);

    // forced: everything found is run again, once
    let mut forced = ws.clone();
    forced.force = true;
    let r = run(&forced);
    assert_eq!(r.processed.len(), 4, "the four directories present");
    assert_eq!(ledger(&work).len(), 9);
    assert_eq!(r.trends.exports, 5, "trends keep the latest record of each export");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn settle_interval_cancel_and_the_polling_loop() {
    let d = tmp("loop");
    let (watch_dir, work) = (d.join("exports"), d.join("work"));
    std::fs::create_dir_all(&watch_dir).unwrap();
    std::fs::create_dir_all(&work).unwrap();
    let ws = spec(&watch_dir, &work, &probe_dataset(&work));
    export(&watch_dir.join("a"), false);

    // inside the settle interval the export is pending
    let mut settling = ws.clone();
    settling.settle_ms = 3_600_000;
    let r = run(&settling);
    assert!(r.processed.is_empty());
    assert!(r.pending[0].reason.starts_with("settling"), "{}", r.pending[0].reason);

    // a copy that keeps the source's old modification times still settles from its arrival
    let kept = d.join("kept");
    std::fs::create_dir_all(&kept).unwrap();
    for f in ["config.json", "model.safetensors"] {
        std::fs::copy(source().join(f), kept.join(f)).unwrap();
        let old = std::time::SystemTime::now() - std::time::Duration::from_secs(7 * 86_400);
        std::fs::File::options().write(true).open(kept.join(f)).unwrap().set_modified(old).unwrap();
    }
    match watch::readiness(&kept, std::time::Duration::from_secs(3600), std::time::SystemTime::now()) {
        Readiness::Pending(why) => assert!(why.starts_with("settling: the directory"), "{why}"),
        Readiness::Ready => panic!("week-old file times hid an export that arrived just now"),
    }

    // cancelled before it starts: nothing is recorded
    let cancel = AtomicBool::new(true);
    let r = watch::run(&ws, &cancel, &mut |_| {}).unwrap();
    assert!(r.cancelled && r.processed.is_empty());
    assert!(ledger(&work).is_empty());

    // cancelled in the middle of a step: still nothing recorded, and a later run does it
    let cancel = AtomicBool::new(false);
    let r = watch::run(&ws, &cancel, &mut |p| {
        if p.step == "suite" {
            cancel.store(true, Ordering::Relaxed);
        }
    })
    .unwrap();
    assert!(r.cancelled && r.processed.is_empty() && ledger(&work).is_empty());

    // the polling loop picks up an export that appears while it runs, then stops at the cap
    let mut looping = ws.clone();
    looping.once = false;
    looping.max_exports = Some(2);
    let late = watch_dir.join("b");
    let writer = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(250));
        export(&late, false);
    });
    let mut steps_seen = std::collections::BTreeSet::new();
    let r = watch::run(&looping, &AtomicBool::new(false), &mut |p| {
        steps_seen.insert(p.step);
    })
    .unwrap();
    writer.join().unwrap();
    assert_eq!(r.processed.iter().map(|x| x.id.as_str()).collect::<Vec<_>>(), ["a", "b"]);
    assert!(r.polls > 1, "it polled until the second export arrived");
    assert!(!r.cancelled);
    assert!(steps_seen.contains("suite") && steps_seen.contains("diff"), "{steps_seen:?}");

    // a watcher with no directories is a usage error
    let mut none = ws.clone();
    none.dirs.clear();
    assert!(watch::run(&none, &AtomicBool::new(false), &mut |_| {}).is_err());
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn baseline_verify_chat_gates_and_unsupported_exports() {
    let d = tmp("gates");
    let (watch_dir, work, base) = (d.join("exports"), d.join("work"), d.join("baseline"));
    std::fs::create_dir_all(&watch_dir).unwrap();
    std::fs::create_dir_all(&work).unwrap();
    export(&base, false);
    std::fs::copy(source().join("golden_check.json"), base.join("golden_check.json")).unwrap();
    let dataset = probe_dataset(&work);
    let ws: WatchSpec = serde_json::from_value(json!({
        "dirs": [watch_dir],
        "ledger": work.join("index.jsonl"),
        "settle_ms": 0,
        "once": true,
        "baseline": base,
        "tokenizer": fixtures().join("root_tiny/tokenizers/lain16k.tok"),
        "steps": [
            {"kind": "verify"},
            {"kind": "suite", "spec": {"datasets": [{"kind": "tokens", "path": dataset, "name": "probe"}], "variants": [{"quant": "n64"}], "threads": 1}, "max_ce": 6.0},
            {"kind": "regression", "against": "baseline", "threshold": 0.05},
            {"kind": "chat_gates", "spec": {"source": {"kind": "records", "records": ["<|user|>hello<|end|>\n<|lain|>", "<|user|>are you there<|end|>\n<|lain|>"]}, "max_new_tokens": 12}},
            {"kind": "diff", "against": "baseline", "max_kl": 0.5, "synthetic_docs": 2}
        ]
    }))
    .unwrap();

    // the baseline is evaluated first, with its golden file
    let r = run(&ws);
    assert_eq!(r.processed.len(), 1);
    let b = &r.processed[0];
    assert_eq!((b.role.as_str(), b.id.as_str()), ("baseline", "baseline"));
    let v = step(b, "verify");
    assert_eq!(v.status, StepStatus::Pass, "{}", v.message);
    assert!(v.numbers["verify/fp32/top8_mae"] < 1e-4 && v.numbers.contains_key("verify/qat_sim/max_err"));
    let g = step(b, "chat_gates");
    assert!(matches!(g.status, StepStatus::Pass | StepStatus::Fail), "{g:?}");
    assert_eq!(g.numbers["gates/rollouts"], 2.0);
    assert!(g.numbers.contains_key("gates/tag_syntax_pct") && g.artifact.is_some());
    assert_eq!(step(b, "regression").status, StepStatus::Skipped);
    assert!(b.metrics.contains_key("ce/probe/N64-QAT") && !b.metrics.contains_key("ce/probe/FP32"), "one variant asked for");

    // a good export has no golden file: verify is skipped, the rest compares with the baseline
    export(&watch_dir.join("good"), false);
    // a damaged one carries the baseline's golden file, which it no longer matches
    std::thread::sleep(Duration::from_millis(20));
    export(&watch_dir.join("worse"), true);
    std::fs::copy(source().join("golden_check.json"), watch_dir.join("worse/golden_check.json")).unwrap();
    // and one the engine refuses
    std::thread::sleep(Duration::from_millis(20));
    export(&watch_dir.join("zz-refused"), false);
    let cfg_path = watch_dir.join("zz-refused/config.json");
    let mut cfg: Value = serde_json::from_str(&std::fs::read_to_string(&cfg_path).unwrap()).unwrap();
    cfg["model_config"]["arch_type"] = "something-new".into();
    std::fs::write(&cfg_path, serde_json::to_string(&cfg).unwrap()).unwrap();

    let r = run(&ws);
    assert_eq!(r.processed.iter().map(|x| x.id.as_str()).collect::<Vec<_>>(), ["good", "worse", "zz-refused"]);
    let good = &r.processed[0];
    assert_eq!(good.status, if step(good, "chat_gates").status == StepStatus::Fail { Status::Fail } else { Status::Pass });
    assert_eq!(step(good, "verify").status, StepStatus::Skipped);
    assert_eq!(step(good, "regression").status, StepStatus::Pass);
    assert!(step(good, "regression").message.contains("against baseline"));
    assert_eq!(step(good, "diff").status, StepStatus::Pass);

    let worse = &r.processed[1];
    assert_eq!(worse.status, Status::Fail);
    assert_eq!(step(worse, "verify").status, StepStatus::Fail, "{}", step(worse, "verify").message);
    let s = step(worse, "suite");
    assert_eq!(s.status, StepStatus::Fail, "above max_ce: {}", s.message);
    assert!(s.message.contains("above the limit"));
    assert_eq!(step(worse, "regression").status, StepStatus::Fail);
    let diff = step(worse, "diff");
    assert_eq!(diff.status, StepStatus::Fail, "KL above the limit: {}", diff.message);

    let refused = &r.processed[2];
    assert_eq!(refused.status, Status::Error);
    assert_eq!(refused.steps.len(), 1);
    assert!(refused.steps[0].message.contains("arch_type"), "{}", refused.steps[0].message);
    // an export that errored is not retried on every poll
    let r = run(&ws);
    assert!(r.processed.is_empty());
    assert_eq!(r.already_known, 3);
    assert_eq!(r.trends.errors, vec!["zz-refused"]);

    // without a tokenizer the chat gates are skipped; a required golden file that is missing fails
    let mut bare = ws.clone();
    bare.tokenizer = None;
    bare.baseline = None;
    bare.force = true;
    bare.dirs = vec![watch_dir.join("good").display().to_string()];
    bare.steps = serde_json::from_value(json!([{"kind": "verify", "required": true}, {"kind": "chat_gates", "spec": {"source": {"kind": "records", "records": ["<|user|>hi<|end|>\n<|lain|>"]}}}])).unwrap();
    let r = run(&bare);
    assert_eq!(r.processed.len(), 1, "a watched directory may be an export itself");
    assert_eq!(step(&r.processed[0], "verify").status, StepStatus::Fail);
    assert_eq!(step(&r.processed[0], "chat_gates").status, StepStatus::Skipped);

    // a baseline that is not a complete export is refused up front
    let mut broken = ws.clone();
    broken.baseline = Some(d.join("missing").display().to_string());
    assert!(watch::run(&broken, &AtomicBool::new(false), &mut |_| {}).is_err());
    let _ = std::fs::remove_dir_all(&d);
}

/// A gate supplied by the caller through the `GateStep` trait.
struct MaxParams(u64);

impl GateStep for MaxParams {
    fn name(&self) -> String {
        "max_params".into()
    }
    fn run(&self, cx: &mut StepCx<'_>) -> Option<StepResult> {
        let n = cx.model.n_params;
        let mut r = StepResult::new(&self.name(), if n <= self.0 { StepStatus::Pass } else { StepStatus::Fail }, format!("{n} parameters, limit {}", self.0));
        r.numbers.insert("params".into(), n as f64);
        Some(r)
    }
}

#[test]
fn custom_gate_steps_and_spec_round_trip() {
    let d = tmp("custom");
    let (watch_dir, work) = (d.join("exports"), d.join("work"));
    export(&watch_dir.join("only"), false);
    std::fs::create_dir_all(&work).unwrap();
    let ws = WatchSpec { settle_ms: 0, once: true, ..WatchSpec::new(vec![watch_dir.display().to_string()], work.join("index.jsonl").display().to_string(), Vec::new()) };
    let steps: Vec<Box<dyn GateStep>> = vec![Box::new(MaxParams(1_000_000)), Box::new(MaxParams(10))];
    let r = watch::run_with(&ws, &steps, &AtomicBool::new(false), &mut |_| {}).unwrap();
    let rec = &r.processed[0];
    assert_eq!(rec.status, Status::Fail);
    assert_eq!(rec.steps.iter().map(|s| s.status).collect::<Vec<_>>(), [StepStatus::Pass, StepStatus::Fail]);
    assert!(rec.metrics["params"] > 10.0);

    // specs and reports are serde both ways; defaults fill in
    let ws: WatchSpec = serde_json::from_value(json!({"dirs": ["x"], "ledger": "l.jsonl", "steps": [{"kind": "verify"}, {"kind": "regression"}, {"kind": "diff"}]})).unwrap();
    assert_eq!((ws.settle_ms, ws.poll_ms, ws.once, ws.force), (2000, 5000, false, false));
    let again: WatchSpec = serde_json::from_str(&serde_json::to_string(&ws).unwrap()).unwrap();
    assert_eq!(serde_json::to_value(&again).unwrap(), serde_json::to_value(&ws).unwrap());
    let report: watch::WatchReport = serde_json::from_str(&r.to_json()).unwrap();
    assert_eq!((report.schema.as_str(), report.processed.len()), (watch::SCHEMA, 1));
    assert_eq!(report.processed[0].schema, watch::RECORD_SCHEMA);
    let _ = std::fs::remove_dir_all(&d);
}

/// `watch::cost` is what the watcher holds for the costliest export it can see: the export
/// loaded once, its file, a session per suite worker, and for a `diff` step the reference
/// as `modeldiff` reads and loads it (the export under test is not loaded a second time).
#[test]
fn cost_follows_the_steps_and_the_exports_in_sight() {
    use lain_eval::resources::{estimate_model, estimate_session};
    let work = tmp("cost");
    let watch_dir = work.join("exports");
    std::fs::create_dir_all(&watch_dir).unwrap();
    let est = estimate_model(&source()).unwrap();
    let cfg: lain_eval::config::ModelMeta = serde_json::from_str(&std::fs::read_to_string(source().join("config.json")).unwrap()).unwrap();
    let session = estimate_session(&cfg.model_config, cfg.model_config.seq_len).total_bytes;
    let with_steps = |steps: Value| -> WatchSpec { serde_json::from_value(json!({"dirs": [watch_dir], "ledger": work.join("index.jsonl"), "once": true, "settle_ms": 0, "steps": steps})).unwrap() };

    // nothing to look at yet: nothing to hold
    let c = watch::cost(&with_steps(json!([{"kind": "verify"}])));
    assert_eq!((c.export.as_deref(), c.total_bytes(), c.threads), (None, 0, 1));

    export(&watch_dir.join("step-1"), false);
    let c = watch::cost(&with_steps(json!([])));
    assert_eq!((c.model_bytes, c.file_bytes, c.sessions, c.threads), (est.resident_bytes, est.file_bytes, 0, 1));
    assert!(c.diff.is_none() && c.export.is_some());
    assert_eq!(c.total_bytes(), est.resident_bytes + est.file_bytes);
    // verify and the chat gates run one session, a suite one per worker
    let c = watch::cost(&with_steps(json!([{"kind": "verify"}])));
    assert_eq!((c.sessions, c.session_bytes, c.threads), (1, session, 1));
    let suite = json!({"kind": "suite", "spec": {"threads": 3}});
    let c = watch::cost(&with_steps(json!([{"kind": "verify"}, suite, {"kind": "regression"}])));
    assert_eq!((c.sessions, c.threads), (3, 3));
    assert_eq!(c.total_bytes(), est.resident_bytes + est.file_bytes + 3 * session);
    // a diff step: modeldiff loads the reference itself and keeps both files
    let c = watch::cost(&with_steps(json!([{"kind": "diff"}])));
    let d = c.diff.clone().unwrap();
    let (reference, under_test) = (d.base.clone().unwrap(), d.other.clone().unwrap());
    assert_eq!((reference.model_bytes, reference.file_bytes, reference.open_bytes), (est.resident_bytes, est.file_bytes, est.file_bytes));
    assert_eq!((under_test.model_bytes, under_test.file_bytes, under_test.open_bytes), (0, est.file_bytes, 0), "the watcher's loaded model is handed in");
    assert_eq!((reference.session_bytes, d.open_bytes), (0, est.file_bytes));
    assert_eq!(c.total_bytes(), est.resident_bytes + est.file_bytes + d.total_bytes());
    // with a probe (given or synthetic) each side runs a session
    for step in [json!({"kind": "diff", "synthetic_docs": 2}), json!({"kind": "diff", "behaviour": {"docs": [{"id": "d", "tokens": [1, 2]}]}})] {
        let d = watch::cost(&with_steps(json!([step]))).diff.unwrap();
        assert_eq!((d.base.unwrap().session_bytes, d.other.unwrap().session_bytes), (session, session));
    }
    // a baseline outside the watched directories is an export too, and a diff's reference
    let mut spec = with_steps(json!([{"kind": "diff", "against": "baseline"}]));
    std::fs::remove_dir_all(watch_dir.join("step-1")).unwrap();
    assert_eq!(watch::cost(&spec).export, None);
    spec.baseline = Some(source().display().to_string());
    let c = watch::cost(&spec);
    assert_eq!(c.model_bytes, est.resident_bytes);
    assert_eq!(c.diff.unwrap().base.unwrap().model_bytes, est.resident_bytes);
    let _ = std::fs::remove_dir_all(&work);
}

/// `run_admitted` asks before each export is loaded, with what the watcher will hold for
/// it against the reference its diff will really use, and drops the hold when the export's
/// steps have ended. A refusal ends a `once` run; otherwise the export waits and is asked
/// for again.
#[test]
fn admission_is_asked_export_by_export_and_a_refusal_waits_or_ends_the_run() {
    use lain_eval::watch::WatchCost;
    use std::any::Any;
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;
    struct Hold(Rc<Cell<usize>>);
    impl Drop for Hold {
        fn drop(&mut self) {
            self.0.set(self.0.get() - 1);
        }
    }
    let work = tmp("admit");
    let watch_dir = work.join("exports");
    let dataset = probe_dataset(&work);
    export(&watch_dir.join("step-1"), false);
    export(&watch_dir.join("step-2"), true);
    let no = AtomicBool::new(false);
    let mut s = spec(&watch_dir, &work, &dataset);

    // a `once` run that is refused ends with the error; nothing is loaded or recorded
    let err = watch::run_admitted(&s, &no, &mut |_| {}, &mut |_: &WatchCost| Err(anyhow::anyhow!("no room"))).unwrap_err();
    assert_eq!(err.to_string(), "no room");
    assert!(!work.join("index.jsonl").exists());

    // asked once per export, never while the previous hold is alive
    let (asked, live) = (RefCell::new(Vec::<WatchCost>::new()), Rc::new(Cell::new(0usize)));
    let r = watch::run_admitted(&s, &no, &mut |_| {}, &mut |c: &WatchCost| {
        assert_eq!(live.get(), 0, "the hold of the export before was dropped when its steps ended");
        live.set(live.get() + 1);
        asked.borrow_mut().push(c.clone());
        Ok(Box::new(Hold(live.clone())) as Box<dyn Any>)
    })
    .unwrap();
    assert_eq!((r.processed.len(), asked.borrow().len(), live.get()), (2, 2, 0));
    let asked = asked.into_inner();
    // the first export has nothing to be compared with: the diff holds nothing
    assert!(asked[0].diff.is_none() && asked[0].model_bytes > 0 && asked[0].sessions == 2);
    // the second is compared with the first, which modeldiff loads itself
    let d = asked[1].diff.clone().unwrap();
    assert_eq!(d.base.clone().unwrap().dir, watch_dir.join("step-1").display().to_string());
    assert!(d.base.unwrap().model_bytes > 0 && d.other.unwrap().model_bytes == 0);
    // the same as the plain run would have recorded
    let plain_work = tmp("admit-plain");
    let mut plain = spec(&watch_dir, &plain_work, &dataset);
    plain.ledger = plain_work.join("index.jsonl").display().to_string();
    let p = run(&plain);
    let strip = |r: &Record| (r.id.clone(), r.status, r.metrics.clone(), r.steps.iter().map(|s| (s.step.clone(), s.status, s.message.clone())).collect::<Vec<_>>());
    assert_eq!(r.processed.iter().map(strip).collect::<Vec<_>>(), p.processed.iter().map(strip).collect::<Vec<_>>());

    // a run that keeps watching: a refused export waits and is asked for again
    export(&watch_dir.join("step-3"), false);
    s.once = false;
    s.poll_ms = 10;
    s.max_exports = Some(1);
    let asks = Cell::new(0usize);
    let r = watch::run_admitted(&s, &no, &mut |_| {}, &mut |_: &WatchCost| {
        asks.set(asks.get() + 1);
        if asks.get() < 3 {
            Err(anyhow::anyhow!("no room"))
        } else {
            Ok(Box::new(()) as Box<dyn Any>)
        }
    })
    .unwrap();
    assert_eq!((r.processed.len(), asks.get()), (1, 3));
    assert!(r.polls >= 3 && r.pending.is_empty(), "{} polls, {:?}", r.polls, r.pending);
    assert_eq!(r.processed[0].id, "step-3");
    // cancelled while an export waits: the report says what it was waiting for
    export(&watch_dir.join("step-4"), false);
    s.max_exports = None;
    let cancel = AtomicBool::new(false);
    let asks = Cell::new(0usize);
    let mut waiting = Vec::new();
    let r = watch::run_admitted(&s, &cancel, &mut |p| waiting.push(p.step), &mut |_: &WatchCost| {
        asks.set(asks.get() + 1);
        if asks.get() == 2 {
            cancel.store(true, Ordering::SeqCst);
        }
        Err(anyhow::anyhow!("no room"))
    })
    .unwrap();
    assert!(r.cancelled && r.processed.is_empty());
    assert_eq!(r.pending.len(), 1);
    assert_eq!((r.pending[0].dir.as_str(), r.pending[0].reason.as_str()), (watch_dir.join("step-4").display().to_string().as_str(), "waiting for memory: no room"));
    assert!(waiting.iter().all(|s| s == "waiting for memory") && !waiting.is_empty());
    assert_eq!(ledger(&work).len(), 3, "a waiting export is not recorded");
    for d in [&work, &plain_work] {
        let _ = std::fs::remove_dir_all(d);
    }
}
