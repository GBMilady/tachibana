//! The memory governor against a fake machine (deterministic), plus the size estimates
//! against the real models when the default models root exists (`$LAIN_MODELS_ROOT`, else
//! `$HOME/LainModels`). Without it those tests print a `SKIP(models-root)` line, or fail
//! under `LAIN_EVAL_REQUIRE_ROOT=1`; without `/usr/bin/time` the measured one prints
//! `SKIP(tool)`.
//!
//! The second half runs the ops layer over a fake machine and the fixture root
//! `tests/fixtures/root_tiny`: what `model_diff` and the checkpoint watcher reserve, the
//! kinds `resources` shows, a cancel that lands during admission, and the warning sink.
//! Files are written only under the system temp dir.

mod common;

use lain_eval::model::{Model, QuantMode, Session, FP32, QAT};
use lain_eval::ops::{self, guard, jobs::JobState, Ctx, JobCtl};
use lain_eval::registry::resolve_root;
use lain_eval::resources::{
    estimate_config, estimate_model, estimate_session, human, process_rss_bytes, FixedProbe, Governor, GovernorConfig, Kind, Overrides, Plan, Policy, Probe, Scope, SystemInfo, Verdict, ENV_GUARD,
};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

/// 36 GiB of RAM, 20 GiB available without swapping, 12 cores, default config
/// (headroom = max(2 GiB, 10 %) = 3.6 GiB, safety factor 1.10).
fn machine() -> (Arc<FixedProbe>, Governor) {
    let probe = Arc::new(FixedProbe::machine(36 * GIB, 20 * GIB, 12));
    let gov = Governor::new(probe.clone(), GovernorConfig::default(), None);
    (probe, gov)
}

fn big() -> Plan {
    Plan::new("too big").item(Kind::Job, "30 GiB of something", 30 * GIB)
}

#[test]
fn fits_is_ok_and_over_budget_follows_the_policy() {
    let (_, gov) = machine();
    let small = Plan::new("one model").item(Kind::Model, "m", 130 * MIB);
    let v = gov.preflight(&small, &Overrides::none());
    assert!(v.is_ok(), "{}", v.message());
    assert!(v.report().overrides.is_empty());
    assert_eq!(v.report().needed_bytes, (130.0 * MIB as f64 * 1.10).ceil() as u64);
    assert_eq!(v.report().headroom_bytes, (36.0 * GIB as f64 * 0.10) as u64);

    // exactly at the edge: needed + headroom == available fits, one byte more does not
    let edge = 20 * GIB - v.report().headroom_bytes;
    let cfg = GovernorConfig { safety_factor: 1.0, ..GovernorConfig::default() };
    gov.set_config(cfg);
    assert!(gov.preflight(&Plan::new("edge").item(Kind::Job, "j", edge), &Overrides::none()).is_ok());
    assert!(gov.preflight(&Plan::new("edge+1").item(Kind::Job, "j", edge + 1), &Overrides::none()).is_refuse());
    gov.set_config(GovernorConfig::default());

    let v = gov.preflight(&big(), &Overrides::none());
    assert!(v.is_refuse() && !v.allowed());
    assert_eq!((v.report().policy, v.report().policy_scope), (Policy::Enforce, Scope::Default));
    assert!(v.report().shortfall_bytes.unwrap() > 0);
    assert!(v.message().contains("thrashing") && v.message().contains("Refused"), "{}", v.message());
    assert_eq!(v.report().overrides.len(), 5, "every override scope is named");

    let v = gov.preflight(&big(), &Overrides::invocation(Policy::Warn));
    assert!(v.is_warn() && v.allowed());
    assert!(v.message().contains("Going ahead"), "{}", v.message());
    let v = gov.preflight(&big(), &Overrides::invocation(Policy::Off));
    assert!(v.is_ok(), "off never complains");
    assert!(v.message().contains("off"));
}

#[test]
fn every_scope_overrides_and_the_most_specific_wins() {
    let probe = Arc::new(FixedProbe::machine(36 * GIB, 20 * GIB, 12));
    // environment: off disables the guard for the whole process
    let gov = Governor::new(probe.clone(), GovernorConfig::default(), Some(Policy::Off));
    let v = gov.preflight(&big(), &Overrides::none());
    assert!(v.is_ok());
    assert_eq!(v.report().policy_scope, Scope::Environment);

    // process beats environment
    gov.set_process_policy(Some(Policy::Enforce));
    let v = gov.preflight(&big(), &Overrides::none());
    assert!(v.is_refuse());
    assert_eq!(v.report().policy_scope, Scope::Process);

    // session beats process; a session with no policy set defers to the next scope
    let session = gov.session("mcp connection 1");
    assert!(gov.preflight(&big(), &Overrides::session(&session)).is_refuse());
    session.set_policy(Some(Policy::Warn));
    let v = gov.preflight(&big(), &Overrides::session(&session));
    assert!(v.is_warn());
    assert_eq!(v.report().policy_scope, Scope::Session);
    // another session is not affected
    let other = gov.session("chat session 2");
    assert!(gov.preflight(&big(), &Overrides::session(&other)).is_refuse());

    // job beats session
    let v = gov.preflight(&big(), &Overrides::session(&session).with_job(Some(Policy::Enforce)));
    assert!(v.is_refuse());
    assert_eq!(v.report().policy_scope, Scope::Job);
    let v = gov.preflight(&big(), &Overrides::job(Policy::Off));
    assert!(v.is_ok());

    // invocation beats everything, in both directions
    let v = gov.preflight(&big(), &Overrides::session(&session).with_job(Some(Policy::Enforce)).with_invocation(Some(Policy::Off)));
    assert!(v.is_ok());
    assert_eq!(v.report().policy_scope, Scope::Invocation);
    let v = gov.preflight(&big(), &Overrides::job(Policy::Off).with_invocation(Some(Policy::Enforce)));
    assert!(v.is_refuse());

    // clearing puts the next scope back in charge
    session.set_policy(None);
    gov.set_process_policy(None);
    assert_eq!(gov.effective_policy(&Overrides::session(&session)), (Policy::Off, Scope::Environment));

    let st = gov.status();
    assert_eq!(st.policy.environment, Some(Policy::Off));
    assert_eq!(st.policy.process, None);
    assert_eq!(st.policy.sessions.len(), 2);
    assert_eq!((st.policy.effective, st.policy.effective_scope), (Policy::Off, Scope::Environment));
    drop(other);
    assert_eq!(gov.status().policy.sessions.len(), 1, "a dropped session scope leaves the status");
}

/// The real environment variable, read when the governor is created. This is the only test
/// that touches it.
#[test]
fn the_env_switch_is_honoured() {
    let probe = Arc::new(FixedProbe::machine(36 * GIB, 20 * GIB, 12));
    std::env::set_var(ENV_GUARD, "off");
    let off = Governor::from_env_with(probe.clone());
    std::env::set_var(ENV_GUARD, "warn");
    let warn = Governor::from_env_with(probe.clone());
    std::env::set_var(ENV_GUARD, "enforce");
    let enforce = Governor::from_env_with(probe.clone());
    std::env::set_var(ENV_GUARD, "nonsense");
    let junk = Governor::from_env_with(probe.clone());
    std::env::remove_var(ENV_GUARD);
    let unset = Governor::from_env_with(probe);
    assert_eq!(off.env_policy(), Some(Policy::Off));
    assert!(off.preflight(&big(), &Overrides::none()).is_ok());
    assert!(warn.preflight(&big(), &Overrides::none()).is_warn());
    assert!(enforce.preflight(&big(), &Overrides::none()).is_refuse());
    assert_eq!(junk.env_policy(), None, "an unknown word is ignored, the default stays");
    assert!(junk.preflight(&big(), &Overrides::none()).is_refuse());
    assert!(unset.preflight(&big(), &Overrides::none()).is_refuse());
    // off from the environment can still be turned back on for one call
    assert!(off.preflight(&big(), &Overrides::invocation(Policy::Enforce)).is_refuse());
}

#[test]
fn reservations_add_up_across_threads_and_release_on_drop() {
    let (_, gov) = machine();
    let handles: Vec<_> = (0..8)
        .map(|t| {
            let gov = gov.clone();
            std::thread::spawn(move || (0..10).map(|i| gov.reserve(Kind::Session, format!("t{t} s{i}"), 10 * MIB)).collect::<Vec<_>>())
        })
        .collect();
    let held: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    assert_eq!(gov.reserved_bytes(), 80 * 10 * MIB);
    let st = gov.status();
    assert_eq!(st.by_kind["session"].count, 80);
    assert_eq!(st.by_kind["session"].pending_bytes, 800 * MIB);
    assert_eq!(st.reservations.len(), 80);
    drop(held);
    assert_eq!(gov.reserved_bytes(), 0);
    assert!(gov.status().reservations.is_empty());
}

#[test]
fn a_queued_job_is_seen_by_the_next_preflight() {
    let probe = Arc::new(FixedProbe::machine(36 * GIB, 10 * GIB, 12));
    let cfg = GovernorConfig { headroom_bytes: Some(2 * GIB), ..GovernorConfig::default() };
    let gov = Governor::new(probe, cfg, None);
    let job_a = Plan::new("eval job A").item(Kind::Job, "A", 6 * GIB).threads(4);
    let a = gov.admit(&job_a, &Overrides::none());
    assert!(a.admitted());
    assert_eq!(a.reservations.len(), 2, "the item plus its workers");
    // A is only queued: the OS still shows 10 GiB available, but B must not be told it fits
    let job_b = Plan::new("eval job B").item(Kind::Job, "B", 2 * GIB);
    let v = gov.preflight(&job_b, &Overrides::none());
    assert!(v.is_refuse(), "{}", v.message());
    assert!(v.report().reserved_pending_bytes >= 6 * GIB);
    assert!(v.message().contains("already reserved"));
    let refused = gov.admit(&job_b, &Overrides::none());
    assert!(!refused.admitted() && refused.reservations.is_empty(), "a refusal books nothing");
    assert!(refused.into_result().is_err());

    // once A's memory is really allocated the OS number carries it, so it stops counting
    // as pending (here the fake OS number is left alone: B now fits)
    for r in &a.reservations {
        r.mark_resident();
    }
    let v = gov.preflight(&job_b, &Overrides::none());
    assert!(v.is_ok(), "{}", v.message());
    assert_eq!(v.report().reserved_pending_bytes, 0);
    assert!(v.report().reserved_resident_bytes >= 6 * GIB);
    assert_eq!(v.report().threads_active, 4);

    drop(a);
    assert_eq!(gov.reserved_bytes(), 0);
    let ok = gov.admit(&job_b, &Overrides::none()).into_result();
    assert!(ok.is_ok());
}

#[test]
fn a_shared_model_is_counted_once() {
    let (_, gov) = machine();
    let plan = Plan::new("arena").keyed(Kind::Model, "moe", 130 * MIB, "/models/moe").keyed(Kind::Model, "moe again", 130 * MIB, "/models/moe").keyed(Kind::Model, "dense", 128 * MIB, "/models/dense");
    let v = gov.preflight(&plan, &Overrides::none());
    assert_eq!(v.report().needed_bytes, ((130 + 128) as f64 * MIB as f64 * 1.10).ceil() as u64, "a key repeated in one plan counts once");
    let first = gov.admit(&plan, &Overrides::none());
    assert_eq!(gov.reserved_bytes(), (130 + 128) * MIB);
    // a second job using the same models needs nothing new
    let again = gov.admit(&Plan::new("eval").keyed(Kind::Model, "moe", 130 * MIB, "/models/moe"), &Overrides::none());
    assert_eq!(again.verdict.report().needed_bytes, 0);
    assert_eq!(gov.reserved_bytes(), (130 + 128) * MIB);
    assert_eq!(gov.status().reservations.iter().find(|r| r.label == "moe").unwrap().holders, 3);
    drop(first);
    assert_eq!(gov.reserved_bytes(), 130 * MIB, "still held by the second job");
    drop(again);
    assert_eq!(gov.reserved_bytes(), 0);
}

/// No limit on counts: 200 models are refused for their bytes, not their number, and go
/// through with an override.
#[test]
fn two_hundred_models_on_a_36_gib_machine() {
    let (_, gov) = machine();
    let mut plan = Plan::new("load 200 models");
    for i in 0..200 {
        plan = plan.keyed(Kind::Model, format!("model {i}"), 130 * MIB, format!("/models/{i}"));
    }
    let v = gov.preflight(&plan, &Overrides::none());
    assert!(v.is_refuse());
    let r = v.report();
    assert_eq!(r.items, 200);
    assert_eq!(r.needed_bytes, (200.0 * 130.0 * MIB as f64 * 1.10).ceil() as u64);
    let msg = v.message();
    println!("{msg}");
    for needle in [human(r.needed_bytes), human(20 * GIB), human(36 * GIB), human(r.headroom_bytes), human(r.shortfall_bytes.unwrap()), "200 items".to_string()] {
        assert!(msg.contains(&needle), "message should name {needle}: {msg}");
    }
    assert!(r.overrides.iter().any(|o| o.contains("mem_guard")) && r.overrides.iter().any(|o| o.contains(ENV_GUARD)));

    // 20 of them fit: there is no cap on the count itself
    let mut twenty = Plan::new("load 20 models");
    for i in 0..20 {
        twenty = twenty.keyed(Kind::Model, format!("model {i}"), 130 * MIB, format!("/models/{i}"));
    }
    assert!(gov.preflight(&twenty, &Overrides::none()).is_ok());

    let adm = gov.admit(&plan, &Overrides::invocation(Policy::Warn));
    assert!(adm.admitted() && adm.verdict.is_warn());
    assert_eq!(adm.reservations.len(), 200);
    assert_eq!(gov.reserved_bytes(), 200 * 130 * MIB);
    assert_eq!(gov.status().by_kind["model"].count, 200);
}

#[test]
fn unknown_available_memory_warns_and_never_passes_silently() {
    let probe = Arc::new(FixedProbe::new(SystemInfo { os: "mystery".into(), total_bytes: Some(36 * GIB), available_bytes: None, available_basis: "no memory probe for this OS".into(), cores: Some(8), ..Default::default() }));
    let gov = Governor::new(probe, GovernorConfig::default(), None);
    let tiny = Plan::new("tiny").item(Kind::Model, "m", MIB);
    let v = gov.preflight(&tiny, &Overrides::none());
    assert!(v.is_warn(), "{}", v.message());
    assert!(v.message().contains("cannot tell") && v.message().contains("no memory probe for this OS"), "{}", v.message());
    assert!(!v.report().overrides.is_empty());
    assert!(gov.preflight(&tiny, &Overrides::invocation(Policy::Warn)).is_warn());
    assert!(gov.preflight(&tiny, &Overrides::invocation(Policy::Off)).is_ok(), "off is the only way to silence it");
    assert!(gov.admit(&tiny, &Overrides::none()).admitted(), "a warning does not block");
}

#[test]
fn cpu_oversubscription_and_swap_are_advice_only() {
    let probe = Arc::new(FixedProbe::machine(36 * GIB, 20 * GIB, 12));
    probe.update(|s| {
        s.performance_cores = Some(6);
        s.swap_used_bytes = Some(7 * GIB);
        s.pressure_level = Some(2);
    });
    let gov = Governor::new(probe, GovernorConfig::default(), None);
    let first = gov.admit(&Plan::new("eval").item(Kind::Job, "j", 100 * MIB).threads(8), &Overrides::none());
    assert!(first.verdict.is_ok());
    assert!(first.verdict.report().advice.iter().all(|a| !a.contains("worker threads")), "8 threads on 12 cores is fine");
    let v = gov.preflight(&Plan::new("bench").item(Kind::Job, "j", 100 * MIB).threads(8), &Overrides::none());
    assert!(v.is_ok(), "threads never change the verdict");
    let advice = v.report().advice.join(" | ");
    assert!(advice.contains("16 worker threads") && advice.contains("12 cores (6 performance)"), "{advice}");
    assert!(advice.contains("swap is already in use") && advice.contains("pressure level 2"), "{advice}");
    assert_eq!(gov.status().threads_active, 8);
    // per-worker overhead is part of the need
    let cfg = gov.config();
    assert_eq!(v.report().needed_bytes, ((100 * MIB + 8 * cfg.worker_overhead_bytes) as f64 * cfg.safety_factor).ceil() as u64);
}

#[test]
fn headroom_and_safety_factor_are_configurable() {
    let probe = Arc::new(FixedProbe::machine(36 * GIB, 20 * GIB, 12));
    let gov = Governor::new(probe, GovernorConfig::default(), None);
    let plan = Plan::new("p").item(Kind::Job, "j", 15 * GIB);
    // 15 * 1.10 + 3.6 > 20
    assert!(gov.preflight(&plan, &Overrides::none()).is_refuse());
    gov.set_config(GovernorConfig { headroom_bytes: Some(GIB), safety_factor: 1.0, ..GovernorConfig::default() });
    let v = gov.preflight(&plan, &Overrides::none());
    assert!(v.is_ok());
    assert_eq!((v.report().headroom_bytes, v.report().needed_bytes), (GIB, 15 * GIB));
    assert_eq!(gov.status().headroom_bytes, GIB);
}

#[test]
fn verdicts_and_status_are_serde_types() {
    let (_, gov) = machine();
    let v = gov.preflight(&big(), &Overrides::none());
    let json = serde_json::to_value(&v).unwrap();
    assert_eq!(json["verdict"], "refuse");
    assert_eq!(json["report"]["policy"], "enforce");
    assert_eq!(json["report"]["policy_scope"], "default");
    assert!(json["report"]["message"].as_str().unwrap().contains("Refused"));
    let back: Verdict = serde_json::from_value(json).unwrap();
    assert_eq!(back, v);
    let plan: Plan = serde_json::from_str(r#"{"label":"from a harness","items":[{"kind":"model","label":"m","bytes":1048576,"key":"/x"}]}"#).unwrap();
    assert_eq!((plan.items.len(), plan.threads), (1, 0));
    let _held = gov.reserve_keyed(Kind::Model, "m", 130 * MIB, "/x");
    let st = serde_json::to_value(gov.status()).unwrap();
    assert_eq!(st["reserved_bytes"], 130 * MIB);
    assert_eq!(st["by_kind"]["model"]["count"], 1);
    assert_eq!(st["policy"]["effective"], "enforce");
    assert_eq!(st["system"]["total_bytes"], 36 * GIB);
    let p: Policy = serde_json::from_str("\"off\"").unwrap();
    assert_eq!(p, Policy::Off);
}

/// The real machine answers something sensible (no assertion on values the OS may not give).
#[test]
fn the_real_probe_runs() {
    let gov = Governor::new(Arc::new(lain_eval::resources::SystemProbe), GovernorConfig::default(), None);
    let s = gov.system();
    println!("system: {}", serde_json::to_string(&s).unwrap());
    if let (Some(total), Some(avail)) = (s.total_bytes, s.available_bytes) {
        assert!(avail <= total, "available {avail} > total {total}");
        assert!(total >= GIB);
    }
    if cfg!(any(target_os = "macos", target_os = "linux")) {
        assert!(s.total_bytes.is_some() && s.available_bytes.is_some() && s.cores.is_some(), "{s:?}");
    }
    assert!(!s.available_basis.is_empty());
}

fn model_dirs() -> Vec<std::path::PathBuf> {
    let Ok(root) = resolve_root(None) else { return Vec::new() };
    let Ok(rd) = std::fs::read_dir(root.join("models")) else { return Vec::new() };
    let mut v: Vec<_> = rd.flatten().map(|e| e.path()).filter(|p| p.join("config.json").is_file() && p.join("model.safetensors").is_file()).collect();
    v.sort();
    v
}

/// Estimates from `config.json` + the safetensors header against the loaded models: the
/// byte counts of both weight sets exactly, and the process RSS growth for information.
#[test]
fn estimates_match_the_real_models() {
    let dirs = model_dirs();
    if dirs.is_empty() {
        common::skip_root(format!("no model under the models root {}", common::root_text()));
        return;
    }
    println!("{:<26} {:>10} {:>10} {:>10} {:>12} {:>12}", "model", "file", "est fp32", "est qat", "est resident", "RSS delta");
    // loaded models stay alive so a later load cannot reuse their memory and hide its cost
    let mut kept: Vec<Arc<Model>> = Vec::new();
    for dir in dirs {
        let est = estimate_model(&dir).unwrap();
        let before = process_rss_bytes();
        let model = Model::load(&dir).unwrap();
        let after = process_rss_bytes();
        // matrices that got a separate QAT buffer, as the loader actually built them
        let (matrices, copies): (u64, u64) = {
            let (fp, qat) = (model.named_weights(FP32), model.named_weights(QAT));
            (fp.iter().map(|(_, w)| 4 * w.len() as u64).sum(), fp.iter().zip(&qat).filter(|((_, a), (_, b))| a.as_ptr() != b.as_ptr()).map(|((_, a), _)| 4 * a.len() as u64).sum())
        };
        assert_eq!(est.qat_bytes, copies, "{}: QAT-copy rule disagrees with the loader", est.id);
        assert_eq!(est.fp32_bytes, 4 * model.n_params, "{}: FP32 bytes", est.id);
        assert!(matrices <= est.fp32_bytes);
        assert_eq!(est.resident_bytes, est.fp32_bytes + est.qat_bytes);
        assert_eq!(est.peak_load_bytes, est.resident_bytes + est.file_bytes);
        // the config-only estimate agrees with the header-based one
        assert_eq!(estimate_config(&model.cfg), (est.fp32_bytes, est.qat_bytes), "{}", est.id);
        let delta = match (before, after) {
            (Some(b), Some(a)) => human(a.saturating_sub(b)),
            _ => "n/a".into(),
        };
        println!("{:<26} {:>10} {:>10} {:>10} {:>12} {:>12}", est.id, human(est.file_bytes), human(est.fp32_bytes), human(est.qat_bytes), human(est.resident_bytes), delta);

        // a session's KV estimate is what the cache really holds when full
        let cap = 24;
        let model = Arc::new(model);
        kept.push(model.clone());
        let mut s = Session::with_capacity(model, QuantMode::N64, cap);
        for t in 0..cap as u32 {
            s.step(t + 40);
        }
        let cfg = s.model.cfg.clone();
        let mut held = 0u64;
        for l in 0..cfg.n_layers {
            for h in 0..cfg.n_kv_heads {
                let (k, v) = s.kv_cache(l, h);
                held += 4 * (k.len() + v.len()) as u64;
            }
        }
        let se = estimate_session(&cfg, cap);
        assert_eq!(se.kv_bytes, held, "{}: session KV bytes", cfg.name);
        assert_eq!(se.logits_bytes, 4 * cfg.vocab_size as u64);
        assert!(se.total_bytes > se.kv_bytes);
        // past seq_len the vectors grow by doubling: the estimate covers the allocation
        let big = estimate_session(&cfg, cfg.seq_len * 3);
        assert_eq!(big.kv_bytes, (cfg.n_layers * cfg.n_kv_heads * cfg.head_dim() * cfg.seq_len * 4 * 4 * 2) as u64);
    }
}

// ---- the ops layer over a fake machine -------------------------------------------------------

fn tiny_root() -> PathBuf {
    PathBuf::from(format!("{}/tests/fixtures/root_tiny", env!("CARGO_MANIFEST_DIR")))
}

fn tiny(id: &str) -> PathBuf {
    tiny_root().join("models").join(id)
}

/// Exact arithmetic: no headroom, no safety margin, no worker overhead, every sample fresh.
fn exact_config() -> GovernorConfig {
    GovernorConfig { headroom_bytes: Some(0), safety_factor: 1.0, worker_overhead_bytes: 0, probe_ttl_ms: 0, ..Default::default() }
}

fn ctx_on(available: u64) -> (Arc<FixedProbe>, Arc<Ctx>) {
    let probe = Arc::new(FixedProbe::machine(64 * GIB, available, 8));
    let gov = Governor::new(probe.clone(), exact_config(), None);
    (probe, Ctx::open_with(tiny_root(), gov).unwrap())
}

fn call(ctx: &Ctx, op: &str, a: Value) -> anyhow::Result<Value> {
    ops::run_op(ctx, op, a, &JobCtl::new("t"))
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("lain-eval-resources-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A complete export in `to`, written (not copied) so its modification time is now.
fn export(from: &str, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for f in ["config.json", "model.safetensors"] {
        std::fs::write(to.join(f), std::fs::read(tiny(from).join(f)).unwrap()).unwrap();
    }
}

/// (count, bytes) on the books under one kind.
fn kind(ctx: &Ctx, k: &str) -> (usize, u64) {
    ctx.governor.status().by_kind.get(k).map(|t| (t.count, t.bytes)).unwrap_or((0, 0))
}

fn items<'a>(preflight: &'a Value, k: &str) -> Vec<&'a Value> {
    preflight["plan"]["items"].as_array().unwrap().iter().filter(|i| i["kind"] == k).collect()
}

fn bytes(items: &[&Value]) -> Vec<u64> {
    items.iter().map(|i| i["bytes"].as_u64().unwrap()).collect()
}

/// Runs `op` and returns its result with `status.by_kind` of the `resources` op as it was
/// the first time each kind was seen while the op ran (asked from the op's own progress
/// callback, so while its reservations are held).
fn kinds_while_running(ctx: &Arc<Ctx>, op: &str, a: Value) -> (Value, BTreeMap<String, Value>) {
    let seen: Arc<Mutex<BTreeMap<String, Value>>> = Arc::default();
    let ctl = {
        let (ctx, seen) = (ctx.clone(), seen.clone());
        JobCtl::with_sink("t", move |_| {
            let r = ops::run_op(&ctx, "resources", json!({}), &JobCtl::new("r")).unwrap();
            let mut seen = seen.lock().unwrap();
            for (k, v) in r["status"]["by_kind"].as_object().unwrap() {
                seen.entry(k.clone()).or_insert_with(|| v.clone());
            }
        })
    };
    let r = ops::run_op(ctx, op, a.clone(), &ctl).unwrap_or_else(|e| panic!("{op} {a}: {e:#}"));
    let seen = seen.lock().unwrap().clone();
    (r, seen)
}

/// G1. `model_diff` reads and loads its exports itself, so a model that is already in the
/// cache is in memory a second time: the job's plan counts that copy, and the call is
/// refused when the copy does not fit.
#[test]
fn model_diff_on_a_cached_model_is_refused_when_its_own_copy_does_not_fit() {
    let (probe, ctx) = ctx_on(64 * GIB);
    let (dense, moe) = (estimate_model(&tiny("tiny-dense")).unwrap(), estimate_model(&tiny("tiny-moe")).unwrap());
    // tiny-dense is loaded and cached: on the books once, keyed by its directory, resident
    call(&ctx, "generate", json!({"model": "tiny-dense", "prompt": "The Wired is", "max_tokens": 2, "seed": 1})).unwrap();
    assert_eq!(kind(&ctx, "model"), (1, dense.resident_bytes));
    assert_eq!(ctx.governor.reserved_bytes(), dense.resident_bytes);

    let args = json!({"spec": {"base": "tiny-dense", "others": ["tiny-moe"]}});
    let pre = call(&ctx, "resources_preflight", json!({"op": "model_diff", "arguments": args})).unwrap();
    // nothing is keyed: the plan does not lean on the cached copy
    assert!(pre["plan"]["items"].as_array().unwrap().iter().all(|i| i.get("key").is_none()), "{}", pre["plan"]);
    // both exports as loaded models of the diff's own (the engine loads them for `quant`,
    // which is on by default: no `behaviour` spec is needed for this), and both files
    assert_eq!(bytes(&items(&pre, "model")), vec![dense.resident_bytes, moe.resident_bytes]);
    let other: u64 = bytes(&items(&pre, "other")).iter().sum();
    assert!(other >= dense.file_bytes + moe.file_bytes, "the files as read are counted: {other}");
    assert_eq!(pre["plan"]["threads"], 1);
    let needed = pre["assessment"]["needed_bytes"].as_u64().unwrap();
    assert_eq!(needed, bytes(&items(&pre, "model")).iter().sum::<u64>() + other);
    assert!(needed > dense.resident_bytes + moe.resident_bytes);

    // room for everything but one byte: refused, although tiny-dense is already cached
    probe.update(|s| s.available_bytes = Some(needed - 1));
    let e = call(&ctx, "model_diff", args.clone()).unwrap_err();
    let refusal = guard::refusal(&e).unwrap_or_else(|| panic!("not a refusal: {e:#}"));
    assert_eq!(refusal.shortfall_bytes, Some(1));
    assert_eq!(refusal.needed_bytes, needed);
    // room for the second model alone (all the old plan asked for, since the base was
    // keyed and cached) is not enough either
    probe.update(|s| s.available_bytes = Some(moe.resident_bytes + 4 * MIB.min(needed / 8)));
    assert!(guard::refusal(&call(&ctx, "model_diff", args.clone()).unwrap_err()).is_some());
    // as a job it could never fit, even alone: refused at submit, with the numbers
    let job = ctx.jobs.submit(&ctx, ops::find_op("model_diff").unwrap(), args.clone());
    assert!(matches!(job.state(), JobState::Failed(_)), "{:?}", job.state());
    assert_eq!(job.refusal().unwrap()["error"], "resource_refused");
    assert_eq!(job.history(), vec!["queued", "failed"]);
    // a refusal books nothing and leaves the cached model alone
    assert_eq!(ctx.governor.reserved_bytes(), dense.resident_bytes);
    assert!(call(&ctx, "models_loaded", json!({})).unwrap()["models"].as_array().unwrap().iter().any(|m| m["model_id"] == "tiny-dense"));

    // with exactly enough it runs, and gives everything back
    probe.update(|s| s.available_bytes = Some(needed));
    let r = call(&ctx, "model_diff", args).unwrap();
    assert_eq!(r["report"]["pairs"].as_array().unwrap().len(), 1);
    assert!(r.get("resource_warning").is_none());
    assert_eq!(ctx.governor.reserved_bytes(), dense.resident_bytes);
}

/// The parts of a `model_diff` plan follow the spec: no model is loaded without `quant`
/// and `behaviour`, no file is kept without `weights`, and a probe adds two sessions.
#[test]
fn a_model_diff_plan_follows_the_spec() {
    let (_, ctx) = ctx_on(64 * GIB);
    let (dense, moe) = (estimate_model(&tiny("tiny-dense")).unwrap(), estimate_model(&tiny("tiny-moe")).unwrap());
    let pre = |spec: Value, extra: Value| {
        let mut a = json!({"spec": spec});
        for (k, v) in extra.as_object().unwrap() {
            a[k.as_str()] = v.clone();
        }
        call(&ctx, "resources_preflight", json!({"op": "model_diff", "arguments": a})).unwrap()
    };
    let pair = json!({"base": "tiny-dense", "others": ["tiny-moe"]});
    let with = |k: &str, v: Value| {
        let mut s = pair.clone();
        s[k] = v;
        s
    };
    // weights only: the two files and the tensor being compared, no loaded model
    let p = pre(with("quant", json!(false)), json!({}));
    assert!(items(&p, "model").is_empty() && items(&p, "session").is_empty() && items(&p, "capture").is_empty());
    assert!(bytes(&items(&p, "other")).iter().sum::<u64>() >= dense.file_bytes + moe.file_bytes);
    // structure only: nothing is kept, only the file while its header is read
    let mut s = with("quant", json!(false));
    s["weights"] = json!(false);
    let p = pre(s, json!({}));
    assert_eq!(p["plan"]["items"].as_array().unwrap().len(), 1, "{}", p["plan"]);
    assert_eq!(bytes(&items(&p, "other")), vec![dense.file_bytes + moe.file_bytes]);
    // a probe (given as a dataset or as documents): a session and its captures per side
    for p in [pre(pair.clone(), json!({"probe_dataset": {"kind": "builtin"}})), pre(with("behaviour", json!({"docs": [{"id": "d", "tokens": [1, 2, 3]}]})), json!({}))] {
        assert_eq!(items(&p, "session").len(), 2);
        assert_eq!(items(&p, "capture").len(), 2);
        assert_eq!(items(&p, "model").len(), 2);
    }
    // several others: one at a time, so the base and the costliest other
    let p3 = pre(json!({"base": "tiny-dense", "others": ["tiny-moe", "tiny-dense", "tiny-moe"]}), json!({}));
    let p1 = pre(pair.clone(), json!({}));
    assert_eq!(items(&p3, "model").len(), 2);
    assert!(p3["assessment"]["needed_bytes"].as_u64().unwrap() >= p1["assessment"]["needed_bytes"].as_u64().unwrap().min(2 * dense.resident_bytes));
    // a reference that does not resolve is left to the op to report
    let p = pre(json!({"base": "no-such-model", "others": ["tiny-moe"]}), json!({}));
    assert!(p["plan"]["items"].as_array().unwrap().is_empty());
}

/// G2. What the watcher asks for an export is what it holds for it: its own loaded copy,
/// the file, a session per suite worker, and for a `diff` step the reference as
/// `modeldiff` reads and loads it. `resources_preflight` shows it for the costliest export
/// in sight; a `once` run is refused when it does not fit; nothing is asked for
/// `summarize`.
#[test]
fn the_watcher_reserves_what_its_steps_hold() {
    let (probe, ctx) = ctx_on(64 * GIB);
    let dense = estimate_model(&tiny("tiny-dense")).unwrap();
    let dir = tmp("watch");
    export("tiny-dense", &dir.join("exports").join("step-1"));
    let spec = |ledger: &str, steps: Value| json!({"dirs": [dir.join("exports")], "ledger": dir.join(ledger), "once": true, "settle_ms": 0, "steps": steps});
    let pre = |spec: Value| call(&ctx, "resources_preflight", json!({"op": "watch", "arguments": {"spec": spec}})).unwrap();
    let suite = json!({"kind": "suite", "spec": {"datasets": [{"kind": "builtin"}], "threads": 2}, "require_qat_gate": false});

    // verify only: the export loaded once, its file, one session, one thread
    let p = pre(spec("a.jsonl", json!([{"kind": "verify"}])));
    assert_eq!(bytes(&items(&p, "model")), vec![dense.resident_bytes]);
    assert_eq!(bytes(&items(&p, "other")), vec![dense.file_bytes]);
    assert_eq!(items(&p, "session").len(), 1);
    assert_eq!(p["plan"]["threads"], 1);
    assert!(p["plan"]["items"].as_array().unwrap().iter().all(|i| i.get("key").is_none()));
    // a suite step: a session per worker
    let p = pre(spec("a.jsonl", json!([{"kind": "verify"}, suite.clone()])));
    assert_eq!((items(&p, "session").len(), p["plan"]["threads"].as_u64()), (2, Some(2)));
    let needed_without_diff = p["assessment"]["needed_bytes"].as_u64().unwrap();
    // a diff step: the reference is loaded by modeldiff (a second model), both files are
    // kept, and the probe runs a session on each side; the export under test is not
    // loaded again
    let full = json!([{"kind": "verify"}, suite, {"kind": "diff", "synthetic_docs": 1}]);
    let p = pre(spec("a.jsonl", full.clone()));
    assert_eq!(bytes(&items(&p, "model")), vec![dense.resident_bytes, dense.resident_bytes]);
    assert_eq!(items(&p, "session").len(), 4);
    assert_eq!(items(&p, "capture").len(), 2);
    let needed = p["assessment"]["needed_bytes"].as_u64().unwrap();
    assert!(needed >= 2 * dense.resident_bytes + 3 * dense.file_bytes, "{needed}");
    assert!(p["note"].as_str().unwrap().contains("export by export"));
    // `summarize` loads nothing
    let s = call(&ctx, "resources_preflight", json!({"op": "watch", "arguments": {"summarize": dir.join("a.jsonl")}})).unwrap();
    assert!(s["plan"]["items"].as_array().unwrap().is_empty());
    // an empty directory: nothing to reserve yet
    std::fs::create_dir_all(dir.join("empty")).unwrap();
    let e = call(&ctx, "resources_preflight", json!({"op": "watch", "arguments": {"spec": {"dirs": [dir.join("empty")], "ledger": dir.join("e.jsonl"), "once": true, "steps": full}}})).unwrap();
    assert!(e["plan"]["items"].as_array().unwrap().is_empty());

    // The only export has nothing to be compared with yet, so its diff step is skipped and
    // that part is not asked for (the preflight counts it: the next export will need it).
    // One byte short of the rest: refused before anything is loaded or written.
    probe.update(|s| s.available_bytes = Some(needed_without_diff - 1));
    let err = call(&ctx, "watch", json!({"spec": spec("a.jsonl", full.clone())})).unwrap_err();
    assert_eq!(guard::refusal(&err).unwrap_or_else(|| panic!("{err:#}")).shortfall_bytes, Some(1));
    assert!(!dir.join("a.jsonl").exists());
    assert_eq!(ctx.governor.reserved_bytes(), 0);
    // exactly enough: it runs, holds its reservation while the export's steps run, and
    // gives it back: one model on the books, not two
    probe.update(|s| s.available_bytes = Some(needed_without_diff));
    let (r, seen) = kinds_while_running(&ctx, "watch", json!({"spec": spec("a.jsonl", full.clone())}));
    assert_eq!(r["report"]["processed"].as_array().unwrap().len(), 1, "{r}");
    assert_eq!(seen["model"], json!({"count": 1, "bytes": dense.resident_bytes, "pending_bytes": dense.resident_bytes, "resident_bytes": 0}), "{seen:?}");
    assert!(!seen.contains_key("capture"));
    assert_eq!(ctx.governor.reserved_bytes(), 0);
    // a second export is diffed against the first: now the reference is loaded as well,
    // and the whole of what the preflight showed is on the books while its steps run
    export("tiny-dense", &dir.join("exports").join("step-2"));
    probe.update(|s| s.available_bytes = Some(needed));
    let (r, seen) = kinds_while_running(&ctx, "watch", json!({"spec": spec("a.jsonl", full.clone())}));
    assert_eq!((r["report"]["processed"].as_array().unwrap().len(), r["report"]["already_known"].as_u64()), (1, Some(1)), "{r}");
    assert_eq!(seen["model"]["count"], 2, "{seen:?}");
    assert_eq!(seen["model"]["bytes"], 2 * dense.resident_bytes);
    assert_eq!(seen["capture"]["count"], 2);
    assert_eq!(seen["session"]["count"], 4);
    let held: u64 = seen.values().map(|k| k["bytes"].as_u64().unwrap()).sum();
    assert_eq!(held, needed, "what is booked for an export is what the preflight showed");
    assert_eq!(ctx.governor.reserved_bytes(), 0);
    // one byte short for that second export: a `once` run ends with the refusal, and the
    // ledger keeps what was done before
    export("tiny-dense", &dir.join("exports").join("step-3"));
    probe.update(|s| s.available_bytes = Some(needed - 1));
    let err = call(&ctx, "watch", json!({"spec": spec("a.jsonl", full)})).unwrap_err();
    assert_eq!(guard::refusal(&err).unwrap_or_else(|| panic!("{err:#}")).shortfall_bytes, Some(1));
    assert_eq!(lain_eval::watch::read_ledger(&dir.join("a.jsonl")).unwrap().0.len(), 2);
    assert_eq!(ctx.governor.reserved_bytes(), 0);
    // the watcher loads outside the model cache
    assert!(call(&ctx, "models_loaded", json!({})).unwrap()["models"].as_array().unwrap().is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

/// A watcher job is started before any export exists and holds nothing but its thread. An
/// export that arrives is asked for when it is about to be loaded; one that does not fit
/// waits (the job keeps running and says so) and is evaluated once the memory is there.
/// Between exports nothing is on the books.
#[test]
fn a_running_watcher_asks_export_by_export_and_waits_for_memory() {
    let probe = Arc::new(FixedProbe::machine(64 * GIB, 0, 8));
    let ctx = Ctx::open_with(tiny_root(), Governor::new(probe.clone(), exact_config(), None)).unwrap();
    let dir = tmp("watch-live");
    let exports = dir.join("exports");
    std::fs::create_dir_all(&exports).unwrap();
    let ledger = dir.join("ledger.jsonl");
    let records = || lain_eval::watch::read_ledger(&ledger).unwrap().0;
    let until = |what: &str, done: &dyn Fn() -> bool| {
        let deadline = Instant::now() + Duration::from_secs(60);
        while !done() {
            assert!(Instant::now() < deadline, "timed out waiting for: {what}");
            std::thread::sleep(Duration::from_millis(5));
        }
    };
    let spec = json!({"dirs": [exports], "ledger": ledger, "settle_ms": 0, "poll_ms": 20, "steps": [{"kind": "verify"}, {"kind": "diff", "synthetic_docs": 1}]});
    // no memory at all, no export yet: the job is admitted (it needs none) and runs
    let job = ctx.jobs.submit(&ctx, ops::find_op("watch").unwrap(), json!({"spec": spec}));
    until("the watcher to start", &|| matches!(job.state(), JobState::Running));
    assert_eq!(ctx.governor.reserved_bytes(), 0);
    assert_eq!(kind(&ctx, "worker").0, 1);

    // an export arrives and does not fit: it waits, nothing is loaded or recorded
    export("tiny-dense", &exports.join("step-1"));
    until("the watcher to say it is waiting", &|| job.status(false, false)["progress"]["label"].as_str().unwrap_or("").contains("waiting for memory"));
    assert!(matches!(job.state(), JobState::Running));
    assert_eq!(ctx.governor.reserved_bytes(), 0);
    assert!(records().is_empty());

    // the memory is there: evaluated at the next poll, and given back afterwards
    probe.update(|s| s.available_bytes = Some(64 * GIB));
    until("the first export to be recorded", &|| records().len() == 1);
    until("its reservation to be released", &|| ctx.governor.reserved_bytes() == 0);
    // a later export is asked for in its turn (with the first as the diff's reference)
    export("tiny-moe", &exports.join("step-2"));
    until("the second export to be recorded", &|| records().len() == 2);
    until("its reservation to be released", &|| ctx.governor.reserved_bytes() == 0);
    assert!(records()[1].steps.iter().any(|s| s.step == "diff" && s.status != lain_eval::watch::StepStatus::Skipped), "{:?}", records()[1].steps);
    // the watcher never used the model cache
    assert!(call(&ctx, "models_loaded", json!({})).unwrap()["models"].as_array().unwrap().is_empty());

    // a cancelled watcher ends with its report, which says it was cancelled
    ctx.jobs.cancel(&job);
    ctx.jobs.wait(&job, Duration::from_secs(30));
    assert_eq!(job.history(), vec!["queued", "running", "done"]);
    let result = job.status(true, false)["result"]["report"].clone();
    assert_eq!((result["cancelled"].as_bool(), result["processed"].as_array().map(|p| p.len())), (Some(true), Some(2)), "{result}");
    assert_eq!(ctx.governor.reserved_bytes(), 0);
    assert_eq!(kind(&ctx, "worker").0, 0);
    let _ = std::fs::remove_dir_all(&dir);
}

/// G4. What-if weight sets and the diff probe's captures are booked under their own kinds,
/// and `resources` shows them while they are held.
#[test]
fn what_if_and_capture_show_under_their_own_kind_in_resources() {
    let (_, ctx) = ctx_on(64 * GIB);
    let dense = estimate_model(&tiny("tiny-dense")).unwrap();
    let (r, seen) = kinds_while_running(&ctx, "precision_whatif", json!({"models": ["tiny-dense"], "spec": {"threads": 1, "quantizers": ["FP"], "bootstrap": {"resamples": 20}}}));
    assert!(r["report"].is_object());
    // one extra weight set for the one model
    let extra = lain_eval::precision::whatif::extra_bytes(&Model::load(&tiny("tiny-dense")).unwrap()) as u64;
    assert!(extra > 0);
    assert_eq!(seen["what_if"], json!({"count": 1, "bytes": extra, "pending_bytes": extra, "resident_bytes": 0}), "{seen:?}");
    assert!(!seen.contains_key("capture"));
    assert_eq!(kind(&ctx, "what_if"), (0, 0), "released when the job ends");
    assert_eq!(kind(&ctx, "other"), (0, 0));

    let (r, seen) = kinds_while_running(&ctx, "model_diff", json!({"spec": {"base": "tiny-dense", "others": ["tiny-moe"]}, "probe_dataset": {"kind": "builtin"}}));
    assert!(r["report"]["pairs"][0]["behaviour"].is_object());
    assert_eq!(seen["capture"]["count"], 2, "{seen:?}");
    assert!(seen["capture"]["bytes"].as_u64().unwrap() > 0);
    // the cached tiny-dense (from the what-if run) and the diff's own two copies
    assert_eq!(seen["model"]["count"], 3);
    assert!(!seen.contains_key("what_if"));
    assert_eq!(kind(&ctx, "capture"), (0, 0));
    assert_eq!(kind(&ctx, "model"), (1, dense.resident_bytes));

    // the helper for ops that keep captures of their own
    let held = guard::admit(&ctx, &guard::capture_plan("a latent store being written", 3 * MIB), &Overrides::none()).unwrap();
    assert_eq!(call(&ctx, "resources", json!({})).unwrap()["status"]["by_kind"]["capture"]["bytes"], 3 * MIB);
    drop(held);
    assert_eq!(kind(&ctx, "capture"), (0, 0));
}

// ---- adapters in the plan of a call ---------------------------------------------------------------

fn lora_fixture(name: &str) -> String {
    format!("{}/tests/fixtures/lora/{name}", env!("CARGO_MANIFEST_DIR"))
}

fn adapted_job_schema() -> Value {
    json!({"type": "object", "properties": {"adapter": {"type": "string"}}})
}

/// A job op that takes an `adapter`, for `guard::plan_for` (it is never run).
static ADAPTED_JOB: ops::OpDef = ops::OpDef { name: "adapted_job", summary: "a job op with an adapter argument", kind: ops::OpKind::Job, schema: adapted_job_schema, run: cancel_probe_run };

/// `resources_preflight` plans the adapter a call names as `lora_ops` admits it: keyed by
/// the file's canonical path at eight times the file, plus the file as a load buffer; once
/// the adapter is loaded it is on the books and the same call asks for nothing more. The
/// adapter ops themselves plan no model: they read a `config.json` at most.
#[test]
fn preflight_plans_the_adapter_a_call_names_as_the_load_admits_it() {
    let (_, ctx) = ctx_on(8 * GIB);
    let l1 = lora_fixture("tiny__tiny-l1.fp32.lnlr");
    let int8 = lora_fixture("tiny__tiny-l1.int8.lnlr");
    let len = |p: &str| std::fs::metadata(p).unwrap().len();
    let key = |p: &str| std::fs::canonicalize(p).unwrap().display().to_string();
    let pre = |op: &str, arguments: Value| call(&ctx, "resources_preflight", json!({"op": op, "arguments": arguments})).unwrap();
    let needed = |v: &Value| v["assessment"]["needed_bytes"].as_u64().unwrap();
    let generate = |adapter: Option<&str>| {
        let mut a = json!({"model": "tiny-dense", "prompt": "The Wired is", "max_tokens": 2, "seed": 1});
        if let Some(p) = adapter {
            a["adapter"] = json!(p);
        }
        a
    };

    // before anything is loaded: the adapter and its load buffer are new bytes
    let base = pre("generate", generate(None));
    assert!(items(&base, "adapter").is_empty() && items(&base, "other").is_empty());
    let with = pre("generate", generate(Some(&l1)));
    let ad = items(&with, "adapter");
    assert_eq!(ad.len(), 1, "{}", with["plan"]);
    assert_eq!((ad[0]["bytes"].as_u64().unwrap(), ad[0]["key"].as_str().unwrap()), (8 * len(&l1), key(&l1).as_str()));
    assert_eq!(bytes(&items(&with, "other")), vec![len(&l1)], "the file itself, as a load buffer");
    assert_eq!(needed(&with), needed(&base) + 9 * len(&l1), "exact config: no safety factor");
    // the model and its session are planned as without the adapter
    assert_eq!((bytes(&items(&with, "model")), bytes(&items(&with, "session"))), (bytes(&items(&base, "model")), bytes(&items(&base, "session"))));

    // what the real load asks for is what the plan lists: with the model already loaded and
    // one byte too little for the adapter and its buffer, the load itself is refused, for
    // exactly the bytes of the plan's two adapter items
    {
        let (probe, tight) = ctx_on(8 * GIB);
        call(&tight, "generate", generate(None)).unwrap();
        probe.update(|i| i.available_bytes = Some(9 * len(&l1) - 1));
        let e = call(&tight, "generate", generate(Some(&l1))).unwrap_err();
        let a = guard::refusal(&e).unwrap_or_else(|| panic!("not a refusal: {e:#}"));
        assert!(a.plan.starts_with("load adapter "), "{}", a.plan);
        assert_eq!((a.needed_bytes, a.items), (9 * len(&l1), 2), "{}", a.message);
        assert_eq!(kind(&tight, "adapter"), (0, 0), "a refused load leaves nothing on the books");
        let said = call(&tight, "resources_preflight", json!({"op": "generate", "arguments": generate(Some(&l1))})).unwrap();
        assert_eq!((said["verdict"].clone(), bytes(&items(&said, "adapter")), bytes(&items(&said, "other"))), (json!("refuse"), vec![8 * len(&l1)], vec![len(&l1)]), "the preflight had said so");
        probe.update(|i| i.available_bytes = Some(8 * GIB));
        call(&tight, "generate", generate(Some(&l1))).unwrap();
    }

    // adapter_load: the adapter only; its `model` is read from config.json, not loaded
    let load = pre("adapter_load", json!({"path": l1, "model": "tiny-dense"}));
    assert_eq!((bytes(&items(&load, "adapter")), bytes(&items(&load, "other"))), (vec![8 * len(&l1)], vec![len(&l1)]));
    assert!(items(&load, "model").is_empty() && items(&load, "session").is_empty(), "{}", load["plan"]);
    for (op, a) in [("adapters", json!({"model": "tiny-dense"})), ("adapter_route", json!({"prompt": "the wired", "model": "tiny-dense"})), ("adapter_unload", json!({"path": l1}))] {
        let v = pre(op, a);
        assert_eq!(v["plan"]["items"], json!([]), "{op} loads nothing");
    }

    // sides: a side's own adapter, `null` on a side, and the call's for the rest; one file
    // named twice is planned once
    let sides = pre("compare", json!({"prompt": "x", "adapter": l1, "sides": [{"model": "tiny-dense"}, {"model": "tiny-dense", "adapter": int8}, {"model": "tiny-dense", "adapter": null}, {"model": "tiny-dense", "adapter": l1}]}));
    assert_eq!(bytes(&items(&sides, "adapter")), vec![8 * len(&l1), 8 * len(&int8)]);
    assert_eq!(bytes(&items(&sides, "other")), vec![len(&l1), len(&int8)]);
    // the call's adapter is not planned when every side says otherwise
    let none = pre("compare", json!({"prompt": "x", "adapter": l1, "a": {"model": "tiny-dense", "adapter": null}, "b": {"model": "tiny-dense", "adapter": int8}}));
    assert_eq!(items(&none, "adapter").iter().map(|i| i["key"].as_str().unwrap().to_string()).collect::<Vec<_>>(), vec![key(&int8)]);
    let models = pre("score", json!({"text": "x", "adapter": l1, "models": ["tiny-dense", {"model": "tiny-dense", "adapter": null}]}));
    assert_eq!(bytes(&items(&models, "adapter")), vec![8 * len(&l1)]);
    // chat: chat_open's `adapter`, and chat_edit's only for set_adapter
    assert_eq!(bytes(&items(&pre("chat_open", json!({"model": "tiny-dense", "adapter": l1})), "adapter")), vec![8 * len(&l1)]);
    assert_eq!(bytes(&items(&pre("chat_edit", json!({"session_id": "x", "op": "set_adapter", "args": {"adapter": int8}})), "adapter")), vec![8 * len(&int8)]);
    assert!(items(&pre("chat_edit", json!({"session_id": "x", "op": "set_name", "args": {"adapter": int8}})), "adapter").is_empty());
    // a path that is no file is left out: the op itself reports it
    assert!(items(&pre("generate", generate(Some("/no/such/adapter.lnlr"))), "adapter").is_empty());
    assert!(items(&pre("adapter_load", json!({"path": tiny_root().display().to_string()})), "adapter").is_empty(), "a directory");

    // a job op that takes an adapter holds its plan until it ends, so its plan carries the
    // adapter and not the load buffer, which the load inside the job asks for itself (as
    // with a model's). No registered job op takes one today, hence the stand-in
    let job_plan = serde_json::to_value(guard::plan_for(&ctx, &ADAPTED_JOB, &json!({"adapter": l1}))).unwrap();
    let job_items = job_plan["items"].as_array().unwrap();
    assert_eq!(job_items.iter().map(|i| (i["kind"].as_str().unwrap(), i["bytes"].as_u64().unwrap())).collect::<Vec<_>>(), vec![("adapter", 8 * len(&l1))], "{job_plan}");

    // once loaded: on the books under the same key, so the same call asks for nothing more
    let loaded = call(&ctx, "adapter_load", json!({"path": l1})).unwrap();
    let resident = loaded["adapter"]["resident_bytes"].as_u64().unwrap();
    assert_eq!(kind(&ctx, "adapter"), (1, resident));
    let again = pre("generate", generate(Some(&l1)));
    let ad = items(&again, "adapter");
    assert_eq!((ad.len(), ad[0]["bytes"].as_u64().unwrap(), ad[0]["key"].as_str().unwrap()), (1, resident, key(&l1).as_str()), "listed with what it holds");
    assert!(items(&again, "other").is_empty(), "a loaded adapter has no load buffer");
    assert_eq!(needed(&again), needed(&base), "nothing new for the adapter");
    assert_eq!(needed(&pre("adapter_load", json!({"path": l1}))), 0);
    // another spelling of the same file is the same key
    let dotted = format!("{}/tests/fixtures/lora/../lora/tiny__tiny-l1.fp32.lnlr", env!("CARGO_MANIFEST_DIR"));
    assert_eq!(needed(&pre("generate", generate(Some(&dotted)))), needed(&base));
    // and the run itself changes nothing on the adapter's books
    call(&ctx, "generate", generate(Some(&l1))).unwrap();
    assert_eq!(kind(&ctx, "adapter"), (1, resident));
    assert_eq!(kind(&ctx, "other"), (0, 0));
}

// ---- activation captures of the trace ops and latent_capture ------------------------------------

/// The ops that keep activations book them as `capture` while they run, for the bytes
/// their sizing functions give, and give them back when they return; a capture that does
/// not fit is refused by name before a token is stepped.
#[test]
fn trace_ops_and_latent_capture_reserve_their_activation_buffers() {
    use lain_eval::ops::interp_ops as io;
    use lain_eval::{latent, trace};
    let (probe, ctx) = ctx_on(8 * GIB);
    let model = Arc::new(Model::load(&tiny("tiny-moe")).unwrap());
    let toks: Vec<u32> = (0..12).map(|i| 40 + i * 3).collect();
    let common = trace::Common::default();

    let lens = trace::lens::LensSpec::new(toks.clone());
    let dla = trace::dla::DlaSpec { tokens: toks.clone(), common: common.clone(), position: None, target: None, baseline: None, split_experts: true, split_anchor: false };
    let attn = trace::attn::AttnSpec::new(toks.clone());
    let patch = trace::patch::PatchSpec::new(toks.clone(), toks.iter().map(|t| t + 1).collect(), trace::patch::Metric::TargetLogprob { token: 41 });
    let cases: Vec<(&str, Value, u64)> = vec![
        ("trace_lens", json!({"model": "tiny-moe", "spec": {"tokens": toks}}), io::lens_capture_bytes(&model, &lens)),
        ("trace_dla", json!({"model": "tiny-moe", "spec": {"tokens": toks}}), io::dla_capture_bytes(&model, &dla)),
        ("trace_attn", json!({"model": "tiny-moe", "spec": {"tokens": toks}}), io::attn_capture_bytes(&model, &attn)),
        ("trace_patch", json!({"model": "tiny-moe", "spec": {"clean": patch.clean, "corrupt": patch.corrupt, "metric": {"kind": "target_logprob", "token": 41}, "threads": 1}}), io::patch_capture_bytes(&model, &patch)),
    ];
    for (op, a, want) in &cases {
        assert!(*want > 0, "{op}");
        let (r, seen) = kinds_while_running(&ctx, op, a.clone());
        assert!(r["report"].is_object(), "{op}");
        assert_eq!(seen["capture"], json!({"count": 1, "bytes": want, "pending_bytes": want, "resident_bytes": 0}), "{op}: {seen:?}");
        assert_eq!(kind(&ctx, "capture"), (0, 0), "{op}: given back when the op returns");
    }

    // latent_capture: the library's estimate without the sessions
    let out = tmp("latent-capture");
    let texts = ["The Wired is", "present day, present time", "who is lain"];
    let docs: Vec<latent::Doc> = texts.iter().enumerate().map(|(i, t)| latent::Doc::new(format!("text-{i}"), ctx.tok.encode(t, true, false))).collect();
    let mut spec = latent::capture::CaptureSpec::new(&["embed", "resid_post.0"], latent::capture::PositionRule::All);
    spec.threads = 1;
    let want = io::latent_capture_bytes(&model, &spec, &docs);
    let a = json!({"model": "tiny-moe", "texts": texts, "spec": {"sites": ["embed", "resid_post.0"], "positions": "all", "threads": 1}, "out_dir": out.display().to_string()});
    let (r, seen) = kinds_while_running(&ctx, "latent_capture", a.clone());
    assert_eq!(r["report"]["rows"].as_u64().unwrap(), docs.iter().map(|d| d.tokens.len() as u64).sum::<u64>());
    assert_eq!(seen["capture"], json!({"count": 1, "bytes": want, "pending_bytes": want, "resident_bytes": 0}), "{seen:?}");
    assert_eq!(kind(&ctx, "capture"), (0, 0));

    // refused by name when it does not fit: the model is loaded and resident, the session
    // (asked for first) fits, the capture is one byte short
    let session = estimate_session(&model.cfg, model.cfg.seq_len).total_bytes;
    let (op, a, want) = &cases[0];
    probe.update(|i| i.available_bytes = Some(session + want - 1));
    let e = call(&ctx, op, a.clone()).unwrap_err();
    let refusal = guard::refusal(&e).unwrap_or_else(|| panic!("not a refusal: {e:#}"));
    assert_eq!((refusal.plan.as_str(), refusal.needed_bytes, refusal.shortfall_bytes), ("trace_lens captures on tiny-moe", *want, Some(1)), "{}", refusal.message);
    assert_eq!((kind(&ctx, "capture"), kind(&ctx, "session")), ((0, 0), (0, 0)), "a refused call holds nothing");
    probe.update(|i| i.available_bytes = Some(session + want));
    call(&ctx, op, a.clone()).unwrap();
    // under `warn` it goes ahead and the result says what was short
    probe.update(|i| i.available_bytes = Some(session + want - 1));
    let mut warned = a.clone();
    warned["mem_guard"] = json!("warn");
    let r = call(&ctx, op, warned).unwrap();
    assert_eq!(r["resource_warning"]["plan"], "trace_lens captures on tiny-moe", "{}", r["resource_warning"]);

    // a job op's capture is admitted inside the job, on top of the job's own plan
    let (op, a, want) = &cases[3];
    probe.update(|i| i.available_bytes = Some(8 * GIB));
    let pre = call(&ctx, "resources_preflight", json!({"op": op, "arguments": a})).unwrap();
    assert!(items(&pre, "capture").is_empty(), "the job's plan does not count its captures: {}", pre["plan"]);
    let job = pre["assessment"]["needed_bytes"].as_u64().unwrap();
    probe.update(|i| i.available_bytes = Some(job + want - 1));
    let e = call(&ctx, op, a.clone()).unwrap_err();
    let refusal = guard::refusal(&e).unwrap_or_else(|| panic!("not a refusal: {e:#}"));
    assert_eq!((refusal.plan.as_str(), refusal.needed_bytes, refusal.shortfall_bytes), ("trace_patch captures on tiny-moe", *want, Some(1)), "{}", refusal.message);
    // through the job manager: the job is admitted (its own plan fits), starts, and ends
    // `failed` with the refusal of its capture; it does not go back to the queue
    let submitted = ctx.jobs.submit(&ctx, ops::find_op(op).unwrap(), a.clone());
    ctx.jobs.wait(&submitted, Duration::from_secs(60));
    match submitted.state() {
        JobState::Failed(message) => assert!(message.starts_with("resource_refused: ") && message.contains("trace_patch captures on tiny-moe"), "{message}"),
        other => panic!("the job should have failed on its capture: {other:?}"),
    }
    let refusal = submitted.refusal().expect("the job carries the refusal");
    assert_eq!((refusal["error"].clone(), refusal["assessment"]["plan"].clone(), refusal["assessment"]["needed_bytes"].as_u64()), (json!("resource_refused"), json!("trace_patch captures on tiny-moe"), Some(*want)));
    assert_eq!((kind(&ctx, "capture"), kind(&ctx, "session"), kind(&ctx, "worker")), ((0, 0), (0, 0), (0, 0)), "and holds nothing afterwards");
    probe.update(|i| i.available_bytes = Some(job + want));
    call(&ctx, op, a.clone()).unwrap();
    let submitted = ctx.jobs.submit(&ctx, ops::find_op(op).unwrap(), a.clone());
    ctx.jobs.wait(&submitted, Duration::from_secs(60));
    assert!(matches!(submitted.state(), JobState::Done(_)), "{:?}", submitted.state());
    assert_eq!((kind(&ctx, "capture"), kind(&ctx, "session"), kind(&ctx, "worker")), ((0, 0), (0, 0), (0, 0)));
    let _ = std::fs::remove_dir_all(&out);
}

// ---- G7: a cancel that lands while the job is being admitted ----------------------------------

static CANCEL_PROBE_RAN: AtomicBool = AtomicBool::new(false);

fn cancel_probe_schema() -> Value {
    json!({"type": "object", "properties": {}})
}

fn cancel_probe_run(ctx: &Ctx, _a: Value, ctl: &JobCtl) -> anyhow::Result<Value> {
    CANCEL_PROBE_RAN.store(true, Ordering::SeqCst);
    ctl.check()?;
    Ok(ctx.finish("cancel_probe", json!({}), &[]))
}

/// Not in `ops::OPS`: the job manager runs the definition it is given.
static CANCEL_PROBE: ops::OpDef = ops::OpDef { name: "cancel_probe", summary: "records that it ran", kind: ops::OpKind::Job, schema: cancel_probe_schema, run: cancel_probe_run };

type Target = (Arc<Ctx>, Arc<ops::jobs::Job>);

/// A machine whose sample, when taken on a job's thread, first cancels that job. The job
/// thread samples inside `Governor::admit`, after its own cancel check and before it would
/// start: exactly the window of the race.
struct CancelDuringAdmission {
    machine: FixedProbe,
    target: Mutex<Option<Target>>,
    fired: AtomicUsize,
}

impl Probe for CancelDuringAdmission {
    fn sample(&self) -> SystemInfo {
        if self.fired.load(Ordering::SeqCst) == 0 && std::thread::current().name().map(|n| n.starts_with("job ")).unwrap_or(false) {
            // the job thread can be here before `submit` has returned the handle
            let deadline = Instant::now() + Duration::from_secs(20);
            loop {
                let target = self.target.lock().unwrap().clone();
                if let Some((ctx, job)) = target {
                    ctx.jobs.cancel(&job);
                    self.fired.fetch_add(1, Ordering::SeqCst);
                    break;
                }
                if Instant::now() > deadline {
                    break;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        self.machine.sample()
    }
}

#[test]
fn a_cancel_during_admission_never_shows_running_after_cancelled() {
    let probe = Arc::new(CancelDuringAdmission { machine: FixedProbe::machine(64 * GIB, 32 * GIB, 8), target: Mutex::new(None), fired: AtomicUsize::new(0) });
    let gov = Governor::new(probe.clone(), GovernorConfig { worker_overhead_bytes: GIB, ..exact_config() }, None);
    let ctx = Ctx::open_with(tiny_root(), gov).unwrap();
    let job = ctx.jobs.submit(&ctx, &CANCEL_PROBE, json!({}));
    *probe.target.lock().unwrap() = Some((ctx.clone(), job.clone()));
    // the cancel has landed inside the admission; the job thread then comes out of it
    let deadline = Instant::now() + Duration::from_secs(30);
    while Instant::now() < deadline && !(probe.fired.load(Ordering::SeqCst) == 1 && job.state().finished() && ctx.jobs.waiting() == 0 && kind(&ctx, "worker").0 == 0) {
        std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(probe.fired.load(Ordering::SeqCst), 1, "the cancel was issued from inside the admission");
    // long enough for a job thread that wrongly went on to have started the op
    std::thread::sleep(Duration::from_millis(150));
    assert_eq!(job.history(), vec!["queued", "cancelled"], "running must never follow cancelled");
    assert!(matches!(job.state(), JobState::Cancelled));
    assert!(!CANCEL_PROBE_RAN.load(Ordering::SeqCst), "a cancelled job's op must not run");
    let st = job.status(true, true);
    assert_eq!(st["state"], "cancelled");
    assert_eq!(st["elapsed_s"], 0.0, "it never started");
    // the reservation the admission granted is back on the books, and the queue is empty
    assert_eq!(ctx.governor.reserved_bytes(), 0);
    assert_eq!((ctx.jobs.running(), ctx.jobs.waiting()), (0, 0));
    // the manager goes on working: the next job runs and its history is the usual one
    let next = ctx.jobs.submit(&ctx, &CANCEL_PROBE, json!({}));
    ctx.jobs.wait(&next, Duration::from_secs(30));
    assert_eq!(next.history(), vec!["queued", "running", "done"]);
    assert!(CANCEL_PROBE_RAN.load(Ordering::SeqCst));
    // a finished job stays finished whatever is asked of it afterwards
    ctx.jobs.cancel(&next);
    ctx.jobs.cancel(&job);
    assert_eq!(next.history(), vec!["queued", "running", "done"]);
    assert_eq!(job.history(), vec!["queued", "cancelled"]);
    *probe.target.lock().unwrap() = None;
}

/// The same race without a hook: many jobs, each cancelled from another thread at the
/// moment it is submitted. Whichever side wins, `running` never follows `cancelled`, a job
/// that ends `cancelled` without having run was never `running`, and nothing stays booked.
#[test]
fn cancel_racing_admission_keeps_every_history_in_order() {
    let probe = Arc::new(FixedProbe::machine(64 * GIB, 32 * GIB, 8));
    let ctx = Ctx::open_with(tiny_root(), Governor::new(probe, GovernorConfig { worker_overhead_bytes: MIB, ..exact_config() }, None)).unwrap();
    let bench = ops::find_op("bench").unwrap();
    let mut outcomes: BTreeMap<String, usize> = BTreeMap::new();
    for i in 0..60u64 {
        let barrier = Arc::new(std::sync::Barrier::new(2));
        let job = ctx.jobs.submit(&ctx, bench, json!({"models": ["tiny-dense"], "new_tokens": 2, "repeats": 1, "warmup": 0, "seed": i}));
        let canceller = {
            let (ctx, job, barrier) = (ctx.clone(), job.clone(), barrier.clone());
            std::thread::spawn(move || {
                barrier.wait();
                // spread the cancel over the first microseconds of the job's life
                for _ in 0..(i % 6) * 200 {
                    std::hint::spin_loop();
                }
                ctx.jobs.cancel(&job);
            })
        };
        barrier.wait();
        canceller.join().unwrap();
        ctx.jobs.wait(&job, Duration::from_secs(60));
        let h = job.history();
        assert!(job.state().finished(), "{h:?}");
        let end = h.iter().position(|s| matches!(*s, "done" | "failed" | "cancelled")).unwrap();
        assert_eq!(end, h.len() - 1, "a finished state is the last one: {h:?}");
        assert!(h == ["queued", "cancelled"] || h == ["queued", "running", "cancelled"] || h == ["queued", "running", "done"], "{h:?}");
        *outcomes.entry(h.join(" > ")).or_default() += 1;
    }
    println!("cancel against admission, 60 jobs: {outcomes:?}");
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline && (kind(&ctx, "worker").0 != 0 || kind(&ctx, "session").0 != 0) {
        std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!((kind(&ctx, "worker").0, kind(&ctx, "session").0), (0, 0));
    assert_eq!((ctx.jobs.running(), ctx.jobs.waiting()), (0, 0));
}

/// G8. A `warn` verdict's text goes to the warning sink when one is set, and the warning is
/// on the result either way. The sink is process-wide, so this only looks for its own line.
#[test]
fn warnings_go_to_the_sink_that_is_set() {
    let (_, ctx) = ctx_on(MIB / 2);
    let lines: Arc<Mutex<Vec<String>>> = Arc::default();
    let sink = lines.clone();
    guard::set_warning_sink(Some(Box::new(move |m: &str| sink.lock().unwrap().push(m.to_string()))));
    // a load that does not fit, let through by `warn`
    let r = call(&ctx, "generate", json!({"model": "tiny-moe", "prompt": "The Wired is", "max_tokens": 2, "seed": 1, "mem_guard": "warn"})).unwrap();
    let message = r["resource_warning"]["message"].as_str().unwrap().to_string();
    assert!(message.contains("load tiny-moe"), "{message}");
    assert!(lines.lock().unwrap().iter().any(|l| *l == message), "the sink was given the message, without a prefix: {:?}", lines.lock().unwrap());
    // a job admitted under `warn` by the job manager reports through the same sink
    let job = ctx.jobs.submit(&ctx, ops::find_op("bench").unwrap(), json!({"models": ["tiny-dense"], "new_tokens": 2, "repeats": 1, "warmup": 0, "seed": 1, "mem_guard": "warn"}));
    ctx.jobs.wait(&job, Duration::from_secs(60));
    assert!(matches!(job.state(), JobState::Done(_)), "{:?}", job.state());
    assert!(lines.lock().unwrap().iter().any(|l| l.contains("\"bench job\"")), "{:?}", lines.lock().unwrap());
    // back to the default (stderr): the sink is no longer called
    guard::set_warning_sink(None);
    let before = lines.lock().unwrap().len();
    guard::emit_warning("to stderr again");
    assert_eq!(lines.lock().unwrap().len(), before);
}

// ---- G2: measured peak RSS of real runs against what is reserved --------------------------------

/// Runs `lain-eval-tui call <op> <args>` in a child process under `/usr/bin/time` and
/// returns its peak resident set size in bytes and its stdout. `None` when the platform's
/// `time` cannot tell.
fn child_peak_rss(root: &Path, op: &str, a: &Value) -> Option<(u64, String)> {
    let flag = if cfg!(target_os = "macos") { "-l" } else { "-v" };
    let out = std::process::Command::new("/usr/bin/time").arg(flag).arg(env!("CARGO_BIN_EXE_lain-eval-tui")).arg("--root").arg(root).args(["call", op]).arg(a.to_string()).output().ok()?;
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{op} failed: {err}");
    // macOS: "<bytes>  maximum resident set size"; GNU time: "Maximum resident set size (kbytes): <n>"
    let bytes = err.lines().find_map(|l| {
        let l = l.trim();
        if let Some(n) = l.strip_suffix("maximum resident set size") {
            n.trim().parse::<u64>().ok()
        } else {
            l.strip_prefix("Maximum resident set size (kbytes):").and_then(|n| n.trim().parse::<u64>().ok()).map(|kb| kb * 1024)
        }
    })?;
    Some((bytes, String::from_utf8_lossy(&out.stdout).into_owned()))
}

fn child_json(root: &Path, op: &str, a: &Value) -> Value {
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_lain-eval-tui")).arg("--root").arg(root).args(["call", op]).arg(a.to_string()).output().unwrap();
    assert!(out.status.success(), "{op} failed: {}", String::from_utf8_lossy(&out.stderr));
    serde_json::from_slice(&out.stdout).unwrap()
}

/// A real `model_diff` and a real watcher step (every gate, with a `diff` against the
/// previous export), each in a process of its own: the peak resident set, less that of a
/// call that loads nothing, against what the job's plan reserves. Skipped without the
/// models root or a `time` that reports the peak.
///
/// The peak resident set counts pages the allocator has freed and the OS has not taken
/// back yet, so it is an upper bound of what the run holds. It is checked against the
/// plan's need (the booked bytes times the safety factor, which is what the governor
/// compares with the machine); the booked bytes and the ratio to them are printed.
#[test]
fn measured_peak_rss_of_model_diff_and_a_watcher_step_is_within_the_plans_need() {
    let dirs = model_dirs();
    let Some(root) = common::or_skip_root(resolve_root(None).map_err(|e| format!("no models root: {e:#}"))) else { return };
    if dirs.len() < 2 {
        common::skip_root(format!("needs two models under {}, found {}", root.join("models").display(), dirs.len()));
        return;
    }
    if !Path::new("/usr/bin/time").exists() {
        common::skip_tool("no /usr/bin/time to measure the peak resident set with");
        return;
    }
    let (a, b) = (dirs[0].display().to_string(), dirs[1].display().to_string());
    let Some((idle, _)) = child_peak_rss(&root, "resources", &json!({})) else {
        common::skip_tool("/usr/bin/time does not report the peak resident set here");
        return;
    };
    let work = tmp("rss");
    let docs: Vec<Value> = (0..2u32).map(|d| json!({"id": format!("d{d}"), "tokens": (0..32u32).map(|i| 1 + d + 4 * i).collect::<Vec<_>>()})).collect();
    std::fs::write(work.join("probe.json"), json!({"docs": docs}).to_string()).unwrap();
    let mib = |b: u64| b as f64 / MIB as f64;
    // (booked bytes: the plan's items and its workers; need: booked x the safety factor)
    let reserved = |op: &str, a: &Value| {
        let p = child_json(&root, "resources_preflight", &json!({"op": op, "arguments": a}));
        let items: u64 = p["plan"]["items"].as_array().unwrap().iter().map(|i| i["bytes"].as_u64().unwrap()).sum();
        assert!(p["plan"]["items"].as_array().unwrap().iter().all(|i| i.get("key").is_none()));
        let overhead = child_json(&root, "resources", &json!({}))["status"]["config"]["worker_overhead_bytes"].as_u64().unwrap();
        (items + p["plan"]["threads"].as_u64().unwrap() * overhead, p["assessment"]["needed_bytes"].as_u64().unwrap())
    };
    let check = |what: &str, op: &str, args: Value| {
        let (booked, need) = reserved(op, &args);
        let mut run = args.clone();
        // the measurement must not depend on how much memory this machine has free now
        run["mem_guard"] = json!("off");
        let (peak, out) = child_peak_rss(&root, op, &run).unwrap();
        let grown = peak.saturating_sub(idle);
        println!("{what}: peak RSS {:.1} MiB over an idle call ({:.1} MiB); booked {:.1} MiB, need {:.1} MiB; peak / booked {:.3}", mib(grown), mib(idle), mib(booked), mib(need), grown as f64 / booked as f64);
        assert!(grown <= need, "{what}: peak RSS grew by {:.1} MiB, the plan's need is {:.1} MiB", mib(grown), mib(need));
        serde_json::from_str::<Value>(&out).unwrap()
    };

    // model_diff: the weights, the N64 weight set and a behavioural probe
    let r = check("model_diff", "model_diff", json!({"spec": {"base": a, "others": [b], "behaviour": {"docs": docs}}}));
    assert_eq!(r["report"]["pairs"].as_array().unwrap().len(), 1);

    // one watcher step: the ledger already has the first export (from a process that has
    // ended), the second arrives and runs every gate, diffed against the first
    let steps = json!([
        {"kind": "verify"},
        {"kind": "suite", "spec": {"datasets": [{"kind": "tokens", "path": work.join("probe.json"), "name": "probe"}], "threads": 2}, "require_qat_gate": false},
        {"kind": "regression"},
        {"kind": "diff", "synthetic_docs": 2}
    ]);
    let spec = |dirs: Value| json!({"spec": {"dirs": dirs, "ledger": work.join("ledger.jsonl"), "once": true, "settle_ms": 0, "steps": steps}});
    let mut first = spec(json!([a]));
    first["mem_guard"] = json!("off");
    assert_eq!(child_json(&root, "watch", &first)["report"]["processed"].as_array().unwrap().len(), 1);
    let r = check("watcher step", "watch", spec(json!([a, b])));
    let processed = r["report"]["processed"].as_array().unwrap();
    assert_eq!((processed.len(), r["report"]["already_known"].as_u64()), (1, Some(1)), "{r}");
    // the step that holds the most ran: the diff against the first export
    let ran: Vec<&str> = processed[0]["steps"].as_array().unwrap().iter().filter(|s| s["status"] != "skipped").map(|s| s["step"].as_str().unwrap()).collect();
    assert!(ran.contains(&"diff"), "{ran:?}");
    let _ = std::fs::remove_dir_all(&work);
}
