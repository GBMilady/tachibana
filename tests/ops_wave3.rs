//! Wave 3 wiring: the memory governor in front of every load, session and job, the override
//! scopes, concurrency without a cap, and every new op through the registry.
//!
//! Hermetic: the models root is `tests/fixtures/root_tiny`, the machine is a
//! `resources::FixedProbe`, and files are written only under the system temp dir.

use tachibana::ops::{self, guard, jobs::JobState, Ctx, JobCtl};
use tachibana::resources::{self, FixedProbe, Governor, GovernorConfig, Overrides, Policy};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

const KIB: u64 = 1024;
const MIB: u64 = 1024 * KIB;
const GIB: u64 = 1024 * MIB;

fn root() -> PathBuf {
    PathBuf::from(format!("{}/tests/fixtures/root_tiny", env!("CARGO_MANIFEST_DIR")))
}

/// A fake machine: no headroom, no safety margin, every sample fresh.
fn machine(available: u64, env: Option<Policy>) -> (Arc<FixedProbe>, Governor) {
    let probe = Arc::new(FixedProbe::machine(64 * GIB, available, 8));
    let cfg = GovernorConfig { headroom_bytes: Some(0), safety_factor: 1.0, worker_overhead_bytes: 0, probe_ttl_ms: 0, ..Default::default() };
    (probe.clone(), Governor::new(probe, cfg, env))
}

fn ctx_on(available: u64) -> (Arc<FixedProbe>, Arc<Ctx>) {
    let (probe, gov) = machine(available, None);
    (probe, Ctx::open_with(root(), gov).unwrap())
}

fn roomy() -> Arc<Ctx> {
    ctx_on(32 * GIB).1
}

fn call(ctx: &Ctx, op: &str, a: Value) -> anyhow::Result<Value> {
    ops::run_op(ctx, op, a, &JobCtl::new("t"))
}

fn ok(ctx: &Ctx, op: &str, a: Value) -> Value {
    call(ctx, op, a.clone()).unwrap_or_else(|e| panic!("{op} {a}: {e:#}"))
}

/// The structured refusal of a call that must be refused.
fn refused(ctx: &Ctx, op: &str, a: Value) -> Value {
    let e = call(ctx, op, a.clone()).err().unwrap_or_else(|| panic!("{op} {a} was not refused"));
    let r = guard::refusal(&e).unwrap_or_else(|| panic!("{op}: not a refusal: {e:#}"));
    guard::refusal_json(r)
}

fn gen_args() -> Value {
    json!({"model": "tiny-dense", "prompt": "The Wired is", "max_tokens": 6, "seed": 5})
}

fn wait_done(ctx: &Ctx, job: &ops::jobs::Job) -> JobState {
    ctx.jobs.wait(job, Duration::from_secs(120));
    job.state()
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("lain-eval-wave3-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Strips what legitimately differs between two runs of the same op.
fn stable(mut v: Value) -> Value {
    fn strip(v: &mut Value) {
        match v {
            Value::Object(o) => {
                for k in ["generated_utc", "mac_tps", "prime_ms", "seconds", "elapsed_s", "job_id", "out_dir", "oversubscribed", "wall_s", "tok_per_s", "n64_est_seconds", "started_utc", "finished_utc", "duration_s", "dir", "path", "gen_tps", "prefill_tps", "tps", "ms", "ttft_ms", "load_ms"] {
                    o.remove(k);
                }
                o.values_mut().for_each(strip);
            }
            Value::Array(a) => a.iter_mut().for_each(strip),
            _ => {}
        }
    }
    strip(&mut v);
    v
}

/// The first path at which two values differ (a short message instead of two dumps).
fn first_diff(a: &Value, b: &Value, path: &str) -> Option<String> {
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            for k in x.keys().chain(y.keys()) {
                match (x.get(k), y.get(k)) {
                    (Some(p), Some(q)) => {
                        if let Some(d) = first_diff(p, q, &format!("{path}.{k}")) {
                            return Some(d);
                        }
                    }
                    _ => return Some(format!("{path}.{k}: present on one side only")),
                }
            }
            None
        }
        (Value::Array(x), Value::Array(y)) => {
            if x.len() != y.len() {
                return Some(format!("{path}: {} items vs {}", x.len(), y.len()));
            }
            x.iter().zip(y).enumerate().find_map(|(i, (p, q))| first_diff(p, q, &format!("{path}[{i}]")))
        }
        _ if a == b => None,
        _ => {
            let short = |v: &Value| v.to_string().chars().take(120).collect::<String>();
            Some(format!("{path}: {} vs {}", short(a), short(b)))
        }
    }
}

fn same(a: &Value, b: &Value, what: &str) {
    if let Some(d) = first_diff(a, b, "") {
        panic!("{what}: {d}");
    }
}

// ---- registry ------------------------------------------------------------------------------

#[test]
fn every_op_has_an_object_schema_with_mem_guard() {
    let mut names = std::collections::HashSet::new();
    for op in ops::OPS {
        assert!(names.insert(op.name), "{} is registered twice", op.name);
        let own = (op.schema)();
        assert_eq!(own["type"], "object", "{}: schema is not an object schema", op.name);
        let s = ops::op_schema(op);
        assert_eq!(s["properties"][resources::OVERRIDE_FIELD]["enum"], json!(["enforce", "warn", "off"]), "{}: no mem_guard", op.name);
        assert!(!op.summary.is_empty());
    }
    let tools = tachibana::mcp::tools();
    assert_eq!(tools.len(), ops::OPS.len(), "tools/list is generated from the registry");
    for (t, op) in tools.iter().zip(ops::OPS) {
        assert_eq!(t["name"], op.name);
        assert!(t["inputSchema"]["properties"].get("mem_guard").is_some());
    }
    for name in ["resources", "resources_policy", "resources_preflight", "models_loaded", "model_unload"] {
        assert!(ops::find_op(name).is_some(), "{name} is missing");
    }
}

// ---- governor: refusal and the five override scopes ----------------------------------------------

/// A machine with less free memory than one tiny model needs.
const TOO_SMALL: u64 = 64 * KIB;

#[test]
fn an_oversized_load_is_refused_with_the_numbers_and_the_overrides() {
    let (_p, ctx) = ctx_on(TOO_SMALL);
    let r = refused(&ctx, "generate", gen_args());
    assert_eq!(r["error"], "resource_refused");
    let a = &r["assessment"];
    assert!(a["needed_bytes"].as_u64().unwrap() > TOO_SMALL);
    assert_eq!(a["available_bytes"], TOO_SMALL);
    assert!(a["shortfall_bytes"].as_u64().unwrap() > 0);
    assert_eq!(a["policy"], "enforce");
    assert_eq!(a["policy_scope"], "default");
    assert_eq!(a["overrides"].as_array().unwrap().len(), 5, "the five ways to override are named");
    assert!(a["message"].as_str().unwrap().contains("Refused"));
    // nothing stays on the books after a refusal, and nothing was loaded
    assert_eq!(ctx.governor.reserved_bytes(), 0);
    assert_eq!(ok(&ctx, "models_loaded", json!({}))["count"], 0);
    // a job op is refused the same way when it is run inline (the CLI path)
    let r = refused(&ctx, "bench", json!({"models": ["tiny-dense"], "new_tokens": 4, "repeats": 1, "warmup": 0}));
    assert_eq!(r["assessment"]["policy_scope"], "default");
}

#[test]
fn scope_invocation_lets_it_through() {
    let (_p, ctx) = ctx_on(TOO_SMALL);
    let mut a = gen_args();
    a["mem_guard"] = json!("off");
    let r = ok(&ctx, "generate", a);
    assert_eq!(r["generated"], 6);
    assert!(r.get("resource_warning").is_none(), "off does not warn");
    // the override covered that call only (the model is cached now, so use the other one)
    let mut b = gen_args();
    b["model"] = json!("tiny-moe");
    refused(&ctx, "generate", b);
    // a bad value is a usage error
    let mut c = gen_args();
    c["mem_guard"] = json!("sometimes");
    assert!(ops::is_bad_args(&call(&ctx, "generate", c).unwrap_err()));
}

#[test]
fn warn_runs_and_reports_resource_warning() {
    let (_p, ctx) = ctx_on(TOO_SMALL);
    let mut a = gen_args();
    a["mem_guard"] = json!("warn");
    let r = ok(&ctx, "generate", a);
    assert_eq!(r["generated"], 6);
    let w = &r["resource_warning"];
    assert_eq!(w["policy"], "warn");
    assert_eq!(w["policy_scope"], "invocation");
    assert!(w["shortfall_bytes"].as_u64().unwrap() > 0);
    assert!(!w["overrides"].as_array().unwrap().is_empty());
}

#[test]
fn scope_job_covers_everything_the_job_starts() {
    let (_p, ctx) = ctx_on(TOO_SMALL);
    let bench = ops::find_op("bench").unwrap();
    let args = json!({"models": ["tiny-dense"], "new_tokens": 4, "repeats": 1, "warmup": 0, "seed": 1});
    // refused at submit: it could never fit, even alone
    let j = ctx.jobs.submit(&ctx, bench, args.clone());
    assert!(matches!(j.state(), JobState::Failed(_)), "{:?}", j.state());
    let st = j.status(true, true);
    assert_eq!(st["resource_refused"]["error"], "resource_refused");
    assert_eq!(st["resource_refused"]["assessment"]["policy_scope"], "default");
    // the same job with mem_guard in its spec runs: the load inside it is covered too
    let mut with = args.clone();
    with["mem_guard"] = json!("off");
    let j = ctx.jobs.submit(&ctx, bench, with);
    assert!(matches!(wait_done(&ctx, &j), JobState::Done(_)), "{:?}", j.state());
    assert_eq!(j.status(false, false)["mem_guard"], "off", "job_status shows the job's policy");
    assert_eq!(j.mem_guard, Some(Policy::Off));
    // and it covered that job only
    ok(&ctx, "model_unload", json!({"all": true}));
    let j = ctx.jobs.submit(&ctx, bench, args);
    assert!(j.refusal().is_some());
}

#[test]
fn scope_session_lets_it_through() {
    let (_p, ctx) = ctx_on(TOO_SMALL);
    // an MCP connection's scope, carried by the control
    let conn = ctx.governor.session("connection A");
    let other = ctx.governor.session("connection B");
    let on = |scope: &resources::SessionScope, op: &str, a: Value| ops::run_op(&ctx, op, a, &JobCtl::new("t").in_session(scope));
    assert!(guard::refusal(&on(&conn, "generate", gen_args()).unwrap_err()).is_some());
    let set = on(&conn, "resources_policy", json!({"scope": "session", "policy": "off"})).unwrap();
    assert_eq!(set["effective_policy"], "off");
    assert_eq!(set["effective_scope"], "session");
    assert_eq!(on(&conn, "generate", gen_args()).unwrap()["generated"], 6);
    // another connection is not covered
    let mut b = gen_args();
    b["model"] = json!("tiny-moe");
    assert!(guard::refusal(&on(&other, "generate", b.clone()).unwrap_err()).is_some());
    // cleared: enforced again
    on(&conn, "resources_policy", json!({"scope": "session", "policy": "clear"})).unwrap();
    assert!(guard::refusal(&on(&conn, "generate", b).unwrap_err()).is_some());

    // the context's own scope is the session of a CLI process
    ctx.session.set_policy(Some(Policy::Off));
    let mut m = gen_args();
    m["model"] = json!("tiny-moe");
    assert_eq!(ok(&ctx, "generate", m)["generated"], 6);
}

#[test]
fn scope_chat_session_has_its_own_policy() {
    let (_p, ctx) = ctx_on(TOO_SMALL);
    refused(&ctx, "chat_open", json!({"model": "tiny-dense"}));
    let o = ok(&ctx, "chat_open", json!({"model": "tiny-dense", "config": {"reply_cap": 16}, "seed": 3, "mem_guard": "off"}));
    let id = o["session_id"].as_str().unwrap().to_string();
    // later turns need no mem_guard: the session carries it, including a model switch
    let t = ok(&ctx, "chat_send", json!({"session_id": id, "user": "hello"}));
    assert!(t["turn"].is_object() || t.get("events").is_some() || t.is_object());
    ok(&ctx, "chat_edit", json!({"session_id": id, "op": "set_model", "args": {"model": "tiny-moe"}}));
    // the session's reservation is on the books until it is closed
    let before = ctx.governor.status();
    assert!(before.by_kind.get("session").map(|k| k.count).unwrap_or(0) >= 1);
    ok(&ctx, "chat_close", json!({"session_id": id}));
    assert_eq!(ctx.governor.status().by_kind.get("session").map(|k| k.count).unwrap_or(0), 0);
    // another chat is not covered by the closed one's policy
    ok(&ctx, "model_unload", json!({"all": true}));
    refused(&ctx, "chat_open", json!({"model": "tiny-dense"}));
}

#[test]
fn scope_process_lets_it_through_until_cleared() {
    let (_p, ctx) = ctx_on(TOO_SMALL);
    refused(&ctx, "generate", gen_args());
    let set = ok(&ctx, "resources_policy", json!({"scope": "process", "policy": "off"}));
    assert_eq!(set["effective_scope"], "process");
    assert_eq!(ok(&ctx, "generate", gen_args())["generated"], 6);
    let st = ok(&ctx, "resources", json!({}));
    assert_eq!(st["effective_policy"], "off");
    assert_eq!(st["status"]["policy"]["process"], "off");
    // jobs are covered too
    let j = ctx.jobs.submit(&ctx, ops::find_op("bench").unwrap(), json!({"models": ["tiny-moe"], "new_tokens": 4, "repeats": 1, "warmup": 0, "seed": 1}));
    assert!(matches!(wait_done(&ctx, &j), JobState::Done(_)), "{:?}", j.state());
    ok(&ctx, "resources_policy", json!({"scope": "process", "policy": null}));
    ok(&ctx, "model_unload", json!({"all": true}));
    refused(&ctx, "generate", gen_args());
}

#[test]
fn scope_environment_disables_it_completely() {
    // TACHIBANA_MEM_GUARD=off, as the governor reads it at start (tests/cli.rs sets the real
    // variable on a child process)
    let (_p, gov) = machine(TOO_SMALL, Some(Policy::Off));
    let ctx = Ctx::open_with(root(), gov).unwrap();
    assert_eq!(ok(&ctx, "generate", gen_args())["generated"], 6);
    let st = ok(&ctx, "resources", json!({}));
    assert_eq!(st["effective_policy"], "off");
    assert_eq!(st["effective_scope"], "environment");
    let j = ctx.jobs.submit(&ctx, ops::find_op("bench").unwrap(), json!({"models": ["tiny-moe"], "new_tokens": 4, "repeats": 1, "warmup": 0, "seed": 1}));
    assert!(matches!(wait_done(&ctx, &j), JobState::Done(_)), "{:?}", j.state());
}

#[test]
fn the_most_specific_scope_wins_in_either_direction() {
    // pairwise: each scope beats every broader one, whether it loosens or tightens
    let (_p, gov) = machine(TOO_SMALL, Some(Policy::Off));
    let ctx = Ctx::open_with(root(), gov).unwrap();
    let args = |model: &str, guard: Option<&str>| {
        let mut a = gen_args();
        a["model"] = json!(model);
        if let Some(g) = guard {
            a["mem_guard"] = json!(g);
        }
        a
    };
    // environment off < process enforce
    ok(&ctx, "resources_policy", json!({"scope": "process", "policy": "enforce"}));
    assert_eq!(refused(&ctx, "generate", args("tiny-dense", None))["assessment"]["policy_scope"], "process");
    // process enforce < session off
    ok(&ctx, "resources_policy", json!({"scope": "session", "policy": "off"}));
    ok(&ctx, "generate", args("tiny-dense", None));
    ok(&ctx, "model_unload", json!({"all": true}));
    // session off < invocation enforce
    assert_eq!(refused(&ctx, "generate", args("tiny-dense", Some("enforce")))["assessment"]["policy_scope"], "invocation");
    // session off < job enforce (a job's mem_guard is the job scope)
    let bench = ops::find_op("bench").unwrap();
    let j = ctx.jobs.submit(&ctx, bench, json!({"models": ["tiny-dense"], "new_tokens": 4, "repeats": 1, "warmup": 0, "mem_guard": "enforce"}));
    assert_eq!(j.status(false, false)["resource_refused"]["assessment"]["policy_scope"], "job");
    // session enforce < job off; session enforce < invocation warn
    ok(&ctx, "resources_policy", json!({"scope": "session", "policy": "enforce"}));
    assert_eq!(refused(&ctx, "generate", args("tiny-dense", None))["assessment"]["policy_scope"], "session");
    let j = ctx.jobs.submit(&ctx, bench, json!({"models": ["tiny-dense"], "new_tokens": 4, "repeats": 1, "warmup": 0, "seed": 1, "mem_guard": "off"}));
    assert!(matches!(wait_done(&ctx, &j), JobState::Done(_)), "{:?}", j.state());
    ok(&ctx, "model_unload", json!({"all": true}));
    assert_eq!(ok(&ctx, "generate", args("tiny-dense", Some("warn")))["resource_warning"]["policy_scope"], "invocation");
    // the library's own order, for the pairs an op cannot express at once
    let g = &ctx.governor;
    let s = g.session("s");
    s.set_policy(Some(Policy::Warn));
    assert_eq!(g.effective_policy(&Overrides::session(&s).with_job(Some(Policy::Off)).with_invocation(Some(Policy::Enforce))).0, Policy::Enforce);
    assert_eq!(g.effective_policy(&Overrides::session(&s).with_job(Some(Policy::Off))).0, Policy::Off);
    assert_eq!(g.effective_policy(&Overrides::session(&s)).0, Policy::Warn);
}

#[test]
fn preflight_reports_without_reserving() {
    let (_p, ctx) = ctx_on(TOO_SMALL);
    let r = ok(&ctx, "resources_preflight", json!({"op": "generate", "arguments": gen_args()}));
    assert_eq!(r["verdict"], "refuse");
    assert_eq!(r["allowed"], false);
    assert_eq!(r["fits_alone"], false);
    assert!(r["plan"]["items"].as_array().unwrap().len() >= 2, "a model and a session");
    assert_eq!(ctx.governor.reserved_bytes(), 0);
    let mut a = gen_args();
    a["mem_guard"] = json!("off");
    let r = ok(&ctx, "resources_preflight", json!({"op": "generate", "arguments": a}));
    assert_eq!(r["verdict"], "ok");
    assert_eq!(ok(&ctx, "models_loaded", json!({}))["count"], 0, "nothing was loaded");
    assert!(ops::is_bad_args(&call(&ctx, "resources_preflight", json!({"op": "nope"})).unwrap_err()));
}

// ---- reservations ------------------------------------------------------------------------------

#[test]
fn a_shared_model_is_counted_once_and_released_with_the_cache() {
    let ctx = roomy();
    for _ in 0..3 {
        ok(&ctx, "generate", gen_args());
    }
    let st = ctx.governor.status();
    let models = st.by_kind.get("model").cloned().unwrap();
    assert_eq!(models.count, 1, "one cached model, one reservation");
    let est = resources::estimate_model(&root().join("models/tiny-dense")).unwrap();
    assert_eq!(models.bytes, est.resident_bytes);
    assert_eq!(st.by_kind.get("session").map(|k| k.count).unwrap_or(0), 0, "sessions are released when the call returns");
    assert_eq!(st.by_kind.get("other").map(|k| k.count).unwrap_or(0), 0, "the load buffer is released once loaded");
    let l = ok(&ctx, "models_loaded", json!({}));
    assert_eq!(l["count"], 1);
    assert_eq!(l["models"][0]["users"], 0);
    let u = ok(&ctx, "model_unload", json!({"model": "tiny-dense"}));
    assert_eq!(u["unloaded"].as_array().unwrap().len(), 1);
    assert_eq!(ctx.governor.reserved_bytes(), 0);
}

#[test]
fn eviction_frees_an_unreferenced_model_and_never_a_held_one() {
    let (probe, ctx) = ctx_on(32 * GIB);
    // tiny-dense is held by an open chat session; tiny-moe is only cached
    let o = ok(&ctx, "chat_open", json!({"model": "tiny-dense"}));
    let mut m = gen_args();
    m["model"] = json!("tiny-moe");
    ok(&ctx, "generate", m);
    assert_eq!(ok(&ctx, "models_loaded", json!({}))["count"], 2);
    // explicit unload: the held one stays
    let u = ok(&ctx, "model_unload", json!({"all": true}));
    assert_eq!(u["unloaded"][0]["model_id"], "tiny-moe");
    assert_eq!(u["in_use"][0]["model_id"], "tiny-dense");
    let mut m = gen_args();
    m["model"] = json!("tiny-moe");
    ok(&ctx, "generate", m);
    let dir = tmp("evict");
    let copy = dir.join("tiny-copy");
    std::fs::create_dir_all(&copy).unwrap();
    for f in ["config.json", "model.safetensors"] {
        std::fs::copy(root().join("models/tiny-dense").join(f), copy.join(f)).unwrap();
    }
    let mut c = gen_args();
    c["model"] = json!(copy.to_str().unwrap());
    // a request that eviction cannot rescue is refused without flushing the cache
    probe.update(|s| s.available_bytes = Some(TOO_SMALL));
    refused(&ctx, "generate", c.clone());
    assert_eq!(ok(&ctx, "models_loaded", json!({}))["count"], 2, "nothing was evicted for a hopeless request");
    // short by less than the idle model holds: it is evicted (never the held one), its
    // bytes are credited by the governor, and the load goes through at once, before the
    // machine's own number has moved
    let est = resources::estimate_model(&copy).unwrap();
    let pending = ctx.governor.status().reserved_pending_bytes; // the open chat session
    let available = est.resident_bytes + est.file_bytes + pending - 64 * KIB;
    probe.update(|s| s.available_bytes = Some(available));
    let t0 = Instant::now();
    let r = ok(&ctx, "generate", c.clone());
    assert_eq!(r["generated"], 6);
    assert!(t0.elapsed() < Duration::from_secs(5));
    let left = ok(&ctx, "models_loaded", json!({}));
    let ids: Vec<&str> = left["models"].as_array().unwrap().iter().filter_map(|m| m["model_id"].as_str()).collect();
    assert!(ids.contains(&"tiny-dense"), "the held model was evicted: {left}");
    assert!(!ids.contains(&"tiny-moe"), "the idle model is still cached: {left}");
    ok(&ctx, "chat_close", json!({"session_id": o["session_id"]}));
    let _ = std::fs::remove_dir_all(&dir);
}

/// A machine where a job's worker reservation is what matters: 1 GiB per worker.
fn worker_machine(available: u64) -> Arc<Ctx> {
    let probe = Arc::new(FixedProbe::machine(64 * GIB, available, 8));
    let cfg = GovernorConfig { headroom_bytes: Some(0), safety_factor: 1.0, worker_overhead_bytes: GIB, probe_ttl_ms: 0, ..Default::default() };
    Ctx::open_with(root(), Governor::new(probe, cfg, None)).unwrap()
}

fn slow_bench(seed: u64) -> Value {
    json!({"models": ["tiny-dense"], "new_tokens": 48, "prompt_tokens": [16], "repeats": 6, "warmup": 0, "seed": seed})
}

#[test]
fn two_jobs_that_fit_one_at_a_time_run_in_sequence() {
    let ctx = worker_machine(GIB + GIB / 2);
    let bench = ops::find_op("bench").unwrap();
    let a = ctx.jobs.submit(&ctx, bench, slow_bench(1));
    let b = ctx.jobs.submit(&ctx, bench, slow_bench(2));
    // b fits alone but not beside a: it queues on memory
    let deadline = Instant::now() + Duration::from_secs(30);
    let mut seen_waiting = None;
    while Instant::now() < deadline && !b.state().finished() {
        let st = b.status(false, false);
        if st["state"] == "queued" && st["waiting_on"] == "memory" {
            seen_waiting = Some(st);
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    let st = seen_waiting.expect("the second job never reported waiting_on: memory");
    assert!(st["waiting_bytes"].as_u64().unwrap() >= GIB);
    assert!(matches!(a.state(), JobState::Running | JobState::Done(_)));
    assert!(matches!(wait_done(&ctx, &a), JobState::Done(_)), "{:?}", a.state());
    assert!(matches!(wait_done(&ctx, &b), JobState::Done(_)), "{:?}", b.state());
    let (sa, sb) = (a.status(false, false), b.status(false, false));
    assert!(sb["queued_s"].as_f64().unwrap() >= sa["elapsed_s"].as_f64().unwrap() * 0.5, "b waited for a: {sa} {sb}");
    assert!(sb.get("waiting_on").is_none(), "no longer waiting once it has run");
    assert_eq!(ctx.governor.status().by_kind.get("worker").map(|k| k.count).unwrap_or(0), 0);
}

#[test]
fn a_cancelled_job_and_a_panicking_job_release_their_reservations() {
    let ctx = worker_machine(GIB + GIB / 2);
    let bench = ops::find_op("bench").unwrap();
    let workers = |ctx: &Ctx| ctx.governor.status().by_kind.get("worker").map(|k| k.bytes).unwrap_or(0);
    // cancelled while running
    let a = ctx.jobs.submit(&ctx, bench, json!({"models": ["tiny-dense"], "new_tokens": 64, "prompt_tokens": [16], "repeats": 400, "warmup": 0, "seed": 1}));
    let deadline = Instant::now() + Duration::from_secs(30);
    while !matches!(a.state(), JobState::Running) && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(workers(&ctx), GIB, "a running job holds its reservation");
    // a second one queues behind it and is cancelled while queued
    let q = ctx.jobs.submit(&ctx, bench, slow_bench(3));
    ctx.jobs.cancel(&q);
    ctx.jobs.cancel(&a);
    assert!(matches!(wait_done(&ctx, &a), JobState::Cancelled), "{:?}", a.state());
    assert!(matches!(wait_done(&ctx, &q), JobState::Cancelled), "{:?}", q.state());
    let deadline = Instant::now() + Duration::from_secs(10);
    while (workers(&ctx) != 0 || ctx.jobs.waiting() != 0) && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(workers(&ctx), 0, "cancel released the reservation");
    assert_eq!(ctx.jobs.waiting(), 0);
    // a panic inside a job: the reservation is dropped as the thread unwinds
    let held = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let plan = resources::Plan::new("doomed").threads(1);
        let _hold = guard::admit(&ctx, &plan, &Overrides::none()).unwrap();
        assert_eq!(workers(&ctx), GIB);
        panic!("boom");
    }));
    assert!(held.is_err());
    assert_eq!(workers(&ctx), 0, "a panic released the reservation");
    // and the machine is usable again
    let c = ctx.jobs.submit(&ctx, bench, json!({"models": ["tiny-dense"], "new_tokens": 4, "repeats": 1, "warmup": 0, "seed": 1}));
    assert!(matches!(wait_done(&ctx, &c), JobState::Done(_)), "{:?}", c.state());
}

// ---- concurrency ---------------------------------------------------------------------------------

#[test]
fn forty_chat_sessions_are_open_at_once() {
    let ctx = roomy();
    let ids: Vec<String> = (0..40)
        .map(|i| ok(&ctx, "chat_open", json!({"model": if i % 2 == 0 { "tiny-dense" } else { "tiny-moe" }, "config": {"reply_cap": 16}, "seed": i}))["session_id"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(ctx.chats.len(), 40);
    let st = ctx.governor.status();
    assert_eq!(st.by_kind.get("session").unwrap().count, 40, "each session holds a reservation");
    assert_eq!(st.by_kind.get("model").unwrap().count, 2, "the two models are counted once each");
    // they all still answer
    std::thread::scope(|s| {
        for id in ids.iter().take(8) {
            let ctx = &ctx;
            s.spawn(move || {
                ok(ctx, "chat_send", json!({"session_id": id, "user": "hello", "scripted_reply": "<mood:smile>hi."}));
            });
        }
    });
    for id in &ids {
        assert_eq!(ok(&ctx, "chat_close", json!({"session_id": id}))["closed"], true);
    }
    assert_eq!(ctx.governor.status().by_kind.get("session").map(|k| k.count).unwrap_or(0), 0);
}

#[test]
fn twelve_jobs_run_at_once_and_equal_serial_runs() {
    let ctx = roomy();
    let script = ops::find_op("chat_script").unwrap();
    let users = ["my name is Alice", "do you remember me?", "tell me about the wired", "what is protocol 7?"];
    let steps: Vec<Value> = (0..40).map(|i| json!({"user": users[i % 4]})).collect();
    let args = |i: u64| json!({"model": if i % 2 == 0 { "tiny-dense" } else { "tiny-moe" }, "config": {"reply_cap": 24}, "seed": 100 + i, "steps": steps});
    // serial reference, inline
    let serial: Vec<Value> = (0..12).map(|i| stable(ok(&ctx, "chat_script", args(i)))).collect();
    let jobs: Vec<_> = (0..12).map(|i| ctx.jobs.submit(&ctx, script, args(i))).collect();
    let mut peak = 0;
    let deadline = Instant::now() + Duration::from_secs(120);
    while jobs.iter().any(|j| !j.state().finished()) && Instant::now() < deadline {
        peak = peak.max(ctx.jobs.running());
        std::thread::sleep(Duration::from_millis(1));
    }
    for (i, j) in jobs.iter().enumerate() {
        match j.state() {
            JobState::Done(v) => same(&stable(v), &serial[i], &format!("job {i} differs from its serial run")),
            other => panic!("job {i}: {other:?}"),
        }
    }
    // they overlapped in time: all twelve were running at the same moment
    assert_eq!(peak, 12, "the twelve jobs were never all running at once (peak {peak})");
    assert_eq!(ctx.jobs.waiting(), 0);
    assert_eq!(ctx.governor.status().by_kind.get("worker").map(|k| k.count).unwrap_or(0), 0);
}

#[test]
fn concurrent_sync_calls_equal_serial_calls() {
    let ctx = roomy();
    let args = |i: u64| json!({"model": if i % 2 == 0 { "tiny-dense" } else { "tiny-moe" }, "prompt": "The Wired is", "max_tokens": 12, "seed": i, "per_token": true});
    let serial: Vec<Value> = (0..16).map(|i| stable(ok(&ctx, "generate", args(i)))).collect();
    ok(&ctx, "model_unload", json!({"all": true}));
    let got: Vec<Value> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..16)
            .map(|i| {
                let ctx = &ctx;
                s.spawn(move || stable(ok(ctx, "generate", args(i))))
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for (i, (g, s)) in got.iter().zip(&serial).enumerate() {
        same(g, s, &format!("concurrent call {i}"));
    }
    assert_eq!(ok(&ctx, "models_loaded", json!({}))["count"], 2, "concurrent callers share one load per model");
}

// ---- step 2: batch tools, each op against the direct library call --------------------------------

use tachibana::model::Model;
use tachibana::registry::Entry;
use std::sync::atomic::AtomicBool;

fn models_of(ctx: &Ctx, ids: &[&str]) -> Vec<(Entry, Arc<Model>)> {
    ids.iter().map(|id| ctx.model(id).unwrap()).collect()
}

fn builtin(ctx: &Ctx) -> Vec<tachibana::eval::data::Dataset> {
    vec![tachibana::eval::data::load(&tachibana::eval::data::DatasetSpec::Builtin { name: None }, Some(&ctx.root), Some(&ctx.tok)).unwrap()]
}

fn report_eq<R: serde::Serialize>(op_result: &Value, direct: &R, what: &str) {
    same(&stable(op_result["report"].clone()), &stable(serde_json::to_value(direct).unwrap()), what);
}

fn copy_model(from: &str, to: &std::path::Path) {
    std::fs::create_dir_all(to).unwrap();
    for f in std::fs::read_dir(root().join("models").join(from)).unwrap() {
        let f = f.unwrap();
        std::fs::copy(f.path(), to.join(f.file_name())).unwrap();
    }
}

#[test]
fn suite_and_suite_compare_equal_the_library() {
    use tachibana::eval::{compare, suite};
    let ctx = roomy();
    let spec_json = json!({"datasets": [{"kind": "builtin"}], "threads": 2});
    let dir = tmp("suite");
    let r = ok(&ctx, "suite", json!({"models": ["tiny-dense", "tiny-moe"], "spec": spec_json, "out_dir": dir.to_str().unwrap()}));
    assert_eq!(r["schema"], "lain-eval/suite/v1");
    assert_eq!(r["report"]["schema"], suite::SCHEMA);
    let spec: suite::SuiteSpec = serde_json::from_value(spec_json).unwrap();
    let models = models_of(&ctx, &["tiny-dense", "tiny-moe"]);
    let datasets = suite::load_datasets(&spec, Some(&ctx.root), Some(&ctx.tok)).unwrap();
    let direct = suite::try_run(&models, &datasets, &spec, &AtomicBool::new(false), &mut |_| {}).unwrap().unwrap();
    report_eq(&r, &direct, "suite");
    // the artifact is the result
    let file = r["artifacts"]["result"].as_str().unwrap();
    assert!(file.starts_with(dir.to_str().unwrap()));
    let on_disk: Value = serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
    let printed: Value = serde_json::from_str(&serde_json::to_string(&r["report"]).unwrap()).unwrap();
    same(&on_disk["report"], &printed, "suite result.json");

    // compare: by path (the op result file) and by object (the bare library report)
    let one = ok(&ctx, "suite", json!({"models": ["tiny-dense"], "spec": {"threads": 1}}));
    let c = ok(&ctx, "suite_compare", json!({"a": file, "b": one["report"]}));
    let direct = compare::compare(&r["report"], &one["report"], &compare::CompareSpec::default()).unwrap();
    report_eq(&c, &direct, "suite_compare");
    assert!(ops::is_bad_args(&call(&ctx, "suite_compare", json!({"a": 3, "b": {}})).unwrap_err()));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn precision_ops_equal_the_library() {
    use tachibana::precision::{kv, matrix, report, whatif};
    let ctx = roomy();
    let ids = ["tiny-dense", "tiny-moe"];
    let models = models_of(&ctx, &ids);
    let ds = builtin(&ctx);
    let no = AtomicBool::new(false);
    let args = |spec: Value| json!({"models": ids, "spec": spec});

    let sj = json!({"threads": 2});
    let r = ok(&ctx, "precision_matrix", args(sj.clone()));
    let d = matrix::run(&models, &ds, &serde_json::from_value(sj.clone()).unwrap(), &no, &mut |_| {}).unwrap().unwrap();
    assert_eq!(r["report"]["schema"], matrix::SCHEMA);
    report_eq(&r, &d, "precision_matrix");

    let wj = json!({"threads": 2, "roles": null});
    let r = ok(&ctx, "precision_whatif", json!({"models": ["tiny-dense"], "spec": wj}));
    let d = whatif::run(&models[..1], &ds, &serde_json::from_value(wj.clone()).unwrap(), &no, &mut |_| {}).unwrap().unwrap();
    assert_eq!(r["report"]["schema"], whatif::SCHEMA);
    report_eq(&r, &d, "precision_whatif");

    let r = ok(&ctx, "precision_kv", args(sj.clone()));
    let d = kv::run(&models, &ds, &serde_json::from_value(sj.clone()).unwrap(), &no, &mut |_| {}).unwrap().unwrap();
    assert_eq!(r["report"]["schema"], kv::SCHEMA);
    report_eq(&r, &d, "precision_kv");

    let pj = json!({"matrix": {"threads": 2}, "whatif": null, "kv": {"threads": 2}});
    let r = ok(&ctx, "precision_report", json!({"models": ["tiny-dense"], "spec": pj}));
    let d = report::run(&models[..1], &ds, &serde_json::from_value(pj.clone()).unwrap(), &no, &mut |_| {}).unwrap().unwrap();
    assert_eq!(r["report"]["schema"], report::SCHEMA);
    report_eq(&r, &d, "precision_report");
    // every reservation the ops took is gone; only the two cached models remain
    let st = ctx.governor.status();
    assert_eq!(st.by_kind.get("other").map(|k| k.count).unwrap_or(0), 0);
    assert!(ops::is_bad_args(&call(&ctx, "precision_kv", json!({"spec": {"no_such_field_at_all": 1}, "bogus": 1})).unwrap_err()));
}

fn dir_bytes(dir: &std::path::Path) -> std::collections::BTreeMap<String, Vec<u8>> {
    let mut out = std::collections::BTreeMap::new();
    for f in std::fs::read_dir(dir).unwrap() {
        let f = f.unwrap();
        let name = f.file_name().to_string_lossy().into_owned();
        if f.path().is_file() && !name.contains("manifest") && !name.ends_with(".json") {
            out.insert(name, std::fs::read(f.path()).unwrap());
        }
    }
    out
}

#[test]
fn bulk_ops_equal_the_library() {
    use tachibana::bulk::{self, BulkModel};
    let ctx = roomy();
    let dir = tmp("bulk");
    let no = AtomicBool::new(false);
    let bm: Vec<BulkModel> = models_of(&ctx, &["tiny-dense", "tiny-moe"]).into_iter().map(|(e, m)| BulkModel { id: e.id.clone(), model: m, weights_path: Some(e.dir.join("model.safetensors")) }).collect();

    // prompt matrix
    let mj = json!({"prompts": [{"id": "a", "prompt": "The Wired is"}, {"id": "b", "messages": [{"role": "user", "content": "are you awake?"}]}], "models": ["tiny-dense", "tiny-moe"], "variants": [{"quant": "n64"}, {"quant": "fp32"}], "seeds": [0, 1], "max_tokens": 8});
    let r = ok(&ctx, "prompt_matrix", json!({"spec": mj}));
    let d = bulk::matrix::run_matrix(&bm, &ctx.tok, &serde_json::from_value(mj.clone()).unwrap(), &no, &mut |_, _| {}).unwrap().unwrap();
    assert_eq!(r["report"]["schema"], bulk::matrix::SCHEMA);
    report_eq(&r, &d, "prompt_matrix");

    // bulk runner: the shards are byte-identical to a direct run
    let prompts = dir.join("prompts.jsonl");
    std::fs::write(&prompts, "{\"id\": \"p0\", \"prompt\": \"The Wired is\"}\n{\"id\": \"p1\", \"prompt\": \"Present day, present time.\"}\n").unwrap();
    let bj = json!({"prompts": {"path": prompts.to_str().unwrap()}, "models": ["tiny-dense", "tiny-moe"], "variants": [{"quant": "n64"}], "seeds": [0, 1], "max_tokens": 8, "workers": 3});
    let (via_op, direct) = (dir.join("op"), dir.join("direct"));
    let r = ok(&ctx, "bulk_run", json!({"spec": bj, "out_dir": via_op.to_str().unwrap()}));
    assert_eq!(r["report"]["schema"], bulk::runner::SCHEMA);
    assert_eq!(r["report"]["state"], "done");
    let tok_path = ctx.root.join("tokenizers/lain16k.tok");
    let bctx = bulk::runner::BulkCtx { models: &bm, tok: &ctx.tok, tok_path: Some(&tok_path), base: Some(&ctx.root) };
    let mut spec: bulk::runner::BulkSpec = serde_json::from_value(bj.clone()).unwrap();
    spec.workers = 1;
    let d = bulk::runner::run_bulk(&bctx, &spec, &direct, &no, &mut |_| {}).unwrap();
    assert_eq!(r["report"]["cells_total"], d.cells_total);
    let (x, y) = (dir_bytes(&via_op), dir_bytes(&direct));
    assert!(!x.is_empty());
    assert!(x == y, "bulk_run shards differ from the direct run");
    assert!(ops::is_bad_args(&call(&ctx, "bulk_run", json!({"spec": bj})).unwrap_err()), "out_dir is required: no default write location");

    // soft targets
    let sj = json!({"dataset": {"kind": "builtin"}, "teachers": [{"model": "tiny-dense", "variant": {"quant": "fp32"}}, {"model": "tiny-moe", "variant": {"quant": "n64"}}], "workers": 2});
    let (via_op, direct) = (dir.join("soft-op"), dir.join("soft-direct"));
    let r = ok(&ctx, "distill_dump", json!({"spec": sj, "out_dir": via_op.to_str().unwrap()}));
    assert_eq!(r["report"]["schema"], bulk::soft::SCHEMA);
    let spec: bulk::soft::SoftSpec = serde_json::from_value(sj.clone()).unwrap();
    assert_eq!(spec.temperature, 1.5, "the default is the trainer's distillation temperature");
    assert_eq!(spec.k, 256);
    bulk::soft::run_soft(&bm, Some(&ctx.tok), Some(&ctx.root), &spec, &direct, &no, &mut |_| {}).unwrap();
    let (x, y) = (dir_bytes(&via_op), dir_bytes(&direct));
    assert!(!x.is_empty());
    assert!(x == y, "distill_dump files differ from the direct run");
    assert!(ops::is_bad_args(&call(&ctx, "distill_dump", json!({"spec": sj})).unwrap_err()));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn model_diff_and_watch_equal_the_library() {
    use tachibana::{modeldiff, watch};
    let ctx = roomy();
    let dir = tmp("diffwatch");
    let no = AtomicBool::new(false);
    let other = dir.join("exports").join("tiny-copy");
    copy_model("tiny-dense", &other);

    // model diff: an ID and a directory, the probe given as a dataset
    let r = ok(&ctx, "model_diff", json!({"spec": {"base": "tiny-dense", "others": [other.to_str().unwrap()]}, "probe_dataset": {"kind": "builtin"}}));
    assert_eq!(r["report"]["schema"], modeldiff::SCHEMA);
    let docs = modeldiff::probe_docs_from(&builtin(&ctx)[0]);
    let spec: modeldiff::DiffSpec = serde_json::from_value(json!({"base": root().join("models/tiny-dense").to_str().unwrap(), "others": [other.to_str().unwrap()], "behaviour": {"docs": docs}})).unwrap();
    let d = modeldiff::run(&spec, &no, &mut |_| {}).unwrap().unwrap();
    report_eq(&r, &d, "model_diff");
    assert!(ops::is_bad_args(&call(&ctx, "model_diff", json!({"spec": {"others": []}})).unwrap_err()));

    // watch: one pass over a directory with one export
    let steps = json!([{"kind": "verify"}]);
    let spec_for = |ledger: &std::path::Path| json!({"dirs": [dir.join("exports").to_str().unwrap()], "ledger": ledger.to_str().unwrap(), "once": true, "settle_ms": 0, "steps": steps});
    let r = ok(&ctx, "watch", json!({"spec": spec_for(&dir.join("op.jsonl"))}));
    assert_eq!(r["report"]["schema"], watch::SCHEMA);
    let mut direct_spec = spec_for(&dir.join("direct.jsonl"));
    direct_spec["tokenizer"] = json!(root().join("tokenizers/lain16k.tok").to_str().unwrap());
    direct_spec["data_base"] = json!(root().to_str().unwrap());
    let d = watch::run(&serde_json::from_value(direct_spec).unwrap(), &no, &mut |_| {}).unwrap();
    let got = r["report"]["processed"].as_array().unwrap();
    assert_eq!(got.len(), 1);
    assert_eq!(got.len(), d.processed.len());
    let want = serde_json::to_value(&d.processed[0]).unwrap();
    assert_eq!(got[0]["status"], want["status"]);
    assert_eq!(got[0]["steps"].as_array().unwrap().len(), want["steps"].as_array().unwrap().len());
    // a second pass knows the export; summarize reads the ledger without a model
    let again = ok(&ctx, "watch", json!({"spec": spec_for(&dir.join("op.jsonl"))}));
    assert_eq!(again["report"]["processed"].as_array().unwrap().len(), 0);
    assert_eq!(again["report"]["already_known"], 1);
    let s = ok(&ctx, "watch", json!({"summarize": dir.join("op.jsonl").to_str().unwrap()}));
    assert!(s["trends"].is_object());
    assert_eq!(ctx.governor.status().by_kind.get("other").map(|k| k.count).unwrap_or(0), 0);
    let _ = std::fs::remove_dir_all(&dir);
}

// ---- step 3: chat lab, RL, corpus ------------------------------------------------------------------

fn fixture(rel: &str) -> PathBuf {
    PathBuf::from(format!("{}/tests/fixtures/{rel}", env!("CARGO_MANIFEST_DIR")))
}

#[test]
fn chat_lab_ops_equal_the_library() {
    use tachibana::chat::session::{ConfigSpec, MemoryFile, VariantSpec};
    use tachibana::chat::{budget, gates, scenario};
    let ctx = roomy();
    let no = AtomicBool::new(false);
    let (e, model) = ctx.model("tiny-dense").unwrap();

    // scenario, from a file
    let path = fixture("chat_lab/scenario_memory.json");
    let r = ok(&ctx, "scenario", json!({"model": "tiny-dense", "scenario_path": path.to_str().unwrap()}));
    assert_eq!(r["report"]["schema"], scenario::SCHEMA);
    let sc = scenario::Scenario::from_json(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let d = scenario::run(&sc, &ctx.tok, Some(&model), &VariantSpec::default(), &no, &mut |_| {}).unwrap();
    report_eq(&r, &d, "scenario");
    // inline, and scripted steps need no model
    let inline: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let r2 = ok(&ctx, "scenario", json!({"model": "tiny-dense", "scenario": inline}));
    same(&stable(r2["report"].clone()), &stable(r["report"].clone()), "scenario inline vs path");
    assert!(ops::is_bad_args(&call(&ctx, "scenario", json!({"model": "tiny-dense"})).unwrap_err()));

    // recall
    let mut m = tachibana::agent::Memory::new(1);
    m.set_name("Kirt");
    m.upsert(tachibana::agent::Kind::Fact, "cat", "cat is named Mika", 9, 2, tachibana::agent::FLAG_PINNED);
    let spec = scenario::RecallSpec { cases: vec![scenario::RecallCase { id: "cat".into(), memory: MemoryFile::from_memory(&m), question: "what is my cat called?".into(), expect_any: vec!["Mika".into()] }], seed: 3, ..Default::default() };
    let r = ok(&ctx, "recall", json!({"model": "tiny-dense", "spec": spec}));
    let d = scenario::recall(&model, &ctx.tok, &spec, &no, &mut |_| {}).unwrap();
    report_eq(&r, &d, "recall");

    // gates: given replies need no model; records are rolled out by one
    let spec = gates::GateSpec::new(gates::GateSource::Replies { replies: vec!["<mood:smile>hello.".into(), "<mem:like:n64=likes N64>ok".into(), "<mood:smile>Let's delve into it.".into()] });
    let r = ok(&ctx, "gates", json!({"spec": spec}));
    assert_eq!(r["report"]["schema"], gates::SCHEMA);
    let d = gates::run(None, &ctx.tok, &spec, &no, &mut |_| {}).unwrap();
    report_eq(&r, &d, "gates (replies)");
    let mut spec = gates::GateSpec::new(gates::GateSource::Records { records: vec!["<|user|>hi<|end|>\n<|lain|>".into(), "<|user|>are you awake?<|end|>\n<|lain|>".into()] });
    spec.max_new_tokens = 12;
    let r = ok(&ctx, "gates", json!({"model": "tiny-dense", "spec": spec}));
    let d = gates::run(Some(&model), &ctx.tok, &spec, &no, &mut |_| {}).unwrap();
    report_eq(&r, &d, "gates (records)");

    // budget
    let spec = budget::BudgetSpec { turns: 2, kv_modes: vec!["reset".into(), "prefix".into()], card_modes: vec!["off".into()], config: ConfigSpec { reply_cap: Some(16), ..Default::default() }, seed: 7, n64_tps: e.n64_tps, ..Default::default() };
    let mut sj = serde_json::to_value(&spec).unwrap();
    sj.as_object_mut().unwrap().remove("n64_tps"); // the op fills it from the model's metadata
    let r = ok(&ctx, "budget", json!({"model": "tiny-dense", "spec": sj}));
    assert_eq!(r["report"]["schema"], budget::SCHEMA);
    let d = budget::run(&model, &ctx.tok, &spec, &no, &mut |_| {}).unwrap();
    report_eq(&r, &d, "budget");
    assert_eq!(ctx.governor.status().by_kind.get("session").map(|k| k.count).unwrap_or(0), 0);
}

#[test]
fn chat_save_and_chat_load_round_trip_a_session() {
    use tachibana::chat::session::SessionFile;
    let ctx = roomy();
    let dir = tmp("chatsave");
    let o = ok(&ctx, "chat_open", json!({"model": "tiny-dense", "config": {"reply_cap": 16}, "seed": 3}));
    let id = o["session_id"].as_str().unwrap();
    ok(&ctx, "chat_send", json!({"session_id": id, "user": "my name is Alice", "scripted_reply": "<mood:smile>hello, Alice."}));
    ok(&ctx, "chat_send", json!({"session_id": id, "user": "do you remember me?"}));
    let path = dir.join("session.json");
    let s = ok(&ctx, "chat_save", json!({"session_id": id, "path": path.to_str().unwrap(), "note": "wave 3"}));
    assert_eq!(s["turns"], 2);
    // the file is the library's own format
    let file = SessionFile::load(&path).unwrap();
    assert_eq!(file.schema, tachibana::chat::session::SCHEMA);
    assert_eq!(file.note, "wave 3");
    assert_eq!(file.turns.len(), 2);
    // reopened on another model: same memory and transcript, a fresh session
    let l = ok(&ctx, "chat_load", json!({"path": path.to_str().unwrap(), "model": "tiny-moe", "seed": 3}));
    let id2 = l["session_id"].as_str().unwrap();
    assert_ne!(id, id2);
    assert_eq!(l["turns"], 2);
    assert_eq!(l["model_id"], "tiny-moe");
    let (a, b) = (ok(&ctx, "chat_state", json!({"session_id": id, "include": ["transcript"]})), ok(&ctx, "chat_state", json!({"session_id": id2, "include": ["transcript"]})));
    for k in ["user_name", "memory", "bond", "mood", "turns"] {
        same(&stable(a[k].clone()), &stable(b[k].clone()), &format!("chat_load: {k}"));
    }
    for (x, y) in a["transcript"].as_array().unwrap().iter().zip(b["transcript"].as_array().unwrap()) {
        for k in ["user", "raw", "visible", "card", "events"] {
            same(&x[k], &y[k], &format!("chat_load: transcript {k}"));
        }
    }
    // it is a live session: it takes a turn, and saving it again gives the library's file back
    ok(&ctx, "chat_send", json!({"session_id": id2, "user": "hello again", "scripted_reply": "<mood:smile>hi."}));
    let again = dir.join("again.json");
    ok(&ctx, "chat_save", json!({"session_id": id2, "path": again.to_str().unwrap()}));
    assert_eq!(SessionFile::load(&again).unwrap().turns.len(), 3);
    assert_eq!(ctx.governor.status().by_kind.get("session").unwrap().count, 2);
    assert!(call(&ctx, "chat_load", json!({"path": dir.join("missing.json").to_str().unwrap(), "model": "tiny-dense"})).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

fn rl_context() -> tachibana::rl::Context {
    tachibana::rl::Context { key: "k".into(), prompt: "<|sys|>[U:Kirt|B:friend(a+32,t+20,p+10,w40)]<|end|>\n<|user|>i like the n64<|end|>\n<|lain|>".into(), expect_tags: vec!["<mem:like:n64=likes N64>".into()], ..Default::default() }
}

#[test]
fn rl_rollout_and_the_environment_equal_the_library() {
    use tachibana::chat::session::VariantSpec;
    use tachibana::rl::{self, env::Action, env::RlEnv, Policy, RlSpec};
    let ctx = roomy();
    let no = AtomicBool::new(false);
    let (_, dense) = ctx.model("tiny-dense").unwrap();
    let (_, moe) = ctx.model("tiny-moe").unwrap();
    let contexts = vec![rl_context(), rl::Context { key: "k2".into(), expect_tags: Vec::new(), expect_no_mem: true, ..rl_context() }];
    let spec = RlSpec { samples: 2, max_new_tokens: 12, seed: 7, workers: 2, keep_results: true, ..RlSpec::default() };

    let r = ok(&ctx, "rl_rollout", json!({"policies": [{"model": "tiny-dense"}, {"model": "tiny-moe", "variant": {"quant": "fp32"}}], "judges": [{"model": "tiny-moe"}], "contexts": contexts, "spec": spec}));
    assert_eq!(r["report"]["schema"], rl::SCHEMA);
    let fp32 = VariantSpec { quant: "fp32".into(), top_k: None };
    let policies = [Policy::new(dense.clone(), VariantSpec::default()), Policy::new(moe.clone(), fp32)];
    let judges = [Policy::new(moe.clone(), VariantSpec::default())];
    let d = rl::run(&policies, &judges, &ctx.tok, &contexts, &spec, &no, &mut |_| {}).unwrap();
    report_eq(&r, &d, "rl_rollout");
    // with out_dir the pair files are written there, and only there
    let dir = tmp("rl");
    let w = ok(&ctx, "rl_rollout", json!({"policies": [{"model": "tiny-dense"}], "contexts": contexts, "spec": {"samples": 2, "max_new_tokens": 12, "seed": 7}, "out_dir": dir.to_str().unwrap()}));
    assert!(std::fs::read_dir(&dir).unwrap().count() > 0, "{w}");
    assert!(ops::is_bad_args(&call(&ctx, "rl_rollout", json!({"policies": [{"model": "tiny-dense"}], "contexts": contexts, "spec": {"out_dir": dir.to_str().unwrap()}})).unwrap_err()));

    // the reset / step environment
    let o = ok(&ctx, "rl_env_open", json!({"model": "tiny-dense", "judges": [{"model": "tiny-moe"}], "spec": spec}));
    let id = o["env_id"].as_str().unwrap();
    let mut env = RlEnv::new(ctx.tok.clone(), spec.clone(), Some(Policy::new(dense, VariantSpec::default())), vec![Policy::new(moe, VariantSpec::default())]).unwrap();
    let obs = ok(&ctx, "rl_env_reset", json!({"env_id": id, "context": rl_context()}));
    same(&obs["observation"], &serde_json::to_value(env.reset(rl_context())).unwrap(), "rl_env_reset");
    let reply = "<mem:like:n64=likes N64><mood:smile>me too.";
    let s = ok(&ctx, "rl_env_step", json!({"env_id": id, "action": {"type": "reply", "text": reply}}));
    same(&stable(s["step"].clone()), &stable(serde_json::to_value(env.step(Action::Reply { text: reply.into() }).unwrap()).unwrap()), "rl_env_step (reply)");
    ok(&ctx, "rl_env_reset", json!({"env_id": id, "context": rl_context()}));
    env.reset(rl_context());
    let s = ok(&ctx, "rl_env_step", json!({"env_id": id, "action": {"type": "sample", "seed": 5}}));
    same(&stable(s["step"].clone()), &stable(serde_json::to_value(env.step(Action::Sample { seed: Some(5) }).unwrap()).unwrap()), "rl_env_step (sample)");
    // environments hold sessions until they are closed; there is no cap on them
    let more: Vec<String> = (0..20).map(|_| ok(&ctx, "rl_env_open", json!({"spec": {}}))["env_id"].as_str().unwrap().to_string()).collect();
    assert_eq!(ctx.envs.len(), 21);
    assert_eq!(ctx.governor.status().by_kind.get("session").unwrap().count, 2);
    for e in more.iter().chain([&id.to_string()]) {
        assert_eq!(ok(&ctx, "rl_env_close", json!({"env_id": e}))["closed"], true);
    }
    assert_eq!(ctx.governor.status().by_kind.get("session").map(|k| k.count).unwrap_or(0), 0);
    assert!(call(&ctx, "rl_env_step", json!({"env_id": id, "action": {"type": "sample"}})).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn corpus_stage_equals_the_library() {
    use tachibana::corpus::{self, InputSpec, StageSpec};
    let ctx = roomy();
    let fx = fixture("corpus");
    let mut spec = StageSpec::new(vec![InputSpec { path: fx.join("raw/lora_fx_wired_raw.jsonl"), bank: None }, InputSpec { path: fx.join("mixed.jsonl"), bank: None }], fx.join("registry.json"));
    spec.dry_run = true;
    let r = ok(&ctx, "corpus_stage", json!({"spec": spec}));
    assert_eq!(r["report"]["schema"], corpus::SCHEMA);
    let d = corpus::run(&spec, &ctx.tok, &[], &AtomicBool::new(false), &mut |_| {}).unwrap();
    report_eq(&r, &d, "corpus_stage (dry run)");
    // writing needs an explicit out_dir, given as the op's argument
    spec.dry_run = false;
    assert!(ops::is_bad_args(&call(&ctx, "corpus_stage", json!({"spec": spec})).unwrap_err()));
    let dir = tmp("corpus");
    let w = ok(&ctx, "corpus_stage", json!({"spec": spec, "out_dir": dir.to_str().unwrap()}));
    assert!(std::fs::read_dir(&dir).unwrap().count() > 0, "{w}");
    assert_eq!(ok(&ctx, "models_loaded", json!({}))["count"], 0, "no model is loaded unless records are scored");
    let _ = std::fs::remove_dir_all(&dir);
}

// ---- step 4: residual tracing, the neuron steerer, the latent explorer -------------------------------

const TEXT_A: &str = "The Wired is not merely a network of computers";
const TEXT_B: &str = "Present day, present time. The girl sat in front";

fn toks(ctx: &Ctx, text: &str) -> Vec<u32> {
    ctx.tok.encode(text, true, false)
}

#[test]
fn probe_sites_and_trace_ops_equal_the_library() {
    use tachibana::trace::{attn, dla, lens, patch};
    let ctx = roomy();
    let no = AtomicBool::new(false);
    for id in ["tiny-dense", "tiny-moe"] {
        let (_, model) = ctx.model(id).unwrap();
        let s = ok(&ctx, "probe_sites", json!({"model": id}));
        let sites: Vec<&str> = s["lens_sites"].as_array().unwrap().iter().filter_map(|x| x.as_str()).collect();
        assert!(sites.contains(&"resid_post.0"), "{sites:?}");
        assert!(sites.iter().all(|n| tachibana::trace::parse_site(n).is_some()));
        assert!(!s["hidden_sites"].as_array().unwrap().is_empty());
        assert!(s["quant_plan"]["trained"].is_object());

        let t = toks(&ctx, TEXT_A);
        // text and token IDs give the same report, and both equal the library
        let sj = json!({"tokens": t, "k": 3});
        let by_tokens = ok(&ctx, "trace_lens", json!({"model": id, "spec": sj}));
        let by_text = ok(&ctx, "trace_lens", json!({"model": id, "text": TEXT_A, "spec": {"k": 3}}));
        assert_eq!(by_tokens["report"]["schema"], lens::SCHEMA);
        same(&stable(by_text["report"].clone()), &stable(by_tokens["report"].clone()), "trace_lens: text vs tokens");
        report_eq(&by_tokens, &lens::run(&model, &serde_json::from_value(sj).unwrap(), &no, &mut |_| {}).unwrap(), "trace_lens");

        let sj = json!({"tokens": t});
        let r = ok(&ctx, "trace_dla", json!({"model": id, "text": TEXT_A}));
        assert_eq!(r["report"]["schema"], dla::SCHEMA);
        report_eq(&r, &dla::run(&model, &serde_json::from_value(sj.clone()).unwrap(), &no, &mut |_| {}).unwrap(), "trace_dla");

        let r = ok(&ctx, "trace_attn", json!({"model": id, "text": TEXT_A}));
        assert_eq!(r["report"]["schema"], attn::SCHEMA);
        report_eq(&r, &attn::run(&model, &serde_json::from_value(sj).unwrap(), &no, &mut |_| {}).unwrap(), "trace_attn");

        // patching needs two prompts of the same length
        let (clean, mut corrupt) = (t.clone(), t.clone());
        let last = corrupt.len() - 2;
        corrupt[last] = corrupt[last] % 200 + 20;
        let pj = json!({"clean": clean, "corrupt": corrupt, "metric": {"kind": "target_logprob", "token": t[t.len() - 1]}, "threads": 2, "top": 5});
        let r = ok(&ctx, "trace_patch", json!({"model": id, "spec": pj}));
        assert_eq!(r["report"]["schema"], patch::SCHEMA);
        report_eq(&r, &patch::run(&model, &serde_json::from_value(pj).unwrap(), &no, &mut |_| {}).unwrap(), "trace_patch");
    }
    // a spec the model cannot run is a usage error, not a failure
    assert!(ops::is_bad_args(&call(&ctx, "trace_lens", json!({"model": "tiny-dense", "spec": {"tokens": []}})).unwrap_err()));
    assert!(ops::is_bad_args(&call(&ctx, "trace_lens", json!({"model": "tiny-dense", "text": "x", "spec": {"tokens": [1, 2]}})).unwrap_err()));
    assert_eq!(ctx.governor.status().by_kind.get("session").map(|k| k.count).unwrap_or(0), 0);
}

#[test]
fn steer_ops_equal_the_library() {
    use tachibana::steer::edit::{self, EditSpec, Intervention};
    use tachibana::steer::find::{self, FindSpec};
    use tachibana::steer::router::{self, RouterSpec};
    use tachibana::steer::vector::{self, ApplySpec, FitSpec, Positions, SweepSpec};
    use tachibana::steer::{GenSpec, Quant};
    let ctx = roomy();
    let no = AtomicBool::new(false);
    let dir = tmp("steer");
    let (e, model) = ctx.model("tiny-dense").unwrap();
    let texts = [TEXT_A, TEXT_B, "People say the network is only a medium"];
    let docs: Vec<Vec<u32>> = texts.iter().map(|t| toks(&ctx, t)).collect();

    // find units, then edit the strongest
    let fspec = FindSpec { top_units: 5, ..FindSpec::default() };
    let r = ok(&ctx, "neuron_find", json!({"model": "tiny-dense", "texts": texts, "spec": fspec}));
    assert_eq!(r["report"]["schema"], find::SCHEMA);
    let d = find::run(&model, &docs, None, &fspec, &no, &mut |_| {}).unwrap().unwrap();
    report_eq(&r, &d, "neuron_find");
    let top = &d.units[0];
    let gen = GenSpec { max_tokens: 8, ..GenSpec::default() };
    let espec = EditSpec { interventions: vec![Intervention::Ablate { layer: top.layer, expert: top.expert, target: top.target, indices: vec![top.index] }], quants: Quant::BOTH.to_vec(), top_k: None, docs: docs.clone(), bootstrap: Default::default(), prompts: vec![docs[0].clone()], targets: vec![20], generate: Some(gen.clone()) };
    // the documents and prompts given as text
    let mut ej = serde_json::to_value(&espec).unwrap();
    ej["docs"] = json!([]);
    ej["prompts"] = json!([]);
    let r = ok(&ctx, "neuron_edit", json!({"model": "tiny-dense", "doc_texts": texts, "prompt_texts": [TEXT_A], "spec": ej}));
    assert_eq!(r["report"]["schema"], edit::SCHEMA);
    report_eq(&r, &edit::run(&model, &espec, &no, &mut |_| {}).unwrap().unwrap(), "neuron_edit");

    // fit a steering vector, apply it, sweep it
    let (pos, neg) = (vec![docs[0].clone(), docs[2].clone()], vec![docs[1].clone()]);
    let fit = FitSpec { site: "resid_post.0".into(), quant: Quant::Fp32, positions: Positions::Last, top_k: None, model_sha256: Some(ctx.weights_hash(&e).unwrap().sha256) };
    let mut fj = serde_json::to_value(&fit).unwrap();
    fj.as_object_mut().unwrap().remove("model_sha256"); // the op records the model file's hash
    let vpath = dir.join("vector.json");
    let r = ok(&ctx, "steer_fit", json!({"model": "tiny-dense", "pos_texts": [texts[0], texts[2]], "neg_docs": neg, "spec": fj, "out_path": vpath.to_str().unwrap()}));
    assert_eq!(r["report"]["schema"], vector::VECTOR_SCHEMA);
    let v = vector::fit(&model, &pos, &neg, &fit, &no).unwrap().unwrap();
    report_eq(&r, &v, "steer_fit");
    assert_eq!(vector::SteerVector::load(&vpath).unwrap().vector, v.vector, "the written file is the vector");

    let ap = ApplySpec { scale: 4.0, norm_matched: true, quants: Quant::BOTH.to_vec(), prompts: vec![docs[0].clone()], include_prompt: false, generate: gen.clone(), top_k: None };
    let by_path = ok(&ctx, "steer_apply", json!({"model": "tiny-dense", "vector_path": vpath.to_str().unwrap(), "spec": ap}));
    let inline = ok(&ctx, "steer_apply", json!({"model": "tiny-dense", "vector": r["report"], "spec": ap}));
    assert_eq!(by_path["report"]["schema"], vector::APPLY_SCHEMA);
    same(&stable(by_path["report"].clone()), &stable(inline["report"].clone()), "steer_apply: path vs inline vector");
    report_eq(&by_path, &vector::apply(&model, &v, &ap, &no).unwrap().unwrap(), "steer_apply");

    let sw = SweepSpec { scales: vec![-2.0, 0.0, 2.0], norm_matched: true, quants: vec![Quant::Fp32], prompts: vec![docs[0].clone()], targets: vec![40, 41], pos_docs: pos.clone(), neg_docs: neg.clone(), generate: gen, top_k: None };
    let r = ok(&ctx, "steer_sweep", json!({"model": "tiny-dense", "vector_path": vpath.to_str().unwrap(), "spec": sw}));
    assert_eq!(r["report"]["schema"], vector::SWEEP_SCHEMA);
    report_eq(&r, &vector::sweep(&model, &v, &sw, &no).unwrap().unwrap(), "steer_sweep");
    assert!(ops::is_bad_args(&call(&ctx, "steer_apply", json!({"model": "tiny-dense", "spec": ap})).unwrap_err()));

    // the MoE router report
    let (_, moe) = ctx.model("tiny-moe").unwrap();
    let rs = RouterSpec { quant: Quant::Fp32, top_k: None, gears: None };
    let r = ok(&ctx, "moe_router", json!({"model": "tiny-moe", "texts": texts, "spec": rs}));
    assert_eq!(r["report"]["schema"], router::SCHEMA);
    report_eq(&r, &router::run(&moe, &docs, &rs, &no, &mut |_| {}).unwrap().unwrap(), "moe_router");
    assert_eq!(ctx.governor.status().by_kind.get("session").map(|k| k.count).unwrap_or(0), 0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn latent_ops_equal_the_library() {
    use tachibana::latent::{self, capture, direction, neighbors, project, stats};
    let ctx = roomy();
    let no = AtomicBool::new(false);
    let dir = tmp("latent");
    let (e, model) = ctx.model("tiny-dense").unwrap();
    let texts = [TEXT_A, TEXT_B, "People say the network is only a medium"];

    // capture: the store written by the op is byte-identical to a direct capture
    let cj = json!({"sites": ["embed", "resid_post.0"], "positions": "all", "threads": 2, "covariance": true});
    let (via_op, direct) = (dir.join("op"), dir.join("direct"));
    let r = ok(&ctx, "latent_capture", json!({"model": "tiny-dense", "texts": texts, "spec": cj, "out_dir": via_op.to_str().unwrap()}));
    assert_eq!(r["report"]["schema"], capture::CAPTURE_SCHEMA);
    let docs: Vec<latent::Doc> = texts.iter().enumerate().map(|(i, t)| latent::Doc { id: format!("text-{i}"), tokens: toks(&ctx, t) }).collect();
    let mut cspec: capture::CaptureSpec = serde_json::from_value(cj.clone()).unwrap();
    cspec.threads = 1;
    let sha = ctx.weights_hash(&e).unwrap().sha256;
    capture::run(&model, Some(&sha), &docs, &cspec, &direct, &no, &mut |_| {}).unwrap().unwrap();
    let (x, y) = (dir_bytes(&via_op), dir_bytes(&direct));
    assert!(!x.is_empty());
    assert!(x == y, "latent_capture: the store differs from a direct capture");
    assert!(ops::is_bad_args(&call(&ctx, "latent_capture", json!({"model": "tiny-dense", "texts": texts, "spec": cj})).unwrap_err()), "out_dir is required");

    let store = latent::Store::open(&direct).unwrap();
    let st = via_op.to_str().unwrap();
    let r = ok(&ctx, "latent_stats", json!({"store": st}));
    assert_eq!(r["report"]["schema"], stats::STATS_SCHEMA);
    report_eq(&r, &stats::run(&store, &stats::StatsSpec::default(), &no, &mut |_, _| {}).unwrap().unwrap(), "latent_stats");

    let pj = json!({"site": "resid_post.0", "components": 2, "points": 8, "seed": 1});
    let r = ok(&ctx, "latent_project", json!({"store": st, "spec": pj}));
    assert_eq!(r["report"]["schema"], project::PCA_SCHEMA);
    report_eq(&r, &project::run(&store, &serde_json::from_value(pj).unwrap(), &no, &mut |_, _| {}).unwrap().unwrap(), "latent_project");

    // neighbours: the embedding table needs the model, a store site needs the store
    let ns = neighbors::NeighborSpec { space: neighbors::Space::Embedding { projected: false }, query: neighbors::Query::Token { token: 5 }, metric: neighbors::Metric::Cosine, k: 4, quant: tachibana::model::QuantPlan::FP32, exclude_query: true };
    let r = ok(&ctx, "latent_neighbors", json!({"model": "tiny-dense", "spec": ns}));
    assert_eq!(r["report"]["schema"], neighbors::NEIGHBORS_SCHEMA);
    report_eq(&r, &neighbors::run(Some(&model), None, &ns, &no, &mut |_, _| {}).unwrap().unwrap(), "latent_neighbors (embedding)");
    let ns = neighbors::NeighborSpec { space: neighbors::Space::Store { site: "resid_post.0".into() }, query: neighbors::Query::Row { row: 1 }, ..ns };
    let r = ok(&ctx, "latent_neighbors", json!({"store": st, "spec": ns}));
    report_eq(&r, &neighbors::run(None, Some(&store), &ns, &no, &mut |_, _| {}).unwrap().unwrap(), "latent_neighbors (store)");

    // a direction, written as a steer vector only when a path is given
    let vpath = dir.join("direction.json");
    let ds = direction::DirectionSpec {
        space: neighbors::Space::Store { site: "resid_post.0".into() },
        terms: vec![direction::Term::Row { row: 1, weight: 1.0 }, direction::Term::Mean { weight: -1.0 }],
        metric: neighbors::Metric::Cosine,
        k: 2,
        lens_top: 4,
        hist_bins: 4,
        quant: tachibana::model::QuantPlan::FP32,
        write_vector: None,
        label: None,
    };
    let r = ok(&ctx, "latent_direction", json!({"model": "tiny-dense", "store": st, "spec": ds}));
    assert_eq!(r["report"]["schema"], direction::DIRECTION_SCHEMA);
    report_eq(&r, &direction::run(Some(&model), Some(&store), &ds, &no, &mut |_, _| {}).unwrap().unwrap(), "latent_direction");
    assert!(!vpath.exists());
    let ds = direction::DirectionSpec { write_vector: Some(vpath.clone()), ..ds };
    ok(&ctx, "latent_direction", json!({"model": "tiny-dense", "store": st, "spec": ds}));
    // the file is a steer-vector file, with the latent explorer's own `source` block and
    // no weights fingerprint
    let written: Value = serde_json::from_str(&std::fs::read_to_string(&vpath).unwrap()).unwrap();
    assert_eq!(written["schema"], tachibana::latent::STEER_VECTOR_SCHEMA);
    assert_eq!(written["site"], "resid_post.0");
    assert_eq!(written["source"]["kind"], "latent-direction");
    assert!(written["source"].get("weights_fingerprint").is_none());
    // the steerer reads it, from the path and as an object, and applies it
    use tachibana::steer::vector as sv;
    let loaded = sv::SteerVector::load(&vpath).expect("the steer loader rejected a latent_direction vector");
    assert_eq!(loaded.site, "resid_post.0");
    assert_eq!(loaded.dim, model.cfg.dim);
    assert_eq!(loaded.source.kind, "latent-direction");
    assert!(!loaded.has_resid_norm());
    let ap = json!({"scale": 6.0, "prompts": [toks(&ctx, TEXT_A)], "generate": {"max_tokens": 6}});
    let by_path = ok(&ctx, "steer_apply", json!({"model": "tiny-dense", "vector_path": vpath.to_str().unwrap(), "spec": ap}));
    let inline = ok(&ctx, "steer_apply", json!({"model": "tiny-dense", "vector": written, "spec": ap}));
    assert_eq!(by_path["report"]["schema"], sv::APPLY_SCHEMA);
    assert_eq!(by_path["report"]["effective_scale"], 6.0);
    same(&stable(by_path["report"].clone()), &stable(inline["report"].clone()), "steer_apply: latent vector by path vs inline");
    report_eq(&by_path, &sv::apply(&model, &loaded, &serde_json::from_value(ap.clone()).unwrap(), &no).unwrap().unwrap(), "steer_apply with a latent_direction vector");
    // and it steers: no shift at scale 0, a real one at a large scale
    let sw = json!({"scales": [0.0, 40.0], "quants": ["fp32"], "prompts": [toks(&ctx, TEXT_A)], "generate": {"max_tokens": 4}});
    let r = ok(&ctx, "steer_sweep", json!({"model": "tiny-dense", "vector_path": vpath.to_str().unwrap(), "spec": sw}));
    let rows = r["report"]["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 2);
    assert!(rows[0]["kl_to_base"].as_f64().unwrap().abs() < 1e-9, "{}", rows[0]);
    assert!(rows[1]["kl_to_base"].as_f64().unwrap() > 1e-6, "the vector had no effect: {}", rows[1]);
    assert_eq!(rows[1]["effective_scale"], 40.0);
    // it carries no residual norm, so norm-matched scaling is a usage error, not a silent 0
    let mut nm = ap.clone();
    nm["norm_matched"] = json!(true);
    let err = call(&ctx, "steer_apply", json!({"model": "tiny-dense", "vector_path": vpath.to_str().unwrap(), "spec": nm})).unwrap_err();
    assert!(ops::is_bad_args(&err) && format!("{err:#}").contains("norm_matched"), "{err:#}");
    // a vector fitted by steer_fit still loads as before (tested in steer_ops_equal_the_library)
    assert!(ops::is_bad_args(&call(&ctx, "latent_stats", json!({})).unwrap_err()));
    let _ = std::fs::remove_dir_all(&dir);
}

// ---- step 5: multi-model forms -----------------------------------------------------------------------

fn without_envelope(mut v: Value) -> Value {
    if let Some(o) = v.as_object_mut() {
        for k in ["schema", "tool", "generated_utc", "provenance"] {
            o.remove(k);
        }
    }
    stable(v)
}

#[test]
fn generate_over_eight_sides_equals_eight_single_calls() {
    let ctx = roomy();
    let sides: Vec<Value> = vec![
        json!({"model": "tiny-dense"}),
        json!({"model": "tiny-dense", "variant": {"quant": "fp32"}}),
        json!({"model": "tiny-moe"}),
        json!({"model": "tiny-moe", "variant": {"quant": "fp32"}}),
        json!({"model": "tiny-moe", "variant": {"quant": "n64", "top_k": 1}}),
        json!({"model": "tiny-moe", "variant": {"quant": "fp32", "top_k": 4}}),
        json!({"model": "tiny-dense"}),
        json!({"model": "tiny-moe", "variant": {"top_k": 2}}),
    ];
    let shared = json!({"prompt": "The Wired is", "max_tokens": 10, "seed": 9, "per_token": true});
    let mut multi = shared.clone();
    multi["models"] = json!(sides);
    let r = ok(&ctx, "generate", multi);
    assert_eq!(r["schema"], "lain-eval/generate/v1");
    assert_eq!(r["seed"], 9);
    let results = r["results"].as_array().unwrap();
    assert_eq!(results.len(), 8);
    assert_eq!(r["provenance"]["models"].as_array().unwrap().len(), 2, "each model is listed once");
    for (i, side) in sides.iter().enumerate() {
        let mut one = shared.clone();
        one["model"] = side["model"].clone();
        if let Some(v) = side.get("variant") {
            one["variant"] = v.clone();
        }
        same(&stable(results[i].clone()), &without_envelope(ok(&ctx, "generate", one)), &format!("generate side {i}"));
    }
    // a seed left out is drawn once, for every side
    let r = ok(&ctx, "generate", json!({"prompt": "The Wired is", "max_tokens": 4, "models": ["tiny-dense", {"model": "tiny-dense"}]}));
    assert!(r["seed"].is_u64());
    assert_eq!(r["results"][0]["seed"], r["seed"]);
    assert_eq!(r["results"][0]["text"], r["results"][1]["text"]);
    // usage errors
    assert!(ops::is_bad_args(&call(&ctx, "generate", json!({"prompt": "x", "model": "tiny-dense", "models": ["tiny-moe"]})).unwrap_err()));
    assert!(ops::is_bad_args(&call(&ctx, "generate", json!({"prompt": "x", "models": []})).unwrap_err()));
    assert!(ops::is_bad_args(&call(&ctx, "generate", json!({"prompt": "x"})).unwrap_err()));
    // every side's session was reserved and released
    assert_eq!(ctx.governor.status().by_kind.get("session").map(|k| k.count).unwrap_or(0), 0);
    // on a machine too small, the multi form is refused like the single one
    let (_p, small) = ctx_on(TOO_SMALL);
    refused(&small, "generate", json!({"prompt": "x", "max_tokens": 2, "models": ["tiny-dense", "tiny-moe"]}));
    assert_eq!(small.governor.reserved_bytes(), 0);
    let w = ok(&small, "generate", json!({"prompt": "x", "max_tokens": 2, "models": ["tiny-dense", "tiny-moe"], "mem_guard": "warn"}));
    assert_eq!(w["resource_warning"]["policy_scope"], "invocation", "a side's warning reaches the merged result");
}

#[test]
fn compare_takes_any_number_of_sides_and_keeps_a_b() {
    let ctx = roomy();
    let base = json!({"prompt": "The Wired is", "max_tokens": 10, "seed": 4});
    let (a, b, c) = (json!({"model": "tiny-dense"}), json!({"model": "tiny-dense", "variant": {"quant": "fp32"}}), json!({"model": "tiny-moe"}));
    // the two-sided form is unchanged
    let mut two = base.clone();
    two["a"] = a.clone();
    two["b"] = b.clone();
    let legacy = ok(&ctx, "compare", two);
    assert!(legacy["a"].is_object() && legacy["b"].is_object() && legacy.get("sides").is_none());
    // N sides: pairwise agreement and first divergence over every pair
    let mut three = base.clone();
    three["sides"] = json!([a, b, c, a]);
    let r = ok(&ctx, "compare", three);
    let sides = r["sides"].as_array().unwrap();
    assert_eq!(sides.len(), 4);
    let pairs = r["pairs"].as_array().unwrap();
    assert_eq!(pairs.len(), 6);
    assert_eq!((pairs[0]["a"].clone(), pairs[0]["b"].clone()), (json!(0), json!(1)));
    same(&stable(sides[0].clone()), &stable(legacy["a"].clone()), "compare side 0 vs a");
    same(&stable(sides[1].clone()), &stable(legacy["b"].clone()), "compare side 1 vs b");
    assert_eq!(pairs[0]["same_tokens"], legacy["same_tokens"]);
    assert_eq!(pairs[0]["first_divergence"], legacy["first_divergence"]);
    // the same side twice agrees with itself everywhere
    let twin = pairs.iter().find(|p| p["a"] == 0 && p["b"] == 3).unwrap();
    assert_eq!(twin["agreement"], 1.0);
    assert!(twin["first_divergence"].is_null());
    // and a side equals the single generate with the same settings
    let g = ok(&ctx, "generate", json!({"model": "tiny-moe", "prompt": "The Wired is", "max_tokens": 10, "seed": 4, "per_token": true}));
    assert_eq!(sides[2]["text"], g["text"]);
    assert!(ops::is_bad_args(&call(&ctx, "compare", json!({"prompt": "x", "sides": [{"model": "tiny-dense"}]})).unwrap_err()));
    assert!(ops::is_bad_args(&call(&ctx, "compare", json!({"prompt": "x", "a": {"model": "tiny-dense"}})).unwrap_err()));
}

#[test]
fn score_eval_suite_and_bench_take_many_models() {
    let ctx = roomy();
    let dir = tmp("multi");
    // score over sides equals single scores
    let sides = json!([{"model": "tiny-dense"}, {"model": "tiny-moe", "variant": {"quant": "fp32"}}, {"model": "tiny-moe"}]);
    let r = ok(&ctx, "score", json!({"text": TEXT_A, "models": sides, "per_token": true}));
    let results = r["results"].as_array().unwrap();
    assert_eq!(results.len(), 3);
    for (i, side) in sides.as_array().unwrap().iter().enumerate() {
        let mut one = json!({"text": TEXT_A, "model": side["model"], "per_token": true});
        if let Some(v) = side.get("variant") {
            one["variant"] = v.clone();
        }
        same(&stable(results[i].clone()), &without_envelope(ok(&ctx, "score", one)), &format!("score side {i}"));
    }
    // eval: models in parallel give the same report as one at a time
    let args = |par: u64| json!({"models": ["tiny-dense", "tiny-moe"], "out_dir": dir.to_str().unwrap(), "parallel_models": par});
    let (serial, parallel) = (ok(&ctx, "eval", args(1)), ok(&ctx, "eval", args(2)));
    assert_eq!(parallel["parallel_models"], 2);
    same(&stable(parallel["report"].clone()), &stable(serial["report"].clone()), "eval parallel_models");
    // suite: parallel loading, the same report
    let sargs = |par: u64| json!({"models": ["tiny-dense", "tiny-moe"], "spec": {"threads": 2}, "parallel_models": par});
    ok(&ctx, "model_unload", json!({"all": true}));
    let p = ok(&ctx, "suite", sargs(2));
    let s = ok(&ctx, "suite", sargs(1));
    same(&stable(p["report"].clone()), &stable(s["report"].clone()), "suite parallel_models");
    // bench: exclusive waits for the machine, and still reports whether it had company
    let b = ok(&ctx, "bench", json!({"models": ["tiny-dense"], "new_tokens": 4, "repeats": 1, "warmup": 0, "seed": 1, "exclusive": true}));
    assert_eq!(b["exclusive"], true);
    assert_eq!(b["contended"], false);
    assert!(b["exclusive_waited_s"].is_number());
    assert_eq!(b["oversubscribed"], false);
    // exclusive benchmarks take turns instead of waiting on each other, and a queued one
    // is not company for the one measuring
    let bench = ops::find_op("bench").unwrap();
    let jobs: Vec<_> = (0..4).map(|i| ctx.jobs.submit(&ctx, bench, json!({"models": ["tiny-dense"], "new_tokens": 16, "repeats": 2, "warmup": 0, "seed": i, "exclusive": true}))).collect();
    for j in &jobs {
        match wait_done(&ctx, j) {
            JobState::Done(v) => assert_eq!(v["contended"], false, "{}", v["exclusive_waited_s"]),
            other => panic!("{other:?}"),
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

// ---- the wave's op table ---------------------------------------------------------------------------------

#[test]
fn every_op_of_the_wave_is_registered_listed_and_typed() {
    let table: &[(&str, bool)] = &[
        ("suite", true), ("suite_compare", false),
        ("gates", true), ("scenario", true), ("recall", true), ("budget", true), ("chat_save", false), ("chat_load", false),
        ("prompt_matrix", true), ("bulk_run", true), ("distill_dump", true),
        ("corpus_stage", true), ("rl_rollout", true), ("rl_env_open", false), ("rl_env_reset", false), ("rl_env_step", false), ("rl_env_close", false),
        ("probe_sites", false), ("trace_lens", false), ("trace_dla", false), ("trace_attn", false), ("trace_patch", true),
        ("neuron_find", true), ("neuron_edit", true), ("steer_fit", false), ("steer_apply", false), ("steer_sweep", true), ("moe_router", true),
        ("latent_capture", true), ("latent_stats", false), ("latent_project", false), ("latent_neighbors", false), ("latent_direction", false),
        ("precision_matrix", true), ("precision_whatif", true), ("precision_kv", true), ("precision_report", true),
        ("model_diff", true), ("watch", true),
        ("resources", false), ("resources_policy", false), ("resources_preflight", false), ("models_loaded", false), ("model_unload", false),
        ("chat_flag", false), ("flag_generation", false), ("flag_arena", false), ("flags_list", false), ("flags_get", false), ("flags_export", false),
    ];
    let tools = tachibana::mcp::tools();
    for (name, job) in table {
        let op = ops::find_op(name).unwrap_or_else(|| panic!("{name} is not in ops::OPS"));
        assert_eq!(op.kind == ops::OpKind::Job, *job, "{name}: kind");
        let schema = (op.schema)();
        assert_eq!(schema["type"], "object", "{name}");
        assert_eq!(schema["additionalProperties"], false, "{name}");
        let tool = tools.iter().find(|t| t["name"] == *name).unwrap_or_else(|| panic!("{name} is not in tools/list"));
        assert_eq!(tool["inputSchema"]["type"], "object");
        // a wrapped tool says where its spec is defined
        if let Some(spec) = schema["properties"].get("spec") {
            assert!(spec["description"].as_str().unwrap().contains("docs/"), "{name}: the spec description names its doc");
        }
        // every required argument is a declared property
        for r in schema["required"].as_array().into_iter().flatten() {
            assert!(schema["properties"].get(r.as_str().unwrap()).is_some(), "{name}: required {r} is not a property");
        }
    }
    assert_eq!(ops::OPS.len(), 18 + 39 + 5 + 6 + 4 + 3, "the count in README.md and docs/mcp.md: first pass, wrapped tools, governor, flags, adapters, settings");
    // an unknown argument is a usage error on every one of them
    let ctx = roomy();
    for (name, _) in table {
        let e = call(&ctx, name, json!({"no_such_argument": 1})).unwrap_err();
        assert!(ops::is_bad_args(&e), "{name}: {e:#}");
    }
}

#[test]
fn a_job_let_in_under_warn_says_so_in_its_result() {
    let (probe, ctx) = ctx_on(32 * GIB);
    // the model is cached already, so no load inside the job can warn: only its admission
    ok(&ctx, "generate", gen_args());
    probe.update(|s| s.available_bytes = Some(TOO_SMALL));
    let bench = ops::find_op("bench").unwrap();
    let j = ctx.jobs.submit(&ctx, bench, json!({"models": ["tiny-dense"], "new_tokens": 4, "repeats": 1, "warmup": 0, "seed": 1, "mem_guard": "warn"}));
    match wait_done(&ctx, &j) {
        JobState::Done(v) => {
            assert_eq!(v["resource_warning"]["policy"], "warn", "{v}");
            assert_eq!(v["resource_warning"]["policy_scope"], "job");
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(j.status(true, false)["result"]["resource_warning"]["policy_scope"], "job", "job_status shows it once the job is done");
    // run inline (the CLI path), the same
    let v = ok(&ctx, "bench", json!({"models": ["tiny-dense"], "new_tokens": 4, "repeats": 1, "warmup": 0, "seed": 1, "mem_guard": "warn"}));
    assert_eq!(v["resource_warning"]["policy_scope"], "job");
}

#[test]
fn a_job_plan_names_what_the_op_will_load() {
    let ctx = roomy();
    let models = |v: &Value| v["plan"]["items"].as_array().unwrap().iter().filter(|i| i["kind"] == "model").count();
    // no `models`: every runnable model, with or without a spec
    assert_eq!(models(&ok(&ctx, "resources_preflight", json!({"op": "suite", "arguments": {"spec": {"threads": 2}}}))), 2);
    assert_eq!(models(&ok(&ctx, "resources_preflight", json!({"op": "eval", "arguments": {}}))), 2);
    assert_eq!(models(&ok(&ctx, "resources_preflight", json!({"op": "suite", "arguments": {"models": ["tiny-moe"], "spec": {}}}))), 1);
    // models named inside a spec
    assert_eq!(models(&ok(&ctx, "resources_preflight", json!({"op": "bulk_run", "arguments": {"spec": {"models": ["tiny-dense"]}}}))), 1);
    assert_eq!(models(&ok(&ctx, "resources_preflight", json!({"op": "rl_rollout", "arguments": {"policies": [{"model": "tiny-dense"}], "judges": [{"model": "tiny-moe"}]}}))), 2);
    assert_eq!(models(&ok(&ctx, "resources_preflight", json!({"op": "model_diff", "arguments": {"spec": {"base": "tiny-dense", "others": ["tiny-moe"]}}}))), 2);
    // the corpus stager loads models only to score
    assert_eq!(models(&ok(&ctx, "resources_preflight", json!({"op": "corpus_stage", "arguments": {"spec": {"dry_run": true}}}))), 0);
    // a chat's session is sized by its context cap
    let bytes = |cap: u64| ok(&ctx, "resources_preflight", json!({"op": "chat_script", "arguments": {"model": "tiny-dense", "config": {"ctx_cap": cap}}}))["plan"]["items"][1]["bytes"].as_u64().unwrap();
    assert!(bytes(64) < bytes(128));
    // threads: one session per worker
    let sessions = |t: u64| ok(&ctx, "resources_preflight", json!({"op": "suite", "arguments": {"models": ["tiny-dense"], "spec": {"threads": t}}}))["plan"]["items"].as_array().unwrap().iter().filter(|i| i["kind"] == "session").count();
    assert_eq!(sessions(3), 3);
    assert_eq!(ok(&ctx, "models_loaded", json!({}))["count"], 0);
}

// ---- fix-up package: eviction credit, context-cap re-reservation, a panicking job ---------------

fn copy_of(model: &str, dir: &std::path::Path) -> PathBuf {
    let copy = dir.join(format!("{model}-copy"));
    std::fs::create_dir_all(&copy).unwrap();
    for f in ["config.json", "model.safetensors"] {
        std::fs::copy(root().join("models").join(model).join(f), copy.join(f)).unwrap();
    }
    copy
}

fn is_refusal(r: &anyhow::Result<(Entry, Arc<Model>)>) -> bool {
    r.as_ref().err().map(|e| guard::refusal(e).is_some()).unwrap_or(false)
}

#[test]
fn an_unloaded_model_is_credited_to_the_next_load_at_once() {
    let (probe, ctx) = ctx_on(32 * GIB);
    let dir = tmp("credit");
    let copy = copy_of("tiny-dense", &dir);
    let a = resources::estimate_model(&root().join("models/tiny-dense")).unwrap();
    let b = resources::estimate_model(&root().join("models/tiny-moe")).unwrap();
    let need = |e: &resources::ModelEstimate| e.resident_bytes + e.file_bytes;
    // a machine with room for either model (and its load buffer), not for both
    let s = need(&a).max(need(&b)) + 4 * KIB;
    assert!(need(&b) + a.resident_bytes > s && need(&a) + b.resident_bytes > s && need(&a) + a.resident_bytes > s, "the fixture models no longer make this machine tight");
    let os = |available: u64| probe.update(|i| i.available_bytes = Some(available));
    os(s);
    let (_, held_a) = ctx.model("tiny-dense").unwrap();
    // the OS now shows A as allocated; B does not fit beside it, and A is in use
    os(s - a.resident_bytes);
    assert!(is_refusal(&ctx.model("tiny-moe")), "A and B fit together");
    assert_eq!(ctx.governor.released_credit_bytes(), 0);
    drop(held_a);
    let u = ok(&ctx, "model_unload", json!({"model": "tiny-dense"}));
    assert_eq!(u["freed_bytes"], a.resident_bytes);
    // the OS number has not moved, but the governor knows what it just released
    assert_eq!(ctx.governor.released_credit_bytes(), a.resident_bytes);
    assert_eq!(ok(&ctx, "resources", json!({}))["status"]["released_credit_bytes"], a.resident_bytes);
    let t0 = Instant::now();
    let (_, held_b) = ctx.model("tiny-moe").expect("B was refused right after A was unloaded");
    assert!(t0.elapsed() < Duration::from_secs(2), "the load waited for the OS");
    // B used the credit up: what is left is only what A held beyond B
    assert_eq!(ctx.governor.released_credit_bytes(), a.resident_bytes.saturating_sub(b.resident_bytes));
    // so a second model that does not fit beside B is still refused, with the OS number
    // stale ...
    assert!(is_refusal(&ctx.model(copy.to_str().unwrap())), "the credit was counted twice");
    // ... and once the OS has caught up (it now shows B allocated and A freed)
    os(s - b.resident_bytes);
    assert!(is_refusal(&ctx.model(copy.to_str().unwrap())), "the credit outlived the OS catching up");
    assert_eq!(ctx.governor.released_credit_bytes(), 0);
    assert_eq!(ok(&ctx, "models_loaded", json!({}))["count"], 1);
    // an idle model evicted to make room is credited the same way: no wait for the OS
    drop(held_b);
    let (_, held_c) = ctx.model(copy.to_str().unwrap()).expect("evicting idle B did not make room at once");
    let ids: Vec<String> = ok(&ctx, "models_loaded", json!({}))["models"].as_array().unwrap().iter().map(|m| m["model_id"].as_str().unwrap().to_string()).collect();
    assert_eq!(ids.len(), 1, "{ids:?}");
    assert!(!ids.contains(&"tiny-moe".to_string()));
    // the credit lasts `credit_ttl_ms`, no longer
    os(s - a.resident_bytes);
    ctx.governor.set_config(GovernorConfig { credit_ttl_ms: 1, ..ctx.governor.config() });
    drop(held_c);
    assert_eq!(ok(&ctx, "model_unload", json!({"all": true}))["unloaded"].as_array().unwrap().len(), 1);
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(ctx.governor.released_credit_bytes(), 0);
    assert!(is_refusal(&ctx.model("tiny-dense")), "an expired credit was used");
    os(s);
    ctx.model("tiny-dense").expect("the OS shows the memory as free");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_closed_chat_session_is_credited_with_the_kv_cache_it_allocated() {
    let (probe, ctx) = ctx_on(32 * GIB);
    let o = ok(&ctx, "chat_open", json!({"model": "tiny-dense", "config": {"reply_cap": 8}, "seed": 3}));
    ok(&ctx, "chat_send", json!({"session_id": o["session_id"], "user": "hello"}));
    let reserved = ctx.governor.status().by_kind.get("session").unwrap().bytes;
    assert_eq!(ok(&ctx, "chat_close", json!({"session_id": o["session_id"]}))["closed"], true);
    // the reservation is off the books at once, and the KV cache that was really allocated
    // is credited until the OS number shows it
    assert_eq!(ctx.governor.status().by_kind.get("session").map(|k| k.count).unwrap_or(0), 0);
    let credit = ctx.governor.released_credit_bytes();
    assert!(credit > 0 && credit <= reserved, "credit {credit}, reserved {reserved}");
    // the next admission can use exactly that much more than the OS reports
    probe.update(|i| i.available_bytes = Some(MIB));
    let plan = |bytes: u64| resources::Plan::new("after close").item(resources::Kind::Other, "x", bytes);
    assert!(guard::admit(&ctx, &plan(MIB + credit + 1), &Overrides::none()).is_err());
    let hold = guard::admit(&ctx, &plan(MIB + credit), &Overrides::none()).expect("the credit was not usable");
    drop(hold);
    // the OS catches up: the credit is gone, nothing is counted twice
    probe.update(|i| i.available_bytes = Some(MIB + credit));
    assert_eq!(ctx.governor.released_credit_bytes(), 0);
    assert!(guard::admit(&ctx, &plan(MIB + credit + 1), &Overrides::none()).is_err());
}

#[test]
fn a_chat_session_reservation_follows_its_context_cap() {
    let (probe, ctx) = ctx_on(32 * GIB);
    let (_, m) = ctx.model("tiny-dense").unwrap();
    let at = |cap: usize| resources::estimate_session(&m.cfg, cap).total_bytes;
    let held = |ctx: &Ctx| ctx.governor.status().by_kind.get("session").map(|k| k.bytes).unwrap_or(0);
    let o = ok(&ctx, "chat_open", json!({"model": "tiny-dense"}));
    let id = o["session_id"].clone();
    let cap_of = |ctx: &Ctx| ok(ctx, "chat_state", json!({"session_id": id}))["config"]["ctx_cap"].as_u64().unwrap();
    let edit = |cap: u64| json!({"session_id": id, "op": "set_config", "args": {"ctx_cap": cap}});
    assert_eq!(held(&ctx), at(m.cfg.seq_len));
    // raising goes through the governor and enlarges the reservation
    let r = ok(&ctx, "chat_edit", edit(4096));
    assert_eq!(r["config"]["ctx_cap"], 4096);
    assert!(r.get("resource_warning").is_none());
    assert_eq!(held(&ctx), at(4096));
    assert_eq!(ctx.governor.status().by_kind.get("session").unwrap().count, 1, "one entry, grown in place");
    // a raise that does not fit is refused like any admission; nothing changes
    probe.update(|i| i.available_bytes = Some(at(4096) + TOO_SMALL));
    let refusal = refused(&ctx, "chat_edit", edit(65536));
    assert_eq!(refusal["assessment"]["needed_bytes"], at(65536) - at(4096), "only the extra bytes are asked for");
    assert_eq!(refusal["assessment"]["policy"], "enforce");
    assert_eq!(held(&ctx), at(4096));
    assert_eq!(cap_of(&ctx), 4096);
    // the override scopes apply: this call, then the chat session's own policy
    let w = ok(&ctx, "chat_edit", json!({"session_id": id, "op": "set_config", "args": {"ctx_cap": 8192}, "mem_guard": "warn"}));
    assert_eq!(w["resource_warning"]["policy_scope"], "invocation");
    assert_eq!(held(&ctx), at(8192));
    refused(&ctx, "chat_edit", edit(65536));
    ok(&ctx, "resources_policy", json!({"scope": "session", "session_id": id, "policy": "off"}));
    ok(&ctx, "chat_edit", edit(65536));
    assert_eq!(held(&ctx), at(65536));
    assert_eq!(cap_of(&ctx), 65536);
    ok(&ctx, "resources_policy", json!({"scope": "session", "session_id": id, "policy": "clear"}));
    // lowering releases, and needs no room
    probe.update(|i| i.available_bytes = Some(0));
    ok(&ctx, "chat_edit", edit(128));
    assert_eq!(held(&ctx), at(128));
    assert!(at(128) < at(4096) && at(4096) < at(65536));
    // other config edits leave the reservation alone
    ok(&ctx, "chat_edit", json!({"session_id": id, "op": "set_config", "args": {"reply_cap": 32}}));
    assert_eq!(held(&ctx), at(128));
    ok(&ctx, "chat_close", json!({"session_id": id}));
    assert_eq!(held(&ctx), 0);
}

static PANIC_GATE: AtomicBool = AtomicBool::new(false);
static PANIC_STARTED: AtomicBool = AtomicBool::new(false);

fn panic_schema() -> Value {
    json!({"type": "object", "properties": {"model": {"type": "string"}, "threads": {"type": "integer"}}})
}

/// Loads its model, opens a reservation of its own, waits to be told, and panics.
fn panic_run(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> anyhow::Result<Value> {
    let (_, _model) = ctx.model(a["model"].as_str().unwrap())?;
    let _own = guard::admit(ctx, &guard::other_plan("the doomed job's buffer", 3 * MIB), &guard::current())?;
    PANIC_STARTED.store(true, std::sync::atomic::Ordering::SeqCst);
    while !PANIC_GATE.load(std::sync::atomic::Ordering::SeqCst) {
        std::thread::sleep(Duration::from_millis(2));
    }
    panic!("boom from the test operation");
}

/// Not in `ops::OPS`: neither the CLI nor the MCP server can name it.
static PANIC_OP: ops::OpDef = ops::OpDef { name: "test_panic", summary: "panics on request", kind: ops::OpKind::Job, schema: panic_schema, run: panic_run };

#[test]
fn a_job_whose_worker_panics_fails_and_gives_everything_back() {
    let ctx = worker_machine(GIB + GIB / 2);
    assert!(ops::find_op("test_panic").is_none());
    assert!(ops::is_bad_args(&call(&ctx, "test_panic", json!({})).unwrap_err()), "the test op is reachable by name");
    assert!(tachibana::mcp::tools().iter().all(|t| t["name"] != "test_panic"));
    let kind = |ctx: &Ctx, k: &str| ctx.governor.status().by_kind.get(k).map(|t| (t.count, t.bytes)).unwrap_or((0, 0));
    let job = ctx.jobs.submit(&ctx, &PANIC_OP, json!({"model": "tiny-dense", "threads": 1}));
    let deadline = Instant::now() + Duration::from_secs(30);
    while !PANIC_STARTED.load(std::sync::atomic::Ordering::SeqCst) && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(matches!(job.state(), JobState::Running), "{:?}", job.state());
    // while it runs it holds its worker, its session, its model and what it took itself
    assert_eq!(kind(&ctx, "worker"), (1, GIB));
    assert_eq!(kind(&ctx, "session").0, 1);
    assert_eq!(kind(&ctx, "model").0, 1);
    assert_eq!(kind(&ctx, "other"), (1, 3 * MIB));
    assert_eq!(ok(&ctx, "models_loaded", json!({}))["models"][0]["users"], 1);
    // a second job does not fit beside it and queues on memory
    let bench = ops::find_op("bench").unwrap();
    let next = ctx.jobs.submit(&ctx, bench, json!({"models": ["tiny-dense"], "new_tokens": 4, "repeats": 1, "warmup": 0, "seed": 1}));
    PANIC_GATE.store(true, std::sync::atomic::Ordering::SeqCst);
    let state = wait_done(&ctx, &job);
    let JobState::Failed(message) = state else { panic!("{state:?}") };
    assert!(message.contains("panicked") && message.contains("boom from the test operation"), "{message}");
    let st = ok(&ctx, "job_status", json!({"job_id": job.id}));
    assert_eq!(st["state"], "failed");
    assert_eq!(st["error"], message);
    // the job that was waiting behind it runs: the worker reservation came back
    assert!(matches!(wait_done(&ctx, &next), JobState::Done(_)), "{:?}", next.state());
    let deadline = Instant::now() + Duration::from_secs(10);
    while kind(&ctx, "worker").0 != 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(kind(&ctx, "worker"), (0, 0));
    assert_eq!(kind(&ctx, "session"), (0, 0));
    assert_eq!(kind(&ctx, "other"), (0, 0), "the reservation the panicking op took itself was released");
    // only the cache still holds the model, and nobody uses it
    assert_eq!(kind(&ctx, "model").0, 1);
    assert_eq!(ok(&ctx, "models_loaded", json!({}))["models"][0]["users"], 0);
    assert_eq!(ok(&ctx, "model_unload", json!({"all": true}))["unloaded"].as_array().unwrap().len(), 1);
    assert_eq!(ctx.governor.reserved_bytes(), 0);
    // and jobs submitted afterwards run
    let later = ctx.jobs.submit(&ctx, bench, json!({"models": ["tiny-dense"], "new_tokens": 4, "repeats": 1, "warmup": 0, "seed": 2}));
    assert!(matches!(wait_done(&ctx, &later), JobState::Done(_)), "{:?}", later.state());
    assert_eq!(ctx.jobs.running(), 0);
}

/// A report as bytes, without the fields that hold a time.
fn untimed(report: &Value) -> String {
    fn strip(v: &mut Value) {
        match v {
            Value::Object(o) => {
                for k in ["generated_utc", "seconds", "mac_tps"] {
                    o.remove(k);
                }
                o.values_mut().for_each(strip);
            }
            Value::Array(a) => a.iter_mut().for_each(strip),
            _ => {}
        }
    }
    let mut v = report.clone();
    strip(&mut v);
    serde_json::to_string(&v).unwrap()
}

#[test]
fn suite_scores_models_in_parallel_and_equals_the_serial_run() {
    let ctx = roomy();
    let dir = tmp("suite-par");
    // six models, not in sorted order, two architectures
    let named = |model: &str, name: &str| {
        let d = dir.join(name);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::copy(root().join("models").join(model).join("model.safetensors"), d.join("model.safetensors")).unwrap();
        let mut cfg: Value = serde_json::from_str(&std::fs::read_to_string(root().join("models").join(model).join("config.json")).unwrap()).unwrap();
        cfg["id"] = json!(name);
        std::fs::write(d.join("config.json"), serde_json::to_string(&cfg).unwrap()).unwrap();
        d.to_str().unwrap().to_string()
    };
    let models = json!([named("tiny-moe", "zeta"), "tiny-dense", named("tiny-dense", "mid"), named("tiny-moe", "alpha"), "tiny-moe", named("tiny-dense", "beta")]);
    let args = |par: u64, threads: u64| json!({"models": models, "spec": {"threads": threads, "keep_per_doc": true, "bootstrap": {"resamples": 200, "seed": 7}}, "parallel_models": par});
    let serial = ok(&ctx, "suite", args(1, 4));
    let rows = serial["report"]["rows"].as_array().unwrap();
    let order: Vec<&str> = rows.iter().map(|r| r["model_id"].as_str().unwrap()).collect();
    let mut firsts: Vec<&str> = Vec::new();
    for id in &order {
        if !firsts.contains(id) {
            firsts.push(id);
        }
    }
    assert_eq!(firsts, ["zeta", "tiny-dense", "mid", "alpha", "tiny-moe", "beta"], "rows follow the order the models were given in");
    assert!(!serial["report"]["model_pairs"].as_array().unwrap().is_empty());
    assert!(!serial["report"]["qat"].as_array().unwrap().is_empty());
    let want = untimed(&serial["report"]);
    // any number at once, with fewer threads than models too: the same bytes
    for (par, threads) in [(2, 4), (3, 4), (6, 4), (6, 2), (16, 4)] {
        ok(&ctx, "model_unload", json!({"all": true}));
        let p = ok(&ctx, "suite", args(par, threads));
        let mut got = p["report"].clone();
        got["threads"] = json!(4);
        got["spec"]["threads"] = json!(4);
        assert!(untimed(&got) == want, "parallel_models {par}, threads {threads}: {:?}", first_diff(&stable(got.clone()), &stable(serial["report"].clone()), ""));
        assert_eq!(p["models"], serial["models"]);
        assert_eq!(p["provenance"], serial["provenance"]);
    }
    // through the job manager: the job reserves one session per model and thread, and the
    // parallel run stays inside that
    let job = ctx.jobs.submit(&ctx, ops::find_op("suite").unwrap(), args(6, 4));
    match wait_done(&ctx, &job) {
        JobState::Done(v) => assert!(untimed(&v["report"]) == want, "as a job"),
        other => panic!("{other:?}"),
    }
    // models are really scored at once: with room for the models but for one worker only,
    // a job asking for three at a time does not fit and says so
    let tight = worker_machine(GIB + GIB / 2);
    let pre = ok(&tight, "resources_preflight", json!({"op": "suite", "arguments": args(3, 3)}));
    assert_eq!(pre["verdict"], "refuse", "{pre}");
    assert_eq!(pre["plan"]["threads"], 3);
    // a failure is the serial run's failure: the first bad model in the order given
    let e = call(&ctx, "suite", json!({"models": ["tiny-dense", "no-such-model", "tiny-moe"], "parallel_models": 3})).unwrap_err();
    assert!(format!("{e:#}").contains("no-such-model"), "{e:#}");
    let _ = std::fs::remove_dir_all(&dir);
}

// ---- flag and capture ------------------------------------------------------------------------------

#[test]
fn flag_ops_write_list_get_and_export_a_ledger() {
    use tachibana::flag;
    let ctx = roomy();
    let dir = tmp("flags");
    let ledger = dir.join("ledger");
    let ls = ledger.to_str().unwrap();
    let sha = ctx.weights_hash(&ctx.resolve("tiny-dense").unwrap()).unwrap().sha256;

    // a live chat session: one scripted turn, two generated ones
    let o = ok(&ctx, "chat_open", json!({"model": "tiny-dense", "config": {"reply_cap": 12}, "seed": 3}));
    let id = o["session_id"].as_str().unwrap();
    ok(&ctx, "chat_send", json!({"session_id": id, "user": "my name is Alice", "scripted_reply": "<mood:smile>hello, Alice."}));
    ok(&ctx, "chat_send", json!({"session_id": id, "user": "do you remember me?"}));
    ok(&ctx, "chat_send", json!({"session_id": id, "user": "tell me about the wired"}));

    // no ledger, no write: every flag op refuses, and nothing appears under the models root
    for (op, a) in [
        ("chat_flag", json!({"session_id": id, "scope": "reply", "label": "bad"})),
        ("flag_generation", json!({"generation": {}, "label": "good"})),
        ("flag_arena", json!({"slots": [], "winner": 0})),
        ("flags_list", json!({})),
        ("flags_get", json!({"id": "00"})),
        ("flags_export", json!({"out_dir": dir.join("x").to_str().unwrap()})),
    ] {
        let e = call(&ctx, op, a).unwrap_err();
        assert!(ops::is_bad_args(&e), "{op}: {e:#}");
    }
    assert!(!root().join("flags").exists());
    assert!(!ledger.exists());

    // a reply, with a correction
    let r = ok(&ctx, "chat_flag", json!({"session_id": id, "scope": "reply", "label": "bad", "tags": ["off_voice", " loop ", "off_voice"], "note": "flat", "rating": 2, "corrected_reply": "<mood:idle>the wired is here.", "ledger": ls}));
    assert_eq!(r["schema"], "lain-eval/chat_flag/v1");
    let receipt = &r["report"];
    assert_eq!(receipt["schema"], "lain-eval/flag-receipt/v1");
    assert_eq!(receipt["records"], 1);
    assert_eq!(receipt["ledger"], ledger.join(flag::LEDGER_FILE).to_str().unwrap());
    let f = &receipt["flag"];
    assert_eq!((f["kind"].as_str(), f["scope"].as_str(), f["label"].as_str(), f["source"].as_str(), f["model"].as_str()), (Some("chat"), Some("reply"), Some("bad"), Some("ops"), Some("tiny-dense")));
    assert_eq!(f["tags"], json!(["off_voice", "loop"]));
    assert_eq!(f["corrected"], true);
    assert_eq!(r["provenance"]["models"][0]["weights_sha256"], sha);
    // the record is the library's: the turn as it ran, with the hashes on the flag and the turn
    let rec = flag::get(&ledger, f["id"].as_str().unwrap()).unwrap();
    assert_eq!(rec.model.as_ref().unwrap().weights_sha256.as_deref(), Some(sha.as_str()));
    assert_eq!(rec.model.as_ref().unwrap().tokenizer_sha256.as_deref(), Some(ctx.tok_hash.sha256.as_str()));
    let turn = &rec.turns[rec.target.unwrap()];
    assert_eq!(turn.user, "tell me about the wired");
    assert_eq!(ctx.tok.encode(&turn.prompt, true, false), turn.prompt_ids, "the prompt text encodes back to the ids that were fed");
    assert!(!turn.tokens.is_empty());
    let run = turn.run.as_ref().expect("a turn run through the ops carries its run settings");
    assert_eq!((run.model_id.as_str(), run.weights_sha256.as_deref()), ("tiny-dense", Some(sha.as_str())));
    assert!(turn.assessment.is_some() && turn.reward.is_some());

    // the same op equals the library call on the same conversation, id and time aside
    let w = ok(&ctx, "chat_flag", json!({"session": id, "scope": "window", "label": "good", "rating": 5, "ledger": ls}));
    assert_eq!(w["report"]["flag"]["scope"], "window");
    assert_eq!(w["report"]["records"], 2);
    let c = ok(&ctx, "chat_flag", json!({"session_id": id, "scope": "conversation", "label": "good", "tags": "kept, voice", "ledger": ls}));
    assert_eq!(c["report"]["flag"]["turns"], 3);
    assert_eq!(c["report"]["flag"]["tags"], json!(["kept", "voice"]));
    // an earlier turn by index; a turn that does not exist is the library's error
    let t = ok(&ctx, "chat_flag", json!({"session_id": id, "scope": "reply", "turn": 1, "label": "good", "ledger": ls}));
    assert_eq!(flag::get(&ledger, t["report"]["flag"]["id"].as_str().unwrap()).unwrap().turns[0].index, 1);
    assert!(call(&ctx, "chat_flag", json!({"session_id": id, "scope": "reply", "turn": 99, "label": "good", "ledger": ls})).is_err());
    for bad_args in [
        json!({"session_id": id, "session_file": "x", "scope": "reply", "label": "good", "ledger": ls}),
        json!({"scope": "reply", "label": "good", "ledger": ls}),
        json!({"session_id": id, "scope": "page", "label": "good", "ledger": ls}),
        json!({"session_id": id, "scope": "reply", "label": "fine", "ledger": ls}),
        json!({"session_id": id, "scope": "reply", "label": "good", "rating": "high", "ledger": ls}),
        json!({"session_id": id, "model": "tiny-dense", "scope": "reply", "label": "good", "ledger": ls}),
    ] {
        assert!(ops::is_bad_args(&call(&ctx, "chat_flag", bad_args.clone()).unwrap_err()), "{bad_args}");
    }

    // a saved session file, flagged without a live session
    let saved = dir.join("session.json");
    ok(&ctx, "chat_save", json!({"session_id": id, "path": saved.to_str().unwrap()}));
    ok(&ctx, "chat_close", json!({"session_id": id}));
    let s = ok(&ctx, "chat_flag", json!({"session_file": saved.to_str().unwrap(), "model": "tiny-dense", "scope": "reply", "label": "bad", "tags": ["tag_error"], "ledger": ls}));
    assert_eq!(s["report"]["flag"]["model"], "tiny-dense");
    let from_file = flag::get(&ledger, s["report"]["flag"]["id"].as_str().unwrap()).unwrap();
    assert_eq!(from_file.turns[0].prompt_ids, rec.turns[rec.target.unwrap()].prompt_ids, "the saved session carries the prompt the live one fed");
    assert_eq!(from_file.model.unwrap().weights_sha256.as_deref(), Some(sha.as_str()));

    // a one-off generation: `generate {record: true}` hands over what flag_generation takes
    let g = ok(&ctx, "generate", json!({"model": "tiny-dense", "prompt": "The Wired is", "max_tokens": 6, "seed": 5, "record": true, "per_token": true}));
    let record = &g["record"];
    assert_eq!(record["prompt_ids"], json!(ctx.tok.encode("The Wired is", true, false)));
    assert_eq!(record["output"], g["text"]);
    assert_eq!(record["seed"], 5);
    assert_eq!(record["model"]["weights_sha256"], sha);
    assert_eq!(record["tokens"].as_array().unwrap().len(), g["tokens"].as_array().unwrap().len());
    assert!(ok(&ctx, "generate", gen_args()).get("record").is_none(), "only on request");
    let fg = ok(&ctx, "flag_generation", json!({"generation": record, "label": "good", "rating": 4, "ledger": ls}));
    assert_eq!(fg["report"]["flag"]["kind"], "generation");
    assert!(ops::is_bad_args(&call(&ctx, "flag_generation", json!({"generation": {"output": "x"}, "label": "good", "ledger": ls})).unwrap_err()));

    // an arena: the sides of one prompt and seed, and the pick
    let a = ok(&ctx, "generate", json!({"models": [{"model": "tiny-dense"}, {"model": "tiny-moe"}, {"model": "tiny-dense", "variant": {"quant": "fp32"}}], "prompt": "The Wired is", "max_tokens": 6, "seed": 5, "record": true}));
    let slots: Vec<Value> = a["results"].as_array().unwrap().iter().map(|r| r["record"].clone()).collect();
    assert_eq!(slots.len(), 3);
    let fa = ok(&ctx, "flag_arena", json!({"slots": slots, "winner": 1, "tags": ["picked"], "ledger": ls}));
    assert_eq!(fa["report"]["flag"]["kind"], "arena");
    let arena = flag::get(&ledger, fa["report"]["flag"]["id"].as_str().unwrap()).unwrap().arena.unwrap();
    assert_eq!((arena.winner, arena.preferences.len()), (1, 2));
    assert!(call(&ctx, "flag_arena", json!({"slots": slots, "winner": 7, "ledger": ls})).is_err());

    // list, with filters; equal to the library's report
    let l = ok(&ctx, "flags_list", json!({"ledger": ls}));
    assert_eq!(l["report"]["records"], 7);
    assert_eq!(l["report"], serde_json::to_value(flag::list(&ledger, &flag::ListFilter::default()).unwrap()).unwrap());
    let count = |filter: Value| {
        let mut a = filter;
        a["ledger"] = json!(ls);
        ok(&ctx, "flags_list", a)["report"]["flags"].as_array().unwrap().len()
    };
    assert_eq!(count(json!({"kind": "chat"})), 5);
    assert_eq!(count(json!({"kind": "arena"})), 1);
    assert_eq!(count(json!({"label": "bad"})), 2);
    assert_eq!(count(json!({"scope": "window"})), 1);
    assert_eq!(count(json!({"tag": "tag_error"})), 1);
    assert_eq!(count(json!({"model": "tiny-moe"})), 1, "the arena pick is filed under its winner");
    assert_eq!(count(json!({"kind": "chat", "label": "good", "scope": "reply"})), 1);
    assert!(ops::is_bad_args(&call(&ctx, "flags_list", json!({"ledger": ls, "kind": "song"})).unwrap_err()));

    // get: by id and by a unique prefix
    let full = f["id"].as_str().unwrap();
    let got = ok(&ctx, "flags_get", json!({"ledger": ls, "id": full}));
    assert_eq!(got["report"], serde_json::to_value(&rec).unwrap());
    assert_eq!(ok(&ctx, "flags_get", json!({"ledger": ls, "id": &full[..12]}))["report"]["id"], full);
    assert!(call(&ctx, "flags_get", json!({"ledger": ls, "id": "zz"})).is_err());

    // export: the files the training side reads, under the directory given
    let out = dir.join("export");
    let e = ok(&ctx, "flags_export", json!({"ledger": ls, "out_dir": out.to_str().unwrap(), "reward_temperature": 2.0}));
    let report = &e["report"];
    assert_eq!(report["records"], 7);
    assert!(report["pairs"].as_u64().unwrap() >= 3, "a correction and two arena preferences: {report}");
    assert!(report["rejected"].as_u64().unwrap() >= 1, "{report}");
    assert!(report["weighted"].as_u64().unwrap() >= 1 && report["sft"].as_u64().unwrap() >= 1, "{report}");
    for file in ["pairs.simpo.jsonl", "rejected.jsonl", "weighted.sft.jsonl", "sft.jsonl", "export.json"] {
        assert!(out.join(file).is_file(), "{file} was not written");
    }
    let pair: Value = serde_json::from_str(std::fs::read_to_string(out.join("pairs.simpo.jsonl")).unwrap().lines().next().unwrap()).unwrap();
    assert!(pair["prompt"].is_string() && pair["chosen"].is_string() && pair["rejected"].is_string());
    // the same export through the library gives the same rows
    let direct = dir.join("export-direct");
    flag::export::export(&flag::export::ExportSpec { ledger_dir: ledger.clone(), out_dir: direct.clone(), reward_temperature: Some(2.0) }).unwrap();
    for file in ["pairs.simpo.jsonl", "rejected.jsonl", "weighted.sft.jsonl", "sft.jsonl"] {
        assert_eq!(std::fs::read(out.join(file)).unwrap(), std::fs::read(direct.join(file)).unwrap(), "{file}");
    }
    assert!(ops::is_bad_args(&call(&ctx, "flags_export", json!({"ledger": ls})).unwrap_err()), "out_dir is required");
    assert!(ops::is_bad_args(&call(&ctx, "flags_export", json!({"ledger": ls, "out_dir": out.to_str().unwrap(), "reward_temperature": 0})).unwrap_err()));

    // everything was written under the temp dir
    assert!(!root().join("flags").exists());
    let left: Vec<String> = ctx.governor.status().reservations.iter().filter(|r| r.kind == resources::Kind::Session).map(|r| r.label.clone()).collect();
    assert!(left.is_empty(), "{left:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

// ---- JSON Schemas ------------------------------------------------------------------------------------

/// A validator for the JSON Schema keywords the ops' schemas use. It panics on a keyword it
/// does not implement, so a schema cannot rely on something no test checks.
fn validate(schema: &Value, v: &Value, path: &str) -> Result<(), String> {
    let o = schema.as_object().unwrap_or_else(|| panic!("{path}: a schema must be an object, got {schema}"));
    for k in o.keys() {
        assert!(
            ["type", "description", "properties", "required", "additionalProperties", "items", "enum", "default", "minimum", "maximum", "exclusiveMinimum", "minItems", "maxItems", "anyOf"].contains(&k.as_str()),
            "{path}: schema keyword {k:?} is not implemented by the test validator"
        );
    }
    let is_type = |t: &str| match t {
        "object" => v.is_object(),
        "array" => v.is_array(),
        "string" => v.is_string(),
        "boolean" => v.is_boolean(),
        "null" => v.is_null(),
        "number" => v.is_number(),
        "integer" => v.is_i64() || v.is_u64() || v.as_f64().map(|f| f.fract() == 0.0).unwrap_or(false),
        other => panic!("{path}: unknown type {other:?}"),
    };
    match o.get("type") {
        None => {}
        Some(Value::String(t)) => {
            if !is_type(t) {
                return Err(format!("{path}: expected {t}, got {v}"));
            }
        }
        Some(Value::Array(ts)) => {
            if !ts.iter().any(|t| is_type(t.as_str().unwrap())) {
                return Err(format!("{path}: expected one of {ts:?}, got {v}"));
            }
        }
        Some(other) => panic!("{path}: bad type keyword {other}"),
    }
    if let Some(e) = o.get("enum") {
        if !e.as_array().unwrap().contains(v) {
            return Err(format!("{path}: {v} is not one of {e}"));
        }
    }
    if let Some(n) = v.as_f64() {
        if let Some(m) = o.get("minimum").map(|m| m.as_f64().unwrap()) {
            if n < m {
                return Err(format!("{path}: {n} is below the minimum {m}"));
            }
        }
        if let Some(m) = o.get("maximum").map(|m| m.as_f64().unwrap()) {
            if n > m {
                return Err(format!("{path}: {n} is above the maximum {m}"));
            }
        }
        if let Some(m) = o.get("exclusiveMinimum").map(|m| m.as_f64().unwrap()) {
            if n <= m {
                return Err(format!("{path}: {n} is not above {m}"));
            }
        }
    }
    if let Some(items) = v.as_array() {
        if let Some(m) = o.get("minItems").map(|m| m.as_u64().unwrap() as usize) {
            if items.len() < m {
                return Err(format!("{path}: {} items, at least {m} needed", items.len()));
            }
        }
        if let Some(m) = o.get("maxItems").map(|m| m.as_u64().unwrap() as usize) {
            if items.len() > m {
                return Err(format!("{path}: {} items, at most {m} allowed", items.len()));
            }
        }
        if let Some(s) = o.get("items") {
            for (i, x) in items.iter().enumerate() {
                validate(s, x, &format!("{path}[{i}]"))?;
            }
        }
    }
    if let Some(obj) = v.as_object() {
        let props = o.get("properties").and_then(|p| p.as_object());
        for r in o.get("required").map(|r| r.as_array().unwrap().as_slice()).unwrap_or(&[]) {
            let r = r.as_str().unwrap();
            assert!(props.map(|p| p.contains_key(r)).unwrap_or(false), "{path}: required {r:?} is not a declared property");
            if !obj.contains_key(r) {
                return Err(format!("{path}: {r} is required"));
            }
        }
        for (k, x) in obj {
            match props.and_then(|p| p.get(k)) {
                Some(s) => validate(s, x, &format!("{path}.{k}"))?,
                None => match o.get("additionalProperties") {
                    Some(Value::Bool(false)) => return Err(format!("{path}: unknown field {k}")),
                    None | Some(Value::Bool(true)) => {}
                    Some(other) => panic!("{path}: additionalProperties {other} is not implemented"),
                },
            }
        }
    }
    if let Some(shapes) = o.get("anyOf") {
        let errors: Vec<String> = shapes.as_array().unwrap().iter().enumerate().filter_map(|(i, s)| validate(s, v, &format!("{path}|{i}")).err()).collect();
        if errors.len() == shapes.as_array().unwrap().len() {
            return Err(format!("{path}: matches none of the shapes ({})", errors.join("; ")));
        }
    }
    Ok(())
}

/// Every schema node, with its path.
fn walk_schema(schema: &Value, path: &str, f: &mut dyn FnMut(&Value, &str)) {
    f(schema, path);
    if let Some(p) = schema.get("properties").and_then(|p| p.as_object()) {
        for (k, x) in p {
            walk_schema(x, &format!("{path}.{k}"), f);
        }
    }
    if let Some(i) = schema.get("items") {
        walk_schema(i, &format!("{path}[]"), f);
    }
    for (n, x) in schema.get("anyOf").and_then(|a| a.as_array()).into_iter().flatten().enumerate() {
        walk_schema(x, &format!("{path}|{n}"), f);
    }
}

#[test]
fn every_schema_is_a_closed_typed_object_with_valid_defaults() {
    for op in ops::OPS {
        let schema = ops::op_schema(op);
        // the root is a plain object that lists its properties and rejects any other
        assert_eq!(schema["type"], "object", "{}", op.name);
        assert!(schema["properties"].is_object(), "{}", op.name);
        assert_eq!(schema["additionalProperties"], false, "{}: the op rejects unknown fields, so its schema says so", op.name);
        assert!(schema.get("anyOf").is_none(), "{}: the root is a plain object", op.name);
        for (k, p) in schema["properties"].as_object().unwrap() {
            assert!(p.get("description").map(|d| !d.as_str().unwrap_or("").is_empty()).unwrap_or(false), "{}.{k}: no description", op.name);
            assert!(p.get("type").is_some() || p.get("anyOf").is_some(), "{}.{k}: no type", op.name);
        }
        // a wrapped tool's spec is described field by field, and names the doc that defines it
        if let Some(spec) = schema["properties"].get("spec") {
            assert!(spec["description"].as_str().unwrap().contains("docs/"), "{}", op.name);
            let props = spec["properties"].as_object().unwrap_or_else(|| panic!("{}: spec has no properties", op.name));
            assert!(!props.is_empty(), "{}", op.name);
            for (k, p) in props {
                assert!(p.get("description").is_some(), "{}.spec.{k}: no description", op.name);
                assert!(p.get("type").is_some() || p.get("anyOf").is_some(), "{}.spec.{k}: no type", op.name);
            }
        }
        // every default is a value its own schema accepts; every enum is a non-empty closed set
        if op.name == "generate" {
            let p = &schema["properties"];
            assert_eq!((&p["temperature"]["default"], &p["top_p"]["default"], &p["max_tokens"]["default"], &p["stop"]["default"], &p["per_token"]["default"]), (&json!(0.7), &json!(0.9), &json!(128), &json!("eos+end"), &json!(false)));
        }
        if op.name == "bench" {
            let p = &schema["properties"];
            assert_eq!((&p["prompt_tokens"]["default"], &p["new_tokens"]["default"], &p["repeats"]["default"], &p["warmup"]["default"]), (&json!([16]), &json!(256), &json!(3), &json!(1)));
        }
        walk_schema(&schema, op.name, &mut |node, path| {
            validate(node, &json!(null), path).ok();
            if let Some(d) = node.get("default") {
                validate(node, d, path).unwrap_or_else(|e| panic!("default does not validate: {e}"));
            }
            if let Some(e) = node.get("enum") {
                assert!(!e.as_array().unwrap().is_empty(), "{path}: empty enum");
            }
        });
    }
}

/// Equal, numbers compared as the `f32` they may have come from.
fn same_default(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => x == y || (x.as_f64().unwrap() as f32) == (y.as_f64().unwrap() as f32),
        (Value::Array(x), Value::Array(y)) => x.len() == y.len() && x.iter().zip(y).all(|(p, q)| same_default(p, q)),
        (Value::Object(x), Value::Object(y)) => x.len() == y.len() && x.iter().all(|(k, p)| y.get(k).map(|q| same_default(p, q)).unwrap_or(false)),
        _ => a == b,
    }
}

/// The spec schema of an op against the serde type that reads it: every field the type
/// fills in is a property, every default in the schema is the type's, and the type's own
/// serialization validates.
fn spec_matches<T: serde::Serialize + serde::de::DeserializeOwned>(op: &str, minimal: Value, set_by_op: &[&str]) {
    let schema = ops::op_schema(ops::find_op(op).unwrap());
    let spec = &schema["properties"]["spec"];
    let parsed: T = serde_json::from_value(minimal.clone()).unwrap_or_else(|e| panic!("{op}: the minimal spec {minimal} does not parse: {e}"));
    let mut full = serde_json::to_value(parsed).unwrap();
    fn strip_nulls(v: &mut Value) {
        match v {
            Value::Object(o) => {
                o.retain(|_, x| !x.is_null());
                o.values_mut().for_each(strip_nulls);
            }
            Value::Array(a) => a.iter_mut().for_each(strip_nulls),
            _ => {}
        }
    }
    let with_nulls = full.clone();
    strip_nulls(&mut full);
    let props = spec["properties"].as_object().unwrap();
    for (k, v) in with_nulls.as_object().unwrap() {
        if set_by_op.contains(&k.as_str()) {
            assert!(!props.contains_key(k), "{op}: spec.{k} is the op's own argument");
            full.as_object_mut().unwrap().remove(k);
            continue;
        }
        let p = props.get(k).unwrap_or_else(|| panic!("{op}: the type reads spec.{k}, the schema does not list it"));
        let required = spec["required"].as_array().map(|r| r.iter().any(|x| x == k)).unwrap_or(false);
        match p.get("default") {
            // (an f32 default is written the short way: 0.92, not 0.9200000166893005)
            Some(d) => assert!(same_default(d, v), "{op}: spec.{k} default {d} is not the type's {v}"),
            None => assert!(required || v.is_null() || v.is_object() || minimal.get(k).is_some() || p.get("anyOf").is_some() || v.as_array().is_some(), "{op}: spec.{k} has the default {v} in the type and none in the schema"),
        }
    }
    validate(spec, &full, &format!("{op}.spec")).unwrap_or_else(|e| panic!("the type's own serialization does not validate: {e}"));
    // required in the schema = required by the type: the minimal spec lacks nothing, and
    // dropping a required field is a parse error
    for r in spec["required"].as_array().into_iter().flatten() {
        let r = r.as_str().unwrap();
        let mut less = minimal.clone();
        assert!(less.as_object_mut().unwrap().remove(r).is_some(), "{op}: spec.{r} is required by the schema but not part of the minimal spec");
        assert!(serde_json::from_value::<T>(less).is_err(), "{op}: spec.{r} is required by the schema, the type reads a spec without it");
    }
}

#[test]
fn spec_schemas_match_the_library_types() {
    use tachibana::chat::{budget, gates, scenario};
    use tachibana::{bulk, corpus, eval, latent, modeldiff, precision, rl, steer, trace, watch};
    spec_matches::<eval::suite::SuiteSpec>("suite", json!({}), &[]);
    spec_matches::<eval::compare::CompareSpec>("suite_compare", json!({}), &[]);
    spec_matches::<precision::matrix::MatrixSpec>("precision_matrix", json!({}), &[]);
    spec_matches::<precision::whatif::WhatIfSpec>("precision_whatif", json!({}), &[]);
    spec_matches::<precision::kv::KvSpec>("precision_kv", json!({}), &[]);
    spec_matches::<precision::report::PrecisionSpec>("precision_report", json!({}), &[]);
    spec_matches::<bulk::matrix::MatrixSpec>("prompt_matrix", json!({"prompts": []}), &[]);
    spec_matches::<bulk::runner::BulkSpec>("bulk_run", json!({"prompts": {"path": "p.jsonl"}}), &[]);
    spec_matches::<bulk::soft::SoftSpec>("distill_dump", json!({"dataset": {"kind": "builtin"}, "teachers": []}), &[]);
    spec_matches::<modeldiff::DiffSpec>("model_diff", json!({"base": "a", "others": []}), &[]);
    spec_matches::<watch::WatchSpec>("watch", json!({"dirs": [], "ledger": "l.jsonl", "steps": []}), &[]);
    spec_matches::<scenario::RecallSpec>("recall", json!({"cases": []}), &[]);
    spec_matches::<gates::GateSpec>("gates", json!({"source": {"kind": "replies", "replies": []}}), &[]);
    spec_matches::<budget::BudgetSpec>("budget", json!({}), &[]);
    spec_matches::<rl::RlSpec>("rl_rollout", json!({}), &["out_dir"]);
    spec_matches::<rl::RlSpec>("rl_env_open", json!({}), &["out_dir"]);
    spec_matches::<corpus::StageSpec>("corpus_stage", json!({"inputs": [], "registry": "r.json"}), &["out_dir"]);
    spec_matches::<trace::lens::LensSpec>("trace_lens", json!({"tokens": []}), &[]);
    spec_matches::<trace::dla::DlaSpec>("trace_dla", json!({"tokens": []}), &[]);
    spec_matches::<trace::attn::AttnSpec>("trace_attn", json!({"tokens": []}), &[]);
    spec_matches::<trace::patch::PatchSpec>("trace_patch", json!({"clean": [], "corrupt": [], "metric": {"kind": "target_logprob", "token": 1}}), &[]);
    spec_matches::<steer::find::FindSpec>("neuron_find", json!({}), &[]);
    spec_matches::<steer::edit::EditSpec>("neuron_edit", json!({"interventions": []}), &[]);
    spec_matches::<steer::vector::FitSpec>("steer_fit", json!({"site": "embed"}), &[]);
    spec_matches::<steer::vector::ApplySpec>("steer_apply", json!({"scale": 1.0, "prompts": []}), &[]);
    spec_matches::<steer::vector::SweepSpec>("steer_sweep", json!({"scales": [], "prompts": []}), &[]);
    spec_matches::<steer::router::RouterSpec>("moe_router", json!({}), &[]);
    spec_matches::<latent::capture::CaptureSpec>("latent_capture", json!({"sites": [], "positions": "last"}), &[]);
    spec_matches::<latent::stats::StatsSpec>("latent_stats", json!({}), &[]);
    spec_matches::<latent::project::ProjectSpec>("latent_project", json!({"site": "embed"}), &[]);
    spec_matches::<latent::neighbors::NeighborSpec>("latent_neighbors", json!({"space": "embedding", "query": "token", "token": 3}), &[]);
    spec_matches::<latent::direction::DirectionSpec>("latent_direction", json!({"space": "store", "site": "embed", "terms": []}), &[]);
    // every op that takes a spec is in the list above
    let with_spec = ops::OPS.iter().filter(|o| (o.schema)()["properties"].get("spec").is_some()).count();
    assert_eq!(with_spec, 32);
    // the other typed arguments
    let scenario_schema = &ops::op_schema(ops::find_op("scenario").unwrap())["properties"]["scenario"];
    let sc: Value = serde_json::from_str(&std::fs::read_to_string(fixture("chat_lab/scenario_memory.json")).unwrap()).unwrap();
    assert!(sc["steps"].as_array().map(|s| !s.is_empty()).unwrap_or(false));
    validate(scenario_schema, &sc, "scenario.scenario").unwrap();
    let ctx_schema = &ops::op_schema(ops::find_op("rl_env_reset").unwrap())["properties"]["context"];
    validate(ctx_schema, &serde_json::to_value(rl_context()).unwrap(), "rl_env_reset.context").unwrap();
}

/// One op with arguments it accepts. `either` lists arguments of which one must be given
/// (the schema cannot mark them required): dropping the last one left is refused.
/// `spec_either` is the same inside `spec`.
struct Good {
    op: &'static str,
    args: Value,
    either: Vec<Vec<&'static str>>,
    spec_either: Vec<&'static str>,
    /// Spec fields the test must not drop (without `once` the watcher runs until cancelled).
    spec_keep: Vec<&'static str>,
}

fn good(op: &'static str, args: Value) -> Good {
    Good { op, args, either: Vec::new(), spec_either: Vec::new(), spec_keep: Vec::new() }
}

impl Good {
    fn either(mut self, group: &[&'static str]) -> Self {
        self.either.push(group.to_vec());
        self
    }
    fn spec_keep(mut self, names: &[&'static str]) -> Self {
        self.spec_keep.extend(names);
        self
    }
    fn spec_either(mut self, names: &[&'static str]) -> Self {
        self.spec_either.extend(names);
        self
    }
}

/// Known-good arguments for every op, on the tiny root; files go under `dir`.
fn good_arguments(ctx: &Arc<Ctx>, dir: &std::path::Path) -> Vec<Good> {
    let d = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let session = |ctx: &Ctx| {
        let id = ok(ctx, "chat_open", json!({"model": "tiny-dense", "config": {"reply_cap": 8}, "seed": 3}))["session_id"].as_str().unwrap().to_string();
        ok(ctx, "chat_send", json!({"session_id": id, "user": "hello", "scripted_reply": "<mood:smile>hi."}));
        ok(ctx, "chat_send", json!({"session_id": id, "user": "tell me about the wired"}));
        id
    };
    let (chat, to_close, to_flag) = (session(ctx), session(ctx), session(ctx));
    let saved = d("session.json");
    ok(ctx, "chat_save", json!({"session_id": chat, "path": saved}));
    let job = ctx.jobs.submit(ctx, ops::find_op("bench").unwrap(), json!({"models": ["tiny-dense"], "new_tokens": 4, "repeats": 1, "warmup": 0, "seed": 1}));
    wait_done(ctx, &job);
    let suite = ok(ctx, "suite", json!({"models": ["tiny-dense"], "spec": {"threads": 1, "keep_per_doc": true}}));
    std::fs::write(dir.join("prompts.jsonl"), "{\"text\": \"The Wired is\"}\n{\"text\": \"Present day\"}\n").unwrap();
    std::fs::create_dir_all(dir.join("exports")).unwrap();
    copy_model("tiny-dense", &dir.join("exports/tiny-a"));
    let env = ok(ctx, "rl_env_open", json!({"model": "tiny-dense", "spec": {"max_new_tokens": 4}}))["env_id"].as_str().unwrap().to_string();
    let env_to_close = ok(ctx, "rl_env_open", json!({}))["env_id"].as_str().unwrap().to_string();
    let context = serde_json::to_value(rl_context()).unwrap();
    ok(ctx, "rl_env_reset", json!({"env_id": env, "context": context}));
    let store = d("store");
    ok(ctx, "latent_capture", json!({"model": "tiny-dense", "texts": [TEXT_A, TEXT_B], "spec": {"sites": ["embed", "resid_post.0"], "positions": "all"}, "out_dir": store}));
    let vector = ok(ctx, "steer_fit", json!({"model": "tiny-dense", "pos_texts": [TEXT_A], "neg_texts": [TEXT_B], "spec": {"site": "resid_post.0"}}))["report"].clone();
    let ledger = d("ledger");
    let record = ok(ctx, "generate", json!({"model": "tiny-dense", "prompt": "The Wired is", "max_tokens": 4, "seed": 5, "record": true}))["record"].clone();
    let flag_id = ok(ctx, "flag_generation", json!({"generation": record, "label": "good", "ledger": ledger}))["report"]["flag"]["id"].clone();
    let fx = fixture("corpus");
    let memory = json!({"user_name": "Kirt", "entries": [{"kind": "like", "key": "n64", "text": "likes N64", "importance": 7, "valence": 3}]});
    vec![
        good("models", json!({"rescan": true})),
        good("model_info", json!({"model": "tiny-dense"})),
        good("tokenize", json!({"text": "The Wired", "bos": true})).either(&["text", "ids"]),
        good("generate", json!({"model": "tiny-dense", "prompt": "The Wired is", "variant": {"quant": "fp32"}, "temperature": 0.7, "top_p": 0.9, "max_tokens": 4, "seed": 5, "stop": "eos+end", "per_token": true, "chat": false, "record": true})).either(&["model", "models"]),
        good("compare", json!({"a": {"model": "tiny-dense"}, "b": {"model": "tiny-moe", "variant": {"top_k": 2}}, "prompt": "The Wired is", "max_tokens": 4, "seed": 5})).either(&["a", "sides"]).either(&["b", "sides"]),
        good("score", json!({"model": "tiny-dense", "text": TEXT_A, "per_token": true})).either(&["model", "models"]).either(&["text", "file"]),
        good("verify", json!({"models": ["tiny-dense"]})),
        good("eval", json!({"models": ["tiny-dense"], "out_dir": d("eval"), "label": "schema test"})),
        good("bench", json!({"models": ["tiny-dense"], "new_tokens": 4, "repeats": 1, "warmup": 0, "seed": 1, "prompt_tokens": [8]})),
        good("chat_script", json!({"model": "tiny-dense", "steps": [{"user": "hi", "scripted_reply": "<mood:smile>hi."}], "seed": 1})).either(&["steps", "script_path"]),
        good("chat_open", json!({"model": "tiny-dense", "config": {"reply_cap": 8, "kv_mode": "stream", "history": "fit"}, "temperature": 0.7, "seed": 3})),
        good("chat_send", json!({"session_id": chat, "user": "hello again", "scripted_reply": "<mood:smile>hi.", "seed": 4})),
        good("chat_state", json!({"session_id": chat, "include": ["transcript"]})),
        good("chat_edit", json!({"session_id": chat, "op": "set_config", "args": {"reply_cap": 12}})),
        good("chat_close", json!({"session_id": to_close})),
        good("job_status", json!({"job_id": job.id, "wait_ms": 0})),
        good("job_cancel", json!({"job_id": job.id})),
        good("jobs", json!({})),
        good("suite", json!({"models": ["tiny-dense", "tiny-moe"], "spec": {"datasets": [{"kind": "builtin"}], "variants": [{"quant": "fp32"}, {"quant": "n64"}], "mask": "all", "threads": 2, "bootstrap": {"resamples": 50}, "gates": {"qat_ppl_delta_pct": 5.0}}, "parallel_models": 2, "out_dir": d("suite")})),
        good("suite_compare", json!({"a": suite, "b": suite["report"], "spec": {"threshold": 0.02}})),
        good("precision_matrix", json!({"models": ["tiny-dense"], "datasets": [{"kind": "builtin"}], "spec": {"threads": 1, "leave_one_out": false, "bootstrap": {"resamples": 20}}})),
        good("precision_whatif", json!({"models": ["tiny-dense"], "spec": {"threads": 1, "quantizers": ["FP"], "bootstrap": {"resamples": 20}}})),
        good("precision_kv", json!({"models": ["tiny-dense"], "spec": {"threads": 1, "bootstrap": {"resamples": 20}}})),
        good("precision_report", json!({"models": ["tiny-dense"], "spec": {"kv": {"threads": 1, "bootstrap": {"resamples": 20}}, "matrix": null, "whatif": null}})),
        good("prompt_matrix", json!({"models": ["tiny-dense"], "spec": {"prompts": ["The Wired is", {"text": "Present day"}], "max_tokens": 4, "seeds": [1], "sampling": [{"temperature": 0.7, "top_p": 0.9}], "stop": "eos+end"}})),
        good("bulk_run", json!({"models": ["tiny-dense"], "spec": {"prompts": {"path": d("prompts.jsonl")}, "max_tokens": 4, "format": "cells", "workers": 1}, "out_dir": d("bulk")})),
        good("distill_dump", json!({"models": ["tiny-dense"], "spec": {"dataset": {"kind": "builtin"}, "teachers": [{"model": "tiny-dense", "variant": {"quant": "fp32"}}], "k": 4, "temperature": 1.5, "workers": 1}, "out_dir": d("soft")})),
        good("model_diff", json!({"spec": {"base": "tiny-dense", "others": [d("exports/tiny-a")], "top": 5}, "probe_dataset": {"kind": "builtin"}})),
        good("watch", json!({"spec": {"dirs": [d("exports")], "ledger": d("watch.jsonl"), "once": true, "settle_ms": 0, "steps": [{"kind": "verify"}]}})).either(&["spec", "summarize"]).spec_keep(&["once"]),
        good("scenario", json!({"model": "tiny-dense", "variant": {"quant": "n64"}, "scenario": {"name": "hello", "config": {"reply_cap": 8}, "memory": memory, "steps": [{"user": "hi", "scripted_reply": "<mood:smile>hi.", "expect": {"mood": "smile", "visible_contains": ["hi"], "memory": [{"key": "n64"}]}}], "seed": 1}})).either(&["scenario", "scenario_path"]),
        good("recall", json!({"model": "tiny-dense", "spec": {"cases": [{"id": "c", "memory": memory, "question": "what do i like?", "expect_any": ["n64"]}], "config": {"reply_cap": 8}, "seed": 1}})),
        good("gates", json!({"spec": {"source": {"kind": "replies", "replies": ["<mood:smile>hello there."]}, "tag_syntax_min_pct": 50.0}})),
        good("budget", json!({"model": "tiny-dense", "spec": {"turns": 1, "kv_modes": ["stream"], "card_modes": ["compact"], "config": {"reply_cap": 8}}})),
        good("chat_save", json!({"session_id": chat, "path": d("again.json"), "note": "schema test"})),
        good("chat_load", json!({"path": saved, "model": "tiny-dense", "seed": 3})),
        good("rl_rollout", json!({"policies": [{"model": "tiny-dense"}], "judges": [{"model": "tiny-moe", "variant": {"quant": "fp32"}}], "contexts": [context], "spec": {"samples": 2, "max_new_tokens": 4, "workers": 1, "pairs": {"strategy": "best_vs_worst"}, "reward": {"weights": {"judge": 0.5}}}})).either(&["contexts", "contexts_path"]),
        good("rl_env_open", json!({"model": "tiny-dense", "variant": {"quant": "n64"}, "judges": [{"model": "tiny-moe"}], "spec": {"max_new_tokens": 4}})),
        good("rl_env_reset", json!({"env_id": env, "context": context})).either(&["context", "record"]),
        good("rl_env_step", json!({"env_id": env, "action": {"type": "reply", "text": "<mood:smile>i know. <mem:like:n64=likes N64>"}})),
        good("rl_env_close", json!({"env_id": env_to_close})),
        good("corpus_stage", json!({"spec": {"inputs": [{"path": fx.join("mixed.jsonl").to_str().unwrap()}], "registry": fx.join("registry.json").to_str().unwrap(), "dry_run": true, "route": {"mode": "declared_then_auto"}, "split": {"val_fraction": 0.1}}})).spec_either(&["dry_run"]),
        good("probe_sites", json!({"model": "tiny-dense"})),
        good("trace_lens", json!({"model": "tiny-dense", "text": TEXT_A, "spec": {"k": 3, "quant": {"emb": true}}})).either(&["text"]),
        good("trace_dla", json!({"model": "tiny-dense", "text": TEXT_A, "spec": {"split_anchor": false}})).either(&["text"]),
        good("trace_attn", json!({"model": "tiny-dense", "text": TEXT_A, "spec": {"layers": [0], "include_patterns": false}})).either(&["text"]),
        good("trace_patch", json!({"model": "tiny-dense", "clean_text": TEXT_A, "corrupt_text": TEXT_A, "spec": {"metric": {"kind": "target_logprob", "token": 40}, "threads": 1, "top": 3}})).either(&["clean_text"]).either(&["corrupt_text"]),
        good("neuron_find", json!({"model": "tiny-dense", "texts": [TEXT_A], "contrast_texts": [TEXT_B], "spec": {"quant": "fp32", "selector": {"kind": "all"}, "top_units": 4}})).either(&["texts", "docs", "datasets"]),
        good("neuron_edit", json!({"model": "tiny-dense", "doc_texts": [TEXT_A], "prompt_texts": [TEXT_A], "spec": {"interventions": [{"kind": "ablate", "layer": 0, "indices": [0, 1]}], "quants": ["fp32"], "bootstrap": {"resamples": 20}, "generate": {"max_tokens": 4}}})),
        good("steer_fit", json!({"model": "tiny-dense", "pos_texts": [TEXT_A], "neg_texts": [TEXT_B], "spec": {"site": "resid_post.0", "positions": {"kind": "last"}}, "out_path": d("vector.json")})).either(&["pos_texts", "pos_docs"]).either(&["neg_texts", "neg_docs"]),
        good("steer_apply", json!({"model": "tiny-dense", "vector": vector, "prompt_texts": [TEXT_A], "spec": {"scale": 2.0, "quants": ["fp32"], "generate": {"max_tokens": 4}}})).either(&["vector", "vector_path"]).either(&["prompt_texts"]),
        good("steer_sweep", json!({"model": "tiny-dense", "vector": vector, "prompt_texts": [TEXT_A], "spec": {"scales": [0.0, 2.0], "quants": ["fp32"], "generate": {"max_tokens": 4}}})).either(&["vector", "vector_path"]).either(&["prompt_texts"]),
        good("moe_router", json!({"model": "tiny-moe", "texts": [TEXT_A], "spec": {"quant": "fp32", "gears": [1, 2]}})).either(&["texts", "docs", "datasets"]),
        good("latent_capture", json!({"model": "tiny-dense", "texts": [TEXT_A], "spec": {"sites": ["embed"], "positions": {"stride": {"n": 2}}, "threads": 1}, "out_dir": d("store2")})),
        good("latent_stats", json!({"store": store, "spec": {"cosine_sample": 8}})),
        good("latent_project", json!({"store": store, "spec": {"site": "resid_post.0", "components": 2, "points": 4}})),
        good("latent_neighbors", json!({"model": "tiny-dense", "spec": {"space": "embedding", "query": "token", "token": 5, "k": 3, "metric": "cosine"}})).either(&["model"]).spec_either(&["token"]),
        good("latent_direction", json!({"model": "tiny-dense", "store": store, "spec": {"space": "store", "site": "resid_post.0", "terms": [{"term": "row", "row": 1}, {"term": "mean", "weight": -1.0}], "k": 2}})).either(&["store"]).spec_either(&["site"]),
        good("chat_flag", json!({"session_id": to_flag, "scope": "reply", "label": "bad", "tags": ["loop"], "note": "n", "rating": 2, "corrected_reply": "<mood:idle>ok.", "ledger": ledger})).either(&["session_id", "session", "session_file"]),
        good("flag_generation", json!({"generation": record, "label": "good", "tags": "kept", "rating": 4, "ledger": ledger})),
        good("flag_arena", json!({"slots": [record, record], "winner": 0, "tags": ["picked"], "note": "n", "ledger": ledger})),
        good("flags_list", json!({"ledger": ledger, "kind": "generation", "label": "good"})),
        good("flags_get", json!({"ledger": ledger, "id": flag_id})),
        good("flags_export", json!({"ledger": ledger, "out_dir": d("export"), "reward_temperature": 2.0})),
        good("resources", json!({})),
        good("resources_policy", json!({"scope": "session", "policy": "clear"})),
        good("resources_preflight", json!({"op": "generate", "arguments": {"model": "tiny-dense", "prompt": "x"}})),
        good("models_loaded", json!({})),
        good("model_unload", json!({"model": "tiny-moe"})).either(&["model", "all"]),
        good("adapter_load", json!({"path": format!("{}/tests/fixtures/lora/tiny__tiny-l1.fp32.lnlr", env!("CARGO_MANIFEST_DIR")), "model": "tiny-dense"})),
        good("adapters", json!({"model": "tiny-dense"})),
        good("adapter_route", json!({"prompt": "tell me about the wired", "affinity": 0, "wired_sync": 50, "session_id": chat, "model": "tiny-dense"})),
        good("adapter_unload", json!({"path": format!("{}/tests/fixtures/lora/tiny__tiny-l1.fp32.lnlr", env!("CARGO_MANIFEST_DIR"))})).either(&["path", "all"]),
        // (null clears a session value: the context stays on its built-in settings for the other rows)
        good("settings_get", json!({})),
        good("settings_set", json!({"values": {"sampling.max_tokens": null}, "scope": "session"})),
        good("settings_write", json!({"path": d("settings.json"), "values": {"sampling.temperature": 0.2}, "profile": "ci", "from": "effective"})),
    ]
}

/// A value the schema of one property rejects.
fn wrong_typed(schema: &Value) -> Option<Value> {
    [json!(true), json!(-7.5), json!("no such value"), json!([[true]]), json!({"no_such_field": {}})].into_iter().find(|v| validate(schema, v, "").is_err())
}

#[test]
fn known_good_arguments_validate_and_required_matches_what_each_op_refuses() {
    let ctx = roomy();
    let dir = tmp("schemas");
    let table = good_arguments(&ctx, &dir);
    let names: Vec<&str> = table.iter().map(|g| g.op).collect();
    for op in ops::OPS {
        assert_eq!(names.iter().filter(|n| **n == op.name).count(), 1, "{}: exactly one known-good argument object", op.name);
    }
    assert_eq!(names.len(), ops::OPS.len());
    for g in &table {
        let name = g.op;
        let schema = ops::op_schema(ops::find_op(name).unwrap());
        let args = g.args.as_object().unwrap();
        // the known-good arguments validate, and the op takes them
        validate(&schema, &g.args, name).unwrap_or_else(|e| panic!("known-good arguments do not validate: {e}\n{}", g.args));
        call(&ctx, name, g.args.clone()).unwrap_or_else(|e| panic!("{name}: the known-good arguments were refused: {e:#}"));
        // an unknown field is caught by the schema and by the op
        let mut unknown = g.args.clone();
        unknown["no_such_field"] = json!(1);
        assert!(validate(&schema, &unknown, name).is_err(), "{name}: the schema lets an unknown field through");
        assert!(ops::is_bad_args(&call(&ctx, name, unknown).unwrap_err()), "{name}: the op takes an unknown field");
        // a wrong type is caught, for every argument given
        for k in args.keys() {
            let bad = wrong_typed(&schema["properties"][k]).unwrap_or_else(|| panic!("{name}.{k}: the schema accepts any value"));
            let mut wrong = g.args.clone();
            wrong[k] = bad;
            assert!(validate(&schema, &wrong, name).is_err(), "{name}.{k}: a wrong type validates");
        }
        // required: exactly the arguments the op refuses to run without
        let required: Vec<&str> = schema["required"].as_array().map(|r| r.iter().filter_map(|x| x.as_str()).collect()).unwrap_or_default();
        for r in &required {
            assert!(args.contains_key(*r), "{name}: required {r} is missing from the known-good arguments");
        }
        for k in args.keys() {
            let mut less = g.args.clone();
            less.as_object_mut().unwrap().remove(k);
            let last_of_a_group = g.either.iter().any(|group| group.contains(&k.as_str()) && !group.iter().any(|m| m != k && args.contains_key(*m)));
            let r = call(&ctx, name, less);
            if required.contains(&k.as_str()) {
                assert!(validate(&schema, &{ let mut l = g.args.clone(); l.as_object_mut().unwrap().remove(k); l }, name).is_err());
                let e = r.err().unwrap_or_else(|| panic!("{name}: {k} is required by the schema, but the op ran without it"));
                assert!(ops::is_bad_args(&e), "{name} without {k}: {e:#}");
            } else if last_of_a_group {
                let e = r.err().unwrap_or_else(|| panic!("{name}: ran without any of {:?}", g.either));
                assert!(ops::is_bad_args(&e), "{name} without {k}: {e:#}");
            } else if let Err(e) = r {
                // (a run directory that now holds another run is not a usage error)
                assert!(!ops::is_bad_args(&e), "{name}: {k} is optional in the schema, but the op refused to run without it: {e:#}");
            }
        }
        // the same inside `spec`
        let (Some(spec), Some(spec_schema)) = (args.get("spec").and_then(|s| s.as_object()), schema["properties"].get("spec")) else { continue };
        let spec_required: Vec<&str> = spec_schema["required"].as_array().map(|r| r.iter().filter_map(|x| x.as_str()).collect()).unwrap_or_default();
        for k in spec.keys().filter(|k| !g.spec_keep.contains(&k.as_str())) {
            let mut less = g.args.clone();
            less["spec"].as_object_mut().unwrap().remove(k);
            let r = call(&ctx, name, less.clone());
            if spec_required.contains(&k.as_str()) {
                assert!(validate(&schema, &less, name).is_err(), "{name}: spec.{k} is required, but the schema validates without it");
                let e = r.err().unwrap_or_else(|| panic!("{name}: spec.{k} is required by the schema, but the op ran without it"));
                assert!(ops::is_bad_args(&e), "{name} without spec.{k}: {e:#}");
            } else if g.spec_either.contains(&k.as_str()) {
                assert!(ops::is_bad_args(&r.err().unwrap_or_else(|| panic!("{name}: ran without spec.{k}"))));
            } else if let Err(e) = r {
                assert!(!ops::is_bad_args(&e), "{name}: spec.{k} is optional in the schema, but the op refused to run without it: {e:#}");
            }
            let bad = wrong_typed(&spec_schema["properties"][k]).unwrap_or_else(|| panic!("{name}.spec.{k}: the schema accepts any value"));
            let mut wrong = g.args.clone();
            wrong["spec"][k] = bad;
            assert!(validate(&schema, &wrong, name).is_err(), "{name}.spec.{k}: a wrong type validates");
        }
        // and what the schema requires of a spec is exactly what the op needs of it
        for r in &spec_required {
            assert!(spec.contains_key(*r), "{name}: required spec.{r} is missing from the known-good arguments");
        }
    }
    assert!(!root().join("flags").exists() && !root().join("reports").exists(), "something was written under the models root");
    let _ = std::fs::remove_dir_all(&dir);
}
