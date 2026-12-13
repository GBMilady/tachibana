//! The bus: one way to call and one stream of events, the same through every door.
//!
//! Hermetic: every door opens `tests/fixtures/root_tiny` on built-in settings; the spawned
//! binary gets a `HOME` of its own; files are written only under each door's temporary
//! directory. The ring, the gap, topics, pacing and the manual clock are unit tests of
//! `src/bus.rs`; here are the tests that need a context and a second process.

mod common;

use common::doors::{self, scrub, scrub_events, settle, Bare, Door, InProcess, Mcp, Outcome, Through};
use common::rows::{self, Good};
use serde_json::{json, Value};
use std::time::{Duration, Instant};
use tachibana::bus::{self, Caller, Event};
use tachibana::ops::{self, Ctx, JobCtl, OpKind};

fn same(a: &Value, b: &Value, what: &str) {
    if let Some(d) = doors::first_diff(a, b, "") {
        panic!("{what}: {d}");
    }
}

/// The scrubbed outcome of a door's call.
fn clean(door: &dyn Door, out: &Outcome) -> Value {
    scrub(&out.to_json(), door.dir(), &door.client())
}

// ---- every op, every door ----------------------------------------------------------------------

/// Ops whose answer is compared between the doors but not with `ops::run_op`, and why. The
/// list is the whole of what "identical" leaves out; nothing is scrubbed to make an op fit.
const DOOR_ONLY: &[(&str, &str)] = &[
    ("jobs", "a door queues a job op on the job manager and ops::run_op runs it inline (as the CLI does), so the job list of a bare context holds only the jobs submitted to it directly"),
    ("audit_log", "audit entries are recorded at the bus door (Call::run), so bare ops::run_op calls are not logged"),
];

/// For each known-good argument row (one per op): equal results from every door and from
/// `ops::run_op`. Each side replays the same setup and the same rows, in order, on its own
/// equal context. An op that is still pending is skipped by name; that it says so through
/// every door is `a_pending_op_says_so_through_every_door`.
#[test]
fn every_op_answers_the_same_through_every_door() {
    let mut doors = doors::all("parity");
    let mut bare = Bare::open("parity");
    let tables: Vec<Vec<Good>> = doors.iter_mut().map(|d| {
        let dir = d.dir().to_path_buf();
        rows::good_arguments(&mut Through(d.as_mut()), &dir)
    }).collect();
    let bare_dir = bare.dir().to_path_buf();
    let bare_table = rows::good_arguments(&mut bare, &bare_dir);
    let (mut compared, mut skipped, mut door_only) = (Vec::new(), Vec::new(), Vec::new());
    for (i, row) in bare_table.iter().enumerate() {
        let op = row.op;
        let def = ops::find_op(op).unwrap_or_else(|| panic!("a row for {op}, which is not an op"));
        // the same row through each door (a job is waited for), and bare
        let outs: Vec<Outcome> = doors.iter_mut().zip(&tables).map(|(d, t)| {
            assert_eq!(t[i].op, op, "the tables are the same rows in the same order");
            settle(d.as_mut(), op, t[i].args.clone())
        }).collect();
        let bare_out = bare.call(op, row.args.clone());
        if bare_out.is_pending() {
            for (d, o) in doors.iter().zip(&outs) {
                assert!(o.is_pending(), "{op} is pending on a bare context and not through {}: {o:?}", d.name());
            }
            skipped.push(op);
            continue;
        }
        // a job's `progress` is a readout of the last step a worker reported; with workers
        // in parallel, which one that was is a matter of scheduling
        let answer = |d: &dyn Door, o: &Outcome| {
            let mut v = clean(d, o);
            if def.kind == OpKind::Job {
                if let Some(status) = v.get_mut("ok").and_then(|s| s.as_object_mut()) {
                    status.remove("progress");
                }
            }
            v
        };
        let may_refuse = rows::BY_PERMISSION.contains(&op);
        for (d, o) in doors.iter().zip(&outs) {
            assert!(o.is_ok() || (may_refuse && !o.is_pending()), "{op} through {}: {o:?}", d.name());
        }
        assert!(bare_out.is_ok() || may_refuse, "{op} bare: {bare_out:?}");
        // door against door: the whole answer (for a job, the finished job_status). The
        // settings ops answer for the caller: between doors of the same standing
        let by_standing = rows::BY_STANDING.contains(&op);
        for (i, (d, o)) in doors.iter().zip(&outs).enumerate() {
            for (e, p) in doors.iter().zip(&outs).skip(i + 1).filter(|(e, _)| !by_standing || e.standing() == d.standing()) {
                same(&answer(d.as_ref(), o), &answer(e.as_ref(), p), &format!("{op}: {} and {} answer differently", d.name(), e.name()));
            }
        }
        // a door against no door: the op's result (a job's is inside its status).
        // ops::run_op has the standing of a headless caller
        let bare_clean = scrub(&bare_out.to_json(), bare.dir(), doors::BARE_CLIENT);
        for (d, o) in doors.iter().zip(&outs).filter(|(d, _)| !by_standing || d.standing() == "headless") {
            let through = match (def.kind, o) {
                (OpKind::Job, Outcome::Ok(status)) => {
                    assert_eq!(status["state"], "done", "{op}: {status}");
                    Outcome::Ok(status["result"].clone())
                }
                (_, o) => o.clone(),
            };
            match DOOR_ONLY.iter().find(|(name, _)| *name == op) {
                Some((_, why)) => {
                    let note = format!("{op}: {why}");
                    if !door_only.contains(&note) {
                        door_only.push(note);
                    }
                }
                None => same(&clean(d.as_ref(), &through), &bare_clean, &format!("{op}: {} and ops::run_op answer differently", d.name())),
            }
        }
        compared.push(op);
    }
    // every op that works was compared: none fell through for want of a row
    for def in ops::OPS {
        if !compared.contains(&def.name) && !skipped.contains(&def.name) {
            assert!(doors::is_pending(doors[0].as_mut(), def.name), "{} works and has no known-good row (tests/common/rows*.rs)", def.name);
            skipped.push(def.name);
        }
    }
    for op in &skipped {
        common::skip_pending(format!("{op} has no body yet"));
    }
    println!("every_op_answers_the_same_through_every_door: {} ops compared through {} doors and ops::run_op, {} pending and skipped", compared.len(), doors.len(), skipped.len());
    assert_eq!(compared.len() + skipped.len(), ops::OPS.len());
    assert!(compared.len() >= 76, "{} ops compared", compared.len());
    assert_eq!(door_only.len(), DOOR_ONLY.len(), "{door_only:?}");
    // nothing was written under the fixtures, and no door left its directory
    assert!(!doors::root().join("flags").exists() && !doors::root().join("reports").exists(), "something was written under the models root");
}

/// The ops whose bodies are not written yet, by package. Empty when B1 to B4 are merged:
/// then this test is switched on, and it stays on.
#[test]
fn no_op_is_pending() {
    let mut door = InProcess::open("pending");
    let pending: Vec<String> = ops::OPS.iter().filter_map(|o| door.call(o.name, json!({"no_such_argument": 1})).pending_package().map(|p| format!("{} ({p})", o.name))).collect();
    assert!(pending.is_empty(), "{} operations are still pending: {}", pending.len(), pending.join(", "));
}

/// A pending op is honest: the same clear error through every door and from `ops::run_op`,
/// naming the op and its package, whatever the arguments; it is listed like any op, and
/// nothing is started or written for it.
#[test]
fn a_pending_op_says_so_through_every_door() {
    let mut doors = doors::all("pending-ops");
    let bare = Bare::open("pending-ops");
    let mut pending = Vec::new();
    for def in ops::OPS {
        let probe = json!({"no_such_argument": 1});
        let Some(package) = bare.call(def.name, probe.clone()).pending_package() else { continue };
        pending.push(def.name);
        let want = Outcome::Failed(format!("{}: not implemented yet (package {package})", def.name));
        for args in [probe.clone(), json!({})] {
            assert_eq!(bare.call(def.name, args.clone()), want);
            for d in doors.iter_mut() {
                assert_eq!(d.call(def.name, args.clone()), want, "{} through {}", def.name, d.name());
            }
        }
        assert!(matches!(package.as_str(), "B1" | "B2" | "B3" | "B4"), "{}: {package}", def.name);
    }
    // the fifteen that came with the bus, less those whose package has landed; `events` never was
    let new = ["settings_profile", "prompts", "run_plan", "run_start", "run_retune", "run_stop", "run_state", "run_flag", "run_close", "describe", "result_view", "form_save", "form_load", "fs_list"];
    for op in &pending {
        assert!(new.contains(op), "{op} was an operation before the bus and may not be pending");
    }
    // a pending call is a call like any other on the stream: started, then finished with the error
    if let Some(op) = pending.first() {
        let d = doors[0].as_mut();
        let id = d.begin(op, json!({}));
        assert!(d.end(&id).is_pending());
        let events = d.events(&[&bus::call_topic(&id)], &|e| e.kind == "finished");
        assert_eq!(events.iter().map(|e| e.kind).collect::<Vec<_>>(), ["started", "finished"]);
        assert_eq!(events[1].data["error"]["kind"], "failed");
        assert!(events[1].data["error"]["message"].as_str().unwrap().contains(ops::PENDING_MARK));
    }
}

// ---- the stream ------------------------------------------------------------------------------------

fn kinds(events: &[Event]) -> Vec<&'static str> {
    events.iter().map(|e| e.kind).collect()
}

/// The events of one call, without the topic (the call id is the door's own).
fn call_events(door: &mut dyn Door, op: &str, arguments: Value) -> (Outcome, Vec<Value>) {
    let id = door.begin(op, arguments);
    let out = door.end(&id);
    let events = door.events(&[&bus::call_topic(&id)], &|e| e.kind == "finished");
    for e in &events {
        assert_eq!(e.topic, bus::call_topic(&id));
    }
    let (dir, client) = (door.dir().to_path_buf(), door.client());
    (out, events.iter().map(|e| scrub(&json!({"kind": e.kind, "data": e.data}), &dir, &client)).collect())
}

/// A sync call publishes on `call:<call_id>`, the same events in the same order
/// through every door: `started`, `loading` for a model that is not loaded yet, `item` and
/// `progress` for every token `generate` streams, `finished`.
#[test]
fn a_call_streams_the_same_events_through_every_door() {
    let args = json!({"model": "tiny-dense", "prompt": "The Wired is", "max_tokens": 6, "seed": 5, "per_token": true});
    let mut all: Vec<(String, Value, Vec<Value>)> = Vec::new();
    for mut d in doors::all("call-stream") {
        let (out, events) = call_events(d.as_mut(), "generate", args.clone());
        let result = out.ok("generate");
        let kinds: Vec<&str> = events.iter().map(|e| e["kind"].as_str().unwrap()).collect();
        let n = result["generated"].as_u64().unwrap() as usize;
        assert!(n > 0);
        assert_eq!((kinds[0], kinds[1], kinds[kinds.len() - 1]), ("started", "loading", "finished"), "{}: {kinds:?}", d.name());
        assert_eq!(events[0]["data"], json!({"op": "generate", "client": "<client>"}));
        assert_eq!(events[1]["data"], json!({"model_id": "tiny-dense"}));
        assert_eq!(events.last().unwrap()["data"], json!({"ok": true}));
        // the items are the tokens of the result, in order, each followed by its progress
        let items: Vec<&Value> = events.iter().filter(|e| e["kind"] == "item").map(|e| &e["data"]).collect();
        assert_eq!(items.len(), n, "{}", d.name());
        for (item, token) in items.iter().zip(result["tokens"].as_array().unwrap()) {
            assert_eq!((&item["id"], &item["piece"], &item["logprob"]), (&token["id"], &token["piece"], &token["logprob"]), "{}", d.name());
        }
        assert_eq!(kinds.iter().filter(|k| **k == "progress").count(), n, "{}", d.name());
        assert_eq!(kinds.len(), 3 + 2 * n, "{}: {kinds:?}", d.name());
        // a second call finds the model loaded: the same stream without `loading`
        let (_, again) = call_events(d.as_mut(), "generate", args.clone());
        let mut without: Vec<Value> = events.clone();
        without.remove(1);
        assert_eq!(again, without, "{}", d.name());
        // a call that fails says how
        let (bad, failed) = call_events(d.as_mut(), "generate", json!({"model": "nope", "prompt": "x"}));
        assert!(matches!(bad, Outcome::BadArgs(_)), "{bad:?}");
        assert_eq!(failed.iter().map(|e| e["kind"].as_str().unwrap()).collect::<Vec<_>>(), ["started", "finished"]);
        assert_eq!((&failed[1]["data"]["ok"], &failed[1]["data"]["error"]["kind"]), (&json!(false), &json!("bad_args")));
        assert!(failed[1]["data"]["error"]["message"].as_str().unwrap().contains("no model"));
        all.push((d.name().to_string(), scrub(&result, d.dir(), &d.client()), events));
    }
    for (name, result, events) in &all[1..] {
        same(result, &all[0].1, &format!("generate through {name} and {}", all[0].0));
        assert_eq!(events, &all[0].2, "{name} and {}", all[0].0);
    }
}

/// A job publishes on `job:<job_id>`: its states in order, its progress, and every
/// finished row as `partial {index, item}`, the same through every door; the call that
/// queued it publishes `started` and `finished` on its own topic.
#[test]
fn a_job_pushes_its_state_progress_and_rows_through_every_door() {
    let mut all: Vec<(String, Vec<Value>)> = Vec::new();
    for mut d in doors::all("job-stream") {
        let out_dir = d.dir().join("eval").to_str().unwrap().to_string();
        let id = d.begin("eval", json!({"models": ["tiny-dense"], "out_dir": out_dir, "wait_ms": 25000}));
        let status = d.end(&id).ok("eval");
        let job_id = status["job_id"].as_str().unwrap().to_string();
        let topic = bus::job_topic(&job_id);
        let events = d.events(&[&topic], &|e| e.kind == "state" && matches!(e.data["state"].as_str(), Some("done" | "failed" | "cancelled")));
        let states: Vec<&str> = events.iter().filter(|e| e.kind == "state").map(|e| e.data["state"].as_str().unwrap()).collect();
        assert_eq!(states.first(), Some(&"queued"), "{}", d.name());
        assert_eq!(&states[states.len() - 2..], ["running", "done"], "{}: {states:?}", d.name());
        // every row of the result arrived as a partial, in order, before `done`
        let done = settle(d.as_mut(), "job_status", json!({"job_id": job_id})).ok("job_status");
        let rows = done["result"]["report"]["results"].as_array().expect("the eval report has rows").clone();
        let partials: Vec<&Event> = events.iter().filter(|e| e.kind == "partial").collect();
        assert_eq!(partials.len(), rows.len(), "{}", d.name());
        for (i, (p, row)) in partials.iter().zip(&rows).enumerate() {
            assert_eq!(p.data["index"], i);
            assert_eq!(p.data["item"], *row, "{}: partial {i} is the row of the result", d.name());
        }
        let progress: Vec<&Event> = events.iter().filter(|e| e.kind == "progress").collect();
        assert!(!progress.is_empty() && progress.iter().all(|e| e.data["total"].is_u64() && e.data["label"].is_string()), "{}", d.name());
        // the call itself: started, finished (the job's work is not the call's)
        let call = d.events(&[&bus::call_topic(&id)], &|e| e.kind == "finished");
        assert_eq!(kinds(&call), ["started", "finished"], "{}", d.name());
        // the stream of a job that waited for nothing is the same everywhere
        let comparable: Vec<Value> = scrub_events(&events, d.dir(), &d.client()).into_iter().filter(|e| e["data"].get("waiting_on").is_none()).collect();
        all.push((d.name().to_string(), comparable));
    }
    for (name, events) in &all[1..] {
        assert_eq!(events, &all[0].1, "{name} and {}", all[0].0);
    }
}

/// What a list of jobs and an eval table show while a job runs is on its stream: how long
/// it has run (`elapsed_s` on `running`, on every `progress` and `partial`, and on the
/// state it ends in), and beside every row of an eval the row a list marks so far
/// (`best`), by the rule of the result's own `best`. The first `queued` is as it was.
#[test]
fn a_job_says_how_long_it_ran_and_which_row_is_best_so_far() {
    for mut d in doors::all("job-best") {
        let out_dir = d.dir().join("eval").to_str().unwrap().to_string();
        let id = d.begin("eval", json!({"models": ["tiny-dense", "tiny-moe"], "out_dir": out_dir, "wait_ms": 25000}));
        let status = d.end(&id).ok("eval");
        let job_id = status["job_id"].as_str().unwrap().to_string();
        let events = d.events(&[&bus::job_topic(&job_id)], &|e| e.kind == "state" && matches!(e.data["state"].as_str(), Some("done" | "failed" | "cancelled")));
        assert_eq!(events[0].data, json!({"state": "queued"}), "{}", d.name());
        for e in events.iter().skip(1).filter(|e| matches!(e.kind, "state" | "progress" | "partial")) {
            assert!(e.data["elapsed_s"].as_f64().map(|s| s >= 0.0).unwrap_or(false), "{}: {} {}", d.name(), e.kind, e.data);
        }
        let partials: Vec<&Event> = events.iter().filter(|e| e.kind == "partial").collect();
        assert!(partials.len() >= 4, "{}: two models, FP32 and N64 each", d.name());
        let mut rows: Vec<&Value> = Vec::new();
        for p in &partials {
            rows.push(&p.data["item"]);
            // the first row with the lowest cross-entropy among those that did not run in FP32
            let mut best: Option<usize> = None;
            for (i, r) in rows.iter().enumerate() {
                if r["quant"] != "FP32" && best.map(|b| r["ce"].as_f64() < rows[b]["ce"].as_f64()).unwrap_or(true) {
                    best = Some(i);
                }
            }
            let want = best.map(|i| json!({"n64_ce": i})).unwrap_or_else(|| json!({}));
            assert_eq!(p.data["best"], want, "{}: after {} rows", d.name(), rows.len());
        }
        assert_eq!(partials[0].data["best"], json!({}), "{}: the first row ran in FP32, nothing is marked yet", d.name());
        // one model at a time: the rows arrive in the order of the result, and the last
        // word of the stream is the result's
        let done = settle(d.as_mut(), "job_status", json!({"job_id": job_id})).ok("job_status");
        assert_eq!(partials.last().unwrap().data["best"], done["result"]["best"], "{}", d.name());
        assert!(done.get("best").is_none(), "{}: a finished job has its result, not rows so far", d.name());
    }
}

/// What an op says beside its rows is kept with them: the status of a job that still
/// runs has it beside `partial`, as its `partial` events have it beside `item`.
#[test]
fn what_is_said_beside_a_row_is_the_latest() {
    let ctl = JobCtl::new("beside");
    ctl.partial(&json!({"ce": 2.0}));
    assert!(ctl.snapshot().beside.is_empty());
    ctl.partial_with(&json!({"ce": 1.0}), |rows| json!({"rows": rows.len()}));
    ctl.partial_with(&json!({"ce": 3.0}), |rows| json!({"rows": rows.len(), "last": rows[rows.len() - 1]["ce"]}));
    let p = ctl.snapshot();
    assert_eq!((p.partial.len(), Value::Object(p.beside)), (3, json!({"rows": 3, "last": 3.0})));
}

/// `events` over MCP: `after` left out is from now; a cursor goes on where the answer
/// before stopped; `limit` fills an answer; topics match by prefix; a long poll returns as
/// soon as there is something; and reading the stream writes nothing to it.
#[test]
fn events_work_over_mcp() {
    // (the memory guard off by its documented variable: nothing here is about what is free)
    let mut d = Mcp::start("events", &[], &[("TACHIBANA_MEM_GUARD", "off")]);
    let ev = |d: &mut Mcp, a: Value| d.call("events", a).ok("events");
    let start = ev(&mut d, json!({}));
    assert_eq!((start["events"].as_array().unwrap().len(), start["cursor"].as_u64()), (0, Some(0)));
    assert_eq!(start["schema"], "lain-eval/events/v1");
    assert!(start.get("gap").is_none());
    // two calls: four events
    d.call("tokenize", json!({"text": "The Wired"})).ok("tokenize");
    d.call("tokenize", json!({"ids": [1, 2]})).ok("tokenize");
    let all = ev(&mut d, json!({"after": 0}));
    let events = all["events"].as_array().unwrap();
    assert_eq!(events.iter().map(|e| e["kind"].as_str().unwrap()).collect::<Vec<_>>(), ["started", "finished", "started", "finished"], "polls of events are not on the stream: {all}");
    assert_eq!(events.iter().map(|e| e["seq"].as_u64().unwrap()).collect::<Vec<_>>(), [1, 2, 3, 4]);
    assert_eq!(all["cursor"], 4);
    for e in events {
        assert!(e["topic"].as_str().unwrap().starts_with("call:") && e["at_ms"].is_u64() && e["data"].is_object(), "{e}");
        assert!(Event::from_json(e).is_some());
    }
    assert_eq!(events[0]["data"], json!({"op": "tokenize", "client": bus::MCP_CLIENT}));
    // limit, then on from the cursor
    let first = ev(&mut d, json!({"after": 0, "limit": 3}));
    assert_eq!((first["events"].as_array().unwrap().len(), first["cursor"].as_u64()), (3, Some(3)));
    let rest = ev(&mut d, json!({"after": first["cursor"]}));
    assert_eq!(rest["events"].as_array().unwrap().iter().map(|e| e["seq"].as_u64().unwrap()).collect::<Vec<_>>(), [4]);
    // from now: nothing of the past, and the cursor to go on from
    let now = ev(&mut d, json!({}));
    assert_eq!((now["events"].as_array().unwrap().len(), now["cursor"].as_u64()), (0, Some(4)));
    // topics by prefix; the cursor moves past what was not wanted
    let topic = events[2]["topic"].as_str().unwrap();
    let one = ev(&mut d, json!({"after": 0, "topics": [topic]}));
    assert_eq!(one["events"].as_array().unwrap().len(), 2);
    let none = ev(&mut d, json!({"after": 0, "topics": ["job:", "run:"]}));
    assert_eq!((none["events"].as_array().unwrap().len(), none["cursor"].as_u64()), (0, Some(4)));
    // a long poll with nothing to say waits its time out
    let t0 = Instant::now();
    let quiet = ev(&mut d, json!({"after": 4, "wait_ms": 300}));
    assert!(t0.elapsed() >= Duration::from_millis(300) && quiet["events"].as_array().unwrap().is_empty());
    // and one with something to wait for returns when it comes
    let poll = d.begin("events", json!({"after": 4, "topics": ["job:"], "wait_ms": 25000}));
    let t0 = Instant::now();
    let job = d.call("bench", json!({"models": ["tiny-dense"], "new_tokens": 4, "repeats": 1, "warmup": 0, "seed": 1})).ok("bench");
    let got = d.end(&poll).ok("events long poll");
    assert!(t0.elapsed() < Duration::from_secs(20), "the long poll returned on the first job event");
    let first = &got["events"][0];
    assert_eq!((first["topic"].as_str(), first["kind"].as_str(), &first["data"]), (Some(bus::job_topic(job["job_id"].as_str().unwrap()).as_str()), Some("state"), &json!({"state": "queued"})));
    // wrong arguments are usage errors
    for bad in [json!({"limit": 0}), json!({"limit": 1001}), json!({"wait_ms": 25001}), json!({"after": -1}), json!({"topics": "run:"}), json!({"since": 3})] {
        assert!(matches!(d.call("events", bad.clone()), Outcome::BadArgs(_)), "{bad}");
    }
    assert_eq!(d.close(), 0);
}

// ---- cancel ----------------------------------------------------------------------------------------

/// A sync call is cancelled by its call id through every door, ends as cancelled, and
/// says so on its topic; a call that has ended is not there to cancel.
#[test]
fn a_call_in_flight_is_cancelled_through_every_door() {
    let big = "the wired is a second layer of reality ".repeat(60_000);
    for mut d in doors::all("cancel") {
        d.call("model_info", json!({"model": "tiny-dense"})).ok("model_info");
        let id = d.begin("score", json!({"model": "tiny-dense", "text": big}));
        // (the call is in flight once it has said so)
        let started = d.events(&[&bus::call_topic(&id)], &|e| e.kind == "started");
        assert_eq!(kinds(&started), ["started"]);
        d.cancel(&id);
        assert_eq!(d.end(&id), Outcome::Cancelled, "{}", d.name());
        let rest = d.events(&[&bus::call_topic(&id)], &|e| e.kind == "finished");
        let finished = rest.last().unwrap();
        assert_eq!(finished.data, json!({"ok": false, "error": {"kind": "cancelled", "message": "cancelled"}}), "{}", d.name());
        // the door still serves, and cancelling what has ended does nothing
        d.cancel(&id);
        assert!(d.call("tokenize", json!({"text": "x"})).is_ok(), "{}", d.name());
    }
}

/// A cancel written right behind its request always finds the call: a call is on the bus
/// from the moment the transport has read it, not from the moment its thread gets going.
#[test]
fn a_cancel_right_behind_the_request_is_never_lost() {
    let big = "the wired is a second layer of reality ".repeat(20_000);
    for mut d in doors::all("cancel-race") {
        d.call("model_info", json!({"model": "tiny-dense"})).ok("model_info");
        let ids: Vec<String> = (0..24)
            .map(|_| {
                let id = d.begin("score", json!({"model": "tiny-dense", "text": big}));
                d.cancel(&id);
                id
            })
            .collect();
        for id in &ids {
            assert_eq!(d.end(id), Outcome::Cancelled, "{}: call {id}", d.name());
        }
        assert!(d.call("tokenize", json!({"text": "x"})).is_ok(), "{}", d.name());
    }
    // the two halves of the door: open (registered, cancellable), then run
    let d = InProcess::open("open-call");
    let call = d.ctx.open_call(&d.caller, "c1", "score").unwrap();
    assert_eq!((call.call_id(), call.op().name, call.cancelled()), ("c1", "score", false));
    assert_eq!(d.ctx.bus.calls().iter().map(|c| c.call_id.as_str()).collect::<Vec<_>>(), ["c1"]);
    assert!(d.ctx.bus.cancel("c1") && call.cancelled());
    assert_eq!(Outcome::of(call.run(json!({"model": "tiny-dense", "text": big}))), Outcome::Cancelled);
    assert!(d.ctx.bus.calls().is_empty() && !d.ctx.bus.cancel("c1"));
    // a call that is opened and never run leaves the bus without a word
    let seq = d.ctx.bus.last_seq();
    drop(d.ctx.open_call(&d.caller, "c2", "tokenize").unwrap());
    assert!(d.ctx.bus.calls().is_empty());
    assert_eq!(d.ctx.bus.last_seq(), seq);
    assert!(matches!(d.ctx.open_call(&d.caller, "c3", "no_such_op"), Err(e) if ops::is_bad_args(&e)));
}

/// `Ctx::shutdown` is the stop every front end shares: calls in flight and jobs are
/// cancelled, and running jobs get their moment to record that.
#[test]
fn shutdown_cancels_calls_and_jobs() {
    let mut d = InProcess::open("shutdown");
    let big = "the wired is a second layer of reality ".repeat(60_000);
    d.call("model_info", json!({"model": "tiny-dense"})).ok("model_info");
    let job = d.call("bench", json!({"models": ["tiny-dense", "tiny-moe"], "new_tokens": 2000, "repeats": 200, "warmup": 0, "seed": 1})).ok("bench");
    let call = d.begin("score", json!({"model": "tiny-dense", "text": big}));
    d.events(&[&bus::call_topic(&call)], &|e| e.kind == "started");
    assert_eq!(d.ctx.bus.calls().iter().map(|c| (c.op, c.origin, c.client.as_str())).collect::<Vec<_>>(), [("score", "tui", doors::IN_PROCESS_CLIENT)]);
    let t0 = Instant::now();
    d.ctx.shutdown();
    assert!(t0.elapsed() < Duration::from_secs(5), "shutdown waits 1.5 s at most for jobs");
    assert_eq!(d.end(&call), Outcome::Cancelled);
    assert!(d.ctx.bus.calls().is_empty());
    let status = d.call("job_status", json!({"job_id": job["job_id"], "wait_ms": 5000})).ok("job_status");
    assert_eq!(status["state"], "cancelled", "{status}");
}

// ---- the caller ------------------------------------------------------------------------------------

fn whoami_schema() -> Value {
    json!({"type": "object", "properties": {}, "additionalProperties": false})
}

/// What an op sees of its caller.
fn whoami_run(ctx: &Ctx, _a: Value, _ctl: &JobCtl) -> anyhow::Result<Value> {
    let c = bus::caller();
    Ok(json!({"origin": ctx.origin(), "frame_origin": bus::origin(), "client": c.as_ref().map(|c| c.client.clone()), "scope": c.and_then(|c| c.scope), "interactive": bus::interactive(), "call_id": bus::CallFrame::current().map(|f| f.call_id), "has_bus": bus::current().is_some()}))
}

static WHOAMI_JOB: ops::OpDef = ops::OpDef { name: "test_whoami", summary: "what an op sees of its caller", kind: OpKind::Job, schema: whoami_schema, run: whoami_run };

/// The origin travels with the call, not with the context: one context serves a TUI
/// and a web window at once and each flag names its own door; a job runs under the caller
/// of the call that queued it; a direct `ops::run_op` has no caller.
#[test]
fn the_origin_travels_with_the_call() {
    let tui = InProcess::open("origin");
    let ctx = tui.ctx.clone();
    let mut web = InProcess::on(ctx.clone(), Caller::web("window-1"), doors::door_dir("in-process", "origin-web"));
    let mut tui = tui;
    // a flag written through each door says which
    let flag = |d: &mut InProcess| {
        let ledger = d.dir().join("ledger").to_str().unwrap().to_string();
        let record = d.call("generate", json!({"model": "tiny-dense", "prompt": "The Wired is", "max_tokens": 4, "seed": 5, "record": true})).ok("generate")["record"].clone();
        d.call("flag_generation", json!({"generation": record, "label": "good", "ledger": ledger})).ok("flag_generation")["report"]["flag"]["source"].clone()
    };
    assert_eq!((flag(&mut tui), flag(&mut web), flag(&mut tui)), (json!("tui"), json!("web"), json!("tui")));
    // no caller outside the bus, and the context's own origin is what it was told
    let bare = whoami_run(&ctx, json!({}), &JobCtl::new("t")).unwrap();
    assert_eq!(bare, json!({"origin": "ops", "frame_origin": null, "client": null, "scope": null, "interactive": false, "call_id": null, "has_bus": false}));
    ctx.set_origin("cli");
    assert_eq!(whoami_run(&ctx, json!({}), &JobCtl::new("t")).unwrap()["origin"], "cli");
    // a job submitted inside a call runs under that call's caller, on its own thread
    let frame = bus::CallFrame::new(&ctx.bus, &Caller::web("window-1").in_scope("arena"), "call-9");
    let job = {
        let _in_call = frame.enter();
        ctx.jobs.submit(&ctx, &WHOAMI_JOB, json!({}))
    };
    ctx.jobs.wait(&job, Duration::from_secs(60));
    let ops::jobs::JobState::Done(seen) = job.state() else { panic!("{:?}", job.state()) };
    assert_eq!((&seen["origin"], &seen["client"], &seen["scope"], &seen["interactive"], &seen["call_id"], &seen["has_bus"]), (&json!("web"), &json!("window-1"), &json!("arena"), &json!(true), &json!("call-9"), &json!(true)));
    // and one submitted outside any call has none
    let job = ctx.jobs.submit(&ctx, &WHOAMI_JOB, json!({}));
    ctx.jobs.wait(&job, Duration::from_secs(60));
    let ops::jobs::JobState::Done(seen) = job.state() else { panic!("{:?}", job.state()) };
    assert_eq!((&seen["origin"], &seen["client"]), (&json!("cli"), &Value::Null));
    // MCP names itself, as before the bus
    // (the memory guard off by its documented variable: nothing here is about what is free)
    let mut mcp = Mcp::start("origin", &[], &[("TACHIBANA_MEM_GUARD", "off")]);
    let ledger = mcp.dir().join("ledger").to_str().unwrap().to_string();
    let record = mcp.call("generate", json!({"model": "tiny-dense", "prompt": "The Wired is", "max_tokens": 4, "seed": 5, "record": true})).ok("generate")["record"].clone();
    assert_eq!(mcp.call("flag_generation", json!({"generation": record, "label": "good", "ledger": ledger})).ok("flag_generation")["report"]["flag"]["source"], "mcp");
}

/// The memory guard's "this session" belongs to the caller's scope: a policy set under one
/// label does not reach another label or another client, the process policy reaches all,
/// and a client that goes takes its scopes with it. (Package B4 owes `memory_guard_scopes`
/// over the dialogs; this is the part the bus carries.)
#[test]
fn a_session_policy_stays_in_its_scope() {
    let first = InProcess::open("scopes");
    let ctx = first.ctx.clone();
    let door = |caller: Caller| InProcess::on(ctx.clone(), caller, doors::door_dir("in-process", "scopes-more"));
    let (mut own, mut arena, mut lab, mut other) = (first, door(Caller::tui(doors::IN_PROCESS_CLIENT).in_scope("arena")), door(Caller::tui(doors::IN_PROCESS_CLIENT).in_scope("lab")), door(Caller::web("window-2").in_scope("arena")));
    let policy = |d: &mut InProcess| {
        let r = d.call("resources", json!({})).ok("resources");
        (r["effective_policy"].as_str().unwrap().to_string(), r["effective_scope"].as_str().unwrap().to_string(), r["session"]["label"].as_str().unwrap().to_string())
    };
    assert_eq!(policy(&mut arena), ("enforce".into(), "default".into(), "arena".into()));
    assert_eq!(policy(&mut own).2, doors::IN_PROCESS_CLIENT);
    // "this session" in the arena
    let set = arena.call("resources_policy", json!({"scope": "session", "policy": "off"})).ok("resources_policy");
    assert_eq!(set["set"], json!({"session": "arena"}));
    assert_eq!(policy(&mut arena), ("off".into(), "session".into(), "arena".into()));
    for d in [&mut own, &mut lab, &mut other] {
        assert_eq!(policy(d).0, "enforce", "{:?} is another scope", d.caller);
    }
    // a job queued from the arena carries the arena's scope
    let job = settle(&mut arena, "bench", json!({"models": ["tiny-dense"], "new_tokens": 2, "repeats": 1, "warmup": 0, "seed": 1})).ok("bench");
    assert_eq!(job["state"], "done", "{job}");
    // "until exit" reaches every scope
    lab.call("resources_policy", json!({"scope": "process", "policy": "warn"})).ok("resources_policy");
    assert_eq!((policy(&mut own).0, policy(&mut lab).0, policy(&mut other).0, policy(&mut arena).0), ("warn".into(), "warn".into(), "warn".into(), "off".into()));
    lab.call("resources_policy", json!({"scope": "process", "policy": "clear"})).ok("resources_policy");
    // the client goes: its scopes and their policies go, the other client's stay
    other.call("resources_policy", json!({"scope": "session", "policy": "warn"})).ok("resources_policy");
    assert_eq!(ctx.bus.scopes_of(doors::IN_PROCESS_CLIENT).len(), 3);
    ctx.drop_client(doors::IN_PROCESS_CLIENT);
    assert!(ctx.bus.scopes_of(doors::IN_PROCESS_CLIENT).is_empty());
    assert_eq!(policy(&mut arena), ("enforce".into(), "default".into(), "arena".into()), "a new scope, without the old policy");
    assert_eq!(policy(&mut other).0, "warn");
}

/// A model that appears under the root is announced once on `models`; a rescan that finds
/// what it found before says nothing.
#[test]
fn a_changed_model_list_is_announced_once() {
    let dir = doors::door_dir("in-process", "models-root");
    let root = dir.join("root");
    for part in ["tokenizers", "models/tiny-dense"] {
        std::fs::create_dir_all(root.join(part)).unwrap();
    }
    let from = doors::root();
    for file in ["manifest.json", "eval_prompts.json", "tokenizers/lain16k.tok"] {
        std::fs::copy(from.join(file), root.join(file)).unwrap();
    }
    rows::copy_model("tiny-dense", &root.join("models/tiny-dense"));
    let ctx = Ctx::open_with(root.clone(), tachibana::resources::Governor::from_env_lookup(std::sync::Arc::new(tachibana::resources::SystemProbe), &|_| None)).unwrap();
    let mut d = InProcess::on(ctx.clone(), Caller::tui("t"), dir.clone());
    let n = d.call("models", json!({"rescan": true})).ok("models")["models"].as_array().unwrap().len();
    d.call("models", json!({"rescan": true})).ok("models");
    assert!(ctx.bus.subscribe(Some(0), &[bus::TOPIC_MODELS.to_string()]).next(Duration::ZERO).is_none(), "nothing changed, nothing said");
    rows::copy_model("tiny-dense", &root.join("models/tiny-copy"));
    d.call("models", json!({"rescan": true})).ok("models");
    d.call("models", json!({"rescan": true})).ok("models");
    let mut sub = ctx.bus.subscribe(Some(0), &[bus::TOPIC_MODELS.to_string()]);
    let e = sub.next(Duration::ZERO).expect("the new model is announced");
    assert_eq!((e.kind, e.data["count"].as_u64().unwrap() as usize > n || e.data["count"].as_u64().unwrap() as usize == n + 1), ("rescanned", true));
    assert!(sub.next(Duration::ZERO).is_none(), "once");
    let _ = std::fs::remove_dir_all(&dir);
}

// ---- the registry behind the door ------------------------------------------------------------------

/// A door's schema is the registry's, plus the door's own `wait_ms` on a job op, and
/// `Ctx::call` is where that argument is taken off: the same rule for every door.
#[test]
fn the_door_schema_and_the_job_arguments_are_one_rule() {
    for op in ops::OPS {
        let (plain, door) = (ops::op_schema(op), bus::call_schema(op));
        match op.kind {
            OpKind::Sync => assert_eq!(plain, door, "{}", op.name),
            OpKind::Job => {
                let mut less = door.clone();
                assert_eq!(less["properties"].as_object_mut().unwrap().remove("wait_ms").map(|w| w["maximum"].clone()), Some(json!(ops::jobs::MAX_WAIT_MS)), "{}", op.name);
                assert_eq!(plain, less, "{}", op.name);
            }
        }
    }
    let tools = tachibana::mcp::tools();
    assert_eq!(tools.len(), ops::OPS.len());
    for (t, op) in tools.iter().zip(ops::OPS) {
        assert_eq!(t["inputSchema"], bus::call_schema(op), "{}", op.name);
    }
    // the same refusals in process as over MCP
    let mut doors = doors::all("job-args");
    let outs: Vec<(Outcome, Outcome, Outcome)> = doors
        .iter_mut()
        .map(|d| (d.call("eval", json!({"models": ["tiny-dense"]})), d.call("bench", json!({"models": ["tiny-dense"], "wait_ms": 99_999_999})), d.call("no_such_op", json!({}))))
        .collect();
    assert_eq!(outs[0].0, Outcome::BadArgs("out_dir is required: the job writes <out_dir>/<job_id>/{status.json, result.json, report.md}".into()));
    assert_eq!(outs[0].1, Outcome::BadArgs("wait_ms must be an integer 0..=25000".into()));
    assert_eq!(outs[0].2, Outcome::BadArgs("unknown operation \"no_such_op\"".into()));
    for o in &outs[1..] {
        assert_eq!(o, &outs[0]);
    }
}

// ---- behaviour tests, once per door ------------------------------------------------------------------

/// A sync op, a job op, a usage error and a missing model, through one door.
fn the_four_outcomes(d: &mut dyn Door) {
    let r = d.call("tokenize", json!({"text": "The Wired", "bos": true})).ok("tokenize");
    assert_eq!(r["count"], 5);
    let status = settle(d, "bench", json!({"models": ["tiny-dense"], "new_tokens": 4, "repeats": 1, "warmup": 0, "seed": 1})).ok("bench");
    assert_eq!((status["state"].as_str(), status["op"].as_str()), (Some("done"), Some("bench")));
    assert!(matches!(d.call("tokenize", json!({"bogus": 1})), Outcome::BadArgs(m) if m.contains("bogus")));
    assert!(matches!(d.call("job_status", json!({"job_id": "nope"})), Outcome::Failed(m) if m.contains("no job")));
}

/// What a caller left out is filled the same way behind every door: a session value set
/// through the door is in force for the next call through it, and the result says so.
fn a_session_setting_fills_the_next_call(d: &mut dyn Door) {
    d.call("settings_set", json!({"values": {"sampling.max_tokens": 3}, "scope": "session"})).ok("settings_set");
    let r = d.call("generate", json!({"model": "tiny-dense", "prompt": "The Wired is", "seed": 5})).ok("generate");
    assert_eq!(r["generated"], 3, "{}: {r}", d.name());
    assert!(r["settings"].is_object(), "{}: the result says what was filled", d.name());
    let status = settle(d, "bench", json!({"models": ["tiny-dense"], "repeats": 1, "warmup": 0, "seed": 1})).ok("bench");
    assert_eq!(status["state"], "done", "{}: {status}", d.name());
}

door_tests! {
    four_outcomes => the_four_outcomes,
    session_settings => a_session_setting_fills_the_next_call,
}

/// A refusal of the memory guard is the call's error through every door, with the same
/// assessment: a sync op that would load, a job that could never fit; and `mem_guard` on
/// the call lets it through, as everywhere.
#[test]
fn a_refusal_is_the_same_through_every_door() {
    // a machine with an absurd headroom: every plan is short of memory, on any machine
    const STARVED: (&str, &str) = ("TACHIBANA_MEM_HEADROOM_MB", "1000000000");
    let dir = doors::door_dir("in-process", "starved");
    let governor = tachibana::resources::Governor::from_env_lookup(std::sync::Arc::new(tachibana::resources::SystemProbe), &|name| (name == STARVED.0).then(|| STARVED.1.to_string()));
    let ctx = Ctx::open_with(doors::root(), governor).unwrap();
    ctx.set_settings(tachibana::settings::Settings::builtin_headless());
    ctx.protect_settings_file(Some(doors::settings_path(&dir)));
    let mut starved: Vec<Box<dyn Door>> = vec![Box::new(InProcess::on(ctx, Caller::tui(doors::IN_PROCESS_CLIENT), dir)), Box::new(Mcp::start("starved", &[], &[STARVED]))];
    let mut seen: Vec<Vec<Value>> = Vec::new();
    for d in starved.iter_mut() {
        let sync = d.call("generate", json!({"model": "tiny-dense", "prompt": "x", "max_tokens": 2, "seed": 1}));
        let job = d.call("bench", json!({"models": ["tiny-dense"], "new_tokens": 2, "repeats": 1}));
        for (what, out) in [("generate", &sync), ("bench", &job)] {
            let Outcome::Refused(a) = out else { panic!("{what} through {}: {out:?}", d.name()) };
            assert!(a["needed_bytes"].as_u64().unwrap() > 0 && a["overrides"].as_array().map(|o| !o.is_empty()).unwrap_or(false), "{what} through {}: {a}", d.name());
        }
        let ok = d.call("generate", json!({"model": "tiny-dense", "prompt": "x", "max_tokens": 2, "seed": 1, "mem_guard": "off"}));
        assert!(ok.is_ok(), "{}: {ok:?}", d.name());
        seen.push([sync, job].iter().map(|o| scrub(&o.to_json(), d.dir(), &d.client())).collect());
    }
    for (i, s) in seen.iter().enumerate().skip(1) {
        for (a, b) in s.iter().zip(&seen[0]) {
            same(a, b, &format!("the refusal through {} and {}", starved[i].name(), starved[0].name()));
        }
    }
}
