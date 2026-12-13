//! Known-good argument rows of package B1: `prompts`, `run_plan`, `run_start`, `run_retune`, `run_stop`, `run_state`, `run_flag`, `run_close`.
//!
//! One row per operation, as soon as its body is written: `good("op", json!({..}))`, with
//! `.either(&[..])` for arguments of which one must be given. State a row needs (a run, a
//! saved form, a result file) is made through `s`, never on a context directly, because
//! the same rows are replayed behind every door; files go under `dir`. A row may not
//! depend on time, on a random seed, or on what another package's rows did.
//!
//! While an op is pending it has no row and both tests that read this table skip it by
//! name. An op that works and has no row fails
//! `known_good_arguments_validate_and_required_matches_what_each_op_refuses`.

use super::rows::{good, Good, Setup};
use serde_json::{json, Value};
use std::path::Path;

pub fn rows(s: &mut dyn Setup, dir: &Path) -> Vec<Good> {
    let d = |name: &str| dir.join(name).to_str().unwrap().to_string();
    std::fs::write(dir.join("b1-prompts.jsonl"), "{\"text\": \"The Wired is\"}\n\"Present day\"\n").unwrap();
    // a run a row reads has ended: started with a fixed seed and no pace, and waited for
    // (when `run_state` says it has ended, its worker is gone and its reservations are back)
    let ended = |s: &mut dyn Setup, sides: Value| {
        let id = s.run("run_start", json!({"sides": sides, "prompt": "The Wired is", "max_tokens": 4, "seed": 5}))["run_id"].as_str().unwrap().to_string();
        let state = s.run("run_state", json!({"run_id": id, "tokens": false, "wait_ms": 25000}));
        assert_ne!(state["state"], "running", "the run of a row has ended in time: {state}");
        id
    };
    let one = json!([{"model": "tiny-dense"}]);
    let two = json!([{"model": "tiny-dense"}, {"model": "tiny-moe", "variant": {"top_k": 2}}]);
    // one run per row, so that no row sees what another did to its run
    let (shown, retuned, stopped) = (ended(s, two.clone()), ended(s, one.clone()), ended(s, one.clone()));
    let (flagged, closed, replaced) = (ended(s, one.clone()), ended(s, one.clone()), ended(s, one));
    vec![
        good("prompts", json!({"builtin": true, "files": [d("b1-prompts.jsonl")]})),
        good("run_plan", json!({"slots": [{"model": "tiny-dense", "quant": "fp32"}, {"model": "tiny-moe", "top_k": 1}, {"model": "tiny-moe"}, {"model": "tiny-moe"}], "defaults": {"quant": "n64", "top_k": 2}, "start": "first-two", "ask_first_mb": 4096})),
        good("run_start", json!({"sides": two, "prompt": "are you still awake?", "temperature": 0.7, "top_p": 0.9, "max_tokens": 4, "seed": 5, "stop": "eos+end", "chat": true, "system": "You are Lain.", "pace": false, "replace": replaced})),
        // (a run that has ended is not retuned: the call says so and changes nothing)
        good("run_retune", json!({"run_id": retuned, "variant": {"quant": "fp32"}, "pace": false})),
        good("run_stop", json!({"run_id": stopped})),
        good("run_state", json!({"run_id": shown, "tokens": true, "compare": {"a": 0, "b": 1}, "wait_ms": 0})),
        good("run_flag", json!({"run_id": flagged, "side": 0, "label": "bad", "tags": ["loop"], "note": "n", "rating": 2, "corrected_reply": "a network of people", "ledger": d("b1-ledger")})).either(&["label", "winner"]),
        good("run_close", json!({"run_id": closed})),
    ]
}
