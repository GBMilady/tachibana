//! Known-good arguments: for every operation of the registry, one argument object the op
//! accepts on the hermetic root. `tests/ops_wave3.rs` checks each against the op's schema
//! (required, optional, wrong types, unknown fields); `tests/bus.rs` sends each through
//! every door and compares the answers.
//!
//! The rows of the operations that came with the bus are in `rows_b1.rs` .. `rows_b4.rs`,
//! one file per package, so that no two packages edit one file. An op that is still
//! pending (`ops::pending`) needs no row and is skipped by name; an op that works has
//! exactly one.

use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// How the rows make the state they need, so that the same table can be built on a bare
/// context and behind every door.
pub trait Setup {
    /// Runs an op and returns its result; a job op is waited for and its result returned.
    /// Panics when the op fails.
    fn run(&mut self, op: &str, arguments: Value) -> Value;
    /// Submits a job op to the job manager, waits until it is done, and returns its job id.
    fn job(&mut self, op: &str, arguments: Value) -> String;
}

/// The settings ops answer for the caller: the user's own front end reads every scope and
/// may save, a headless caller reads the shared values and saves only with
/// `--settings-write`. They are compared between doors of the same standing
/// (`Door::standing`); every other op answers the same through every door.
pub const BY_STANDING: &[&str] = &["settings_get", "settings_set", "settings_write", "settings_profile"];

/// Ops that may refuse on the hermetic contexts of the table-driven tests, which have no
/// settings file: `settings_profile` saves. Its row is still checked against its schema and
/// sent through every door; whether it is allowed, and for whom, is tested where the
/// contexts are made for it (`tests/settings_bus.rs`, package B4).
pub const BY_PERMISSION: &[&str] = &["settings_profile"];

pub const TEXT_A: &str = "The Wired is not merely a network of computers";
pub const TEXT_B: &str = "Present day, present time. The girl sat in front";

pub fn root() -> PathBuf {
    PathBuf::from(format!("{}/tests/fixtures/root_tiny", env!("CARGO_MANIFEST_DIR")))
}

pub fn fixture(rel: &str) -> PathBuf {
    PathBuf::from(format!("{}/tests/fixtures/{rel}", env!("CARGO_MANIFEST_DIR")))
}

pub fn copy_model(from: &str, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for f in std::fs::read_dir(root().join("models").join(from)).unwrap() {
        let f = f.unwrap();
        std::fs::copy(f.path(), to.join(f.file_name())).unwrap();
    }
}

pub fn rl_context() -> tachibana::rl::Context {
    tachibana::rl::Context { key: "k".into(), prompt: "<|sys|>[U:Kirt|B:friend(a+32,t+20,p+10,w40)]<|end|>\n<|user|>i like the n64<|end|>\n<|lain|>".into(), expect_tags: vec!["<mem:like:n64=likes N64>".into()], ..Default::default() }
}

/// One op with arguments it accepts. `either` lists arguments of which one must be given
/// (the schema cannot mark them required): dropping the last one left is refused.
/// `spec_either` is the same inside `spec`.
pub struct Good {
    pub op: &'static str,
    pub args: Value,
    pub either: Vec<Vec<&'static str>>,
    pub spec_either: Vec<&'static str>,
    /// Spec fields the test must not drop (without `once` the watcher runs until cancelled).
    pub spec_keep: Vec<&'static str>,
}

pub fn good(op: &'static str, args: Value) -> Good {
    Good { op, args, either: Vec::new(), spec_either: Vec::new(), spec_keep: Vec::new() }
}

impl Good {
    pub fn either(mut self, group: &[&'static str]) -> Self {
        self.either.push(group.to_vec());
        self
    }
    pub fn spec_keep(mut self, names: &[&'static str]) -> Self {
        self.spec_keep.extend(names);
        self
    }
    pub fn spec_either(mut self, names: &[&'static str]) -> Self {
        self.spec_either.extend(names);
        self
    }
}

/// Known-good arguments for every op, on the tiny root; files go under `dir`. The state
/// the rows need (chat sessions, a finished job, a latent store, a ledger) is made through
/// `s`, so the same table serves `ops::run_op` and every door. The rows of the operations
/// added with the bus come from `rows_b1.rs` .. `rows_b4.rs`, one file per package.
pub fn good_arguments(s: &mut dyn Setup, dir: &Path) -> Vec<Good> {
    let d = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let session = |s: &mut dyn Setup| {
        let id = s.run("chat_open", json!({"model": "tiny-dense", "config": {"reply_cap": 8}, "seed": 3}))["session_id"].as_str().unwrap().to_string();
        s.run("chat_send", json!({"session_id": id, "user": "hello", "scripted_reply": "<mood:smile>hi."}));
        s.run("chat_send", json!({"session_id": id, "user": "tell me about the wired"}));
        id
    };
    let (chat, to_close, to_flag) = (session(s), session(s), session(s));
    let saved = d("session.json");
    s.run("chat_save", json!({"session_id": chat, "path": saved}));
    let job = s.job("bench", json!({"models": ["tiny-dense"], "new_tokens": 4, "repeats": 1, "warmup": 0, "seed": 1}));
    let suite = s.run("suite", json!({"models": ["tiny-dense"], "spec": {"threads": 1, "keep_per_doc": true}}));
    std::fs::write(dir.join("prompts.jsonl"), "{\"text\": \"The Wired is\"}\n{\"text\": \"Present day\"}\n").unwrap();
    std::fs::create_dir_all(dir.join("exports")).unwrap();
    copy_model("tiny-dense", &dir.join("exports/tiny-a"));
    let env = s.run("rl_env_open", json!({"model": "tiny-dense", "spec": {"max_new_tokens": 4}}))["env_id"].as_str().unwrap().to_string();
    let env_to_close = s.run("rl_env_open", json!({}))["env_id"].as_str().unwrap().to_string();
    let context = serde_json::to_value(rl_context()).unwrap();
    s.run("rl_env_reset", json!({"env_id": env, "context": context}));
    let store = d("store");
    s.run("latent_capture", json!({"model": "tiny-dense", "texts": [TEXT_A, TEXT_B], "spec": {"sites": ["embed", "resid_post.0"], "positions": "all"}, "out_dir": store}));
    let vector = s.run("steer_fit", json!({"model": "tiny-dense", "pos_texts": [TEXT_A], "neg_texts": [TEXT_B], "spec": {"site": "resid_post.0"}}))["report"].clone();
    let ledger = d("ledger");
    let record = s.run("generate", json!({"model": "tiny-dense", "prompt": "The Wired is", "max_tokens": 4, "seed": 5, "record": true}))["record"].clone();
    let flag_id = s.run("flag_generation", json!({"generation": record, "label": "good", "ledger": ledger}))["report"]["flag"]["id"].clone();
    let fx = fixture("corpus");
    let memory = json!({"user_name": "Kirt", "entries": [{"kind": "like", "key": "n64", "text": "likes N64", "importance": 7, "valence": 3}]});
    let wf_graph = json!({
        "id": "test-wf",
        "name": "Test Workflow",
        "nodes": [
            {"id": "in1", "label": "In", "kind": "input", "arguments": {"who": "Lain"}, "position": {"x": 20, "y": 20}},
            {"id": "fmt", "label": "Fmt", "kind": "transform", "arguments": {"mode": "template", "template": "Hi {{who}}"}, "position": {"x": 220, "y": 20}},
            {"id": "out", "label": "Out", "kind": "output", "arguments": {"name": "greeting"}, "position": {"x": 420, "y": 20}}
        ],
        "edges": [
            {"id": "e1", "from_node": "in1", "from_path": "who", "to_node": "fmt", "to_arg": "who"},
            {"id": "e2", "from_node": "fmt", "from_path": "text", "to_node": "out", "to_arg": "value"}
        ]
    });
    let key_id = s.run("auth_key_create", json!({"label": "schema-key", "role": "viewer"}))["key"]["id"].as_str().unwrap().to_string();
    let wf_run = s.run("workflow_run", json!({"graph": wf_graph, "wait": true}))["run"]["run_id"].as_str().unwrap().to_string();
    let art_id = s.run("artifacts_list", json!({"limit": 1}))["artifacts"][0]["id"].as_str().unwrap().to_string();
    let hrn_run = s.run("harness_run", json!({"name": "schema-hrn", "approval_policy": "gate_each", "steps": [{"id": "s1", "op": "models", "arguments": {}}], "wait_ms": 500}))["run"]["run_id"].as_str().unwrap().to_string();
    s.run("auth_user_upsert", json!({"username": "schema_user", "password": "schema-password-1", "role": "viewer"}));
    s.run("cluster_node_add", json!({"name": "schema-peer", "url": "http://127.0.0.1:19999", "probe": false}));
    let sch_id = s.run("schedule_create", json!({"name": "schema-timer", "every_s": 3600, "enabled": false, "target": {"kind": "op", "op": "models", "arguments": {}}}))["schedule"]["id"].as_str().unwrap().to_string();
    std::fs::write(dir.join("bundle_sample.txt"), "tachibana-evidence-sample\n").unwrap();
    let ev_bundle = d("ev_bundle");
    s.run("evidence_bundle", json!({"action": "export", "label": "schema-bundle", "files": [d("bundle_sample.txt")], "out_dir": ev_bundle}));
    let mut table = vec![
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
        good("chat_open", json!({"model": "tiny-dense", "config": {"reply_cap": 8, "kv_mode": "stream", "history": "fit"}, "temperature": 0.7, "seed": 3, "reserve": true})),
        good("chat_send", json!({"session_id": chat, "user": "hello again", "scripted_reply": "<mood:smile>hi.", "seed": 4})),
        good("chat_state", json!({"session_id": chat, "include": ["transcript"]})),
        good("chat_edit", json!({"session_id": chat, "op": "set_config", "args": {"reply_cap": 12}})),
        good("chat_close", json!({"session_id": to_close})),
        good("job_status", json!({"job_id": job, "wait_ms": 0})),
        good("job_cancel", json!({"job_id": job})),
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
        good("trace_flow", json!({"model": "tiny-dense", "text": TEXT_A, "spec": {"lens_top_k": 2, "top_neurons": 4, "neuron_bins": 8, "embed_cloud": 8}})).either(&["text"]),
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
        good("settings_set", json!({"values": {"sampling.max_tokens": null}, "scope": "session", "get": true})),
        good("settings_write", json!({"path": d("settings.json"), "values": {"sampling.temperature": 0.2}, "profile": "ci", "from": "effective"})),
        // (the first event of the bench job above: its `state {state: "queued"}`)
        good("events", json!({"after": 0, "topics": ["job:bench"], "wait_ms": 0, "limit": 1})),
        // ---- Security, Cluster, Harness, Workflows ----
        good("auth_whoami", json!({})),
        good("auth_users", json!({})),
        good("auth_user_upsert", json!({"username": "schema_user2", "password": "schema-password-2", "role": "researcher", "active": true})),
        good("auth_user_delete", json!({"username": "schema_user"})),
        good("auth_keys", json!({})),
        good("auth_key_create", json!({"label": "row-key", "role": "viewer", "max_calls": 100})),
        good("auth_key_revoke", json!({"id": key_id})),
        good("audit_log", json!({"limit": 10, "denied_only": false})),
        good("cluster_nodes", json!({"refresh": false})),
        good("cluster_node_add", json!({"name": "peer-row", "url": "http://127.0.0.1:19998", "tags": ["lab"], "probe": false})),
        good("cluster_node_remove", json!({"node": "schema-peer"})),
        good("cluster_dispatch", json!({"node": "local", "op": "models", "arguments": {}})),
        good("cluster_broadcast", json!({"op": "models", "arguments": {}, "nodes": ["local"]})),
        good("providers", json!({"discover": false})),
        good("provider_add", json!({"id": "llama-row", "url": "http://127.0.0.1:18080", "probe": false})),
        good("provider_remove", json!({"id": "llama-row"})),
        good("harness_run", json!({"name": "row-hrn", "approval_policy": "auto", "steps": [{"id": "m", "op": "models", "arguments": {}}], "wait_ms": 2000})).either(&["template", "workflow_id", "notebook_id", "steps"]),
        good("harness_status", json!({"run_id": hrn_run, "include_results": false})),
        good("harness_list", json!({})),
        good("harness_control", json!({"run_id": hrn_run, "action": "cancel"})),
        good("artifacts_list", json!({"limit": 10})),
        good("artifact_read", json!({"id": art_id})),
        good("workflow_validate", json!({"graph": wf_graph})),
        good("workflow_save", json!({"graph": wf_graph})),
        good("workflow_load", json!({"id": "tpl-circuit-observatory"})),
        good("workflow_list", json!({})),
        good("workflow_run", json!({"graph": wf_graph, "inputs": {"who": "Tachibana"}, "wait": true})).either(&["id", "graph"]),
        good("workflow_status", json!({"run_id": wf_run})),
        good("workflow_cancel", json!({"run_id": wf_run})),
        good("workflow_delete", json!({"id": "test-wf"})),
        good("data_transform", json!({"mode": "math", "config": {"op": "add", "a": 2, "b": 3}})),
        good("prompt_template", json!({"template": "Hello {{name}}", "vars": {"name": "Lain"}})),
        good("batch_fanout", json!({"op": "tokenize", "items": ["Lain", "Wired"], "item_arg": "text", "base_arguments": {"bos": true}, "node": "local"})),
        // ---- Scripting, Notebooks & Scheduler ----
        good("script_run", json!({"source": "let x = 2 + 3\nemit(x)", "kernel_id": "schema-k", "reset": true})),
        good("script_compile", json!({"source": "let p = \"Lain\"\nlet t = @tokenize(text: p, bos: true)\nemit(t.ids)", "id": "sc-row", "name": "Row"})).either(&["source", "graph"]),
        good("notebook_list", json!({})),
        good("notebook_save", json!({"notebook": {"id": "nb-row", "name": "Row NB", "cells": [{"id": "c1", "kind": "code", "source": "emit(1)"}]}})),
        good("notebook_load", json!({"id": "nb-circuit-interp"})),
        good("schedule_create", json!({"name": "row-sched", "cron": "0 3 * * *", "enabled": false, "target": {"kind": "script", "source": "emit(1)"}})).either(&["trigger", "delay_s", "every_s", "cron"]),
        good("schedule_list", json!({})),
        good("schedule_control", json!({"id": sch_id, "action": "delete"})),
        // ---- Mechanistic Interpretability, Controls, Guard, Flight Recorder, Hybrid & GPU Guard ----
        good("static_xray", json!({"model": "tiny-dense", "axes": [{"name": "a", "positive_tokens": [1], "negative_tokens": [2]}], "threshold": 0.1, "top_k": 4, "seed": 7})).either(&["model", "path"]),
        good("tuned_lens", json!({"model": "tiny-dense", "mode": "diagnose", "tokens": [1, 4, 5, 6], "k": 3})).either(&["text", "tokens"]),
        good("steer_controls", json!({"action": "orthogonal_null", "target": [1.0, 2.0, 3.0, 4.0], "seed": 7})).either(&["target", "target_layers"]),
        good("steer_guard", json!({"action": "status"})),
        good("interocept", json!({})),
        good("flight_recorder", json!({"action": "demo"})),
        good("hybrid_anatomy", json!({"demo": true, "site": "qsa_indexer.3"})).either(&["model", "path", "demo"]),
        good("prefix_splice_eval", json!({"model": "tiny-dense", "prefix_tokens": [1, 2, 3], "arms": [{"id": "a", "suffix_tokens": [4, 5], "seed": 1}], "quant": "fp32"})),
        good("gpu_guard_status", json!({"scan_processes": false})),
        // ---- Wave 2 Axon ops: weight merge, latent bookmarks, provenance receipts, neuron carving, quant policy ----
        good("weight_merge", json!({"models": ["tiny-dense"], "method": "task_arithmetic", "dry_run": true})),
        good("bookmark_manage", json!({"action": "list_spaces"})),
        good("bookmark_search", json!({"action": "list"})),
        good("eval_receipt", json!({"action": "merkle_build", "items": [{"id": 1}]})),
        good("neuron_carve", json!({"action": "plan_and_eval", "model": "tiny-dense", "prompts": ["hello world"], "keep_ratio": 0.75})),
        good("quant_policy", json!({"action": "evaluate", "source": "fp16", "target": "q4_k", "container": "gguf"})),
        // ---- Hardware numeric canary, streaming checkpoint X-Ray, divergence, causal sweeps, & evidence bundles ----
        good("compute_canary", json!({"seed": 7, "shapes": {"gemv": [32, 64], "gemm": [32, 32, 2], "quant_matvec": [32, 64]}})),
        good("xray_lora", json!({"adapters": [{"name": "inline-r1", "pairs": [{"layer": 0, "target": "w2", "in_dim": 4, "out_dim": 4, "u": [1.0, 0.0, 0.0, 0.0], "v": [0.0, 1.0, 0.0, 0.0], "sigma": 2.0}]}], "energy": 0.99})),
        good("xray_probe", json!({"source": "tiny-dense"})),
        good("xray_diff", json!({"base": "tiny-dense", "target": "tiny-dense", "coverage": "headers"})),
        good("trace_diverge", json!({"model": "tiny-dense", "a_tokens": [1, 4, 5], "b_tokens": [1, 4, 6]})).either(&["a_tokens", "a_text"]).either(&["b_tokens", "b_text"]),
        good("causal_sweep", json!({"action": "graph", "store": d("causal_store")})),
        good("evidence_bundle", json!({"action": "verify", "dir": ev_bundle})).either(&["dir"]),
    ];
    table.extend(super::rows_b1::rows(s, dir));
    table.extend(super::rows_b2::rows(s, dir));
    table.extend(super::rows_b3::rows(s, dir));
    table.extend(super::rows_b4::rows(s, dir));
    table
}

