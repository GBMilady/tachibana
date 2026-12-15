//! Comprehensive security, chaos & soak regression tests covering every critical/high bug
//! discovered and fixed during the multi-clone audit & Wave 2 hardening pass.

use reqwest::blocking::Client as HttpClient;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::{Duration, Instant};
use tachibana::auth::{Budget, Role};
use tachibana::bus::Caller;
use tachibana::ops::{self, Ctx};
use tachibana::scheduler::{ScheduleRecord, ScheduleTarget, ScheduleTrigger, SchedulerManager};
use tachibana::server::{self, ServeOptions};
use tachibana::workflow::{GraphEdge, GraphNode, NodeKind, NodePos, WorkflowGraph, WORKFLOW_SCHEMA};

fn tiny_root() -> PathBuf {
    PathBuf::from(format!("{}/tests/fixtures/root_tiny", env!("CARGO_MANIFEST_DIR")))
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir().join(format!("tachibana-soak-{tag}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&p).unwrap();
        Self(p)
    }
    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn scheduler_principal_persistence_cron_validation_and_control() {
    let tmp = TempDir::new("sched");
    let sched_file = tmp.path().join("schedules.json");

    let ctx = Ctx::open(tiny_root()).unwrap();
    ctx.auth.configure(Some(tmp.path().join("auth.json")), None, vec![tmp.path().to_path_buf()], true).unwrap();
    ctx.auth.upsert_user("admin", Some("admin-pass-123"), Role::Admin, true).unwrap();
    ctx.auth.upsert_user("alice", Some("alice-pass-123"), Role::Researcher, true).unwrap();
    ctx.auth.upsert_user("op", Some("op-pass-123"), Role::Operator, true).unwrap();
    ctx.scheduler.configure(Some(sched_file.clone())).unwrap();

    let alice_p = ctx.auth.authenticate_password("127.0.0.1", "alice", "alice-pass-123").unwrap().2;
    let admin_p = ctx.auth.authenticate_password("127.0.0.1", "admin", "admin-pass-123").unwrap().2;
    let op_p = ctx.auth.authenticate_password("127.0.0.1", "op", "op-pass-123").unwrap().2;

    // 1. Create a disabled schedule as Researcher Alice targeting an Admin-only op
    let rec = ctx
        .scheduler
        .create(
            &ctx,
            "alice-priv-target".into(),
            ScheduleTrigger::Interval { every_s: 3600 },
            ScheduleTarget::Op {
                op: "auth_user_upsert".into(),
                arguments: json!({"username": "pwn_alice", "password": "pw", "role": "admin", "active": true}),
                node: None,
            },
            false,
            Some(1),
            alice_p.clone(),
        )
        .unwrap();

    // 2. Operator cannot control Admin's or higher-privileged schedule; Admin creates one, Op fails run_now
    let admin_rec = ctx
        .scheduler
        .create(
            &ctx,
            "admin-op".into(),
            ScheduleTrigger::Interval { every_s: 3600 },
            ScheduleTarget::Op {
                op: "auth_user_upsert".into(),
                arguments: json!({"username": "pwn_op", "password": "pw", "role": "admin", "active": true}),
                node: None,
            },
            false,
            Some(1),
            admin_p.clone(),
        )
        .unwrap();
    let op_caller = Caller::new("test", "op", false).with_principal(op_p.clone());
    let err = ctx.scheduler.control(&ctx, &op_caller, &admin_rec.id, "run_now").unwrap_err();
    assert!(ops::is_forbidden(&err), "expected forbidden, got: {err:#}");

    // 3. Reload SchedulerManager from disk (simulating daemon restart): Alice's principal MUST NOT
    // escalate to local_admin!
    let reloaded = SchedulerManager::default();
    reloaded.configure(Some(sched_file.clone())).unwrap();
    let alice_caller = Caller::new("test", "alice", false).with_principal(alice_p.clone());
    // run_now runs the job under the stored principal -> outcome must record forbidden failure
    let out = reloaded.control(&ctx, &alice_caller, &rec.id, "run_now").unwrap();
    assert_eq!(out["run"]["ok"], false, "reloaded researcher schedule must still fail admin op: {out}");
    assert!(
        out["run"]["error"].as_str().unwrap_or("").contains("requires role admin"),
        "expected role admin error, got: {out}"
    );
    assert!(
        ctx.auth.authenticate_password("127.0.0.1", "pwn_alice", "pw").is_err(),
        "pwn_alice must NEVER be created across restart"
    );

    // 4. Re-running run_now when run_count >= max_runs (1) must fail cleanly
    let max_err = reloaded.control(&ctx, &alice_caller, &rec.id, "run_now").unwrap_err();
    assert!(max_err.to_string().contains("max_runs"), "expected max_runs guard, got: {max_err:#}");

    // 5. Legacy schedules.json missing `principal` deserializes as least-privilege Viewer fallback
    let legacy_json = json!([
        {
            "id": "sched-legacy1",
            "name": "legacy",
            "enabled": false,
            "trigger": {"type": "interval", "every_s": 3600},
            "target": {"kind": "op", "op": "models", "arguments": {}, "node": null},
            "owner": "legacy",
            "created_utc": "2026-01-01T00:00:00Z",
            "run_count": 0
        }
    ]);
    let parsed: Vec<ScheduleRecord> = serde_json::from_value(legacy_json).unwrap();
    assert_eq!(parsed[0].principal.role, Role::Viewer);
    assert_eq!(parsed[0].principal.allow_ops, Some(Vec::new()));

    // 6. Malformed crons fail upfront immediately
    for bad_cron in [
        "*,bad * * * *",
        "*,*/0 * * * *",
        "20-5 * * * *",
        "99 * * * *",
        "0-59,*/0 * * * *",
    ] {
        let e = tachibana::scheduler::validate_cron(bad_cron).unwrap_err();
        assert!(!e.to_string().is_empty(), "cron {bad_cron:?} unexpectedly accepted");
    }
    ctx.scheduler.stop();
    reloaded.stop();
}

#[test]
fn script_depth_concat_range_interp_traversal_kernel_and_shadowing() {
    let tmp = TempDir::new("script");
    let ctx = Ctx::open(tiny_root()).unwrap();
    ctx.auth.configure(Some(tmp.path().join("auth.json")), None, vec![tmp.path().to_path_buf()], true).unwrap();
    ctx.auth.upsert_user("admin", Some("admin-pass-123"), Role::Admin, true).unwrap();
    ctx.auth.upsert_user("alice", Some("alice-pass-123"), Role::Researcher, true).unwrap();
    ctx.auth.upsert_user("bob", Some("bob-pass-123"), Role::Researcher, true).unwrap();
    ctx.scripts.set_dir(Some(tmp.path().join("notebooks")));
    ctx.workflows.set_dir(Some(tmp.path().join("workflows")));

    let admin_c = Caller::new("t", "admin", false).with_principal(ctx.auth.authenticate_password("127.0.0.1", "admin", "admin-pass-123").unwrap().2);
    let alice_c = Caller::new("t", "alice", false).with_principal(ctx.auth.authenticate_password("127.0.0.1", "alice", "alice-pass-123").unwrap().2);
    let bob_c = Caller::new("t", "bob", false).with_principal(ctx.auth.authenticate_password("127.0.0.1", "bob", "bob-pass-123").unwrap().2);

    // 1. 800 nested parentheses fail cleanly instead of stack-overflowing
    let deep_src = format!("{}1{}", "(".repeat(800), ")".repeat(800));
    assert!(tachibana::script::validate_source(&deep_src).is_err());
    assert!(ctx.scripts.eval_script(&ctx, &alice_c, &deep_src, None, false, None).is_err());

    // 2. Exponential string concatenation fails within memory cap
    let exp_src = r#"let x = "a"
for i in range(0, 25) { x = x + x }
emit(len(x))"#;
    assert!(ctx.scripts.eval_script(&ctx, &alice_c, exp_src, None, false, None).is_err());

    // 3. Extreme range bounds & round precision don't panic or produce null
    let num_src = r#"let r = round(1.23456, 400)
let b = range(-9223372036854775808, 9223372036854775807)
emit([r, len(b)])"#;
    let num_out = ctx.scripts.eval_script(&ctx, &alice_c, num_src, None, false, None).unwrap();
    assert!(num_out.outputs[0][0].as_f64().unwrap().is_finite());

    // 4. Balanced ${...} object interpolation works & trailing garbage errors
    let ok_interp = ctx.scripts.eval_script(&ctx, &alice_c, r#"emit('v=${{"a": 42}.a}')"#, None, false, None).unwrap();
    assert_eq!(ok_interp.outputs[0], json!("v=42"));
    assert!(ctx.scripts.eval_script(&ctx, &alice_c, r#"emit("${1 trailing}")"#, None, false, None).is_err());

    // 5. Notebook load path traversal rejected
    assert!(ctx.scripts.load_notebook("../secret").is_err());

    // 6. Cross-tenant kernel hijack rejected
    ctx.scripts.eval_script(&ctx, &alice_c, r#"let secret = "alice-42""#, Some("alice-k"), false, None).unwrap();
    let bob_err = ctx.scripts.eval_script(&ctx, &bob_c, "emit(secret)", Some("alice-k"), false, None).unwrap_err();
    assert!(ops::is_forbidden(&bob_err), "bob hijacked alice kernel: {bob_err:#}");

    // 7. Non-admin cannot shadow built-in notebooks (`nb-*`) or workflow templates (`tpl-*`)
    let nb = ctx.scripts.load_notebook("nb-circuit-interp").unwrap();
    let nb_err = ctx.scripts.save_notebook(&alice_c, nb).unwrap_err();
    assert!(ops::is_forbidden(&nb_err), "expected forbidden overwriting nb-*: {nb_err:#}");

    let wf = ctx.workflows.load("tpl-circuit-observatory").unwrap();
    let wf_err = ctx.workflows.save(&alice_c, wf).unwrap_err();
    assert!(ops::is_forbidden(&wf_err), "expected forbidden overwriting tpl-*: {wf_err:#}");

    // Admin still allowed
    let wf_admin = ctx.workflows.load("tpl-circuit-observatory").unwrap();
    assert!(ctx.workflows.save(&admin_c, wf_admin).is_ok());
}

#[test]
fn harness_ownership_reject_race_sse_and_builtin_templates() {
    let tmp = TempDir::new("harness");
    let ctx = Ctx::open(tiny_root()).unwrap();
    ctx.auth.configure(Some(tmp.path().join("auth.json")), None, vec![tmp.path().to_path_buf()], true).unwrap();
    ctx.auth.upsert_user("admin", Some("admin-pass-123"), Role::Admin, true).unwrap();
    ctx.auth.upsert_user("op", Some("op-pass-123"), Role::Operator, true).unwrap();
    ctx.auth.upsert_user("alice", Some("alice-pass-123"), Role::Researcher, true).unwrap();
    ctx.auth.upsert_user("bob", Some("bob-pass-123"), Role::Researcher, true).unwrap();

    let op_p = ctx.auth.authenticate_password("127.0.0.1", "op", "op-pass-123").unwrap().2;
    let alice_p = ctx.auth.authenticate_password("127.0.0.1", "alice", "alice-pass-123").unwrap().2;
    let bob_p = ctx.auth.authenticate_password("127.0.0.1", "bob", "bob-pass-123").unwrap().2;

    let mut srv = server::spawn_background(ctx.clone(), ServeOptions { bind: SocketAddr::from(([127, 0, 0, 1], 0)), ..Default::default() }).unwrap();
    let base = srv.base_url();
    let http = HttpClient::new();

    let (_k_alice, tok_alice) = ctx.auth.create_key_as(&alice_p, "a", Role::Researcher, None, vec![], None, None).unwrap();
    let (_k_bob, tok_bob) = ctx.auth.create_key_as(&bob_p, "b", Role::Researcher, None, vec![], None, None).unwrap();
    let (_k_op, tok_op) = ctx.auth.create_key_as(&op_p, "o", Role::Operator, None, vec![], None, None).unwrap();

    // Open SSE stream as Alice BEFORE launching her playbook
    let sse_resp = http
        .get(format!("{base}/api/v1/events?after=0"))
        .header("Authorization", format!("Bearer {tok_alice}"))
        .send()
        .unwrap();
    assert_eq!(sse_resp.status(), 200);
    let mut sse_lines = BufReader::new(sse_resp).lines();

    // Start gated playbook as Alice
    let r = http
        .post(format!("{base}/api/v1/call"))
        .header("Authorization", format!("Bearer {tok_alice}"))
        .json(&json!({
            "op": "harness_run",
            "arguments": {
                "name": "gate-test",
                "approval_policy": "auto",
                "wait_ms": 2000,
                "steps": [
                    {"id": "s1", "op": "tokenize", "arguments": {"text": "hello"}, "approval_required": true},
                    {"id": "s2", "op": "models", "arguments": {}}
                ]
            }
        }))
        .send()
        .unwrap();
    assert_eq!(r.status(), 200);
    let run_id = r.json::<Value>().unwrap()["result"]["run"]["run_id"].as_str().unwrap().to_string();

    // Verify Alice sees harness:* events on SSE
    let mut saw_harness = false;
    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline {
        if let Some(Ok(line)) = sse_lines.next() {
            if line.contains("\"harness") {
                saw_harness = true;
                break;
            }
        } else {
            break;
        }
    }
    assert!(saw_harness, "playbook owner Alice must receive harness:* SSE events");

    // Bob cannot pause/cancel/read Alice's run
    for action in ["pause", "cancel"] {
        let res = http
            .post(format!("{base}/api/v1/call"))
            .header("Authorization", format!("Bearer {tok_bob}"))
            .json(&json!({"op": "harness_control", "arguments": {"run_id": run_id, "action": action}}))
            .send()
            .unwrap();
        assert_eq!(res.status(), 403, "bob must not {action} alice harness run");
    }
    let st_bob = http
        .post(format!("{base}/api/v1/call"))
        .header("Authorization", format!("Bearer {tok_bob}"))
        .json(&json!({"op": "harness_status", "arguments": {"run_id": run_id}}))
        .send()
        .unwrap();
    assert_eq!(st_bob.status(), 403);

    // Operator rejects Alice's gated step -> state stays "cancelled" (never flips to "failed")
    let rej = http
        .post(format!("{base}/api/v1/call"))
        .header("Authorization", format!("Bearer {tok_op}"))
        .json(&json!({"op": "harness_control", "arguments": {"run_id": run_id, "action": "reject"}}))
        .send()
        .unwrap();
    assert_eq!(rej.status(), 200);
    std::thread::sleep(Duration::from_millis(200));
    let st_alice = http
        .post(format!("{base}/api/v1/call"))
        .header("Authorization", format!("Bearer {tok_alice}"))
        .json(&json!({"op": "harness_status", "arguments": {"run_id": run_id}}))
        .send()
        .unwrap();
    assert_eq!(st_alice.json::<Value>().unwrap()["result"]["run"]["state"], "cancelled");

    // Built-in templates circuit_discovery & steering_calibration run cleanly on tiny-dense
    for tpl in ["circuit_discovery", "steering_calibration"] {
        let res = http
            .post(format!("{base}/api/v1/call"))
            .header("Authorization", format!("Bearer {tok_alice}"))
            .json(&json!({
                "op": "harness_run",
                "arguments": {
                    "template": tpl,
                    "model": "tiny-dense",
                    "prompt": "Testing standalone interpretability",
                    "approval_policy": "auto",
                    "wait_ms": 10000
                }
            }))
            .send()
            .unwrap()
            .json::<Value>()
            .unwrap();
        assert_eq!(res["ok"], true, "{tpl} failed: {res}");
        assert_eq!(res["result"]["run"]["state"], "done", "{tpl} did not finish done: {res}");
    }
    srv.stop();
}

#[test]
fn workflow_depth_fanout_branch_and_data_transform_sandbox() {
    let tmp = TempDir::new("wf");
    let ctx = Ctx::open(tiny_root()).unwrap();
    ctx.auth.configure(Some(tmp.path().join("auth.json")), None, vec![tmp.path().to_path_buf()], true).unwrap();
    ctx.auth.upsert_user("alice", Some("alice-pass-123"), Role::Researcher, true).unwrap();
    let alice_p = ctx.auth.authenticate_password("127.0.0.1", "alice", "alice-pass-123").unwrap().2;
    let alice_c = Caller::new("t", "alice", false).with_principal(alice_p);

    // 1. Self-recursive workflow stops immediately via depth/cycle guard
    ctx.workflows.set_dir(Some(tmp.path().join("wf")));
    let rec_wf = WorkflowGraph {
        schema: WORKFLOW_SCHEMA.into(),
        id: "self-rec".into(),
        name: "Self Recursion".into(),
        description: String::new(),
        tags: vec![],
        nodes: vec![GraphNode {
            id: "r".into(),
            kind: NodeKind::Op,
            label: "recurse".into(),
            op: Some("workflow_run".into()),
            arguments: json!({"id": "self-rec", "wait": true}),
            position: NodePos::default(),
            node: None,
            continue_on_error: false,
        }],
        edges: vec![],
        updated_utc: None,
    };
    ctx.workflows.save(&alice_c, rec_wf.clone()).unwrap();
    let r = ctx.workflows.run_graph(&ctx, alice_c.clone(), rec_wf, Value::Null, true).unwrap();
    assert_eq!(r.state, "failed");

    // 2. Branch skips downstream Op on untaken port
    let branch_wf = WorkflowGraph {
        schema: WORKFLOW_SCHEMA.into(),
        id: "br".into(),
        name: "Branch".into(),
        description: String::new(),
        tags: vec![],
        nodes: vec![
            GraphNode {
                id: "b".into(),
                kind: NodeKind::Branch,
                label: "cond".into(),
                op: None,
                arguments: json!({"value": 1, "op": "eq", "compare_to": 2}),
                position: NodePos::default(),
                node: None,
                continue_on_error: false,
            },
            GraphNode {
                id: "t".into(),
                kind: NodeKind::Op,
                label: "true-only".into(),
                op: Some("models".into()),
                arguments: json!({}),
                position: NodePos::default(),
                node: None,
                continue_on_error: false,
            },
        ],
        edges: vec![GraphEdge {
            id: "e1".into(),
            from_node: "b".into(),
            from_path: "true_out".into(),
            to_node: "t".into(),
            to_arg: "unused".into(),
        }],
        updated_utc: None,
    };
    let br_res = ctx.workflows.run_graph(&ctx, alice_c.clone(), branch_wf, Value::Null, true).unwrap();
    assert_eq!(br_res.state, "done");
    let t_node = &br_res.node_results["t"];
    assert_eq!(t_node.status, "skipped", "untaken branch target must be skipped, got: {t_node:?}");

    // 3. Fanout rejects > 512 items & non-array items
    let big_items: Vec<Value> = (0..520).map(|i| json!(i)).collect();
    let big_err = ctx.call(
        &alice_c,
        "fo-cap",
        "batch_fanout",
        json!({"op": "tokenize", "items": big_items, "item_arg": "text"}),
    ).unwrap_err();
    assert!(big_err.to_string().contains("512"));

    let bad_fo = WorkflowGraph {
        schema: WORKFLOW_SCHEMA.into(),
        id: "fo-bad".into(),
        name: "Fanout Bad".into(),
        description: String::new(),
        tags: vec![],
        nodes: vec![GraphNode {
            id: "f".into(),
            kind: NodeKind::Fanout,
            label: "f".into(),
            op: Some("tokenize".into()),
            arguments: json!({"items": "not-an-array", "item_arg": "text"}),
            position: NodePos::default(),
            node: None,
            continue_on_error: false,
        }],
        edges: vec![],
        updated_utc: None,
    };
    let bad_fo_res = ctx.workflows.run_graph(&ctx, alice_c.clone(), bad_fo, Value::Null, true).unwrap();
    assert_eq!(bad_fo_res.state, "failed");

    // 4. Sandboxed Researcher running workflow_run containing Transform/data_transform path: "a" is NOT blocked
    let dt_wf = WorkflowGraph {
        schema: WORKFLOW_SCHEMA.into(),
        id: "dt-ok".into(),
        name: "Data Transform".into(),
        description: String::new(),
        tags: vec![],
        nodes: vec![GraphNode {
            id: "x".into(),
            kind: NodeKind::Transform,
            label: "extract".into(),
            op: None,
            arguments: json!({"mode": "extract", "input": {"a": 99}, "path": "a"}),
            position: NodePos::default(),
            node: None,
            continue_on_error: false,
        }],
        edges: vec![],
        updated_utc: None,
    };
    let run_ok = ctx.call(
        &alice_c,
        "wf-dt",
        "workflow_run",
        json!({"graph": dt_wf, "wait": true}),
    );
    assert!(run_ok.is_ok(), "data_transform JSON selector blocked falsely: {:?}", run_ok.err());
}

#[test]
fn mcp_rbac_cancel_isolation_and_protocol_validation() {
    let tmp = TempDir::new("mcp");
    let ctx = Ctx::open(tiny_root()).unwrap();
    ctx.auth.configure(Some(tmp.path().join("auth.json")), None, vec![tmp.path().to_path_buf()], true).unwrap();
    ctx.auth.upsert_user("admin", Some("admin-pass-123"), Role::Admin, true).unwrap();
    ctx.auth.upsert_user("viewer", Some("viewer-pass-123"), Role::Viewer, true).unwrap();

    let admin_p = ctx.auth.authenticate_password("127.0.0.1", "admin", "admin-pass-123").unwrap().2;
    let (_ka, admin_tok) = ctx.auth.create_key_as(&admin_p, "adm", Role::Admin, None, vec![], None, None).unwrap();
    let (_kv, limited_tok) = ctx
        .auth
        .create_key_as(
            &admin_p,
            "view-lim",
            Role::Viewer,
            Some(vec!["models".into()]),
            vec!["artifacts_list".into(), "artifact_read".into()],
            None,
            None,
        )
        .unwrap();

    let admin_caller = Caller::new("test", "admin", false).with_principal(admin_p.clone());
    let art = tachibana::bus::CallFrame::new(&ctx.bus, &admin_caller, "art-gen");
    let rec = ctx.harness.record_artifact("note", "secret-title".into(), "script_run", None, None, json!({"secret": 123}));
    drop(art);

    let mut srv = server::spawn_background(ctx.clone(), ServeOptions { bind: SocketAddr::from(([127, 0, 0, 1], 0)), ..Default::default() }).unwrap();
    let base = srv.base_url();
    let http = HttpClient::new();

    // 1. Scoped key sees ONLY "models" in tools/list
    let tl = http
        .post(format!("{base}/mcp"))
        .header("Authorization", format!("Bearer {limited_tok}"))
        .json(&json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}))
        .send()
        .unwrap()
        .json::<Value>()
        .unwrap();
    let tools = tl["result"]["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0]["name"], "models");

    // 2. Scoped key CANNOT bypass deny_ops via resources/list or resources/read
    let rl = http
        .post(format!("{base}/mcp"))
        .header("Authorization", format!("Bearer {limited_tok}"))
        .json(&json!({"jsonrpc": "2.0", "id": 2, "method": "resources/list", "params": {}}))
        .send()
        .unwrap()
        .json::<Value>()
        .unwrap();
    assert!(rl.get("error").is_some(), "resources/list must fail RBAC for limited key: {rl}");

    let rr = http
        .post(format!("{base}/mcp"))
        .header("Authorization", format!("Bearer {limited_tok}"))
        .json(&json!({"jsonrpc": "2.0", "id": 3, "method": "resources/read", "params": {"uri": rec.uri}}))
        .send()
        .unwrap()
        .json::<Value>()
        .unwrap();
    assert!(rr.get("error").is_some(), "resources/read must fail RBAC for limited key: {rr}");

    // 3. Unprivileged viewer CANNOT cancel Admin's in-flight call via notifications/cancelled,
    // while Admin's own notifications/cancelled DOES cancel mcp-http-<id>
    let base_c = base.clone();
    let admin_tok_c = admin_tok.clone();
    let slow = std::thread::spawn(move || {
        let client = HttpClient::builder().timeout(Duration::from_secs(10)).build().unwrap();
        let t0 = Instant::now();
        let resp = client
            .post(format!("{base_c}/mcp"))
            .header("Authorization", format!("Bearer {admin_tok_c}"))
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 9001,
                "method": "tools/call",
                "params": {"name": "events", "arguments": {"wait_ms": 4000, "topics": ["never_emit_xyz"]}}
            }))
            .send()
            .unwrap()
            .json::<Value>()
            .unwrap();
        (t0.elapsed(), resp)
    });
    std::thread::sleep(Duration::from_millis(250));

    // Limited viewer attempts cancel -> must NOT cancel Admin's call
    let c_bad = http
        .post(format!("{base}/mcp"))
        .header("Authorization", format!("Bearer {limited_tok}"))
        .json(&json!({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 9001}}))
        .send()
        .unwrap();
    assert_eq!(c_bad.status(), 202);
    std::thread::sleep(Duration::from_millis(200));
    assert!(!slow.is_finished(), "unprivileged notifications/cancelled killed Admin's call");

    // Admin self-cancels `requestId: 9001` (`mcp-http-9001`) -> completes quickly!
    let c_ok = http
        .post(format!("{base}/mcp"))
        .header("Authorization", format!("Bearer {admin_tok}"))
        .json(&json!({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 9001}}))
        .send()
        .unwrap();
    assert_eq!(c_ok.status(), 202);
    let (elapsed, _resp) = slow.join().unwrap();
    assert!(elapsed < Duration::from_secs(2), "HTTP MCP self-cancel failed; took {elapsed:?}");

    // 4. Malformed JSON -> 400 JSON-RPC -32700; missing method with id -> -32600
    let bad_json = http
        .post(format!("{base}/mcp"))
        .header("Authorization", format!("Bearer {admin_tok}"))
        .header("Content-Type", "application/json")
        .body("{not-json")
        .send()
        .unwrap();
    assert_eq!(bad_json.status(), 400);
    assert_eq!(bad_json.json::<Value>().unwrap()["error"]["code"], -32700);

    let no_method = http
        .post(format!("{base}/mcp"))
        .header("Authorization", format!("Bearer {admin_tok}"))
        .json(&json!({"jsonrpc": "2.0", "id": 77, "params": {}}))
        .send()
        .unwrap()
        .json::<Value>()
        .unwrap();
    assert_eq!(no_method["error"]["code"], -32600);

    srv.stop();
}

#[test]
fn auth_path_sandbox_key_budget_hierarchy_and_sse_revocation() {
    let tmp = TempDir::new("auth-hard");
    let workspace = tmp.path().join("workspace");
    let outside = tmp.path().join("outside");
    std::fs::create_dir_all(&workspace).unwrap();
    std::fs::create_dir_all(&outside).unwrap();
    let secret_file = outside.join("secret.jsonl");
    std::fs::write(&secret_file, "{}\n").unwrap();

    let ctx = Ctx::open(tiny_root()).unwrap();
    ctx.auth.configure(Some(tmp.path().join("auth.json")), None, vec![workspace.clone()], true).unwrap();
    ctx.auth.upsert_user("admin", Some("admin-pass-123"), Role::Admin, true).unwrap();
    ctx.auth.upsert_user("op", Some("op-pass-123"), Role::Operator, true).unwrap();
    ctx.auth.upsert_user("res", Some("res-pass-123"), Role::Researcher, true).unwrap();

    let admin_p = ctx.auth.authenticate_password("127.0.0.1", "admin", "admin-pass-123").unwrap().2;
    let op_p = ctx.auth.authenticate_password("127.0.0.1", "op", "op-pass-123").unwrap().2;
    let res_p = ctx.auth.authenticate_password("127.0.0.1", "res", "res-pass-123").unwrap().2;

    let (admin_k, admin_tok) = ctx.auth.create_key_as(&admin_p, "adm-key", Role::Admin, None, vec![], None, None).unwrap();
    let (_op_k, op_tok) = ctx.auth.create_key_as(&op_p, "op-key", Role::Operator, None, vec![], None, None).unwrap();
    let (_res_k, res_tok) = ctx.auth.create_key_as(&res_p, "res-key", Role::Researcher, None, vec![], None, None).unwrap();

    let mut srv = server::spawn_background(ctx.clone(), ServeOptions { bind: SocketAddr::from(([127, 0, 0, 1], 0)), ..Default::default() }).unwrap();
    let base = srv.base_url();
    let http = HttpClient::new();

    // 1. watch & suite_compare & relative sandbox escapes blocked (403)
    let w_res = http
        .post(format!("{base}/api/v1/call"))
        .header("Authorization", format!("Bearer {res_tok}"))
        .json(&json!({"op": "watch", "arguments": {"summarize": secret_file, "wait_ms": 100}}))
        .send()
        .unwrap();
    assert_eq!(w_res.status(), 403, "watch.summarize bypassed sandbox");

    let sc_res = http
        .post(format!("{base}/api/v1/call"))
        .header("Authorization", format!("Bearer {res_tok}"))
        .json(&json!({"op": "suite_compare", "arguments": {"a": "outside_bare_name.json", "b": "outside_bare_name.json"}}))
        .send()
        .unwrap();
    assert_eq!(sc_res.status(), 403, "suite_compare bare CWD path bypassed sandbox");

    // 2. Operator cannot revoke Admin key
    let rev = http
        .post(format!("{base}/api/v1/call"))
        .header("Authorization", format!("Bearer {op_tok}"))
        .json(&json!({"op": "auth_key_revoke", "arguments": {"id": admin_k.id}}))
        .send()
        .unwrap();
    assert_eq!(rev.status(), 403, "operator must not revoke admin key");

    // 3. Sibling child keys share parent max_calls (3 total)
    let (_pk, parent_tok) = ctx
        .auth
        .create_key_as(
            &admin_p,
            "parent",
            Role::Operator,
            Some(vec!["auth_key_create".into(), "models".into()]),
            vec![],
            Some(Budget { max_calls: Some(4), max_wall_ms: None }),
            None,
        )
        .unwrap();
    let mut children = Vec::new();
    for i in 0..2 {
        let r = http
            .post(format!("{base}/api/v1/call"))
            .header("Authorization", format!("Bearer {parent_tok}"))
            .json(&json!({"op": "auth_key_create", "arguments": {"label": format!("c{i}"), "role": "operator", "max_calls": 2}}))
            .send()
            .unwrap();
        assert_eq!(r.status(), 200);
        children.push(r.json::<Value>().unwrap()["result"]["token"].as_str().unwrap().to_string());
    }
    // 2 calls already spent creating children, only 2 parent calls remain!
    let mut ok_calls = 0;
    for ctok in &children {
        for _ in 0..2 {
            let r = http
                .post(format!("{base}/api/v1/call"))
                .header("Authorization", format!("Bearer {ctok}"))
                .json(&json!({"op": "models", "arguments": {}}))
                .send()
                .unwrap();
            if r.status() == 200 {
                ok_calls += 1;
            }
        }
    }
    assert_eq!(ok_calls, 2, "sibling children exceeded parent remaining budget (spent={ok_calls})");

    // 4. Live SSE closes immediately after API key revocation
    let (_ek, eph_tok) = ctx.auth.create_key_as(&admin_p, "sse-eph", Role::Admin, None, vec![], None, None).unwrap();
    let sse = HttpClient::builder()
        .timeout(Duration::from_secs(6))
        .build()
        .unwrap()
        .get(format!("{base}/api/v1/events"))
        .header("Authorization", format!("Bearer {eph_tok}"))
        .send()
        .unwrap();
    assert_eq!(sse.status(), 200);
    let sse_join = std::thread::spawn(move || {
        let mut r = BufReader::new(sse);
        let mut s = String::new();
        while let Ok(n) = r.read_line(&mut s) {
            if n == 0 {
                break;
            }
            s.clear();
        }
    });
    std::thread::sleep(Duration::from_millis(150));
    let rev_ok = http
        .post(format!("{base}/api/v1/call"))
        .header("Authorization", format!("Bearer {admin_tok}"))
        .json(&json!({"op": "auth_key_revoke", "arguments": {"id": _ek.id}}))
        .send()
        .unwrap();
    assert_eq!(rev_ok.status(), 200);
    // Stream must terminate cleanly on key revocation within recheck window (< 4s)
    let start = Instant::now();
    while !sse_join.is_finished() && start.elapsed() < Duration::from_secs(4) {
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(sse_join.is_finished(), "revoked bearer token SSE stream failed to close");
    let _ = sse_join.join();
    srv.stop();
}

#[test]
fn cluster_self_loop_and_hop_limit() {
    let tmp = TempDir::new("cluster");
    let ctx_a = Ctx::open(tiny_root()).unwrap();
    let ctx_b = Ctx::open(tiny_root()).unwrap();
    ctx_a.auth.configure(Some(tmp.path().join("auth_a.json")), None, vec![tmp.path().to_path_buf()], true).unwrap();
    ctx_b.auth.configure(Some(tmp.path().join("auth_b.json")), None, vec![tmp.path().to_path_buf()], true).unwrap();
    ctx_a.cluster.configure(Some("node-alpha".into()), None, vec![], None).unwrap();
    ctx_b.cluster.configure(Some("node-beta".into()), None, vec![], None).unwrap();

    let (_ka, tok_a) = ctx_a.auth.create_key("peer-a", Role::Admin, None, vec![], None, None, None).unwrap();
    let (_kb, tok_b) = ctx_b.auth.create_key("peer-b", Role::Admin, None, vec![], None, None, None).unwrap();

    let mut srv_a = server::spawn_background(ctx_a.clone(), ServeOptions { bind: SocketAddr::from(([127, 0, 0, 1], 0)), ..Default::default() }).unwrap();
    let mut srv_b = server::spawn_background(ctx_b.clone(), ServeOptions { bind: SocketAddr::from(([127, 0, 0, 1], 0)), ..Default::default() }).unwrap();

    // 1. Self-loop peer registration rejected
    let self_err = ctx_a
        .call(
            &Caller::cli(),
            "self-reg",
            "cluster_node_add",
            json!({"name": "self", "url": srv_a.base_url(), "token": tok_a, "probe": false}),
        )
        .unwrap_err();
    assert!(self_err.to_string().contains("local node") || self_err.to_string().contains("itself"), "got: {self_err:#}");

    // 2. Mutual peers A <-> B cannot bounce > 1 cycle via cluster_dispatch
    ctx_a.call(&Caller::cli(), "reg-b", "cluster_node_add", json!({"name": "node-beta", "url": srv_b.base_url(), "token": tok_b, "probe": false})).unwrap();
    ctx_b.call(&Caller::cli(), "reg-a", "cluster_node_add", json!({"name": "node-alpha", "url": srv_a.base_url(), "token": tok_a, "probe": false})).unwrap();

    let loop_err = ctx_a
        .call(
            &Caller::cli(),
            "bounce",
            "cluster_dispatch",
            json!({
                "node": "node-beta",
                "op": "cluster_dispatch",
                "arguments": {"node": "node-alpha", "op": "models", "arguments": {}}
            }),
        )
        .unwrap_err();
    assert!(
        loop_err.to_string().contains("loop") || loop_err.to_string().contains("visited") || loop_err.to_string().contains("hop"),
        "expected cluster loop guard error, got: {loop_err:#}"
    );

    srv_a.stop();
    srv_b.stop();
}
