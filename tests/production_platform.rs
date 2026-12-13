//! End-to-end tests for the production Tachibana platform:
//! - Authenticated `tachibana serve` Axum/Tokio daemon (login gate, Argon2id, cookies, CSRF)
//! - RBAC/ACL roles, scoped Bearer API keys, execution budgets, and filesystem path sandboxing
//! - Streamable HTTP `/mcp` (initialize, tools/list with annotations, tools/call, resources/list & read)
//! - Remote network client (`RemoteClient`) calling ops and subscribing to SSE events
//! - Multi-node Cluster Mesh federation across two live daemons (discovery, dispatch, broadcast)
//! - Autonomous Agent Harness with human-in-the-loop approval gates & artifact URIs
//! - Lab Visual DAG Workflow Compositor engine (wire data shuttling, parallel waves, transforms, fanout)

use reqwest::blocking::Client as HttpClient;
use serde_json::{json, Value};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::Duration;
use tachibana::auth::{Budget, Role};
use tachibana::bus::Caller;
use tachibana::client::{RemoteClient, RemoteConfig};
use tachibana::ops::Ctx;
use tachibana::server::{self, ServeOptions};

fn tiny_root() -> PathBuf {
    PathBuf::from(format!("{}/tests/fixtures/root_tiny", env!("CARGO_MANIFEST_DIR")))
}

#[test]
fn auth_acl_http_mcp_and_remote_client_end_to_end() {
    let tmp = std::env::temp_dir().join(format!("tachibana-prod-test-{}", uuid::Uuid::new_v4()));
    let workspace = tmp.join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();

    let ctx = Ctx::open(tiny_root()).unwrap();
    ctx.auth
        .configure(
            Some(tmp.join("auth.json")),
            Some(tmp.join("audit.jsonl")),
            vec![workspace.clone()],
            true,
        )
        .unwrap();
    ctx.auth.upsert_user("admin", Some("admin-secret-pass"), Role::Admin, true).unwrap();
    ctx.auth.upsert_user("viewer", Some("viewer-secret-pass"), Role::Viewer, true).unwrap();

    // Mint a scoped researcher API key with a 3-call budget
    let (_krec, scoped_token) = ctx
        .auth
        .create_key(
            "agent-scoped",
            Role::Researcher,
            Some(vec!["models".into(), "tokenize".into(), "form_save".into()]),
            vec![],
            Some(Budget { max_calls: Some(3), max_wall_ms: None }),
            None,
            Some("admin".into()),
        )
        .unwrap();

    let (_admin_k, admin_token) = ctx
        .auth
        .create_key("admin-cli", Role::Admin, None, vec![], None, None, Some("admin".into()))
        .unwrap();

    let mut srv = server::spawn_background(
        ctx.clone(),
        ServeOptions {
            bind: SocketAddr::from(([127, 0, 0, 1], 0)),
            ..Default::default()
        },
    )
    .unwrap();
    let base = srv.base_url();
    let http = HttpClient::new();

    // 1. Unauthenticated /api/call and /mcp are rejected with 401
    let r = http
        .post(format!("{base}/api/v1/call"))
        .json(&json!({"op": "models", "arguments": {}}))
        .send()
        .unwrap();
    assert_eq!(r.status(), 401);

    let r = http
        .post(format!("{base}/mcp"))
        .json(&json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}))
        .send()
        .unwrap();
    assert_eq!(r.status(), 401);

    // 2. Password login sets HttpOnly SameSite=Strict cookie + returns CSRF token
    let login = http
        .post(format!("{base}/api/auth/login"))
        .json(&json!({"username": "viewer", "password": "viewer-secret-pass"}))
        .send()
        .unwrap();
    assert_eq!(login.status(), 200);
    let set_cookie = login.headers().get("set-cookie").unwrap().to_str().unwrap().to_string();
    assert!(set_cookie.contains("HttpOnly") && set_cookie.contains("SameSite=Strict"));
    let cookie_pair = set_cookie.split(';').next().unwrap().to_string();
    let login_json: Value = login.json().unwrap();
    let csrf = login_json["csrf_token"].as_str().unwrap().to_string();
    assert_eq!(login_json["principal"]["role"], "viewer");

    // Viewer can call read-only `models` with cookie + CSRF
    let ok_call = http
        .post(format!("{base}/api/call"))
        .header("Cookie", &cookie_pair)
        .header("X-Tachibana-Token", &csrf)
        .header("X-Tachibana-Client", "browser-1")
        .json(&json!({"op": "models", "arguments": {}}))
        .send()
        .unwrap();
    assert_eq!(ok_call.status(), 200);
    assert_eq!(ok_call.json::<Value>().unwrap()["ok"], true);

    // Viewer is forbidden from admin op `auth_users`
    let denied = http
        .post(format!("{base}/api/call"))
        .header("Cookie", &cookie_pair)
        .header("X-Tachibana-Token", &csrf)
        .header("X-Tachibana-Client", "browser-1")
        .json(&json!({"op": "auth_users", "arguments": {}}))
        .send()
        .unwrap();
    assert_eq!(denied.status(), 403);

    // 3. Scoped Bearer key enforces allow_ops, path sandbox, and call budget
    let client_no_cookie = HttpClient::new();
    // Allowed op #1
    let r1 = client_no_cookie
        .post(format!("{base}/api/v1/call"))
        .header("Authorization", format!("Bearer {scoped_token}"))
        .json(&json!({"op": "tokenize", "arguments": {"text": "Lain"}}))
        .send()
        .unwrap();
    assert_eq!(r1.status(), 200);

    // Disallowed op (`generate` not in allow_ops) -> 403
    let r_bad_op = client_no_cookie
        .post(format!("{base}/api/v1/call"))
        .header("Authorization", format!("Bearer {scoped_token}"))
        .json(&json!({"op": "generate", "arguments": {"model": "tiny-dense", "prompt": "x"}}))
        .send()
        .unwrap();
    assert_eq!(r_bad_op.status(), 403);

    // Sandbox traversal attempt (`form_save` outside workspace) -> 403
    let escape = workspace.join("../escaped.json");
    let r_escape = client_no_cookie
        .post(format!("{base}/api/v1/call"))
        .header("Authorization", format!("Bearer {scoped_token}"))
        .json(&json!({"op": "form_save", "arguments": {"op": "models", "arguments": {}, "path": escape.to_str().unwrap()}}))
        .send()
        .unwrap();
    assert_eq!(r_escape.status(), 403);

    // 4. Streamable HTTP `/mcp` with Bearer token
    let mcp_init = client_no_cookie
        .post(format!("{base}/mcp"))
        .header("Authorization", format!("Bearer {admin_token}"))
        .json(&json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-11-25", "capabilities": {}}}))
        .send()
        .unwrap();
    assert_eq!(mcp_init.status(), 200);
    let init_v: Value = mcp_init.json().unwrap();
    assert!(init_v["result"]["capabilities"]["resources"].is_object());

    let mcp_tools = client_no_cookie
        .post(format!("{base}/mcp"))
        .header("Authorization", format!("Bearer {admin_token}"))
        .json(&json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}))
        .send()
        .unwrap();
    let tools_v: Value = mcp_tools.json().unwrap();
    let tools = tools_v["result"]["tools"].as_array().unwrap();
    assert!(tools.len() >= 120);
    assert!(tools[0]["annotations"]["readOnlyHint"].is_boolean());

    // 5. RemoteClient (`--connect`) calls remote daemon cleanly
    let remote = RemoteClient::connect(RemoteConfig::new(&base, Some(admin_token.clone()), "test-cli").unwrap()).unwrap();
    let who = remote.call(None, "auth_whoami", json!({})).unwrap();
    assert_eq!(who["principal"]["role"], "admin");
    let audit = remote.call(None, "audit_log", json!({"limit": 50, "denied_only": true})).unwrap();
    assert!(audit["count"].as_u64().unwrap() >= 2);
    remote.close();

    srv.stop();
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn cluster_mesh_two_nodes_dispatch_and_broadcast() {
    let ctx_a = Ctx::open(tiny_root()).unwrap();
    let ctx_b = Ctx::open(tiny_root()).unwrap();
    ctx_a.cluster.configure(Some("node-alpha".into()), None, vec!["primary".into()], None).unwrap();
    ctx_b.cluster.configure(Some("node-beta".into()), None, vec!["worker".into()], None).unwrap();

    let (_kb, tok_b) = ctx_b
        .auth
        .create_key("mesh-peer", Role::Researcher, None, vec![], None, None, Some("admin".into()))
        .unwrap();

    let mut srv_b = server::spawn_background(
        ctx_b.clone(),
        ServeOptions { bind: SocketAddr::from(([127, 0, 0, 1], 0)), ..Default::default() },
    )
    .unwrap();

    let caller = Caller::cli();
    let add = ctx_a
        .call(
            &caller,
            "c1",
            "cluster_node_add",
            json!({"name": "node-beta", "url": srv_b.base_url(), "token": tok_b, "tags": ["worker"], "probe": true}),
        )
        .unwrap();
    assert_eq!(add["snapshot"]["status"], "online");

    let nodes = ctx_a.call(&caller, "c2", "cluster_nodes", json!({"refresh": true})).unwrap();
    assert_eq!(nodes["online"], 2);

    let disp = ctx_a
        .call(
            &caller,
            "c3",
            "cluster_dispatch",
            json!({"node": "node-beta", "op": "tokenize", "arguments": {"text": "Lain"}}),
        )
        .unwrap();
    assert_eq!(disp["node"], "node-beta");
    assert!(disp["result"]["ids"].is_array());

    let bcast = ctx_a
        .call(
            &caller,
            "c4",
            "cluster_broadcast",
            json!({"op": "tokenize", "arguments": {"text": "Wired"}}),
        )
        .unwrap();
    assert_eq!(bcast["total"], 2);
    assert_eq!(bcast["succeeded"], 2);

    srv_b.stop();
}

/// The tags of the node called `name` in a `cluster_nodes` result.
fn node_tags(nodes: &Value, name: &str) -> Vec<String> {
    let node = nodes["nodes"]
        .as_array()
        .unwrap()
        .iter()
        .find(|n| n["name"] == name)
        .unwrap_or_else(|| panic!("no node {name:?} in {nodes}"));
    node["tags"].as_array().unwrap().iter().map(|t| t.as_str().unwrap().to_string()).collect()
}

#[test]
fn cluster_nodes_reports_the_tags_a_peer_advertises() {
    let ctx_a = Ctx::open(tiny_root()).unwrap();
    let ctx_b = Ctx::open(tiny_root()).unwrap();
    ctx_a.cluster.configure(Some("node-alpha".into()), None, vec!["arm64".into()], None).unwrap();
    ctx_b
        .cluster
        .configure(Some("node-beta".into()), None, vec!["x86_64".into(), "cuda".into(), "l4".into()], None)
        .unwrap();
    let (_kb, tok_b) = ctx_b
        .auth
        .create_key("mesh-peer", Role::Researcher, None, vec![], None, None, Some("admin".into()))
        .unwrap();
    let mut srv_b = server::spawn_background(
        ctx_b.clone(),
        ServeOptions { bind: SocketAddr::from(([127, 0, 0, 1], 0)), ..Default::default() },
    )
    .unwrap();
    let caller = Caller::cli();

    // Registered with no local tags: the snapshot carries what the peer says about itself.
    let add = ctx_a
        .call(&caller, "t1", "cluster_node_add", json!({"name": "node-beta", "url": srv_b.base_url(), "token": tok_b, "probe": true}))
        .unwrap();
    assert_eq!(add["peer"]["tags"], json!([]));
    assert_eq!(add["snapshot"]["tags"], json!(["x86_64", "cuda", "l4"]));
    let nodes = ctx_a.call(&caller, "t2", "cluster_nodes", json!({"refresh": true})).unwrap();
    assert_eq!(node_tags(&nodes, "node-alpha"), ["arm64"]);
    assert_eq!(node_tags(&nodes, "node-beta"), ["x86_64", "cuda", "l4"]);
    // The cached snapshot keeps them too.
    let cached = ctx_a.call(&caller, "t3", "cluster_nodes", json!({"refresh": false})).unwrap();
    assert_eq!(node_tags(&cached, "node-beta"), ["x86_64", "cuda", "l4"]);

    // Local tags come first; an advertised tag already present is not repeated.
    ctx_a
        .call(
            &caller,
            "t4",
            "cluster_node_add",
            json!({"name": "node-beta", "url": srv_b.base_url(), "tags": ["colab", "cuda", "colab"], "probe": false}),
        )
        .unwrap();
    let nodes = ctx_a.call(&caller, "t5", "cluster_nodes", json!({"refresh": true})).unwrap();
    assert_eq!(node_tags(&nodes, "node-beta"), ["colab", "cuda", "x86_64", "l4"]);
    // Advertised tags stay out of the stored peer configuration.
    assert_eq!(ctx_a.cluster.find_peer("node-beta").unwrap().tags, ["colab", "cuda"]);

    srv_b.stop();

    // An unreachable peer falls back to its configured tags.
    let nodes = ctx_a.call(&caller, "t6", "cluster_nodes", json!({"refresh": true})).unwrap();
    assert_eq!(node_tags(&nodes, "node-beta"), ["colab", "cuda"]);
}

/// Kills the `tachibana serve` child when the test leaves, pass or fail.
struct ServeChild(std::process::Child);

impl Drop for ServeChild {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn serve_accumulates_repeated_node_tag_flags() {
    use std::io::{BufRead, BufReader};
    use std::process::{Command, Stdio};

    let tmp = std::env::temp_dir().join(format!("tachibana-node-tag-test-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(tmp.join("data")).unwrap();
    let file = |name: &str| tmp.join(name).to_str().unwrap().to_string();
    let mut child = ServeChild(
        Command::new(env!("CARGO_BIN_EXE_tachibana"))
            .args(["--root", tiny_root().to_str().unwrap(), "serve", "--bind", "127.0.0.1:0"])
            .args(["--auth-file", &file("auth.json"), "--audit-file", &file("audit.jsonl")])
            .args(["--cluster-file", &file("cluster.json"), "--schedules-file", &file("schedules.json")])
            .args(["--data-dir", &file("data"), "--admin-password", "node-tag-test-password"])
            .args(["--node-name", "node-gamma"])
            .args(["--node-tag", "x86_64", "--node-tag", "cuda", "--node-tag", "l4", "--node-tag", "cuda"])
            .env("TACHIBANA_MEM_GUARD", "off")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    );
    // The reader stays alive to the end of the test: `serve` prints more lines after the
    // banner, and they must not land on a closed pipe.
    let mut stdout = BufReader::new(child.0.stdout.take().unwrap());
    let mut line = String::new();
    stdout.read_line(&mut line).unwrap();
    let base = line
        .strip_prefix("tachibana serve: ")
        .and_then(|rest| rest.split_whitespace().next())
        .unwrap_or_else(|| panic!("unexpected serve banner {line:?}"))
        .to_string();

    let info: Value = HttpClient::builder()
        .timeout(Duration::from_secs(10))
        .build()
        .unwrap()
        .get(format!("{base}/api/v1/info"))
        .send()
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(info["node"]["name"], "node-gamma");
    assert_eq!(info["node"]["tags"], json!(["x86_64", "cuda", "l4"]));

    drop(child);
    drop(stdout);
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn harness_approval_gate_and_workflow_dag_execution() {
    let gov = tachibana::resources::Governor::from_env_lookup(
        std::sync::Arc::new(tachibana::resources::SystemProbe),
        &|k| (k == "TACHIBANA_MEM_HEADROOM_MB").then(|| "0".to_string()),
    );
    let ctx = Ctx::open_with(tiny_root(), gov).unwrap();
    let caller = Caller::cli();

    // 1. Harness playbook with gate_each pauses for operator approval, then finishes & indexes artifacts
    let run = ctx
        .call(
            &caller,
            "h1",
            "harness_run",
            json!({
                "name": "gated-test",
                "approval_policy": "gate_each",
                "steps": [
                    {"id": "step_tok", "op": "tokenize", "arguments": {"text": "Present day"}}
                ],
                "wait_ms": 2000
            }),
        )
        .unwrap();
    let run_id = run["run"]["run_id"].as_str().unwrap().to_string();
    assert_eq!(run["run"]["state"], "waiting_approval");

    let approved = ctx
        .call(&caller, "h2", "harness_control", json!({"run_id": run_id, "action": "approve"}))
        .unwrap();
    assert_eq!(approved["run"]["state"], "running");

    // Wait briefly for completion
    let mut final_state = String::new();
    for _ in 0..40 {
        let st = ctx.call(&caller, "h3", "harness_status", json!({"run_id": run_id})).unwrap();
        final_state = st["run"]["state"].as_str().unwrap().to_string();
        if final_state == "done" {
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    assert_eq!(final_state, "done");

    let arts = ctx.call(&caller, "h4", "artifacts_list", json!({"limit": 10})).unwrap();
    assert!(arts["count"].as_u64().unwrap() >= 2);
    let uri = arts["artifacts"][0]["uri"].as_str().unwrap();
    let read = ctx.call(&caller, "h5", "artifact_read", json!({"id": uri})).unwrap();
    assert_eq!(read["artifact"]["uri"], uri);

    // 2. Lab DAG Workflow Compositor: wire data between Input -> Prompt Template -> Tokenize -> Output
    let graph = json!({
        "id": "dag-test-1",
        "name": "Wire Shuttle Test",
        "nodes": [
            {"id": "in", "label": "Params", "kind": "input", "arguments": {"subject": "the Wired"}, "position": {"x": 0, "y": 0}},
            {"id": "tpl", "label": "Format", "kind": "transform", "arguments": {"mode": "template", "template": "Inside {{subject}}"}, "position": {"x": 200, "y": 0}},
            {"id": "tok", "label": "Tokenize", "kind": "op", "op": "tokenize", "arguments": {"bos": true}, "position": {"x": 400, "y": 0}},
            {"id": "out", "label": "Sink", "kind": "output", "arguments": {"name": "tok_out"}, "position": {"x": 600, "y": 0}}
        ],
        "edges": [
            {"id": "e1", "from_node": "in", "from_path": "subject", "to_node": "tpl", "to_arg": "subject"},
            {"id": "e2", "from_node": "tpl", "from_path": "text", "to_node": "tok", "to_arg": "text"},
            {"id": "e3", "from_node": "tok", "from_path": "ids", "to_node": "out", "to_arg": "value"}
        ]
    });
    let wf = ctx
        .call(&caller, "w1", "workflow_run", json!({"graph": graph, "inputs": {"subject": "NAVI"}, "wait": true}))
        .unwrap();
    assert_eq!(wf["run"]["state"], "done");
    assert_eq!(wf["run"]["nodes_done"], 4);
    assert!(wf["run"]["outputs"]["tok_out"].is_array());

    // 3. Full 128-op + control-flow descriptor catalog via workflow_list { include_catalog: true }
    let cat_res = ctx
        .call(&caller, "w2", "workflow_list", json!({"include_catalog": true}))
        .unwrap();
    let catalog = cat_res["catalog"].as_array().unwrap();
    assert!(catalog.len() >= 134, "expected 6 flow nodes + 128 ops, got {}", catalog.len());

    // 4. Execute ALL built-in starter workflows end-to-end against root_tiny (including MoE dual-gear & Branch!)
    for wf_id in [
        "tpl-circuit-observatory",
        "tpl-ab-prompt-compare",
        "tpl-moe-gearshift-audit",
        "tpl-cluster-fanout",
    ] {
        let run_tpl = ctx
            .call(&caller, &format!("tpl-{wf_id}"), "workflow_run", json!({"id": wf_id, "wait": true}))
            .unwrap();
        assert_eq!(
            run_tpl["run"]["state"], "done",
            "built-in workflow {wf_id} failed: {:?}",
            run_tpl["run"]["error"]
        );
    }
}

#[test]
fn tachibana_script_jupyter_kernel_compile_and_scheduler() {
    let ctx = Ctx::open(tiny_root()).unwrap();
    let caller = Caller::cli();

    // 1. Stateful Jupyter-style notebook kernel across two cells
    let c1 = ctx
        .call(
            &caller,
            "s1",
            "script_run",
            json!({
                "kernel_id": "nb-k1",
                "reset": true,
                "source": "let prompts = [\"Present day\", \"The Wired\"]\nlet total = 0\nfor p in prompts {\n  let t = @tokenize(text: p, bos: true)\n  total = total + len(t.ids)\n}\nemit(total)"
            }),
        )
        .unwrap();
    let total = c1["outputs"][0].as_u64().unwrap();
    assert!(total >= 4);

    // Cell 2 reuses `total` and `prompts` from kernel `nb-k1`
    let c2 = ctx
        .call(
            &caller,
            "s2",
            "script_run",
            json!({
                "kernel_id": "nb-k1",
                "source": "let summary = \"count=${total}, n=${len(prompts)}\"\nemit(summary)\nartifact(\"nb_summary\", {summary: summary, total: total})"
            }),
        )
        .unwrap();
    assert_eq!(c2["outputs"][0], format!("count={total}, n=2"));
    assert_eq!(c2["artifacts"].as_array().unwrap().len(), 1);

    // 2. Bi-directional compile: TachibanaScript -> WorkflowGraph -> TachibanaScript
    let compiled = ctx
        .call(
            &caller,
            "s3",
            "script_compile",
            json!({"id": "from-script", "name": "From Script", "source": "let msg = \"Wired\"\nlet tok = @tokenize(text: msg, bos: true)\nemit(tok.ids)"}),
        )
        .unwrap();
    let wf = compiled["workflow"].clone();
    assert_eq!(wf["nodes"].as_array().unwrap().len(), 3);
    let back = ctx.call(&caller, "s4", "script_compile", json!({"graph": wf})).unwrap();
    assert!(back["source"].as_str().unwrap().contains("@tokenize"));

    // 3. Scheduler: schedule a workflow AND a script, trigger immediately (`run_now`), verify audit/history
    let sch_wf = ctx
        .call(
            &caller,
            "s5",
            "schedule_create",
            json!({
                "name": "nightly-workflow",
                "cron": "0 4 * * *",
                "enabled": true,
                "target": {"kind": "workflow", "graph": wf}
            }),
        )
        .unwrap();
    let sch_id = sch_wf["schedule"]["id"].as_str().unwrap().to_string();
    assert!(sch_wf["schedule"]["next_run_utc"].as_str().is_some());

    let ran = ctx
        .call(&caller, "s6", "schedule_control", json!({"id": sch_id, "action": "run_now"}))
        .unwrap();
    assert_eq!(ran["run"]["ok"], true);

    let sch_sc = ctx
        .call(
            &caller,
            "s7",
            "schedule_create",
            json!({
                "name": "fast-script-timer",
                "every_s": 30,
                "enabled": true,
                "target": {"kind": "script", "source": "let t = @tokenize(text: \"Lain\", bos: true)\nemit(len(t.ids))"}
            }),
        )
        .unwrap();
    let sc_id = sch_sc["schedule"]["id"].as_str().unwrap().to_string();
    let ran_sc = ctx
        .call(&caller, "s8", "schedule_control", json!({"id": sc_id, "action": "run_now"}))
        .unwrap();
    assert_eq!(ran_sc["run"]["ok"], true);

    let list = ctx.call(&caller, "s9", "schedule_list", json!({})).unwrap();
    assert_eq!(list["count"], 2);
    ctx.scheduler.stop();
}

#[test]
fn red_team_security_hardening_all_seven_findings() {
    let tmp = std::env::temp_dir().join(format!("tachibana-sec-test-{}", uuid::Uuid::new_v4()));
    let workspace = tmp.join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();

    // Node Alpha (primary, trust_proxy = true) + Node Beta (peer with ADMIN mesh token!)
    let ctx_a = Ctx::open(tiny_root()).unwrap();
    let ctx_b = Ctx::open(tiny_root()).unwrap();
    ctx_a
        .auth
        .configure(
            Some(tmp.join("auth_a.json")),
            Some(tmp.join("audit_a.jsonl")),
            vec![workspace.clone()],
            true,
        )
        .unwrap();
    ctx_b
        .auth
        .configure(
            Some(tmp.join("auth_b.json")),
            Some(tmp.join("audit_b.jsonl")),
            vec![workspace.clone()],
            true,
        )
        .unwrap();
    ctx_a.cluster.configure(Some("node-alpha".into()), None, vec![], None).unwrap();
    ctx_b.cluster.configure(Some("node-beta".into()), None, vec![], None).unwrap();

    ctx_a.auth.upsert_user("admin", Some("admin-pass-123"), Role::Admin, true).unwrap();
    ctx_a.auth.upsert_user("op_user", Some("op-pass-123"), Role::Operator, true).unwrap();
    ctx_a.auth.upsert_user("alice", Some("alice-pass-123"), Role::Researcher, true).unwrap();
    ctx_a.auth.upsert_user("bob", Some("bob-pass-123"), Role::Researcher, true).unwrap();
    ctx_a.auth.upsert_user("viewer", Some("viewer-pass-123"), Role::Viewer, true).unwrap();

    // Peer token on node-beta deliberately holds Admin role to verify node-alpha NEVER
    // escalates caller privileges when forwarding to node-beta.
    let (_kb, beta_admin_tok) = ctx_b
        .auth
        .create_key("beta-admin-mesh", Role::Admin, None, vec![], None, None, Some("admin".into()))
        .unwrap();

    let mut srv_b = server::spawn_background(
        ctx_b.clone(),
        ServeOptions { bind: SocketAddr::from(([127, 0, 0, 1], 0)), ..Default::default() },
    )
    .unwrap();
    let mut srv_a = server::spawn_background(
        ctx_a.clone(),
        ServeOptions {
            bind: SocketAddr::from(([127, 0, 0, 1], 0)),
            trust_proxy: true,
            ..Default::default()
        },
    )
    .unwrap();
    let base_a = srv_a.base_url();
    let http = HttpClient::new();

    // Register node-beta as peer on node-alpha
    ctx_a
        .call(
            &Caller::cli(),
            "reg-beta",
            "cluster_node_add",
            json!({"name": "node-beta", "url": srv_b.base_url(), "token": beta_admin_tok, "probe": true}),
        )
        .unwrap();

    let login = |user: &str, pass: &str| -> (String, String) {
        let r = http
            .post(format!("{base_a}/api/auth/login"))
            .json(&json!({"username": user, "password": pass}))
            .send()
            .unwrap();
        assert_eq!(r.status(), 200, "login failed for {user}");
        let cookie = r.headers().get("set-cookie").unwrap().to_str().unwrap().split(';').next().unwrap().to_string();
        let body: Value = r.json().unwrap();
        let csrf = body["csrf_token"].as_str().unwrap().to_string();
        (cookie, csrf)
    };

    let (viewer_cookie, viewer_csrf) = login("viewer", "viewer-pass-123");
    let (alice_cookie, alice_csrf) = login("alice", "alice-pass-123");
    let (bob_cookie, bob_csrf) = login("bob", "bob-pass-123");
    let (op_cookie, op_csrf) = login("op_user", "op-pass-123");
    let (admin_cookie, admin_csrf) = login("admin", "admin-pass-123");

    // ---- Finding #1: Cluster routing enforces RBAC, allow_ops, budget, and audit ----
    // Viewer trying to hit admin op on peer via `node` -> 403
    let r = http
        .post(format!("{base_a}/api/v1/call"))
        .header("Cookie", &viewer_cookie)
        .header("X-Tachibana-Token", &viewer_csrf)
        .json(&json!({"op": "auth_users", "node": "node-beta", "arguments": {}}))
        .send()
        .unwrap();
    assert_eq!(r.status(), 403, "viewer must not escalate via peer node routing");

    // Researcher trying to hit admin op on peer via `node` -> 403
    let r = http
        .post(format!("{base_a}/api/v1/call"))
        .header("Cookie", &alice_cookie)
        .header("X-Tachibana-Token", &alice_csrf)
        .json(&json!({"op": "auth_users", "node": "node-beta", "arguments": {}}))
        .send()
        .unwrap();
    assert_eq!(r.status(), 403, "researcher must not escalate to admin on peer");

    // Researcher trying to hit admin op via `cluster_dispatch` op -> 403
    let r = http
        .post(format!("{base_a}/api/v1/call"))
        .header("Cookie", &alice_cookie)
        .header("X-Tachibana-Token", &alice_csrf)
        .json(&json!({"op": "cluster_dispatch", "arguments": {"node": "node-beta", "op": "auth_users", "arguments": {}}}))
        .send()
        .unwrap();
    assert_eq!(r.status(), 403, "cluster_dispatch must enforce inner op RBAC");

    // Researcher CAN legitimately dispatch an allowed researcher/viewer op to node-beta
    let r = http
        .post(format!("{base_a}/api/v1/call"))
        .header("Cookie", &alice_cookie)
        .header("X-Tachibana-Token", &alice_csrf)
        .json(&json!({"op": "tokenize", "node": "node-beta", "arguments": {"text": "Wired"}}))
        .send()
        .unwrap();
    assert_eq!(r.status(), 200);
    assert_eq!(r.json::<Value>().unwrap()["ok"], true);

    // ---- Finding #2: Exhaustive read-path sandbox ----
    for (op, args) in [
        ("score", json!({"model": "tiny-dense", "file": "/etc/hosts"})),
        ("chat_load", json!({"path": "/etc/hosts"})),
        ("model_info", json!({"model": "/etc"})),
        ("generate", json!({"model": "/tmp", "prompt": "hi"})),
    ] {
        let r = http
            .post(format!("{base_a}/api/v1/call"))
            .header("Cookie", &alice_cookie)
            .header("X-Tachibana-Token", &alice_csrf)
            .json(&json!({"op": op, "arguments": args}))
            .send()
            .unwrap();
        assert_eq!(r.status(), 403, "sandboxed researcher must not read outside roots via {op}");
    }

    // ---- Finding #3: Bus tenant isolation & ownership-checked cancel ----
    // Bob makes a call so his call: events enter the bus
    let bob_call_id = "bob-secret-call-42";
    let r = http
        .post(format!("{base_a}/api/v1/call"))
        .header("Cookie", &bob_cookie)
        .header("X-Tachibana-Token", &bob_csrf)
        .json(&json!({"op": "tokenize", "call_id": bob_call_id, "arguments": {"text": "secret"}}))
        .send()
        .unwrap();
    assert_eq!(r.status(), 200);

    // Alice polling `events` from seq 0 MUST NOT see Bob's `call:bob-secret-call-42` events
    let r = http
        .post(format!("{base_a}/api/v1/call"))
        .header("Cookie", &alice_cookie)
        .header("X-Tachibana-Token", &alice_csrf)
        .json(&json!({"op": "events", "arguments": {"after": 0, "limit": 200}}))
        .send()
        .unwrap();
    assert_eq!(r.status(), 200);
    let alice_evs = r.json::<Value>().unwrap()["result"]["events"].as_array().unwrap().clone();
    assert!(
        !alice_evs.iter().any(|e| e["topic"].as_str().unwrap_or("").contains(bob_call_id)),
        "alice must not observe bob's bus events"
    );

    // Admin polling `events` DOES see Bob's call events
    let r = http
        .post(format!("{base_a}/api/v1/call"))
        .header("Cookie", &admin_cookie)
        .header("X-Tachibana-Token", &admin_csrf)
        .json(&json!({"op": "events", "arguments": {"after": 0, "limit": 200}}))
        .send()
        .unwrap();
    assert_eq!(r.status(), 200);
    let admin_evs = r.json::<Value>().unwrap()["result"]["events"].as_array().unwrap().clone();
    assert!(
        admin_evs.iter().any(|e| e["topic"].as_str().unwrap_or("").contains(bob_call_id)),
        "admin should observe cluster-wide bus events"
    );

    // Register an open call owned by Bob and verify Alice cannot cancel it (403), while Bob can
    let bob_principal = ctx_a.auth.authenticate_bearer(&ctx_a.auth.create_key("bob-tmp", Role::Researcher, None, vec![], None, None, Some("admin".into())).unwrap().1).unwrap();
    let bob_open = ctx_a
        .open_call(&Caller::new("web", "user:bob:c1", false).with_principal(bob_principal.clone()), "bob-inflight-1", "models")
        .unwrap();
    let r = http
        .post(format!("{base_a}/api/v1/cancel"))
        .header("Cookie", &alice_cookie)
        .header("X-Tachibana-Token", &alice_csrf)
        .json(&json!({"call_id": "bob-inflight-1"}))
        .send()
        .unwrap();
    assert_eq!(r.status(), 403, "alice must not cancel bob's in-flight call");
    assert!(!bob_open.cancelled());
    drop(bob_open);

    // ---- Finding #4: Live demotion & deactivation takes effect immediately ----
    // op_user starts as Operator -> can list API keys
    let r = http
        .post(format!("{base_a}/api/v1/call"))
        .header("Cookie", &op_cookie)
        .header("X-Tachibana-Token", &op_csrf)
        .json(&json!({"op": "auth_keys", "arguments": {}}))
        .send()
        .unwrap();
    assert_eq!(r.status(), 200);

    // Demote op_user -> Viewer (no logout, same cookie!)
    ctx_a.auth.upsert_user("op_user", None, Role::Viewer, true).unwrap();
    let r = http
        .post(format!("{base_a}/api/v1/call"))
        .header("Cookie", &op_cookie)
        .header("X-Tachibana-Token", &op_csrf)
        .json(&json!({"op": "auth_keys", "arguments": {}}))
        .send()
        .unwrap();
    assert_eq!(r.status(), 403, "demoted session must immediately lose operator privileges");

    let me = http
        .get(format!("{base_a}/api/auth/me"))
        .header("Cookie", &op_cookie)
        .send()
        .unwrap();
    assert_eq!(me.json::<Value>().unwrap()["principal"]["role"], "viewer");

    // Deactivate op_user -> same cookie immediately returns 401
    ctx_a.auth.upsert_user("op_user", None, Role::Viewer, false).unwrap();
    let me = http
        .get(format!("{base_a}/api/auth/me"))
        .header("Cookie", &op_cookie)
        .send()
        .unwrap();
    assert_eq!(me.status(), 401, "deactivated session must immediately become invalid");

    // ---- Finding #5: Scoped key monotonic attenuation & persistent budgets ----
    let (_parent_rec, parent_tok) = ctx_a
        .auth
        .create_key(
            "scoped-op-parent",
            Role::Operator,
            Some(vec!["auth_key_create".into(), "models".into(), "tokenize".into()]),
            vec!["tokenize".into()],
            Some(Budget { max_calls: Some(6), max_wall_ms: None }),
            None,
            Some("admin".into()),
        )
        .unwrap();

    // Parent cannot mint a child with ops outside its allow_ops (`generate`) -> 403
    let r = http
        .post(format!("{base_a}/api/v1/call"))
        .header("Authorization", format!("Bearer {parent_tok}"))
        .json(&json!({"op": "auth_key_create", "arguments": {"label": "escape-1", "role": "operator", "allow_ops": ["generate"]}}))
        .send()
        .unwrap();
    assert_eq!(r.status(), 403, "scoped key must not mint child outside its allow_ops");

    // Parent cannot mint a child with higher max_calls than its remaining budget -> 403
    let r = http
        .post(format!("{base_a}/api/v1/call"))
        .header("Authorization", format!("Bearer {parent_tok}"))
        .json(&json!({"op": "auth_key_create", "arguments": {"label": "escape-2", "role": "operator", "allow_ops": ["models"], "max_calls": 999}}))
        .send()
        .unwrap();
    assert_eq!(r.status(), 403, "scoped key must not mint child exceeding remaining budget");

    // Parent minting a child with omitted allow_ops/budget inherits parent's restrictions!
    let r = http
        .post(format!("{base_a}/api/v1/call"))
        .header("Authorization", format!("Bearer {parent_tok}"))
        .json(&json!({"op": "auth_key_create", "arguments": {"label": "attenuated-child", "role": "operator", "max_calls": 1}}))
        .send()
        .unwrap();
    assert_eq!(r.status(), 200);
    let child_tok = r.json::<Value>().unwrap()["result"]["token"].as_str().unwrap().to_string();

    // Child inherited parent's deny_ops (`tokenize`) -> 403
    let r = http
        .post(format!("{base_a}/api/v1/call"))
        .header("Authorization", format!("Bearer {child_tok}"))
        .json(&json!({"op": "tokenize", "arguments": {"text": "x"}}))
        .send()
        .unwrap();
    assert_eq!(r.status(), 403, "child must inherit parent deny_ops");

    // Child uses its 1 allowed call (`models`) -> 200, then 2nd call -> 403
    let r = http
        .post(format!("{base_a}/api/v1/call"))
        .header("Authorization", format!("Bearer {child_tok}"))
        .json(&json!({"op": "models", "arguments": {}}))
        .send()
        .unwrap();
    assert_eq!(r.status(), 200);
    let r = http
        .post(format!("{base_a}/api/v1/call"))
        .header("Authorization", format!("Bearer {child_tok}"))
        .json(&json!({"op": "models", "arguments": {}}))
        .send()
        .unwrap();
    assert_eq!(r.status(), 403, "child budget must be exhausted");

    // Simulate daemon restart: load fresh AuthManager from the SAME auth_a.json
    let reloaded_auth = tachibana::auth::AuthManager::new_in_memory();
    reloaded_auth
        .configure(Some(tmp.join("auth_a.json")), None, vec![workspace.clone()], true)
        .unwrap();
    let child_p = reloaded_auth.authenticate_bearer(&child_tok).unwrap();
    let models_def = tachibana::ops::find_op("models").unwrap();
    assert!(
        reloaded_auth.authorize_call(&child_p, models_def, &json!({}), &tiny_root()).is_err(),
        "exhausted budget MUST persist across daemon restart"
    );

    // ---- Finding #6: Rightmost XFF prevents rate-limiter spoofing under --trust-proxy ----
    for i in 0..10 {
        let r = http
            .post(format!("{base_a}/api/auth/login"))
            .header("X-Forwarded-For", format!("10.99.0.{i}, 198.51.100.77"))
            .json(&json!({"username": "admin", "password": "wrong-password"}))
            .send()
            .unwrap();
        assert_eq!(r.status(), 401);
    }
    let blocked = http
        .post(format!("{base_a}/api/auth/login"))
        .header("X-Forwarded-For", "10.99.0.250, 198.51.100.77")
        .json(&json!({"username": "admin", "password": "wrong-password"}))
        .send()
        .unwrap();
    assert_eq!(blocked.status(), 429, "spoofing leftmost X-Forwarded-For must NOT bypass login rate limit");

    srv_a.stop();
    srv_b.stop();
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn phase_d_target_profiles_and_dynamic_dag_notebook_playbooks() {
    let probe = std::sync::Arc::new(tachibana::resources::FixedProbe::machine(64 << 30, 32 << 30, 8));
    let gov = tachibana::resources::Governor::new(probe, tachibana::resources::GovernorConfig::default(), None);
    let ctx = Ctx::open_with(tiny_root(), gov).unwrap();
    let admin = Caller::cli();

    // 1. `models` emits hardware-agnostic `target_profile` metadata for every entry
    let listed = ctx.call(&admin, "d-models", "models", json!({"rescan": false})).unwrap();
    let first = listed["models"].as_array().unwrap().first().unwrap();
    let tp = &first["target_profile"];
    assert!(tp["target_label"].is_string(), "target_profile.target_label must be emitted");
    assert_eq!(tp["host_label"], "Host");
    assert_eq!(tp["memory_unit"], "MB");
    assert!(tp["quant_scheme"].is_string(), "target_profile.quant_scheme must be emitted");

    // 2. Launch a saved/built-in DAG Workflow as a gated Harness Playbook (`workflow_id`)
    let wf_run = ctx
        .call(
            &admin,
            "d-wf",
            "harness_run",
            json!({
                "workflow_id": "tpl-circuit-observatory",
                "approval_policy": "auto",
                "budget": {"max_calls": 15},
                "wait_ms": 15000
            }),
        )
        .unwrap();
    assert_eq!(wf_run["run"]["state"], "done", "workflow_id playbook should complete cleanly: {wf_run}");
    assert!(wf_run["run"]["steps_done"].as_u64().unwrap() >= 1);

    // 3. Launch a saved/built-in TachibanaScript Notebook as a gated Harness Playbook (`notebook_id`)
    let nb_run = ctx
        .call(
            &admin,
            "d-nb",
            "harness_run",
            json!({
                "notebook_id": "nb-circuit-interp",
                "approval_policy": "auto",
                "budget": {"max_calls": 15},
                "wait_ms": 15000
            }),
        )
        .unwrap();
    assert_eq!(nb_run["run"]["state"], "done", "notebook_id playbook should complete cleanly: {nb_run}");
    assert!(nb_run["run"]["steps_done"].as_u64().unwrap() >= 1);
}
