//! MCP server over stdio: newline-delimited JSON-RPC 2.0, hand-written on `serde_json`.
//!
//! Implements protocol revision **2026-07-28** (read from the published specification on
//! 2026-12-07): no handshake, every request carries its protocol version and client
//! capabilities in `params._meta`, `server/discover` advertises versions and capabilities,
//! and every result carries `resultType`. For clients of the handshake-based revisions
//! (2025-11-25 and earlier) the server is dual-era: an `initialize` request selects legacy
//! semantics for the rest of the process.
//!
//! `tools/list` is generated from `ops::OPS` and `tools/call` goes through the one door of
//! the bus, `Ctx::call`, which runs the same `run` function the CLI does: this file is the
//! transport around it (the JSON-RPC envelope, one thread per call, `notifications/cancelled`
//! mapped to `Bus::cancel`). Nothing but protocol messages is written to the output; logs go
//! to stderr.

use crate::bus::{self, Caller};
use crate::ops::{self, guard, Ctx, OpKind};
use anyhow::Result;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::io::{BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Per-request-metadata revisions served statelessly.
pub const MODERN_VERSIONS: &[&str] = &["2026-07-28"];
/// Handshake-based revisions served after `initialize`.
pub const LEGACY_VERSIONS: &[&str] = &["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];

const META_VERSION: &str = "io.modelcontextprotocol/protocolVersion";
const META_CLIENT_CAPS: &str = "io.modelcontextprotocol/clientCapabilities";
const META_SERVER_INFO: &str = "io.modelcontextprotocol/serverInfo";

const PARSE_ERROR: i64 = -32700;
const INVALID_REQUEST: i64 = -32600;
const METHOD_NOT_FOUND: i64 = -32601;
const INVALID_PARAMS: i64 = -32602;
const UNSUPPORTED_PROTOCOL_VERSION: i64 = -32022;

const INSTRUCTIONS: &str = "Evaluates Lain64 N64 language models and orchestrates autonomous interpretability pipelines. Start with `models` or `auth_whoami`. Direct ops (`generate`, `compare`, `score`, `verify`, `probe_sites`, `cluster_nodes`, `workflow_run`, `harness_run`, `script_run`) return directly and take any number of models (`models` / `sides`). Job ops (`eval`, `bench`, `suite`, `trace_lens`, `trace_flow`, `latent_capture`, ...) return a job_status object at once; poll `job_status` with `wait_ms` (up to 25000) until `state` is done, then read `result`. `eval` needs an explicit `out_dir`; a wrapped library tool takes `spec` and returns `report`. Interactive chats: `chat_open` -> `chat_send`/`chat_state`/`chat_edit`/`chat_save`/`chat_close` (`scripted_reply` tests the tag protocol without a trained model). Events: `events` reads the ordered bus stream from a cursor. Runs: `run_start`/`run_state`/`run_stop`/`run_retune`/`run_flag`/`run_close`. Cart-LoRA adapters: `generate`, `score`, `compare` and `chat_open` take `adapter` and `adapter_scale` (returning `reference_checked`); `adapter_load`, `adapters`, `adapter_unload` and `adapter_route` manage loaded adapters. Lab DAG Workflows: `workflow_list`, `workflow_load`, `workflow_validate`, `workflow_save`, `workflow_run`, `workflow_status`, `workflow_cancel`, `data_transform`, `prompt_template`, `batch_fanout`. Scripting, Notebooks & Scheduler: `script_run`, `script_compile`, `notebook_list`, `notebook_save`, `notebook_load`, `schedule_create`, `schedule_list`, `schedule_control`. Autonomous Agent Harness: `harness_run`, `harness_status`, `harness_list`, `harness_control`, `artifacts_list`, `artifact_read` (also exposed via MCP resources). Multi-node Clusters: `cluster_nodes`, `cluster_node_add`, `cluster_node_remove`, `cluster_dispatch`, `cluster_broadcast`. Security & RBAC: `auth_whoami`, `auth_users`, `auth_keys`, `auth_key_create`, `auth_key_revoke`, `audit_log`. Memory guard: `resources`, `resources_preflight`, `resources_policy`, `mem_guard` override. Settings: defaults for arguments left out may come from a settings profile the server was started with; `settings_get` shows which (`settings_set`, `settings_write`, `settings_profile`).";

#[derive(Clone, Copy, PartialEq, Eq)]
enum Era {
    Modern,
    Legacy,
}

type Out = Arc<Mutex<Box<dyn Write + Send>>>;

struct Server {
    ctx: Arc<Ctx>,
    out: Out,
    /// Set by `initialize`: requests without per-request metadata are then legacy.
    legacy: AtomicBool,
    /// The request IDs of the calls in flight that were cancelled
    /// (`notifications/cancelled`): such a request gets no further message.
    cancelled: Mutex<HashSet<String>>,
    /// This connection as the bus knows it: origin `mcp`, one client, and so one
    /// memory-guard session scope (`resources_policy {scope: "session"}`).
    caller: Caller,
}

fn server_info() -> Value {
    json!({"name": ops::TOOL_NAME, "version": ops::TOOL_VERSION})
}

fn supported_versions() -> Vec<&'static str> {
    MODERN_VERSIONS.iter().chain(LEGACY_VERSIONS).copied().collect()
}

fn id_key(id: &Value) -> String {
    match id {
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        other => other.to_string(),
    }
}

fn send(out: &Out, msg: &Value) {
    // serde_json never emits a raw newline, so one message is one line
    if let Ok(line) = serde_json::to_string(msg) {
        let mut w = out.lock().unwrap_or_else(|p| p.into_inner());
        let _ = writeln!(w, "{line}");
        let _ = w.flush();
    }
}

fn error_msg(id: Option<&Value>, code: i64, message: impl Into<String>, data: Option<Value>) -> Value {
    let mut err = json!({"code": code, "message": message.into()});
    if let Some(d) = data {
        err["data"] = d;
    }
    let mut msg = json!({"jsonrpc": "2.0", "error": err});
    if let Some(id) = id {
        msg["id"] = id.clone();
    }
    msg
}

/// Wraps a result for the era: modern results carry `resultType` and the server identity.
fn result_msg(id: &Value, era: Era, mut result: Value) -> Value {
    if era == Era::Modern {
        if let Some(o) = result.as_object_mut() {
            o.insert("resultType".into(), json!("complete"));
            o.insert("_meta".into(), json!({META_SERVER_INFO: server_info()}));
        }
    }
    json!({"jsonrpc": "2.0", "id": id, "result": result})
}

/// The tool list for a specific caller, filtered by `principal.can_call(op.name)`.
pub fn tools_for(principal: &crate::auth::Principal) -> Vec<Value> {
    ops::OPS
        .iter()
        .filter(|op| principal.can_call(op.name).is_ok())
        .map(|op| {
            // (a job op also takes the door's own `wait_ms`)
            let schema = bus::call_schema(op);
            let mut description = op.summary.to_string();
            if op.kind == OpKind::Job {
                description.push_str(" Runs as a job: the call returns a job_status object at once (after `wait_ms`, if given); poll `job_status` until `state` is \"done\".");
            }
            let annotations = crate::auth::tool_annotations(op.name);
            json!({
                "name": op.name,
                "description": description,
                "inputSchema": schema,
                "annotations": annotations,
            })
        })
        .collect()
}

/// The full tool list, generated from the ops registry with MCP safety annotations.
pub fn tools() -> Vec<Value> {
    tools_for(&crate::auth::Principal::local_admin())
}

/// Lists structured artifacts as MCP resources (`tachibana://artifact/<id>`).
pub fn resources_list(ctx: &Ctx) -> Vec<Value> {
    ctx.harness
        .list_artifacts_for("local", true)
        .into_iter()
        .take(200)
        .map(|a| {
            json!({
                "uri": a.uri,
                "name": a.title,
                "description": a.summary.unwrap_or_else(|| format!("{} artifact ({})", a.op, a.kind)),
                "mimeType": "application/json",
            })
        })
        .collect()
}

fn is_unrestricted_admin(principal: &crate::auth::Principal) -> bool {
    principal.role == crate::auth::Role::Admin
        && principal.allow_ops.is_none()
        && principal.deny_ops.is_empty()
}

fn validate_modern_meta(id: &Value, params: &Value) -> std::result::Result<Option<Era>, Value> {
    let meta = params.get("_meta");
    let Some(v) = meta.and_then(|m| m.get(META_VERSION)) else {
        return Ok(None);
    };
    let requested = v.as_str().unwrap_or("");
    if !MODERN_VERSIONS.contains(&requested) {
        return Err(error_msg(
            Some(id),
            UNSUPPORTED_PROTOCOL_VERSION,
            "Unsupported protocol version",
            Some(json!({"supported": supported_versions(), "requested": v})),
        ));
    }
    if meta.and_then(|m| m.get(META_CLIENT_CAPS)).map(|c| c.is_object()) != Some(true) {
        return Err(error_msg(
            Some(id),
            INVALID_PARAMS,
            format!("missing required _meta field {META_CLIENT_CAPS}"),
            None,
        ));
    }
    Ok(Some(Era::Modern))
}

fn negotiate_initialize(id: &Value, params: &Value) -> std::result::Result<Value, Value> {
    let requested = params
        .get("protocolVersion")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            error_msg(
                Some(id),
                INVALID_PARAMS,
                "initialize: params.protocolVersion (non-empty string) is required",
                None,
            )
        })?;
    if let Some(caps) = params.get("capabilities") {
        if !caps.is_object() {
            return Err(error_msg(
                Some(id),
                INVALID_PARAMS,
                "initialize: params.capabilities must be an object",
                None,
            ));
        }
    }
    let version = if LEGACY_VERSIONS.contains(&requested) { requested } else { LEGACY_VERSIONS[0] };
    Ok(json!({
        "protocolVersion": version,
        "capabilities": {"tools": {"listChanged": false}, "resources": {"subscribe": false, "listChanged": false}},
        "serverInfo": server_info(),
        "instructions": INSTRUCTIONS,
    }))
}

fn authorize_resource_op(
    ctx: &Ctx,
    caller: &Caller,
    op_name: &str,
    arguments: &Value,
) -> std::result::Result<std::time::Instant, (i64, String)> {
    let t0 = std::time::Instant::now();
    let (_, node_name, _) = ctx.cluster.local_identity();
    let Some(op) = ops::find_op(op_name) else {
        return Err((-32603, format!("internal error: missing op {op_name}")));
    };
    if let Err(e) = ctx.auth.authorize_call(&caller.principal, op, arguments, &ctx.root) {
        ctx.auth.record_audit(
            &caller.principal,
            caller.origin,
            op.name,
            false,
            Some(format!("{e:#}")),
            Some(t0.elapsed().as_millis() as u64),
            Some(node_name),
        );
        return Err((-32003, format!("forbidden: {e:#}")));
    }
    Ok(t0)
}

fn finish_resource_op_audit(
    ctx: &Ctx,
    caller: &Caller,
    op_name: &str,
    t0: std::time::Instant,
    ok: bool,
    reason: Option<String>,
) {
    let dur_ms = t0.elapsed().as_millis() as u64;
    let (_, node_name, _) = ctx.cluster.local_identity();
    ctx.auth.record_wall_ms(&caller.principal, dur_ms);
    ctx.auth.record_audit(
        &caller.principal,
        caller.origin,
        op_name,
        ok,
        reason,
        Some(dur_ms),
        Some(node_name),
    );
}

fn mcp_resources_list(ctx: &Ctx, caller: &Caller) -> std::result::Result<Value, (i64, String)> {
    let t0 = authorize_resource_op(ctx, caller, "artifacts_list", &json!({}))?;
    let is_admin = caller.principal.role == crate::auth::Role::Admin;
    let items: Vec<Value> = ctx
        .harness
        .list_artifacts_for(&caller.principal.id, is_admin)
        .into_iter()
        .take(200)
        .map(|a| {
            json!({
                "uri": a.uri,
                "name": a.title,
                "description": a.summary.unwrap_or_else(|| format!("{} artifact ({})", a.op, a.kind)),
                "mimeType": "application/json",
            })
        })
        .collect();
    finish_resource_op_audit(ctx, caller, "artifacts_list", t0, true, None);
    Ok(json!({"resources": items}))
}

fn mcp_resources_read(
    ctx: &Ctx,
    caller: &Caller,
    uri: &str,
) -> std::result::Result<Value, (i64, String)> {
    let t0 = authorize_resource_op(ctx, caller, "artifact_read", &json!({"id": uri}))?;
    let is_admin = caller.principal.role == crate::auth::Role::Admin;
    match ctx.harness.get_artifact_for(uri, &caller.principal.id, is_admin) {
        Ok(Some(art)) => {
            let text = serde_json::to_string_pretty(&art.payload).unwrap_or_else(|_| "{}".into());
            finish_resource_op_audit(ctx, caller, "artifact_read", t0, true, None);
            Ok(json!({"contents": [{"uri": art.uri, "mimeType": "application/json", "text": text}]}))
        }
        Ok(None) => {
            let msg = format!("Unknown resource: {uri}");
            finish_resource_op_audit(ctx, caller, "artifact_read", t0, false, Some(msg.clone()));
            Err((INVALID_PARAMS, msg))
        }
        Err(e) => {
            let msg = format!("{e:#}");
            let code = if ops::is_forbidden(&e) { -32003 } else { INVALID_PARAMS };
            finish_resource_op_audit(ctx, caller, "artifact_read", t0, false, Some(msg.clone()));
            Err((code, msg))
        }
    }
}

fn tool_result(r: Result<Value>) -> Value {
    match r {
        Ok(v) => json!({
            "content": [{"type": "text", "text": serde_json::to_string(&v).unwrap_or_else(|_| "{}".into())}],
            "structuredContent": v,
            "isError": false,
        }),
        // wrong arguments and failures alike are tool execution errors the caller can act on
        // a governor refusal is a tool error that carries the numbers and the overrides
        Err(e) if guard::refusal(&e).is_some() => {
            let v = guard::refusal_json(guard::refusal(&e).unwrap());
            json!({"content": [{"type": "text", "text": serde_json::to_string(&v).unwrap_or_else(|_| "{}".into())}], "structuredContent": v, "isError": true})
        }
        Err(e) if ops::is_forbidden(&e) => {
            let v = json!({"error": "forbidden", "message": format!("{e:#}")});
            json!({"content": [{"type": "text", "text": format!("forbidden: {e:#}")}], "structuredContent": v, "isError": true})
        }
        Err(e) => {
            let text = if ops::is_bad_args(&e) { format!("invalid arguments: {e:#}") } else { format!("{e:#}") };
            json!({"content": [{"type": "text", "text": text}], "isError": true})
        }
    }
}

impl Server {
    /// The era a request is served under, or the error to return.
    fn era(&self, id: &Value, method: &str, params: &Value) -> std::result::Result<Era, Value> {
        if let Some(era) = validate_modern_meta(id, params)? {
            return Ok(era);
        }
        if self.legacy.load(Ordering::SeqCst) {
            return Ok(Era::Legacy);
        }
        Err(error_msg(
            Some(id),
            INVALID_PARAMS,
            format!("{method}: missing required _meta field {META_VERSION} (supported: {}); clients of {} and earlier send initialize first", MODERN_VERSIONS.join(", "), LEGACY_VERSIONS[0]),
            Some(json!({"supported": supported_versions()})),
        ))
    }

    fn handle(self: &Arc<Self>, msg: Value) {
        let Some(obj) = msg.as_object() else {
            send(&self.out, &error_msg(None, INVALID_REQUEST, "a message must be a JSON-RPC object (batches are not supported)", None));
            return;
        };
        let Some(method) = obj.get("method").and_then(|m| m.as_str()) else {
            if let Some(id) = obj.get("id") {
                let reply_id = if id.is_string() || id.is_number() { Some(id) } else { None };
                send(&self.out, &error_msg(reply_id, INVALID_REQUEST, "a JSON-RPC request must include a string method", None));
            }
            return;
        };
        let params = obj.get("params").cloned().unwrap_or_else(|| json!({}));
        let Some(id) = obj.get("id") else {
            // notification
            if method == "notifications/cancelled" {
                if let Some(rid) = params.get("requestId") {
                    // remembered before the flag is raised, so the call's thread finds it
                    // whenever it ends; forgotten again when no such call was in flight
                    let key = id_key(rid);
                    let mut cancelled = self.cancelled.lock().unwrap_or_else(|p| p.into_inner());
                    cancelled.insert(key.clone());
                    if !self.ctx.bus.cancel(&key) {
                        cancelled.remove(&key);
                    }
                }
            }
            return;
        };
        if !(id.is_string() || id.is_number()) {
            send(&self.out, &error_msg(None, INVALID_REQUEST, "a request id must be a string or a number", None));
            return;
        }
        if !params.is_object() {
            send(&self.out, &error_msg(Some(id), INVALID_PARAMS, "params must be an object", None));
            return;
        }

        if method == "initialize" {
            match negotiate_initialize(id, &params) {
                Ok(result) => {
                    self.legacy.store(true, Ordering::SeqCst);
                    send(&self.out, &json!({"jsonrpc": "2.0", "id": id, "result": result}));
                }
                Err(err) => send(&self.out, &err),
            }
            return;
        }
        let era = match self.era(id, method, &params) {
            Ok(e) => e,
            Err(e) => {
                send(&self.out, &e);
                return;
            }
        };
        match method {
            "server/discover" if era == Era::Modern => {
                let result = json!({"supportedVersions": supported_versions(), "capabilities": {"tools": {"listChanged": false}, "resources": {"subscribe": false, "listChanged": false}}, "instructions": INSTRUCTIONS, "ttlMs": 3_600_000, "cacheScope": "public"});
                send(&self.out, &result_msg(id, era, result));
            }
            "ping" => send(&self.out, &result_msg(id, era, json!({}))),
            "tools/list" => {
                let mut result = json!({"tools": tools_for(&self.caller.principal)});
                if era == Era::Modern {
                    result["ttlMs"] = json!(3_600_000);
                    result["cacheScope"] = json!(if is_unrestricted_admin(&self.caller.principal) { "public" } else { "private" });
                }
                send(&self.out, &result_msg(id, era, result));
            }
            "resources/list" => match mcp_resources_list(&self.ctx, &self.caller) {
                Ok(result) => send(&self.out, &result_msg(id, era, result)),
                Err((code, msg)) => send(&self.out, &error_msg(Some(id), code, msg, None)),
            },
            "resources/read" => {
                let Some(uri) = params.get("uri").and_then(|u| u.as_str()) else {
                    send(&self.out, &error_msg(Some(id), INVALID_PARAMS, "resources/read: params.uri (string) is required", None));
                    return;
                };
                match mcp_resources_read(&self.ctx, &self.caller, uri) {
                    Ok(result) => send(&self.out, &result_msg(id, era, result)),
                    Err((code, msg)) => send(&self.out, &error_msg(Some(id), code, msg, None)),
                }
            }
            "tools/call" => self.call(id.clone(), era, &params),
            other => send(&self.out, &error_msg(Some(id), METHOD_NOT_FOUND, format!("Method not found: {other}"), None)),
        }
    }

    /// Runs a tool on its own thread, so a long poll or a long generation never blocks
    /// another request. The request ID is the call's ID on the bus.
    fn call(self: &Arc<Self>, id: Value, era: Era, params: &Value) {
        let Some(name) = params.get("name").and_then(|n| n.as_str()) else {
            send(&self.out, &error_msg(Some(&id), INVALID_PARAMS, "tools/call: params.name (string) is required", None));
            return;
        };
        let arguments = match params.get("arguments") {
            None | Some(Value::Null) => json!({}),
            Some(a) if a.is_object() => a.clone(),
            Some(_) => {
                send(&self.out, &error_msg(Some(&id), INVALID_PARAMS, "tools/call: params.arguments must be an object", None));
                return;
            }
        };
        let Some(op) = ops::find_op(name) else {
            send(&self.out, &error_msg(Some(&id), INVALID_PARAMS, format!("Unknown tool: {name}"), None));
            return;
        };
        let key = id_key(&id);
        // opened here, on the thread that reads the requests: the call is on the bus
        // before the next message is read, so a cancel right behind it finds it
        let call = match self.ctx.open_call(&self.caller, &key, op.name) {
            Ok(call) => call,
            Err(e) => {
                send(&self.out, &result_msg(&id, era, tool_result(Err(e))));
                return;
            }
        };
        let server = self.clone();
        std::thread::spawn(move || {
            let r = call.run(arguments);
            // a cancelled request gets no further message
            if server.cancelled.lock().unwrap_or_else(|p| p.into_inner()).remove(&key) {
                return;
            }
            send(&server.out, &result_msg(&id, era, tool_result(r)));
        });
    }
}

/// Serves MCP on `input` / `output` until end of input, then cancels what is running.
pub fn serve(ctx: Arc<Ctx>, input: impl BufRead, output: impl Write + Send + 'static) -> Result<()> {
    // flags written through this server say so (`source: "mcp"`)
    ctx.set_origin("mcp");
    // `tachibana --mem-guard P mcp` starts the connection with that session policy
    let caller = Caller::mcp();
    ctx.scope_of(&caller).set_policy(ctx.session.policy());
    let server = Arc::new(Server { ctx, out: Arc::new(Mutex::new(Box::new(output))), legacy: AtomicBool::new(false), cancelled: Mutex::new(HashSet::new()), caller });
    for line in input.lines() {
        let Ok(line) = line else { break };
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        match serde_json::from_str::<Value>(line) {
            Ok(msg) => server.handle(msg),
            Err(e) => send(&server.out, &error_msg(None, PARSE_ERROR, format!("Parse error: {e}"), None)),
        }
    }
    // end of input is the shutdown signal: stop the work, let running jobs record that.
    // A call still in flight is cancelled with the rest and, like any cancelled request,
    // gets no further message
    {
        let mut cancelled = server.cancelled.lock().unwrap_or_else(|p| p.into_inner());
        cancelled.extend(server.ctx.bus.calls().into_iter().filter(|c| c.client == server.caller.client).map(|c| c.call_id));
    }
    server.ctx.shutdown();
    Ok(())
}

/// Handles a single JSON-RPC 2.0 MCP message synchronously for Streamable HTTP (`/mcp`).
/// Returns `None` for notifications that expect HTTP 202 Accepted with no body.
pub fn handle_http_jsonrpc(ctx: &Arc<Ctx>, caller: &Caller, msg: Value) -> Option<Value> {
    let Some(obj) = msg.as_object() else {
        return Some(error_msg(None, INVALID_REQUEST, "a message must be a JSON-RPC object", None));
    };
    let Some(method) = obj.get("method").and_then(|m| m.as_str()) else {
        if let Some(id) = obj.get("id") {
            let reply_id = if id.is_string() || id.is_number() { Some(id) } else { None };
            return Some(error_msg(reply_id, INVALID_REQUEST, "a JSON-RPC request must include a string method", None));
        }
        return None;
    };
    let params = obj.get("params").cloned().unwrap_or_else(|| json!({}));
    let Some(id) = obj.get("id") else {
        if method == "notifications/cancelled" {
            if let Some(rid) = params.get("requestId") {
                let call_id = format!("mcp-http-{}", id_key(rid));
                let is_admin = caller.principal.role == crate::auth::Role::Admin;
                let _ = ctx.bus.cancel_for_principal(&call_id, &caller.principal.id, is_admin);
            }
        }
        return None;
    };
    if !(id.is_string() || id.is_number()) {
        return Some(error_msg(None, INVALID_REQUEST, "a request id must be a string or a number", None));
    }
    if !params.is_object() {
        return Some(error_msg(Some(id), INVALID_PARAMS, "params must be an object", None));
    }

    if method == "initialize" {
        return Some(match negotiate_initialize(id, &params) {
            Ok(result) => json!({"jsonrpc": "2.0", "id": id, "result": result}),
            Err(err) => err,
        });
    }

    // Over Streamable HTTP, accept both validated modern 2026-07-28 metadata AND stateless legacy calls
    let era = match validate_modern_meta(id, &params) {
        Ok(Some(e)) => e,
        Ok(None) => Era::Legacy,
        Err(err) => return Some(err),
    };

    match method {
        "server/discover" => {
            let result = json!({
                "supportedVersions": supported_versions(),
                "capabilities": {"tools": {"listChanged": false}, "resources": {"subscribe": false, "listChanged": false}},
                "instructions": INSTRUCTIONS,
                "ttlMs": 3_600_000,
                "cacheScope": "public",
            });
            Some(result_msg(id, era, result))
        }
        "ping" => Some(result_msg(id, era, json!({}))),
        "tools/list" => {
            let mut result = json!({"tools": tools_for(&caller.principal)});
            if era == Era::Modern {
                result["ttlMs"] = json!(3_600_000);
                result["cacheScope"] = json!(if is_unrestricted_admin(&caller.principal) { "public" } else { "private" });
            }
            Some(result_msg(id, era, result))
        }
        "resources/list" => Some(match mcp_resources_list(ctx, caller) {
            Ok(result) => result_msg(id, era, result),
            Err((code, msg)) => error_msg(Some(id), code, msg, None),
        }),
        "resources/read" => {
            let Some(uri) = params.get("uri").and_then(|u| u.as_str()) else {
                return Some(error_msg(Some(id), INVALID_PARAMS, "resources/read: params.uri (string) is required", None));
            };
            Some(match mcp_resources_read(ctx, caller, uri) {
                Ok(result) => result_msg(id, era, result),
                Err((code, msg)) => error_msg(Some(id), code, msg, None),
            })
        }
        "tools/call" => {
            let Some(name) = params.get("name").and_then(|n| n.as_str()) else {
                return Some(error_msg(Some(id), INVALID_PARAMS, "tools/call: params.name (string) is required", None));
            };
            let arguments = match params.get("arguments") {
                None | Some(Value::Null) => json!({}),
                Some(a) if a.is_object() => a.clone(),
                Some(_) => return Some(error_msg(Some(id), INVALID_PARAMS, "tools/call: params.arguments must be an object", None)),
            };
            if ops::find_op(name).is_none() {
                return Some(error_msg(Some(id), INVALID_PARAMS, format!("Unknown tool: {name}"), None));
            }
            let call_id = format!("mcp-http-{}", id_key(id));
            let res = ctx.call(caller, &call_id, name, arguments);
            Some(result_msg(id, era, tool_result(res)))
        }
        other => Some(error_msg(Some(id), METHOD_NOT_FOUND, format!("Method not found: {other}"), None)),
    }
}

/// Bridges stdio MCP clients directly to a remote `tachibana serve` `/mcp` endpoint
/// (`tachibana mcp --connect https://... --token tch_...`).
pub fn serve_remote(
    client: Arc<crate::client::RemoteClient>,
    input: impl BufRead,
    output: impl Write + Send + 'static,
) -> Result<()> {
    let out: Out = Arc::new(Mutex::new(Box::new(output)));
    let mut handles: Vec<std::thread::JoinHandle<()>> = Vec::new();
    for line in input.lines() {
        let Ok(line) = line else { break };
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let msg = match serde_json::from_str::<Value>(line) {
            Ok(m) => m,
            Err(e) => {
                send(&out, &error_msg(None, PARSE_ERROR, format!("Parse error: {e}"), None));
                continue;
            }
        };
        handles.retain(|h| !h.is_finished());
        let client_bg = client.clone();
        let out_bg = out.clone();
        handles.push(std::thread::spawn(move || {
            let id = msg.get("id").cloned();
            match client_bg.mcp_jsonrpc(&msg) {
                Ok(Some(reply)) => send(&out_bg, &reply),
                Ok(None) => {}
                Err(e) => send(&out_bg, &error_msg(id.as_ref(), -32000, format!("remote MCP error: {e:#}"), None)),
            }
        }));
    }
    for h in handles {
        let _ = h.join();
    }
    client.close();
    Ok(())
}
