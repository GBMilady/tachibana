//! MCP server over stdio: newline-delimited JSON-RPC 2.0, hand-written on `serde_json`.
//!
//! Implements protocol revision **2026-07-28** (read from the published specification on
//! 2026-12-07): no handshake, every request carries its protocol version and client
//! capabilities in `params._meta`, `server/discover` advertises versions and capabilities,
//! and every result carries `resultType`. For clients of the handshake-based revisions
//! (2025-11-25 and earlier) the server is dual-era: an `initialize` request selects legacy
//! semantics for the rest of the process.
//!
//! `tools/list` is generated from `ops::OPS` and `tools/call` runs the same `run` function
//! the CLI does. Nothing but protocol messages is written to the output; logs go to stderr.

use crate::ops::{self, guard, Ctx, JobCtl, OpKind};
use crate::resources::SessionScope;
use anyhow::Result;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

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

const INSTRUCTIONS: &str = "Evaluates Lain64 N64 language models. Start with `models`. `generate`, `compare`, `score` and `verify` return directly and take any number of models (`models` / `sides`). Tools whose description says \"Runs as a job\" (`eval`, `bench`, `chat_script`, `suite`, the precision, bulk, tracing and latent tools, ...) return a job_status object at once; poll `job_status` with `wait_ms` (a long poll, up to 25000) until `state` is done, then read `result`. Jobs run concurrently, with no cap. `eval` needs an explicit `out_dir` and writes <out_dir>/<job_id>/{status.json, result.json, report.md}; no tool writes to a default location. A tool that wraps a library takes that library's spec as `spec` and returns its report as `report`. Interactive chats: `chat_open` returns a session_id for `chat_send` / `chat_state` / `chat_edit` / `chat_save` / `chat_close`; a `scripted_reply` is processed exactly as model output, so the tag protocol can be tested without a trained model. Cart-LoRA adapters: `generate`, `score`, `compare` and `chat_open` take `adapter` (the path of an LNLR image or a LoRA state dict) and `adapter_scale`; the result then carries `adapter` with `reference_checked`, which is false for a run the PyTorch reference never checked. `adapter_load`, `adapters` and `adapter_unload` manage the loaded adapters; `adapter_route` says which one the cartridge would pick for a turn. A model is an ID from `models` or a directory containing config.json and model.safetensors. A seed left out is drawn at random and returned. Memory guard: nothing limits how many models, jobs or sessions are in use except free memory. An action that would not fit is refused with a tool error whose structuredContent is {error: \"resource_refused\", assessment}; override with `mem_guard` (\"warn\" or \"off\") on the call or the job, `resources_policy` for this connection or the process, or TACHIBANA_MEM_GUARD in the server's environment. `resources` shows what is loaded and reserved; `resources_preflight` asks without doing. Settings: defaults for arguments left out may come from a settings profile the server was started with; `settings_get` shows which, and every result that used one says so in its settings block.";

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
    /// Controls of the tool calls in flight, by request ID, for `notifications/cancelled`.
    in_flight: Mutex<HashMap<String, Arc<JobCtl>>>,
    /// The memory-guard session scope of this connection (`resources_policy {scope: "session"}`).
    scope: SessionScope,
}

fn server_info() -> Value {
    json!({"name": ops::TOOL_NAME, "version": ops::TOOL_VERSION})
}

fn supported_versions() -> Vec<&'static str> {
    MODERN_VERSIONS.iter().chain(LEGACY_VERSIONS).copied().collect()
}

fn send(out: &Out, msg: &Value) {
    // serde_json never emits a raw newline, so one message is one line
    if let Ok(line) = serde_json::to_string(msg) {
        let mut w = out.lock().unwrap();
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

/// The tool list, generated from the ops registry.
pub fn tools() -> Vec<Value> {
    ops::OPS
        .iter()
        .map(|op| {
            let mut schema = ops::op_schema(op);
            let mut description = op.summary.to_string();
            if op.kind == OpKind::Job {
                description.push_str(" Runs as a job: the call returns a job_status object at once (after `wait_ms`, if given); poll `job_status` until `state` is \"done\".");
                if let Some(p) = schema.get_mut("properties").and_then(|p| p.as_object_mut()) {
                    p.insert("wait_ms".into(), json!({"type": "integer", "minimum": 0, "maximum": ops::jobs::MAX_WAIT_MS, "default": 0, "description": "Wait up to this long for the job to finish before returning its status (default 0)."}));
                }
            }
            json!({"name": op.name, "description": description, "inputSchema": schema})
        })
        .collect()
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
        Err(e) => {
            let text = if ops::is_bad_args(&e) { format!("invalid arguments: {e:#}") } else { format!("{e:#}") };
            json!({"content": [{"type": "text", "text": text}], "isError": true})
        }
    }
}

impl Server {
    /// The era a request is served under, or the error to return.
    fn era(&self, id: &Value, method: &str, params: &Value) -> std::result::Result<Era, Value> {
        let meta = params.get("_meta");
        match meta.and_then(|m| m.get(META_VERSION)) {
            Some(v) => {
                let requested = v.as_str().unwrap_or("");
                if !MODERN_VERSIONS.contains(&requested) {
                    return Err(error_msg(Some(id), UNSUPPORTED_PROTOCOL_VERSION, "Unsupported protocol version", Some(json!({"supported": supported_versions(), "requested": v}))));
                }
                if meta.and_then(|m| m.get(META_CLIENT_CAPS)).map(|c| c.is_object()) != Some(true) {
                    return Err(error_msg(Some(id), INVALID_PARAMS, format!("missing required _meta field {META_CLIENT_CAPS}"), None));
                }
                Ok(Era::Modern)
            }
            None if self.legacy.load(Ordering::SeqCst) => Ok(Era::Legacy),
            None => Err(error_msg(
                Some(id),
                INVALID_PARAMS,
                format!("{method}: missing required _meta field {META_VERSION} (supported: {}); clients of {} and earlier send initialize first", MODERN_VERSIONS.join(", "), LEGACY_VERSIONS[0]),
                Some(json!({"supported": supported_versions()})),
            )),
        }
    }

    fn handle(self: &Arc<Self>, msg: Value) {
        let Some(obj) = msg.as_object() else {
            send(&self.out, &error_msg(None, INVALID_REQUEST, "a message must be a JSON-RPC object (batches are not supported)", None));
            return;
        };
        let Some(method) = obj.get("method").and_then(|m| m.as_str()) else {
            return; // a response: clients do not send those
        };
        let params = obj.get("params").cloned().unwrap_or_else(|| json!({}));
        let Some(id) = obj.get("id") else {
            // notification
            if method == "notifications/cancelled" {
                if let Some(rid) = params.get("requestId") {
                    if let Some(ctl) = self.in_flight.lock().unwrap().get(&rid.to_string()) {
                        ctl.cancel.store(true, Ordering::Relaxed);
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
            // the handshake of 2025-11-25 and earlier: legacy semantics for this process
            let requested = params.get("protocolVersion").and_then(|v| v.as_str()).unwrap_or("");
            let version = if LEGACY_VERSIONS.contains(&requested) { requested } else { LEGACY_VERSIONS[0] };
            self.legacy.store(true, Ordering::SeqCst);
            let result = json!({"protocolVersion": version, "capabilities": {"tools": {"listChanged": false}}, "serverInfo": server_info(), "instructions": INSTRUCTIONS});
            send(&self.out, &json!({"jsonrpc": "2.0", "id": id, "result": result}));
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
                let result = json!({"supportedVersions": supported_versions(), "capabilities": {"tools": {"listChanged": false}}, "instructions": INSTRUCTIONS, "ttlMs": 3_600_000, "cacheScope": "public"});
                send(&self.out, &result_msg(id, era, result));
            }
            "ping" => send(&self.out, &result_msg(id, era, json!({}))),
            "tools/list" => {
                let mut result = json!({"tools": tools()});
                if era == Era::Modern {
                    result["ttlMs"] = json!(3_600_000);
                    result["cacheScope"] = json!("public");
                }
                send(&self.out, &result_msg(id, era, result));
            }
            "tools/call" => self.call(id.clone(), era, &params),
            other => send(&self.out, &error_msg(Some(id), METHOD_NOT_FOUND, format!("Method not found: {other}"), None)),
        }
    }

    /// Runs a tool on its own thread, so a long poll or a long generation never blocks
    /// another request.
    fn call(self: &Arc<Self>, id: Value, era: Era, params: &Value) {
        let Some(name) = params.get("name").and_then(|n| n.as_str()) else {
            send(&self.out, &error_msg(Some(&id), INVALID_PARAMS, "tools/call: params.name (string) is required", None));
            return;
        };
        let mut arguments = match params.get("arguments") {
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
        let key = id.to_string();
        let ctl = Arc::new(JobCtl::new(key.clone()).in_session(&self.scope));
        self.in_flight.lock().unwrap().insert(key.clone(), ctl.clone());
        let server = self.clone();
        std::thread::spawn(move || {
            let r = match op.kind {
                OpKind::Sync => ops::run_op(&server.ctx, op.name, arguments, &ctl),
                OpKind::Job => (|| {
                    // a job is queued and its status returned, optionally after a wait
                    let wait_ms = match arguments.as_object_mut().and_then(|o| o.remove("wait_ms")) {
                        None | Some(Value::Null) => 0,
                        Some(v) => v.as_u64().filter(|w| *w <= ops::jobs::MAX_WAIT_MS).ok_or_else(|| ops::bad(format!("wait_ms must be an integer 0..={}", ops::jobs::MAX_WAIT_MS)))?,
                    };
                    if op.name == "eval" && arguments.get("out_dir").and_then(|v| v.as_str()).is_none() {
                        return Err(ops::bad("out_dir is required: the job writes <out_dir>/<job_id>/{status.json, result.json, report.md}"));
                    }
                    // a server started with settings fills the arguments left out now, so the
                    // job's memory is planned from what it will really run with
                    server.ctx.prefill(op, &mut arguments);
                    let job = server.ctx.jobs.submit_in(&server.ctx, op, arguments, Some(server.scope.clone()));
                    // refused at submit (it could never fit): a tool error, as for a sync op
                    if let (true, Some(r)) = (job.state().finished(), job.refusal()) {
                        if let Ok(a) = serde_json::from_value(r["assessment"].clone()) {
                            return Err(guard::refused(a));
                        }
                    }
                    let deadline = Instant::now() + Duration::from_millis(wait_ms);
                    while wait_ms > 0 && !job.state().finished() && Instant::now() < deadline && !ctl.cancelled() {
                        server.ctx.jobs.wait(&job, Duration::from_millis(100));
                    }
                    Ok(server.ctx.finish("job_status", job.status(true, true), &[]))
                })(),
            };
            server.in_flight.lock().unwrap().remove(&key);
            // a cancelled request gets no further message
            if ctl.cancelled() {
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
    let scope = ctx.governor.session("mcp connection");
    scope.set_policy(ctx.session.policy());
    let server = Arc::new(Server { ctx, out: Arc::new(Mutex::new(Box::new(output))), legacy: AtomicBool::new(false), in_flight: Mutex::new(HashMap::new()), scope });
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
    // end of input is the shutdown signal: stop the work, let running jobs record that
    for ctl in server.in_flight.lock().unwrap().values() {
        ctl.cancel.store(true, Ordering::Relaxed);
    }
    server.ctx.jobs.cancel_all();
    let deadline = Instant::now() + Duration::from_millis(1500);
    for job in server.ctx.jobs.list() {
        let left = deadline.saturating_duration_since(Instant::now());
        if !job.state().finished() && !left.is_zero() {
            server.ctx.jobs.wait(&job, left);
        }
    }
    Ok(())
}
