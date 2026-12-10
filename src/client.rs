//! Authenticated network client (`RemoteClient`) for connecting TUI, CLI, and stdio MCP
//! front ends to a remote `tachibana serve` daemon or cluster (`--connect <url> --token <tok>`).
//!
//! Speaks `/api/v1/call`, `/api/v1/cancel`, and `/api/v1/events` (SSE) over HTTPS/HTTP with
//! `Authorization: Bearer <token>`, automatic SSE reconnection from the last seen sequence,
//! and optional cluster-node routing.

use crate::bus::Event;
use crate::ops;
use anyhow::{anyhow, Context, Result};
use reqwest::blocking::Client as HttpClient;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::time::Duration;

#[derive(Debug, Clone)]
pub struct RemoteConfig {
    pub base_url: String,
    pub token: Option<String>,
    pub client_id: String,
    pub node: Option<String>,
    pub insecure_tls: bool,
}

impl RemoteConfig {
    pub fn new(base_url: impl Into<String>, token: Option<String>, client_id: impl Into<String>) -> Result<Self> {
        let u = base_url.into().trim().trim_end_matches('/').to_string();
        if !(u.starts_with("http://") || u.starts_with("https://")) {
            return Err(ops::bad("--connect URL must start with http:// or https://"));
        }
        Ok(Self {
            base_url: u,
            token: token.filter(|t| !t.trim().is_empty()),
            client_id: client_id.into(),
            node: None,
            insecure_tls: false,
        })
    }
}

pub struct RemoteClient {
    cfg: RemoteConfig,
    http: HttpClient,
    next_id: AtomicU64,
    closed: AtomicBool,
}

impl RemoteClient {
    pub fn connect(cfg: RemoteConfig) -> Result<Arc<Self>> {
        let http = HttpClient::builder()
            .timeout(Duration::from_secs(180))
            .danger_accept_invalid_certs(cfg.insecure_tls)
            .build()
            .context("building remote HTTP client")?;
        let client = Arc::new(Self {
            cfg,
            http,
            next_id: AtomicU64::new(1),
            closed: AtomicBool::new(false),
        });
        // Verify connectivity & auth early via auth_whoami
        let _ = client.call(None, "auth_whoami", json!({}))?;
        Ok(client)
    }

    pub fn base_url(&self) -> &str {
        &self.cfg.base_url
    }

    pub fn new_call_id(&self) -> String {
        let n = self.next_id.fetch_add(1, Ordering::Relaxed);
        format!("{}-{n}", self.cfg.client_id)
    }

    pub fn call(&self, scope: Option<&str>, op: &str, arguments: Value) -> Result<Value> {
        let cid = self.new_call_id();
        self.call_with_id(&cid, scope, op, arguments)
    }

    pub fn call_with_id(&self, call_id: &str, scope: Option<&str>, op: &str, arguments: Value) -> Result<Value> {
        let url = format!("{}/api/v1/call", self.cfg.base_url);
        let mut payload = json!({
            "op": op,
            "arguments": arguments,
            "call_id": call_id,
        });
        if let Some(s) = scope {
            payload["scope"] = json!(s);
        }
        if let Some(n) = &self.cfg.node {
            payload["node"] = json!(n);
        }
        let mut req = self
            .http
            .post(&url)
            .header("Content-Type", "application/json")
            .header("X-Tachibana-Client", &self.cfg.client_id)
            .json(&payload);
        if let Some(tok) = &self.cfg.token {
            req = req.header("Authorization", format!("Bearer {tok}"));
        }
        let resp = req
            .send()
            .with_context(|| format!("connecting to {} for op {op}", self.cfg.base_url))?;
        let status = resp.status();
        let body: Value = resp
            .json()
            .with_context(|| format!("decoding remote reply for {op} (HTTP {status})"))?;
        if status == reqwest::StatusCode::UNAUTHORIZED {
            let msg = body["error"]["message"].as_str().unwrap_or("authentication required");
            return Err(ops::forbidden(format!("remote unauthorized: {msg}")));
        }
        if status == reqwest::StatusCode::FORBIDDEN {
            let msg = body["error"]["message"].as_str().unwrap_or("forbidden");
            return Err(ops::forbidden(msg.to_string()));
        }
        if !status.is_success() {
            return Err(anyhow!("remote HTTP {status} for {op}: {body}"));
        }
        if body.get("ok").and_then(|v| v.as_bool()) == Some(true) {
            Ok(body["result"].clone())
        } else {
            let err = &body["error"];
            let kind = err.get("kind").and_then(|v| v.as_str()).unwrap_or("failed");
            let msg = err.get("message").and_then(|v| v.as_str()).unwrap_or("remote call failed");
            match kind {
                "bad_args" => Err(ops::bad(msg.to_string())),
                "forbidden" => Err(ops::forbidden(msg.to_string())),
                "cancelled" => Err(anyhow::Error::new(ops::Cancelled)),
                "resource_refused" => {
                    if let Ok(a) = serde_json::from_value(err["assessment"].clone()) {
                        Err(ops::guard::refused(a))
                    } else {
                        Err(anyhow!("{msg}"))
                    }
                }
                _ => Err(anyhow!("{msg}")),
            }
        }
    }

    pub fn cancel(&self, call_id: &str) -> bool {
        let url = format!("{}/api/v1/cancel", self.cfg.base_url);
        let mut req = self
            .http
            .post(&url)
            .header("Content-Type", "application/json")
            .header("X-Tachibana-Client", &self.cfg.client_id)
            .json(&json!({"call_id": call_id}));
        if let Some(tok) = &self.cfg.token {
            req = req.header("Authorization", format!("Bearer {tok}"));
        }
        req.send()
            .ok()
            .and_then(|r| r.json::<Value>().ok())
            .and_then(|v| v.get("cancelled").and_then(|c| c.as_bool()))
            .unwrap_or(false)
    }

    /// Sends a raw JSON-RPC 2.0 MCP message to the remote daemon's `/mcp` endpoint.
    pub fn mcp_jsonrpc(&self, msg: &Value) -> Result<Option<Value>> {
        let url = format!("{}/mcp", self.cfg.base_url);
        let mut req = self
            .http
            .post(&url)
            .header("Content-Type", "application/json")
            .json(msg);
        if let Some(tok) = &self.cfg.token {
            req = req.header("Authorization", format!("Bearer {tok}"));
        }
        let resp = req.send().with_context(|| format!("POST {url}"))?;
        let status = resp.status();
        if status == reqwest::StatusCode::ACCEPTED || status == reqwest::StatusCode::NO_CONTENT {
            return Ok(None);
        }
        if !status.is_success() {
            let text = resp.text().unwrap_or_default();
            return Err(anyhow!("remote /mcp HTTP {status}: {text}"));
        }
        let v: Value = resp.json().context("decoding remote /mcp JSON-RPC reply")?;
        Ok(Some(v))
    }

    /// Spawns a background SSE subscriber thread and returns a channel yielding `bus::Event`s.
    pub fn subscribe_events(self: &Arc<Self>) -> Receiver<Event> {
        let (tx, rx) = mpsc::channel::<Event>();
        let me = self.clone();
        std::thread::Builder::new()
            .name("remote-sse".into())
            .spawn(move || {
                let mut last_seq: Option<u64> = None;
                let stream_http = match HttpClient::builder()
                    .danger_accept_invalid_certs(me.cfg.insecure_tls)
                    .build()
                {
                    Ok(c) => c,
                    Err(_) => return,
                };
                while !me.closed.load(Ordering::Relaxed) {
                    let mut url = format!("{}/api/v1/events", me.cfg.base_url);
                    if let Some(seq) = last_seq {
                        url.push_str(&format!("?after={seq}"));
                    }
                    let mut req = stream_http
                        .get(&url)
                        .header("Accept", "text/event-stream")
                        .header("X-Tachibana-Client", &me.cfg.client_id);
                    if let Some(tok) = &me.cfg.token {
                        req = req.header("Authorization", format!("Bearer {tok}"));
                    }
                    match req.send() {
                        Ok(resp) if resp.status().is_success() => {
                            let mut reader = BufReader::new(resp);
                            let mut line = String::new();
                            let mut cur_id: Option<u64> = None;
                            let mut cur_event: String = String::new();
                            let mut cur_data: String = String::new();
                            loop {
                                line.clear();
                                match reader.read_line(&mut line) {
                                    Ok(0) | Err(_) => break,
                                    Ok(_) => {
                                        let trimmed = line.trim_end_matches(['\r', '\n']);
                                        if trimmed.is_empty() {
                                            if !cur_data.is_empty() {
                                                if let Ok(v) = serde_json::from_str::<Value>(&cur_data) {
                                                    let seq = cur_id.unwrap_or(0);
                                                    if seq > 0 {
                                                        last_seq = Some(seq);
                                                    }
                                                    let kind_static: &'static str = match cur_event.as_str() {
                                                        "started" => "started",
                                                        "finished" => "finished",
                                                        "loading" => "loading",
                                                        "progress" => "progress",
                                                        "token" => "token",
                                                        "primed" => "primed",
                                                        "done" => "done",
                                                        "state" => "state",
                                                        "changed" => "changed",
                                                        "warning" => "warning",
                                                        "gap" => "gap",
                                                        _ => "event",
                                                    };
                                                    let ev = Event {
                                                        seq,
                                                        at_ms: v.get("at_ms").and_then(|x| x.as_u64()).unwrap_or(0),
                                                        topic: v.get("topic").and_then(|x| x.as_str()).unwrap_or("").to_string(),
                                                        kind: kind_static,
                                                        data: v.get("data").cloned().unwrap_or(Value::Null),
                                                        owner: None,
                                                    };
                                                    if tx.send(ev).is_err() {
                                                        return;
                                                    }
                                                }
                                            }
                                            cur_id = None;
                                            cur_event.clear();
                                            cur_data.clear();
                                        } else if let Some(rest) = trimmed.strip_prefix("id:") {
                                            cur_id = rest.trim().parse().ok();
                                        } else if let Some(rest) = trimmed.strip_prefix("event:") {
                                            cur_event = rest.trim().to_string();
                                        } else if let Some(rest) = trimmed.strip_prefix("data:") {
                                            if !cur_data.is_empty() {
                                                cur_data.push('\n');
                                            }
                                            cur_data.push_str(rest.trim());
                                        }
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                    std::thread::sleep(Duration::from_secs(2));
                }
            })
            .ok();
        rx
    }

    pub fn close(&self) {
        self.closed.store(true, Ordering::SeqCst);
    }
}
