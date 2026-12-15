//! `SidecarProvider`: out-of-process JSON-RPC 2.0 bridge over stdio child processes or
//! Unix domain sockets (`tachibana-sidecar/v1`).
//!
//! Enables custom Python (PyTorch / TransformerLens / MLX / JAX) or native research engines
//! to plug into Tachibana with zero C/C++ build-time linking—and optionally advertise full
//! `logits` and `whitebox_probes` capabilities!

use crate::capabilities::EngineCapabilities;
use crate::model::{Probe, Trace};
use crate::providers::ffi::compiled_ffi_backends;
use crate::providers::{
    require_capability, Capability, GenerateChunk, GenerateRequest, GenerateResponse, InferenceProvider, ModelDescriptor, ProviderHealth, ProviderModel,
};
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub const SIDECAR_PROTOCOL: &str = "tachibana-sidecar/v1";

/// Transport configuration for a [`SidecarProvider`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "transport", rename_all = "snake_case")]
pub enum SidecarTransport {
    /// Managed child process communicating via newline-delimited JSON-RPC on stdin/stdout.
    Stdio {
        command: String,
        #[serde(default)]
        args: Vec<String>,
        #[serde(default)]
        env: BTreeMap<String, String>,
    },
    /// Pre-running external server listening on a Unix domain socket.
    #[cfg(unix)]
    UnixSocket { path: PathBuf },
}

enum Conn {
    Stdio {
        child: Child,
        stdin: ChildStdin,
        stdout: BufReader<ChildStdout>,
    },
    #[cfg(unix)]
    Unix {
        writer: std::os::unix::net::UnixStream,
        reader: BufReader<std::os::unix::net::UnixStream>,
    },
}

impl Drop for Conn {
    fn drop(&mut self) {
        if let Conn::Stdio { child, .. } = self {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl Conn {
    fn open(transport: &SidecarTransport) -> Result<Self> {
        match transport {
            SidecarTransport::Stdio { command, args, env } => {
                let mut cmd = Command::new(command);
                cmd.args(args)
                    .envs(env)
                    .stdin(Stdio::piped())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::inherit());
                let mut child = cmd.spawn().with_context(|| format!("spawning sidecar `{command}`"))?;
                let stdin = child.stdin.take().ok_or_else(|| anyhow!("sidecar stdin unavailable"))?;
                let stdout = BufReader::new(child.stdout.take().ok_or_else(|| anyhow!("sidecar stdout unavailable"))?);
                Ok(Conn::Stdio { child, stdin, stdout })
            }
            #[cfg(unix)]
            SidecarTransport::UnixSocket { path } => {
                let stream = std::os::unix::net::UnixStream::connect(path)
                    .with_context(|| format!("connecting sidecar unix socket {}", path.display()))?;
                let reader = BufReader::new(stream.try_clone().context("cloning unix stream")?);
                Ok(Conn::Unix { writer: stream, reader })
            }
        }
    }

    fn call(&mut self, id: u64, method: &str, params: Value) -> Result<Value> {
        let line = serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        }))?;
        let mut resp_line = String::new();
        match self {
            Conn::Stdio { stdin, stdout, .. } => {
                writeln!(stdin, "{line}").context("writing to sidecar stdin")?;
                stdin.flush().context("flushing sidecar stdin")?;
                let n = stdout.read_line(&mut resp_line).context("reading from sidecar stdout")?;
                if n == 0 {
                    bail!("sidecar closed stdout before answering `{method}`");
                }
            }
            #[cfg(unix)]
            Conn::Unix { writer, reader } => {
                writeln!(writer, "{line}").context("writing to sidecar unix socket")?;
                writer.flush().context("flushing sidecar unix socket")?;
                let n = reader.read_line(&mut resp_line).context("reading from sidecar unix socket")?;
                if n == 0 {
                    bail!("sidecar closed unix socket before answering `{method}`");
                }
            }
        }
        let msg: Value = serde_json::from_str(resp_line.trim()).with_context(|| format!("invalid JSON-RPC response from sidecar for `{method}`"))?;
        if msg.get("id").and_then(Value::as_u64) != Some(id) {
            bail!(
                "sidecar JSON-RPC id mismatch for `{method}`: expected {id}, got {:?}",
                msg.get("id")
            );
        }
        if let Some(err) = msg.get("error") {
            let emsg = err.get("message").and_then(Value::as_str).unwrap_or("sidecar RPC error");
            bail!("sidecar `{method}` error: {emsg}");
        }
        msg.get("result").cloned().ok_or_else(|| anyhow!("sidecar `{method}` response missing `result`"))
    }
}

struct SidecarClient {
    id: String,
    conn: Mutex<Conn>,
    next_id: AtomicU64,
    default_caps: EngineCapabilities,
}

impl SidecarClient {
    fn rpc(&self, method: &str, params: Value) -> Result<Value> {
        let req_id = self.next_id.fetch_add(1, Ordering::Relaxed);
        self.conn.lock().unwrap_or_else(|p| p.into_inner()).call(req_id, method, params)
    }
}

/// Out-of-process JSON-RPC 2.0 provider bridging external runtimes (Python/PyTorch/MLX/custom).
pub struct SidecarProvider {
    client: Arc<SidecarClient>,
}

impl SidecarProvider {
    /// Connects to the sidecar transport and performs the `tachibana-sidecar/v1` handshake.
    pub fn connect(id: impl Into<String>, transport: SidecarTransport) -> Result<Self> {
        let id = id.into();
        let mut conn = Conn::open(&transport)?;
        let hs = conn.call(1, "handshake", json!({"protocol": SIDECAR_PROTOCOL}))?;
        let default_caps: EngineCapabilities = hs
            .get("capabilities")
            .cloned()
            .and_then(|v| serde_json::from_value(v).ok())
            .unwrap_or_else(EngineCapabilities::black_box);
        Ok(Self {
            client: Arc::new(SidecarClient {
                id,
                conn: Mutex::new(conn),
                next_id: AtomicU64::new(2),
                default_caps,
            }),
        })
    }

    pub fn capabilities(&self) -> EngineCapabilities {
        self.client.default_caps
    }
}

impl InferenceProvider for SidecarProvider {
    fn id(&self) -> &str {
        &self.client.id
    }

    fn kind(&self) -> &'static str {
        "sidecar"
    }

    fn health(&self) -> ProviderHealth {
        match self.client.rpc("health", json!({})) {
            Ok(v) => ProviderHealth {
                provider_id: self.client.id.clone(),
                kind: self.kind().into(),
                healthy: v.get("ok").and_then(Value::as_bool).unwrap_or(true),
                detail: v.get("detail").and_then(Value::as_str).unwrap_or("sidecar ready").to_string(),
                compiled_ffi: compiled_ffi_backends().into_iter().map(String::from).collect(),
            },
            Err(e) => ProviderHealth {
                provider_id: self.client.id.clone(),
                kind: self.kind().into(),
                healthy: false,
                detail: format!("{e:#}"),
                compiled_ffi: compiled_ffi_backends().into_iter().map(String::from).collect(),
            },
        }
    }

    fn discover(&self) -> Result<Vec<ModelDescriptor>> {
        let res = self.client.rpc("discover", json!({}))?;
        let arr = res.get("models").and_then(Value::as_array).ok_or_else(|| anyhow!("sidecar discover missing `models` array"))?;
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            let id = item.get("id").and_then(Value::as_str).ok_or_else(|| anyhow!("sidecar model missing `id`"))?.to_string();
            let display_name = item.get("display_name").and_then(Value::as_str).unwrap_or(&id).to_string();
            let family = item.get("family").and_then(Value::as_str).unwrap_or("sidecar").to_string();
            let format = item.get("format").and_then(Value::as_str).unwrap_or("sidecar-rpc").to_string();
            let capabilities = item
                .get("capabilities")
                .cloned()
                .and_then(|v| serde_json::from_value(v).ok())
                .unwrap_or(self.client.default_caps);
            let sites = item
                .get("sites")
                .cloned()
                .and_then(|v| serde_json::from_value(v).ok())
                .unwrap_or_default();
            let context_length = item.get("context_length").and_then(Value::as_u64).map(|x| x as usize);
            let params = item.get("params").and_then(Value::as_u64);
            out.push(ModelDescriptor {
                id,
                provider_id: self.client.id.clone(),
                display_name,
                family,
                format,
                capabilities,
                sites,
                context_length,
                params,
                location: Some(SIDECAR_PROTOCOL.into()),
                metadata: item.get("metadata").cloned().unwrap_or(Value::Null),
            });
        }
        Ok(out)
    }

    fn load(&self, model_id: &str) -> Result<Arc<dyn ProviderModel>> {
        let discovered = self.discover()?;
        let desc = discovered.into_iter().find(|m| m.id == model_id).unwrap_or(ModelDescriptor {
            id: model_id.to_string(),
            provider_id: self.client.id.clone(),
            display_name: model_id.to_string(),
            family: "sidecar".into(),
            format: "sidecar-rpc".into(),
            capabilities: self.client.default_caps,
            sites: Vec::new(),
            context_length: None,
            params: None,
            location: Some(SIDECAR_PROTOCOL.into()),
            metadata: Value::Null,
        });
        Ok(Arc::new(SidecarModel { descriptor: desc, client: self.client.clone() }))
    }
}

struct SidecarModel {
    descriptor: ModelDescriptor,
    client: Arc<SidecarClient>,
}

impl ProviderModel for SidecarModel {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn generate(&self, req: &GenerateRequest, mut on_chunk: Option<&mut dyn FnMut(GenerateChunk)>) -> Result<GenerateResponse> {
        require_capability(&self.descriptor.provider_id, &self.descriptor.id, &self.descriptor.capabilities, Capability::TextGeneration)?;
        let t0 = Instant::now();
        let res = self.client.rpc(
            "generate",
            json!({
                "model_id": self.descriptor.id,
                "request": req,
            }),
        )?;
        let mut parsed: GenerateResponse = serde_json::from_value(res).context("parsing sidecar GenerateResponse")?;
        if parsed.elapsed_ms == 0 {
            parsed.elapsed_ms = t0.elapsed().as_millis() as u64;
        }
        if let Some(cb) = on_chunk.as_deref_mut() {
            cb(GenerateChunk {
                text: parsed.text.clone(),
                reasoning: parsed.reasoning.clone(),
                logprob: parsed.logprobs.first().cloned(),
                finished: true,
                finish_reason: Some(parsed.finish_reason.clone()),
            });
        }
        Ok(parsed)
    }

    fn logits_for_tokens(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        require_capability(&self.descriptor.provider_id, &self.descriptor.id, &self.descriptor.capabilities, Capability::Logits)?;
        let res = self.client.rpc("logits", json!({"model_id": self.descriptor.id, "tokens": tokens}))?;
        let logits: Vec<f32> = serde_json::from_value(res.get("logits").cloned().unwrap_or(Value::Null))
            .context("parsing sidecar `logits` response")?;
        Ok(logits)
    }

    fn probe_step(&self, tokens: &[u32], probe: &Probe) -> Result<(Vec<f32>, Vec<Trace>)> {
        require_capability(&self.descriptor.provider_id, &self.descriptor.id, &self.descriptor.capabilities, Capability::WhiteBoxProbes)?;
        let res = self.client.rpc("probe_step", json!({"model_id": self.descriptor.id, "tokens": tokens, "probe": probe}))?;
        let logits: Vec<f32> = serde_json::from_value(res.get("logits").cloned().unwrap_or(Value::Null))
            .context("parsing sidecar `probe_step` logits")?;
        let traces: Vec<Trace> = serde_json::from_value(res.get("traces").cloned().unwrap_or(Value::Null))
            .context("parsing sidecar `probe_step` traces")?;
        Ok((logits, traces))
    }
}
