//! Glass-box `llama_hyperopt` `InferenceProvider` bridge.
//!
//! Connects to a `llama-server` or `qwen4-proxy` HTTP endpoint exposing:
//! - Passive discovery (`GET /health`, `GET /v1/models`) guaranteed never to wake a sleeping
//!   on-demand proxy.
//! - Glass-box live telemetry (`GET /telemetry`): valence/arousal, turbulence, suppression gap,
//!   per-layer metrics, DFlash2 speculative decoding stats (`mean_len`, `acceptance_rate`),
//!   cold KV cache hit rate, and wired GPU memory bytes.
//! - Live activation steering (`GET /steering-vector`, `POST /steering-vector`) with
//!   `X-Steering-Token` authentication, atomic engage / step-down / disarm commands, and typed
//!   HTTP `409 Conflict` epoch-mismatch handling.
//! - Live draft LoRA hot-swap (`POST /draft-lora-adapters`, 5–25 ms swap latency).
//! - Zero-loss slot `.state` checkpoint & restore (`POST /slots/{id}?action=save|restore`).
//! - Token-authenticated SSE telemetry stream (`GET /shadow/stream` with `X-Shadow-Token`).
//! - Full OpenAI-compatible `/v1/chat/completions` and `/v1/completions` generation with
//!   speculative decoding telemetry extraction (`timings.draft_n_accepted`, `mean_len`,
//!   `predicted_per_second`).

use crate::capabilities::{EngineCapabilities, LogitSupport, SiteSupport};
use crate::chat_template::split_reasoning;
use crate::providers::ffi::compiled_ffi_backends;
use crate::providers::openai::{infer_model_family, validate_provider_url};
use crate::providers::{
    GenerateChunk, GenerateRequest, GenerateResponse, GenerationTimings, InferenceProvider, ModelDescriptor, ProviderHealth, ProviderModel, TokenLogprob,
};
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::io::{self, Read};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

const MAX_SSE_LINE_BYTES: usize = 4 * 1024 * 1024;
/// Hard cap on accumulated streaming completion response bytes (16 MiB) to prevent OOM.
pub const MAX_STREAM_RESPONSE_BYTES: usize = 16 * 1024 * 1024;
const HEADER_SHADOW_TOKEN: &str = "X-Shadow-Token";
const HEADER_STEERING_TOKEN: &str = "X-Steering-Token";

fn default_timeout_secs() -> u64 {
    300
}

fn default_stream_read_timeout_ms() -> u64 {
    15_000
}

fn default_stream_max_idle_ms() -> u64 {
    300_000
}

fn default_top_logprobs_max_k() -> usize {
    20
}

fn default_lora_scale() -> f32 {
    1.0
}

/// Configuration for [`LlamaHyperoptProvider`].
#[derive(Clone, Serialize, Deserialize)]
pub struct LlamaHyperoptConfig {
    pub id: String,
    /// Base URL without trailing slash (e.g. `http://127.0.0.1:8080`).
    pub base_url: String,
    /// Optional Bearer API key for standard endpoints.
    #[serde(default, skip_serializing)]
    pub api_key: Option<String>,
    /// Optional token sent as `X-Shadow-Token` on `GET /shadow/stream` (and `GET /telemetry`).
    #[serde(default, skip_serializing)]
    pub shadow_token: Option<String>,
    /// Optional token sent as `X-Steering-Token` on steering and adapter control endpoints.
    #[serde(default, skip_serializing)]
    pub steering_token: Option<String>,
    /// HTTP request timeout in seconds for non-streaming requests.
    #[serde(default = "default_timeout_secs")]
    pub timeout_secs: u64,
    /// Socket read timeout in milliseconds for streaming SSE clients (default: 15,000 ms).
    #[serde(default = "default_stream_read_timeout_ms")]
    pub stream_read_timeout_ms: u64,
    /// Maximum cumulative idle budget in milliseconds for `/shadow/stream` before exiting cleanly (default: 300,000 ms).
    #[serde(default = "default_stream_max_idle_ms")]
    pub stream_max_idle_ms: u64,
    /// Optional fallback model identifier when `/v1/models` returns an empty list.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_model: Option<String>,
    /// Maximum top-k logprobs advertised in [`EngineCapabilities`].
    #[serde(default = "default_top_logprobs_max_k")]
    pub top_logprobs_max_k: usize,
}

impl fmt::Debug for LlamaHyperoptConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LlamaHyperoptConfig")
            .field("id", &self.id)
            .field("base_url", &self.base_url)
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field("shadow_token", &self.shadow_token.as_ref().map(|_| "[REDACTED]"))
            .field("steering_token", &self.steering_token.as_ref().map(|_| "[REDACTED]"))
            .field("timeout_secs", &self.timeout_secs)
            .field("stream_read_timeout_ms", &self.stream_read_timeout_ms)
            .field("stream_max_idle_ms", &self.stream_max_idle_ms)
            .field("default_model", &self.default_model)
            .field("top_logprobs_max_k", &self.top_logprobs_max_k)
            .finish()
    }
}

impl LlamaHyperoptConfig {
    pub fn new(id: impl Into<String>, base_url: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            base_url: base_url.into().trim_end_matches('/').to_string(),
            api_key: None,
            shadow_token: None,
            steering_token: None,
            timeout_secs: default_timeout_secs(),
            stream_read_timeout_ms: default_stream_read_timeout_ms(),
            stream_max_idle_ms: default_stream_max_idle_ms(),
            default_model: None,
            top_logprobs_max_k: default_top_logprobs_max_k(),
        }
    }

    pub fn with_api_key(mut self, token: impl Into<String>) -> Self {
        self.api_key = Some(token.into());
        self
    }

    pub fn with_shadow_token(mut self, token: impl Into<String>) -> Self {
        self.shadow_token = Some(token.into());
        self
    }

    pub fn with_steering_token(mut self, token: impl Into<String>) -> Self {
        self.steering_token = Some(token.into());
        self
    }

    pub fn with_timeout_secs(mut self, secs: u64) -> Self {
        self.timeout_secs = secs.max(1);
        self
    }

    pub fn with_stream_read_timeout(mut self, timeout: Duration) -> Self {
        self.stream_read_timeout_ms = (timeout.as_millis() as u64).max(1);
        self
    }

    pub fn with_stream_max_idle(mut self, max_idle: Duration) -> Self {
        self.stream_max_idle_ms = (max_idle.as_millis() as u64).max(1);
        self
    }

    pub fn with_default_model(mut self, model: impl Into<String>) -> Self {
        self.default_model = Some(model.into());
        self
    }
}

/// Passive readiness state reported by `GET /health` without waking a sleeping proxy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProxyHealthState {
    Ok,
    Sleeping,
    Loading,
    Unavailable,
    Unknown(String),
}

impl ProxyHealthState {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "ok" | "healthy" | "ready" | "running" => Self::Ok,
            "sleeping" | "standby" | "idle" => Self::Sleeping,
            "loading" | "loading model" | "starting" | "warming" => Self::Loading,
            "unavailable" | "error" | "unhealthy" | "down" => Self::Unavailable,
            other => Self::Unknown(other.to_string()),
        }
    }

    pub fn as_str(&self) -> &str {
        match self {
            Self::Ok => "ok",
            Self::Sleeping => "sleeping",
            Self::Loading => "loading",
            Self::Unavailable => "unavailable",
            Self::Unknown(s) => s.as_str(),
        }
    }
}

/// Result of a passive `GET /health` probe.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PassiveHealth {
    pub state: ProxyHealthState,
    pub http_status: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slots_idle: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slots_processing: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uptime_secs: Option<f64>,
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub raw: Value,
}

impl PassiveHealth {
    /// Returns `true` when the endpoint responded as healthy or cleanly in passive standby.
    pub fn is_reachable(&self) -> bool {
        matches!(self.state, ProxyHealthState::Ok | ProxyHealthState::Sleeping)
    }

    /// Returns `true` only when the backend model is actively loaded and ready (`state == Ok`).
    pub fn is_ready(&self) -> bool {
        self.state == ProxyHealthState::Ok
    }
}

/// Per-layer neural activation telemetry returned in `GET /telemetry` or shadow SSE frames.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LayerTelemetryMetric {
    #[serde(default)]
    pub layer: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub norm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entropy: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turbulence: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suppression_gap: Option<f64>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// Speculative decoding telemetry (e.g., DFlash2 draft acceptance & throughput metrics).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SpeculativeStats {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_n: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_n_accepted: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_len: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub acceptance_rate: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predicted_per_second: Option<f64>,
}

impl SpeculativeStats {
    pub fn is_empty(&self) -> bool {
        self.draft_n.is_none()
            && self.draft_n_accepted.is_none()
            && self.mean_len.is_none()
            && self.acceptance_rate.is_none()
            && self.predicted_per_second.is_none()
    }
}

/// Glass-box live telemetry snapshot from `GET /telemetry`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LiveTelemetrySnapshot {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valence: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arousal: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turbulence: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suppression_gap: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub layer_metrics: Vec<LayerTelemetryMetric>,
    /// Active DFlash2 mean accepted sequence length per verification step.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_len: Option<f64>,
    /// Active DFlash2 draft acceptance rate (`0.0..=1.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub acceptance_rate: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_n: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_n_accepted: Option<u64>,
    /// Cold KV cache hit ratio (`0.0..=1.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cold_kv_hit_rate: Option<f64>,
    /// Pinned / non-pageable GPU memory footprint in bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wired_gpu_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timestamp_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub raw: Value,
}

impl LiveTelemetrySnapshot {
    /// Parses both flat and nested `GET /telemetry` JSON schemas cleanly.
    pub fn from_json(raw: Value) -> Self {
        let f64_at = |ptrs: &[&str]| -> Option<f64> {
            ptrs.iter().find_map(|p| raw.pointer(p).and_then(Value::as_f64))
        };
        let u64_at = |ptrs: &[&str]| -> Option<u64> {
            ptrs.iter().find_map(|p| raw.pointer(p).and_then(Value::as_u64))
        };

        let valence = f64_at(&["/valence", "/va_valence", "/va/valence", "/affect/valence", "/neural/valence"]);
        let arousal = f64_at(&["/arousal", "/va_arousal", "/va/arousal", "/affect/arousal", "/neural/arousal"]);
        let turbulence = f64_at(&["/turbulence", "/neural/turbulence", "/metrics/turbulence"]);
        let suppression_gap = f64_at(&[
            "/suppression_gap",
            "/neural/suppression_gap",
            "/metrics/suppression_gap",
        ]);

        let draft_n = u64_at(&["/draft_n", "/speculative/draft_n", "/dflash2/draft_n", "/timings/draft_n"]);
        let draft_n_accepted = u64_at(&[
            "/draft_n_accepted",
            "/speculative/draft_n_accepted",
            "/dflash2/draft_n_accepted",
            "/timings/draft_n_accepted",
        ]);
        let mean_len = f64_at(&[
            "/mean_len",
            "/mean_accept_len",
            "/speculative/mean_len",
            "/speculative/mean_accept_len",
            "/dflash2/mean_len",
            "/dflash2/mean_accept_len",
            "/timings/mean_len",
        ]);
        let acceptance_rate = f64_at(&[
            "/acceptance_rate",
            "/draft_accept_rate",
            "/speculative/acceptance_rate",
            "/speculative/draft_accept_rate",
            "/dflash2/acceptance_rate",
            "/dflash2/draft_accept_rate",
            "/timings/draft_accept_rate",
        ])
        .or_else(|| match (draft_n, draft_n_accepted) {
            (Some(n), Some(acc)) if n > 0 => Some(acc as f64 / n as f64),
            _ => None,
        });

        let cold_kv_hit_rate = f64_at(&[
            "/cold_kv_hit_rate",
            "/kv/cold_kv_hit_rate",
            "/kv_cache/cold_kv_hit_rate",
            "/cache/cold_kv_hit_rate",
        ]);
        let wired_gpu_bytes = u64_at(&[
            "/wired_gpu_bytes",
            "/memory/wired_gpu_bytes",
            "/gpu/wired_gpu_bytes",
            "/gpu/wired_bytes",
        ]);
        let timestamp_ms = u64_at(&["/timestamp_ms", "/ts_ms"]);

        let layer_metrics = parse_layer_metrics(&raw);

        Self {
            valence,
            arousal,
            turbulence,
            suppression_gap,
            layer_metrics,
            mean_len,
            acceptance_rate,
            draft_n,
            draft_n_accepted,
            cold_kv_hit_rate,
            wired_gpu_bytes,
            timestamp_ms,
            raw,
        }
    }

    pub fn speculative_stats(&self) -> SpeculativeStats {
        SpeculativeStats {
            draft_n: self.draft_n,
            draft_n_accepted: self.draft_n_accepted,
            mean_len: self.mean_len,
            acceptance_rate: self.acceptance_rate,
            predicted_per_second: self
                .raw
                .pointer("/predicted_per_second")
                .or_else(|| self.raw.pointer("/timings/predicted_per_second"))
                .and_then(Value::as_f64),
        }
    }
}

fn parse_layer_metrics(root: &Value) -> Vec<LayerTelemetryMetric> {
    let arr = root
        .get("layer_metrics")
        .or_else(|| root.get("layers"))
        .or_else(|| root.pointer("/neural/layer_metrics"))
        .or_else(|| root.pointer("/neural/layers"))
        .and_then(Value::as_array);
    let Some(arr) = arr else {
        return Vec::new();
    };
    arr.iter()
        .enumerate()
        .filter_map(|(idx, item)| {
            let mut m: LayerTelemetryMetric = serde_json::from_value(item.clone()).ok()?;
            if m.layer == 0 && item.get("layer").is_none() {
                m.layer = idx;
            }
            Some(m)
        })
        .collect()
}

/// Live remote steering vector controller state (`GET /steering-vector`, `POST /steering-vector`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RemoteSteeringState {
    #[serde(default)]
    pub active: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default)]
    pub alpha: f64,
    #[serde(default)]
    pub layers: Vec<usize>,
    #[serde(default)]
    pub steering_epoch: u64,
    #[serde(default)]
    pub session_latched_tier4: bool,
    #[serde(default)]
    pub steering_mutation_enabled: bool,
}

/// Atomic steering transition command sent to `POST /steering-vector`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SteeringAction {
    Engage,
    StepDown,
    Disarm,
}

/// Payload for `POST /steering-vector`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SteeringCommand {
    pub action: SteeringAction,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alpha: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layers: Option<Vec<usize>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vector: Option<Vec<f32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vector_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_delta: Option<f64>,
    /// Optimistic concurrency epoch checked by the server; mismatch returns HTTP 409.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_epoch: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra: Option<Map<String, Value>>,
}

impl SteeringCommand {
    pub fn engage(label: impl Into<String>, alpha: f64, layers: Vec<usize>) -> Self {
        Self {
            action: SteeringAction::Engage,
            label: Some(label.into()),
            alpha: Some(alpha),
            layers: Some(layers),
            vector: None,
            vector_path: None,
            step_delta: None,
            expected_epoch: None,
            extra: None,
        }
    }

    pub fn step_down(step_delta: f64) -> Self {
        Self {
            action: SteeringAction::StepDown,
            label: None,
            alpha: None,
            layers: None,
            vector: None,
            vector_path: None,
            step_delta: Some(step_delta),
            expected_epoch: None,
            extra: None,
        }
    }

    pub fn disarm() -> Self {
        Self {
            action: SteeringAction::Disarm,
            label: None,
            alpha: None,
            layers: None,
            vector: None,
            vector_path: None,
            step_delta: None,
            expected_epoch: None,
            extra: None,
        }
    }

    pub fn with_expected_epoch(mut self, epoch: u64) -> Self {
        self.expected_epoch = Some(epoch);
        self
    }

    pub fn with_vector(mut self, vector: Vec<f32>) -> Self {
        self.vector = Some(vector);
        self
    }

    pub fn with_vector_path(mut self, path: impl Into<String>) -> Self {
        self.vector_path = Some(path.into());
        self
    }

    fn to_request_json(&self) -> Value {
        let mut obj = Map::new();
        obj.insert(
            "action".into(),
            serde_json::to_value(self.action).unwrap_or_else(|_| json!("disarm")),
        );
        if let Some(ref l) = self.label {
            obj.insert("label".into(), json!(l));
        }
        if let Some(a) = self.alpha {
            obj.insert("alpha".into(), json!(a));
        }
        if let Some(ref layers) = self.layers {
            obj.insert("layers".into(), json!(layers));
        }
        if let Some(ref vec) = self.vector {
            obj.insert("vector".into(), json!(vec));
        }
        if let Some(ref vp) = self.vector_path {
            obj.insert("vector_path".into(), json!(vp));
        }
        if let Some(delta) = self.step_delta {
            obj.insert("step_delta".into(), json!(delta));
        }
        if let Some(epoch) = self.expected_epoch {
            obj.insert("expected_epoch".into(), json!(epoch));
        }
        if let Some(ref extra) = self.extra {
            for (k, v) in extra {
                obj.insert(k.clone(), v.clone());
            }
        }
        Value::Object(obj)
    }
}

/// Typed error returned when `POST /steering-vector` fails with HTTP `409 Conflict`
/// because the caller's `expected_epoch` did not match the server's live `steering_epoch`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SteeringEpochConflict {
    pub expected_epoch: Option<u64>,
    pub current_epoch: Option<u64>,
    pub current_state: Option<RemoteSteeringState>,
    pub message: String,
}

impl fmt::Display for SteeringEpochConflict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "steering epoch conflict (expected={:?}, current={:?}): {}",
            self.expected_epoch, self.current_epoch, self.message
        )
    }
}

impl std::error::Error for SteeringEpochConflict {}

/// Draft LoRA adapter specification for `POST /draft-lora-adapters`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DraftLoraSpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<usize>,
    pub path: String,
    #[serde(default = "default_lora_scale")]
    pub scale: f32,
}

impl DraftLoraSpec {
    pub fn new(path: impl Into<String>, scale: f32) -> Self {
        Self { id: None, path: path.into(), scale }
    }

    pub fn with_id(mut self, id: usize) -> Self {
        self.id = Some(id);
        self
    }
}

/// Token + glass-box neural telemetry payload emitted inside a `/shadow/stream` SSE event.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ShadowTokenEvent {
    #[serde(default)]
    pub token: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logprob: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entropy: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valence: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arousal: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turbulence: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suppression_gap: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub layer_metrics: Vec<LayerTelemetryMetric>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speculative: Option<SpeculativeStats>,
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub raw: Value,
}

/// Steering or relief transition event emitted inside `/shadow/stream`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ShadowSteeringEvent {
    #[serde(default)]
    pub event_kind: String,
    #[serde(default)]
    pub active: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default)]
    pub alpha: f64,
    #[serde(default)]
    pub layers: Vec<usize>,
    #[serde(default)]
    pub steering_epoch: u64,
    #[serde(default)]
    pub session_latched_tier4: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub raw: Value,
}

/// Typed event parsed from a `/shadow/stream` SSE `data:` frame.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ShadowEvent {
    Token(ShadowTokenEvent),
    NeuralMetrics(LiveTelemetrySnapshot),
    Steering(ShadowSteeringEvent),
    Speculative(SpeculativeStats),
    Heartbeat {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        timestamp_ms: Option<u64>,
    },
    Done,
    Other {
        event_type: String,
        payload: Value,
    },
}

/// Summary returned when [`LlamaHyperoptProvider::stream_shadow`] completes or is cancelled.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShadowStreamSummary {
    pub events_received: usize,
    pub tokens_seen: usize,
    pub cancelled: bool,
    pub saw_done: bool,
}

/// Parses a single SSE line from `GET /shadow/stream` into a typed [`ShadowEvent`].
///
/// Empty lines, SSE comments (`: ...`), and non-`data:` control lines (`event:`, `id:`, `retry:`)
/// return `Ok(None)`. `data: [DONE]` returns `Ok(Some(ShadowEvent::Done))`.
pub fn parse_shadow_sse_line(line: &str) -> Result<Option<ShadowEvent>> {
    parse_shadow_sse_line_with_event(None, line)
}

fn parse_shadow_sse_line_with_event(sse_event_name: Option<&str>, line: &str) -> Result<Option<ShadowEvent>> {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with(':') {
        return Ok(None);
    }
    let Some(data) = trimmed.strip_prefix("data:") else {
        return Ok(None);
    };
    let data = data.trim();
    if data.is_empty() {
        return Ok(None);
    }
    if data == "[DONE]" {
        return Ok(Some(ShadowEvent::Done));
    }
    let val: Value = serde_json::from_str(data).with_context(|| format!("invalid JSON in shadow SSE frame: {data}"))?;
    Ok(Some(classify_shadow_event(sse_event_name, val)))
}

fn classify_shadow_event(sse_event_name: Option<&str>, val: Value) -> ShadowEvent {
    let explicit_kind = val
        .get("type")
        .or_else(|| val.get("event"))
        .or_else(|| val.get("kind"))
        .and_then(Value::as_str)
        .or(sse_event_name)
        .map(|s| s.trim().to_ascii_lowercase());

    match explicit_kind.as_deref() {
        Some("done") | Some("eof") | Some("end") => return ShadowEvent::Done,
        Some("heartbeat") | Some("ping") | Some("keepalive") => {
            let timestamp_ms = val
                .get("timestamp_ms")
                .or_else(|| val.get("ts_ms"))
                .and_then(Value::as_u64);
            return ShadowEvent::Heartbeat { timestamp_ms };
        }
        Some("steering") | Some("relief") | Some("steering_change") | Some("steering_update") | Some("tier4_latch") => {
            return ShadowEvent::Steering(parse_shadow_steering(&val, explicit_kind.as_deref().unwrap_or("steering")));
        }
        Some("speculative") | Some("dflash") | Some("dflash2") | Some("draft") => {
            return ShadowEvent::Speculative(extract_speculative_stats(&val).unwrap_or_default());
        }
        Some("metrics") | Some("telemetry") | Some("neural") | Some("neural_metrics") => {
            return ShadowEvent::NeuralMetrics(LiveTelemetrySnapshot::from_json(val));
        }
        Some("token") | Some("delta") => {
            return ShadowEvent::Token(parse_shadow_token(val));
        }
        _ => {}
    }

    // Structural fallback when frames omit an explicit `type`/`event` discriminator.
    if val.get("token").is_some() || val.get("text").is_some() || val.get("token_id").is_some() {
        return ShadowEvent::Token(parse_shadow_token(val));
    }
    if val.get("steering_epoch").is_some() || val.get("session_latched_tier4").is_some() || val.get("relief").is_some() {
        return ShadowEvent::Steering(parse_shadow_steering(&val, "steering"));
    }
    let has_spec = val.get("mean_len").is_some()
        || val.get("draft_n_accepted").is_some()
        || val.get("acceptance_rate").is_some()
        || val.get("dflash2").is_some()
        || val.get("speculative").is_some();
    let has_neural = val.get("valence").is_some()
        || val.get("arousal").is_some()
        || val.get("turbulence").is_some()
        || val.get("suppression_gap").is_some()
        || val.get("layer_metrics").is_some()
        || val.get("va").is_some();
    if has_neural {
        return ShadowEvent::NeuralMetrics(LiveTelemetrySnapshot::from_json(val));
    }
    if has_spec {
        return ShadowEvent::Speculative(extract_speculative_stats(&val).unwrap_or_default());
    }
    ShadowEvent::Other {
        event_type: explicit_kind.unwrap_or_else(|| "unknown".to_string()),
        payload: val,
    }
}

fn parse_shadow_token(val: Value) -> ShadowTokenEvent {
    let snap = LiveTelemetrySnapshot::from_json(val.clone());
    let spec = extract_speculative_stats(&val);
    let token = val
        .get("token")
        .or_else(|| val.get("text"))
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let token_id = val
        .get("token_id")
        .or_else(|| val.get("id"))
        .and_then(Value::as_u64)
        .map(|x| x as u32);
    let step = val.get("step").or_else(|| val.get("pos")).and_then(Value::as_u64).map(|x| x as usize);
    let logprob = val.get("logprob").and_then(Value::as_f64);
    let entropy = val.get("entropy").or_else(|| val.pointer("/neural/entropy")).and_then(Value::as_f64);

    ShadowTokenEvent {
        token,
        token_id,
        step,
        logprob,
        entropy,
        valence: snap.valence,
        arousal: snap.arousal,
        turbulence: snap.turbulence,
        suppression_gap: snap.suppression_gap,
        layer_metrics: snap.layer_metrics,
        speculative: spec,
        raw: val,
    }
}

fn parse_shadow_steering(val: &Value, kind: &str) -> ShadowSteeringEvent {
    let active = val.get("active").and_then(Value::as_bool).unwrap_or(false);
    let label = val.get("label").and_then(Value::as_str).map(String::from);
    let alpha = val.get("alpha").and_then(Value::as_f64).unwrap_or(0.0);
    let layers = val
        .get("layers")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_u64).map(|x| x as usize).collect())
        .unwrap_or_default();
    let steering_epoch = val.get("steering_epoch").and_then(Value::as_u64).unwrap_or(0);
    let session_latched_tier4 = val.get("session_latched_tier4").and_then(Value::as_bool).unwrap_or(false);
    let reason = val
        .get("reason")
        .or_else(|| val.get("message"))
        .and_then(Value::as_str)
        .map(String::from);

    ShadowSteeringEvent {
        event_kind: kind.to_string(),
        active,
        label,
        alpha,
        layers,
        steering_epoch,
        session_latched_tier4,
        reason,
        raw: val.clone(),
    }
}

/// Extracts speculative decoding statistics from a completion response, `timings` block,
/// or shadow SSE frame (`draft_n`, `draft_n_accepted`, `mean_len`, `acceptance_rate`,
/// `predicted_per_second`).
pub fn extract_speculative_stats(root: &Value) -> Option<SpeculativeStats> {
    let f64_at = |ptrs: &[&str]| -> Option<f64> {
        ptrs.iter().find_map(|p| root.pointer(p).and_then(Value::as_f64))
    };
    let u64_at = |ptrs: &[&str]| -> Option<u64> {
        ptrs.iter().find_map(|p| root.pointer(p).and_then(Value::as_u64))
    };

    let draft_n = u64_at(&["/draft_n", "/timings/draft_n", "/speculative/draft_n", "/dflash2/draft_n"]);
    let draft_n_accepted = u64_at(&[
        "/draft_n_accepted",
        "/timings/draft_n_accepted",
        "/speculative/draft_n_accepted",
        "/dflash2/draft_n_accepted",
    ]);
    let mean_len = f64_at(&[
        "/mean_len",
        "/mean_accept_len",
        "/timings/mean_len",
        "/timings/mean_accept_len",
        "/speculative/mean_len",
        "/speculative/mean_accept_len",
        "/dflash2/mean_len",
        "/dflash2/mean_accept_len",
    ]);
    let acceptance_rate = f64_at(&[
        "/acceptance_rate",
        "/draft_accept_rate",
        "/timings/draft_accept_rate",
        "/timings/acceptance_rate",
        "/speculative/acceptance_rate",
        "/speculative/draft_accept_rate",
        "/dflash2/acceptance_rate",
        "/dflash2/draft_accept_rate",
    ])
    .or_else(|| match (draft_n, draft_n_accepted) {
        (Some(n), Some(acc)) if n > 0 => Some(acc as f64 / n as f64),
        _ => None,
    });
    let predicted_per_second = f64_at(&[
        "/predicted_per_second",
        "/timings/predicted_per_second",
        "/speculative/predicted_per_second",
    ]);

    let stats = SpeculativeStats {
        draft_n,
        draft_n_accepted,
        mean_len,
        acceptance_rate,
        predicted_per_second,
    };
    (!stats.is_empty()).then_some(stats)
}

/// Glass-box external provider bridging `llama-server` / `qwen4-proxy` endpoints.
pub struct LlamaHyperoptProvider {
    cfg: LlamaHyperoptConfig,
    client: reqwest::blocking::Client,
    /// Separate async HTTP client with an explicit `read_timeout` for `/shadow/stream` SSE.
    stream_client: reqwest::Client,
    cached_descriptors: RwLock<HashMap<String, ModelDescriptor>>,
}

impl LlamaHyperoptProvider {
    pub fn new(mut cfg: LlamaHyperoptConfig) -> Result<Self> {
        cfg.base_url = cfg.base_url.trim_end_matches('/').to_string();
        validate_provider_url(&cfg.base_url)?;
        let client = reqwest::blocking::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(Duration::from_secs(cfg.timeout_secs.max(1)))
            .build()
            .context("building llama_hyperopt HTTP client")?;
        let stream_read_timeout = Duration::from_millis(cfg.stream_read_timeout_ms.max(1));
        let stream_max_idle = Duration::from_millis(cfg.stream_max_idle_ms.max(1));
        let prefill_timeout = Duration::from_secs(cfg.timeout_secs.max(1));
        let transport_read_timeout = stream_read_timeout.max(stream_max_idle).max(prefill_timeout);
        let stream_client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(cfg.timeout_secs.clamp(1, 30)))
            .read_timeout(transport_read_timeout)
            .build()
            .context("building llama_hyperopt SSE client")?;
        Ok(Self {
            cfg,
            client,
            stream_client,
            cached_descriptors: RwLock::new(HashMap::new()),
        })
    }

    pub fn config(&self) -> &LlamaHyperoptConfig {
        &self.cfg
    }

    /// Advertises glass-box telemetry probes, live activation steering (`ActivationEdits`),
    /// hot-swappable draft LoRA (`AdapterHotSwap`), zero-loss slot checkpointing
    /// (`CowStateFork`), and top-k logprobs (`TopKLogprobs`).
    pub fn glass_box_capabilities(&self) -> EngineCapabilities {
        EngineCapabilities {
            text_generation: true,
            logits: false,
            logit_support: LogitSupport::TopK {
                max_k: self.cfg.top_logprobs_max_k.max(1),
            },
            whitebox_probes: true,
            probe_support: SiteSupport::Subset,
            activation_edits: true,
            edit_support: SiteSupport::Subset,
            weight_introspection: false,
            quant_grid: false,
            adapter_hotswap: true,
            cow_state_fork: true,
            batched_prefill: true,
            batched_decode: true,
        }
    }

    /// Passive `GET /health` probe — guaranteed never to wake a sleeping on-demand proxy.
    pub fn probe_passive_health(&self) -> Result<PassiveHealth> {
        self.probe_passive_health_with_timeout(Duration::from_secs(self.cfg.timeout_secs.min(10).max(1)))
    }

    /// Passive `GET /health` probe with an explicit timeout.
    pub fn probe_passive_health_with_timeout(&self, timeout: Duration) -> Result<PassiveHealth> {
        let url = self.root_endpoint("/health");
        let resp = self
            .with_api_key(self.client.get(&url).timeout(timeout))
            .send()
            .with_context(|| format!("GET {url}"))?;
        let http_status = resp.status().as_u16();
        let body_text = read_bounded_text(resp, MAX_STREAM_RESPONSE_BYTES, &url)?;
        let raw: Value = serde_json::from_str(&body_text).unwrap_or(Value::Null);

        let state_str = raw
            .get("state")
            .or_else(|| raw.get("status"))
            .or_else(|| raw.pointer("/error/type"))
            .and_then(Value::as_str);

        let state = if let Some(s) = state_str {
            ProxyHealthState::parse(s)
        } else if http_status == 503
            && (body_text.to_ascii_lowercase().contains("loading")
                || raw
                    .pointer("/error/message")
                    .and_then(Value::as_str)
                    .map(|m| m.to_ascii_lowercase().contains("loading"))
                    .unwrap_or(false))
        {
            ProxyHealthState::Loading
        } else if (200..300).contains(&http_status) {
            ProxyHealthState::Ok
        } else {
            ProxyHealthState::Unavailable
        };

        let model = raw
            .get("model")
            .or_else(|| raw.get("model_alias"))
            .and_then(Value::as_str)
            .map(String::from);
        let slots_idle = raw.get("slots_idle").and_then(Value::as_u64).map(|x| x as usize);
        let slots_processing = raw.get("slots_processing").and_then(Value::as_u64).map(|x| x as usize);
        let uptime_secs = raw.get("uptime_secs").or_else(|| raw.get("uptime")).and_then(Value::as_f64);

        Ok(PassiveHealth {
            state,
            http_status,
            model,
            slots_idle,
            slots_processing,
            uptime_secs,
            raw,
        })
    }

    /// Passive `GET /v1/models` discovery — calls ONLY `/v1/models` and never probes `/props`
    /// or completion endpoints so sleeping on-demand proxies remain asleep.
    pub fn list_models(&self) -> Result<Vec<ModelDescriptor>> {
        self.list_models_with_timeout(Duration::from_secs(self.cfg.timeout_secs.max(1)))
    }

    /// Passive `GET /v1/models` discovery with an explicit timeout.
    pub fn list_models_with_timeout(&self, timeout: Duration) -> Result<Vec<ModelDescriptor>> {
        let url = self.v1_endpoint("/v1/models");
        let resp = self
            .with_api_key(self.client.get(&url).timeout(timeout))
            .send()
            .with_context(|| format!("GET {url}"))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let err_text = read_bounded_error_text(resp, MAX_STREAM_RESPONSE_BYTES);
            bail!("GET {url} failed with HTTP {status}: {err_text}");
        }
        let body: Value = read_bounded_json(resp, MAX_STREAM_RESPONSE_BYTES, &url)?;
        let items: Vec<&Value> = body
            .get("data")
            .or_else(|| body.get("models"))
            .and_then(Value::as_array)
            .map(|arr| arr.iter().collect())
            .unwrap_or_default();

        let mut out = Vec::new();
        for item in items {
            let id = item
                .get("id")
                .or_else(|| item.get("name"))
                .and_then(Value::as_str);
            if let Some(id) = id {
                let owner = item.get("owned_by").and_then(Value::as_str);
                out.push(self.descriptor_for(id, owner, Some(item)));
            }
        }
        if out.is_empty() {
            if let Some(ref def) = self.cfg.default_model {
                out.push(self.descriptor_for(def, None, None));
            }
        }
        {
            let mut cache = self.cached_descriptors.write().unwrap_or_else(|p| p.into_inner());
            cache.clear();
            for d in &out {
                cache.insert(d.id.clone(), d.clone());
            }
        }
        Ok(out)
    }

    /// Fetches glass-box neural, speculative decoding, KV cache, and GPU memory telemetry
    /// from `GET /telemetry`.
    pub fn fetch_telemetry(&self) -> Result<LiveTelemetrySnapshot> {
        let url = self.root_endpoint("/telemetry");
        let mut req = self.with_api_key(self.client.get(&url));
        if let Some(ref tok) = self.cfg.shadow_token {
            req = req.header(HEADER_SHADOW_TOKEN, tok);
        }
        let resp = req.send().with_context(|| format!("GET {url}"))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let err_text = read_bounded_error_text(resp, MAX_STREAM_RESPONSE_BYTES);
            bail!("GET {url} failed with HTTP {status}: {err_text}");
        }
        let raw: Value = read_bounded_json(resp, MAX_STREAM_RESPONSE_BYTES, &url)
            .with_context(|| format!("parsing telemetry JSON from {url}"))?;
        Ok(LiveTelemetrySnapshot::from_json(raw))
    }

    /// Reads the live remote steering vector state from `GET /steering-vector`.
    pub fn get_steering_state(&self) -> Result<RemoteSteeringState> {
        let url = self.root_endpoint("/steering-vector");
        let mut req = self.with_api_key(self.client.get(&url));
        if let Some(ref tok) = self.cfg.steering_token {
            req = req.header(HEADER_STEERING_TOKEN, tok);
        }
        let resp = req.send().with_context(|| format!("GET {url}"))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let err_text = read_bounded_error_text(resp, MAX_STREAM_RESPONSE_BYTES);
            bail!("GET {url} failed with HTTP {status}: {err_text}");
        }
        let state: RemoteSteeringState = read_bounded_json(resp, MAX_STREAM_RESPONSE_BYTES, &url)
            .with_context(|| format!("parsing steering state JSON from {url}"))?;
        Ok(state)
    }

    /// Applies an atomic steering vector transition (`engage`, `step_down`, or `disarm`)
    /// via `POST /steering-vector`.
    ///
    /// Sends `X-Steering-Token` when configured and returns a typed [`SteeringEpochConflict`]
    /// error on HTTP `409 Conflict` epoch mismatches.
    pub fn set_steering_vector(&self, cmd: &SteeringCommand) -> Result<RemoteSteeringState> {
        let url = self.root_endpoint("/steering-vector");
        let mut req = self.with_api_key(self.client.post(&url)).json(&cmd.to_request_json());
        if let Some(ref tok) = self.cfg.steering_token {
            req = req.header(HEADER_STEERING_TOKEN, tok);
        }
        let resp = req.send().with_context(|| format!("POST {url}"))?;
        let status = resp.status();
        if status.as_u16() == 409 {
            let body_text = read_bounded_error_text(resp, MAX_STREAM_RESPONSE_BYTES);
            let parsed: Value = serde_json::from_str(&body_text).unwrap_or(Value::Null);
            let current_state = parsed
                .get("current_state")
                .or_else(|| parsed.get("state"))
                .cloned()
                .and_then(|v| serde_json::from_value::<RemoteSteeringState>(v).ok())
                .or_else(|| {
                    parsed
                        .get("steering_epoch")
                        .is_some()
                        .then(|| serde_json::from_value::<RemoteSteeringState>(parsed.clone()).ok())
                        .flatten()
                });
            let current_epoch = parsed
                .get("current_epoch")
                .or_else(|| parsed.get("steering_epoch"))
                .and_then(Value::as_u64)
                .or_else(|| current_state.as_ref().map(|s| s.steering_epoch));
            let message = parsed
                .get("error")
                .or_else(|| parsed.get("message"))
                .and_then(Value::as_str)
                .map(String::from)
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| {
                    if body_text.trim().is_empty() {
                        "HTTP 409 Conflict: steering_epoch mismatch".to_string()
                    } else {
                        body_text
                    }
                });
            return Err(anyhow::Error::new(SteeringEpochConflict {
                expected_epoch: cmd.expected_epoch,
                current_epoch,
                current_state,
                message,
            }));
        }
        if !status.is_success() {
            let err_text = read_bounded_error_text(resp, MAX_STREAM_RESPONSE_BYTES);
            bail!("POST {url} failed with HTTP {status}: {err_text}");
        }
        let state: RemoteSteeringState = read_bounded_json(resp, MAX_STREAM_RESPONSE_BYTES, &url)
            .with_context(|| format!("parsing steering update JSON from {url}"))?;
        Ok(state)
    }

    /// Hot-swaps draft LoRA adapters via `POST /draft-lora-adapters` (5–25 ms live swap).
    pub fn hot_swap_draft_lora(&self, adapters: &[DraftLoraSpec]) -> Result<Value> {
        let url = self.root_endpoint("/draft-lora-adapters");
        let mut req = self.with_api_key(self.client.post(&url)).json(adapters);
        if let Some(ref tok) = self.cfg.steering_token {
            req = req.header(HEADER_STEERING_TOKEN, tok);
        }
        let resp = req.send().with_context(|| format!("POST {url}"))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let err_text = read_bounded_error_text(resp, MAX_STREAM_RESPONSE_BYTES);
            bail!("POST {url} failed with HTTP {status}: {err_text}");
        }
        parse_optional_json_body(resp, &url)
    }

    /// Saves a zero-loss `.state` checkpoint for `slot_id` via `POST /slots/{id}?action=save`.
    pub fn checkpoint_state(&self, slot_id: usize, filename: &str) -> Result<Value> {
        self.slot_state_action(slot_id, "save", filename)
    }

    /// Restores a zero-loss `.state` checkpoint for `slot_id` via `POST /slots/{id}?action=restore`.
    pub fn restore_state(&self, slot_id: usize, filename: &str) -> Result<Value> {
        self.slot_state_action(slot_id, "restore", filename)
    }

    fn slot_state_action(&self, slot_id: usize, action: &str, filename: &str) -> Result<Value> {
        validate_slot_filename(filename)?;
        let url = self.root_endpoint(&format!("/slots/{slot_id}?action={action}"));
        let resp = self
            .with_api_key(self.client.post(&url))
            .json(&json!({ "filename": filename }))
            .send()
            .with_context(|| format!("POST {url}"))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let err_text = read_bounded_error_text(resp, MAX_STREAM_RESPONSE_BYTES);
            bail!("POST {url} failed with HTTP {status}: {err_text}");
        }
        parse_optional_json_body(resp, &url)
    }

    /// Opens a token-authenticated `GET /shadow/stream` SSE connection and yields typed
    /// [`ShadowEvent`] frames to `on_event`.
    ///
    /// Stops cleanly when `cancel` becomes `true`, `on_event` returns `false`, `data: [DONE]`
    /// is received, the cumulative idle budget is exceeded, or the server closes the stream.
    pub fn stream_shadow<F>(&self, cancel: &AtomicBool, mut on_event: F) -> Result<ShadowStreamSummary>
    where
        F: FnMut(ShadowEvent) -> bool,
    {
        if cancel.load(Ordering::Relaxed) {
            return Ok(ShadowStreamSummary {
                events_received: 0,
                tokens_seen: 0,
                cancelled: true,
                saw_done: false,
            });
        }
        let url = self.root_endpoint("/shadow/stream");
        let read_timeout = Duration::from_millis(self.cfg.stream_read_timeout_ms.max(1));
        let max_idle = Duration::from_millis(self.cfg.stream_max_idle_ms.max(1));

        let mut req = self
            .stream_client
            .get(&url)
            .header(reqwest::header::ACCEPT, "text/event-stream")
            .header(reqwest::header::CACHE_CONTROL, "no-cache");
        if let Some(ref k) = self.cfg.api_key {
            req = req.bearer_auth(k);
        }
        if let Some(ref tok) = self.cfg.shadow_token {
            req = req.header(HEADER_SHADOW_TOKEN, tok);
        }

        let fut = async move {
            let mut summary = ShadowStreamSummary::default();
            let mut last_activity = Instant::now();

            // Wait for initial response headers with bounded timeout polling so a stalled
            // server that never sends headers cannot pin the thread past `read_timeout`.
            let send_fut = req.send();
            tokio::pin!(send_fut);
            let mut resp = loop {
                if cancel.load(Ordering::Relaxed) {
                    summary.cancelled = true;
                    return Ok(summary);
                }
                match tokio::time::timeout(read_timeout, &mut send_fut).await {
                    Ok(Ok(r)) => break r,
                    Ok(Err(err)) if err.is_timeout() => {
                        if cancel.load(Ordering::Relaxed) {
                            summary.cancelled = true;
                            return Ok(summary);
                        }
                        if last_activity.elapsed() >= max_idle {
                            return Ok(summary);
                        }
                        return Err(err).with_context(|| format!("GET {url}"));
                    }
                    Ok(Err(err)) => return Err(err).with_context(|| format!("GET {url}")),
                    Err(_elapsed) => {
                        if cancel.load(Ordering::Relaxed) {
                            summary.cancelled = true;
                            return Ok(summary);
                        }
                        if last_activity.elapsed() >= max_idle {
                            return Ok(summary);
                        }
                    }
                }
            };

            if !resp.status().is_success() {
                let status = resp.status();
                let err_text = read_bounded_async_error_text(resp, MAX_STREAM_RESPONSE_BYTES).await;
                bail!("GET {url} failed with HTTP {status}: {err_text}");
            }

            let mut pending = Vec::<u8>::new();
            let mut current_event_name: Option<String> = None;
            last_activity = Instant::now();

            'stream: loop {
                if cancel.load(Ordering::Relaxed) {
                    summary.cancelled = true;
                    break;
                }
                let chunk_opt = match tokio::time::timeout(read_timeout, resp.chunk()).await {
                    Ok(Ok(opt)) => opt,
                    Ok(Err(err)) if is_reqwest_timeout_or_wouldblock(&err) => {
                        if cancel.load(Ordering::Relaxed) {
                            summary.cancelled = true;
                        }
                        break;
                    }
                    Ok(Err(err)) => return Err(err).with_context(|| format!("reading SSE chunk from {url}")),
                    Err(_elapsed) => {
                        if cancel.load(Ordering::Relaxed) {
                            summary.cancelled = true;
                            break;
                        }
                        if last_activity.elapsed() >= max_idle {
                            break;
                        }
                        continue;
                    }
                };

                let Some(chunk) = chunk_opt else {
                    if !pending.is_empty() {
                        let line = String::from_utf8_lossy(&pending).into_owned();
                        pending.clear();
                        if !process_shadow_sse_line(
                            &line,
                            &mut current_event_name,
                            &mut summary,
                            cancel,
                            &mut on_event,
                        )? {
                            break;
                        }
                    }
                    break;
                };

                if chunk.is_empty() {
                    continue;
                }
                last_activity = Instant::now();

                let mut start = 0usize;
                for (i, &b) in chunk.iter().enumerate() {
                    if b == b'\n' {
                        let seg = &chunk[start..=i];
                        if pending.len() + seg.len() > MAX_SSE_LINE_BYTES {
                            bail!("SSE line exceeded {MAX_SSE_LINE_BYTES} byte limit");
                        }
                        pending.extend_from_slice(seg);
                        let line = String::from_utf8_lossy(&pending).into_owned();
                        pending.clear();
                        start = i + 1;
                        if !process_shadow_sse_line(
                            &line,
                            &mut current_event_name,
                            &mut summary,
                            cancel,
                            &mut on_event,
                        )? {
                            break 'stream;
                        }
                    }
                }
                if start < chunk.len() {
                    let rem = &chunk[start..];
                    if pending.len() + rem.len() > MAX_SSE_LINE_BYTES {
                        bail!("SSE line exceeded {MAX_SSE_LINE_BYTES} byte limit");
                    }
                    pending.extend_from_slice(rem);
                }
            }

            Ok(summary)
        };

        block_on_stream(fut)
    }

    /// Loads a typed [`LlamaHyperoptModel`] handle directly.
    pub fn load_hyperopt(&self, model_id: &str) -> Result<Arc<LlamaHyperoptModel>> {
        let descriptor = self
            .cached_descriptors
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(model_id)
            .cloned()
            .unwrap_or_else(|| self.descriptor_for(model_id, None, None));
        Ok(Arc::new(LlamaHyperoptModel {
            descriptor,
            cfg: self.cfg.clone(),
            client: self.client.clone(),
            stream_client: self.stream_client.clone(),
            last_speculative: RwLock::new(None),
        }))
    }

    fn v1_endpoint(&self, suffix: &str) -> String {
        join_v1_endpoint(&self.cfg.base_url, suffix)
    }

    fn root_endpoint(&self, suffix: &str) -> String {
        join_root_endpoint(&self.cfg.base_url, suffix)
    }

    fn with_api_key(&self, req: reqwest::blocking::RequestBuilder) -> reqwest::blocking::RequestBuilder {
        if let Some(ref k) = self.cfg.api_key {
            req.bearer_auth(k)
        } else {
            req
        }
    }

    fn descriptor_for(&self, model_id: &str, owned_by: Option<&str>, raw_item: Option<&Value>) -> ModelDescriptor {
        let family = infer_model_family(model_id, None, owned_by);
        let context_length = raw_item
            .and_then(|i| {
                i.pointer("/meta/n_ctx_train")
                    .or_else(|| i.get("context_length"))
                    .or_else(|| i.get("max_context_length"))
            })
            .and_then(Value::as_u64)
            .map(|v| v as usize);
        let params = raw_item
            .and_then(|i| i.pointer("/meta/n_params").or_else(|| i.get("params")))
            .and_then(Value::as_u64);

        let mut meta = Map::new();
        meta.insert("server_kind".into(), json!("llama_hyperopt"));
        meta.insert("supports_telemetry".into(), json!(true));
        meta.insert("supports_steering".into(), json!(true));
        meta.insert("supports_draft_lora".into(), json!(true));
        meta.insert("supports_shadow_stream".into(), json!(true));
        meta.insert("supports_slot_checkpoint".into(), json!(true));
        meta.insert("passive_discovery".into(), json!(true));
        if let Some(item_meta) = raw_item.and_then(|i| i.get("meta")).and_then(Value::as_object) {
            for k in ["ftype", "n_vocab", "size", "n_embd", "n_layer"] {
                if let Some(v) = item_meta.get(k) {
                    meta.insert(k.to_string(), v.clone());
                }
            }
        }

        ModelDescriptor {
            id: model_id.to_string(),
            provider_id: self.cfg.id.clone(),
            display_name: clean_display_name(model_id),
            family,
            format: "llama-hyperopt".into(),
            capabilities: self.glass_box_capabilities(),
            sites: Vec::new(),
            context_length,
            params,
            location: Some(self.cfg.base_url.clone()),
            metadata: Value::Object(meta),
        }
    }
}

impl InferenceProvider for LlamaHyperoptProvider {
    fn id(&self) -> &str {
        &self.cfg.id
    }

    fn kind(&self) -> &'static str {
        "llama_hyperopt"
    }

    fn health(&self) -> ProviderHealth {
        let compiled_ffi: Vec<String> = compiled_ffi_backends().into_iter().map(String::from).collect();
        match self.probe_passive_health_with_timeout(Duration::from_secs(5)) {
            Ok(h) => ProviderHealth {
                provider_id: self.cfg.id.clone(),
                kind: self.kind().into(),
                healthy: h.is_reachable(),
                detail: format!("passive health state={} (HTTP {}) at {}", h.state.as_str(), h.http_status, self.cfg.base_url),
                compiled_ffi,
            },
            Err(e) => ProviderHealth {
                provider_id: self.cfg.id.clone(),
                kind: self.kind().into(),
                healthy: false,
                detail: format!("unreachable ({e})"),
                compiled_ffi,
            },
        }
    }

    fn discover(&self) -> Result<Vec<ModelDescriptor>> {
        self.list_models()
    }

    fn load(&self, model_id: &str) -> Result<Arc<dyn ProviderModel>> {
        Ok(self.load_hyperopt(model_id)?)
    }
}

/// Loaded model handle backed by a `llama_hyperopt` HTTP endpoint.
pub struct LlamaHyperoptModel {
    descriptor: ModelDescriptor,
    cfg: LlamaHyperoptConfig,
    client: reqwest::blocking::Client,
    stream_client: reqwest::Client,
    last_speculative: RwLock<Option<SpeculativeStats>>,
}

impl LlamaHyperoptModel {
    /// Returns the most recent speculative decoding statistics (`draft_n_accepted`, `mean_len`,
    /// `acceptance_rate`, `predicted_per_second`) extracted from generation responses.
    pub fn last_speculative_stats(&self) -> Option<SpeculativeStats> {
        self.last_speculative.read().unwrap_or_else(|p| p.into_inner()).clone()
    }

    fn v1_endpoint(&self, suffix: &str) -> String {
        join_v1_endpoint(&self.cfg.base_url, suffix)
    }

    fn root_endpoint(&self, suffix: &str) -> String {
        join_root_endpoint(&self.cfg.base_url, suffix)
    }

    fn parse_logprobs(v: &Value) -> Vec<TokenLogprob> {
        let mut out = Vec::new();
        if let Some(items) = v.pointer("/logprobs/content").and_then(Value::as_array) {
            for item in items {
                let token = item.get("token").and_then(Value::as_str).unwrap_or_default().to_string();
                let logprob = item.get("logprob").and_then(Value::as_f64).unwrap_or(0.0) as f32;
                let mut alts = Vec::new();
                if let Some(top) = item.get("top_logprobs").and_then(Value::as_array) {
                    for t in top {
                        if let (Some(tok), Some(lp)) = (t.get("token").and_then(Value::as_str), t.get("logprob").and_then(Value::as_f64)) {
                            alts.push((tok.to_string(), lp as f32));
                        }
                    }
                }
                out.push(TokenLogprob {
                    token,
                    logprob,
                    top_alternatives: alts,
                });
            }
            return out;
        }
        if let Some(items) = v.get("completion_probabilities").and_then(Value::as_array) {
            for item in items {
                let token = item
                    .get("token")
                    .or_else(|| item.get("content"))
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                let logprob = item.get("logprob").and_then(Value::as_f64).unwrap_or(0.0) as f32;
                let mut alts = Vec::new();
                if let Some(top) = item.get("top_logprobs").or_else(|| item.get("probs")).and_then(Value::as_array) {
                    for t in top {
                        let tok = t.get("token").or_else(|| t.get("tok_str")).and_then(Value::as_str);
                        let lp = t.get("logprob").and_then(Value::as_f64);
                        if let (Some(tok), Some(lp)) = (tok, lp) {
                            alts.push((tok.to_string(), lp as f32));
                        }
                    }
                }
                out.push(TokenLogprob {
                    token,
                    logprob,
                    top_alternatives: alts,
                });
            }
        }
        out
    }

    fn parse_timings(root: &Value) -> Option<GenerationTimings> {
        let t = root.get("timings")?.as_object()?;
        let get_u = |k: &str| t.get(k).and_then(Value::as_u64).map(|x| x as usize);
        let get_f = |k: &str| t.get(k).and_then(Value::as_f64);
        let draft_n = get_u("draft_n");
        let draft_n_accepted = get_u("draft_n_accepted");
        let draft_accept_rate = get_f("draft_accept_rate")
            .or_else(|| get_f("acceptance_rate"))
            .or_else(|| match (draft_n, draft_n_accepted) {
                (Some(n), Some(acc)) if n > 0 => Some(acc as f64 / n as f64),
                _ => None,
            });
        Some(GenerationTimings {
            cache_n: get_u("cache_n"),
            prompt_n: get_u("prompt_n"),
            prompt_ms: get_f("prompt_ms"),
            prompt_per_second: get_f("prompt_per_second"),
            predicted_n: get_u("predicted_n"),
            predicted_ms: get_f("predicted_ms"),
            predicted_per_second: get_f("predicted_per_second"),
            draft_n,
            draft_n_accepted,
            draft_accept_rate,
        })
    }

    /// Generate a completion with optional streaming and cooperative cancellation.
    ///
    /// Streaming requests run over the bounded async SSE client with per-read / idle timeout
    /// `stream_read_timeout_ms` (default 15 s, capped by `stream_max_idle_ms`) and honor `cancel`
    /// promptly so a stalled upstream stream can never hang for 300 s.
    pub fn generate_cancelable(
        &self,
        req: &GenerateRequest,
        cancel: Option<&AtomicBool>,
        mut on_chunk: Option<&mut dyn FnMut(GenerateChunk)>,
    ) -> Result<GenerateResponse> {
        let t0 = Instant::now();
        let streaming = on_chunk.is_some();
        let use_chat = !req.messages.is_empty() || req.prompt.is_none();
        let url = self.v1_endpoint(if use_chat { "/v1/chat/completions" } else { "/v1/completions" });

        let mut payload = if use_chat {
            let msgs: Vec<Value> = req
                .messages
                .iter()
                .map(|m| json!({"role": m.role, "content": m.content}))
                .collect();
            json!({
                "model": self.descriptor.id,
                "messages": msgs,
                "max_tokens": req.max_tokens,
                "temperature": req.temperature,
                "top_p": req.top_p,
                "stream": streaming,
            })
        } else {
            json!({
                "model": self.descriptor.id,
                "prompt": req.prompt.as_deref().unwrap_or(""),
                "max_tokens": req.max_tokens,
                "temperature": req.temperature,
                "top_p": req.top_p,
                "stream": streaming,
            })
        };

        if streaming {
            payload["stream_options"] = json!({"include_usage": true});
        }
        if let Some(top_k) = req.top_k {
            payload["top_k"] = json!(top_k);
        }
        if let Some(min_p) = req.min_p {
            payload["min_p"] = json!(min_p);
        }
        if let Some(rp) = req.repeat_penalty {
            payload["repeat_penalty"] = json!(rp);
        }
        if let Some(seed) = req.seed {
            payload["seed"] = json!(seed);
        }
        if !req.stop.is_empty() {
            payload["stop"] = json!(req.stop);
        }
        if let Some(top_n) = req.top_logprobs {
            if use_chat {
                payload["logprobs"] = json!(true);
                payload["top_logprobs"] = json!(top_n);
            } else {
                payload["logprobs"] = json!(top_n);
            }
        }
        let mut tmpl_kwargs = req.chat_template_kwargs.clone().unwrap_or_default();
        if let Some(et) = req.enable_thinking {
            tmpl_kwargs.insert("enable_thinking".into(), json!(et));
        }
        if let Some(ref effort) = req.reasoning_effort {
            let trimmed = effort.trim();
            if !trimmed.is_empty() {
                tmpl_kwargs.insert("reasoning_effort".into(), json!(trimmed));
            }
        }
        if !tmpl_kwargs.is_empty() && use_chat {
            payload["chat_template_kwargs"] = Value::Object(tmpl_kwargs);
        }
        if let Some(extra) = &req.extra_body {
            if let Some(obj) = payload.as_object_mut() {
                for (k, v) in extra {
                    obj.insert(k.clone(), v.clone());
                }
            }
        }

        if streaming {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Ok(GenerateResponse {
                    text: String::new(),
                    reasoning: None,
                    finish_reason: "cancelled".to_string(),
                    prompt_tokens: None,
                    completion_tokens: Some(0),
                    logprobs: Vec::new(),
                    timings: None,
                    elapsed_ms: t0.elapsed().as_millis() as u64,
                });
            }

            let read_timeout = Duration::from_millis(self.cfg.stream_read_timeout_ms.max(1));
            let max_idle = Duration::from_millis(self.cfg.stream_max_idle_ms.max(1));
            let stall_timeout = read_timeout.min(max_idle);
            // Honor `timeout_secs` (default 300s) for long-context prefill / response headers
            // and first-token latency, then switch to `stall_timeout` once tokens begin flowing.
            let prefill_timeout = Duration::from_secs(self.cfg.timeout_secs.max(1)).max(stall_timeout);
            let poll_step = stall_timeout.min(Duration::from_millis(50));

            let mut req_builder = self
                .stream_client
                .post(&url)
                .header(reqwest::header::ACCEPT, "text/event-stream")
                .header(reqwest::header::CACHE_CONTROL, "no-cache")
                .json(&payload);
            if let Some(ref k) = self.cfg.api_key {
                req_builder = req_builder.bearer_auth(k);
            }

            let url_ref = &url;
            let fut = async move {
                let mut text = String::new();
                let mut reasoning = String::new();
                let mut explicit_finish: Option<String> = None;
                let mut saw_done = false;
                let mut cancelled = false;
                let mut logprobs = Vec::new();
                let mut chunk_tokens = 0usize;
                let mut prompt_tokens = None;
                let mut completion_tokens = None;
                let mut timings = None;
                let mut spec_stats: Option<SpeculativeStats> = None;
                let mut stream_bytes: usize = 0;

                let mut last_activity = Instant::now();
                let send_fut = req_builder.send();
                tokio::pin!(send_fut);
                let resp = loop {
                    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                        cancelled = true;
                        break None;
                    }
                    match tokio::time::timeout(poll_step, &mut send_fut).await {
                        Ok(Ok(r)) => break Some(r),
                        Ok(Err(err)) if is_reqwest_timeout_or_wouldblock(&err) => {
                            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                                cancelled = true;
                                break None;
                            }
                            bail!(
                                "SSE streaming request to {url_ref} timed out after {} ms without response",
                                stall_timeout.as_millis()
                            );
                        }
                        Ok(Err(err)) => return Err(err).with_context(|| format!("POST {url_ref}")),
                        Err(_elapsed) => {
                            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                                cancelled = true;
                                break None;
                            }
                            if last_activity.elapsed() >= prefill_timeout {
                                bail!(
                                    "SSE streaming request to {url_ref} timed out after {} ms waiting for response headers",
                                    prefill_timeout.as_millis()
                                );
                            }
                        }
                    }
                };

                if let Some(mut resp) = resp {
                    if !resp.status().is_success() {
                        let status = resp.status();
                        let err_text = read_bounded_async_error_text(resp, MAX_STREAM_RESPONSE_BYTES).await;
                        bail!("POST {url_ref} failed with HTTP {status}: {err_text}");
                    }

                    let mut pending = Vec::<u8>::new();
                    let saw_first_token = std::cell::Cell::new(false);
                    last_activity = Instant::now();

                    let mut process_line = |line: &str| -> Result<bool> {
                        stream_bytes = stream_bytes.saturating_add(line.len());
                        if stream_bytes > MAX_STREAM_RESPONSE_BYTES {
                            bail!(
                                "SSE streaming response from {url_ref} exceeded {MAX_STREAM_RESPONSE_BYTES} byte limit"
                            );
                        }
                        let trimmed = line.trim();
                        let Some(data) = trimmed.strip_prefix("data:") else {
                            return Ok(true);
                        };
                        let data = data.trim();
                        if data == "[DONE]" {
                            saw_done = true;
                            saw_first_token.set(true);
                            if let Some(cb) = on_chunk.as_deref_mut() {
                                cb(GenerateChunk {
                                    text: String::new(),
                                    reasoning: None,
                                    logprob: None,
                                    finished: true,
                                    finish_reason: Some(
                                        explicit_finish.clone().unwrap_or_else(|| "stop".to_string()),
                                    ),
                                });
                            }
                            return Ok(false);
                        }
                        let Ok(ev) = serde_json::from_str::<Value>(data) else {
                            return Ok(true);
                        };
                        if let Some(err_val) = ev.get("error").filter(|e| !e.is_null()) {
                            let msg = err_val
                                .get("message")
                                .and_then(Value::as_str)
                                .map(String::from)
                                .unwrap_or_else(|| err_val.to_string());
                            bail!("SSE error from {url_ref}: {msg}");
                        }
                        if let Some(pt) = ev.pointer("/usage/prompt_tokens").and_then(Value::as_u64) {
                            prompt_tokens = Some(pt as usize);
                        }
                        if let Some(ct) = ev.pointer("/usage/completion_tokens").and_then(Value::as_u64) {
                            completion_tokens = Some(ct as usize);
                        }
                        if let Some(t) = Self::parse_timings(&ev) {
                            timings = Some(t);
                        }
                        if let Some(s) = extract_speculative_stats(&ev) {
                            spec_stats = Some(s);
                        }
                        let Some(choice) = ev.pointer("/choices/0") else {
                            return Ok(true);
                        };
                        let delta_text = choice
                            .pointer("/delta/content")
                            .or_else(|| choice.get("text"))
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        let delta_reasoning = choice
                            .pointer("/delta/reasoning_content")
                            .or_else(|| choice.pointer("/delta/reasoning"))
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        let fr = choice.get("finish_reason").and_then(Value::as_str).map(String::from);
                        if let Some(r) = &fr {
                            explicit_finish = Some(r.clone());
                        }
                        let mut lps = Self::parse_logprobs(choice);
                        let first_lp = lps.first().cloned();
                        logprobs.append(&mut lps);
                        let next_accumulated = text
                            .len()
                            .saturating_add(reasoning.len())
                            .saturating_add(delta_text.len())
                            .saturating_add(delta_reasoning.len());
                        if next_accumulated > MAX_STREAM_RESPONSE_BYTES {
                            bail!(
                                "SSE streaming completion body from {url_ref} exceeded {MAX_STREAM_RESPONSE_BYTES} byte limit"
                            );
                        }
                        if !delta_text.is_empty() {
                            text.push_str(delta_text);
                        }
                        if !delta_reasoning.is_empty() {
                            reasoning.push_str(delta_reasoning);
                        }
                        if !delta_text.is_empty() || !delta_reasoning.is_empty() {
                            chunk_tokens += 1;
                            saw_first_token.set(true);
                        }
                        if !delta_text.is_empty() || !delta_reasoning.is_empty() || fr.is_some() {
                            if let Some(cb) = on_chunk.as_deref_mut() {
                                cb(GenerateChunk {
                                    text: delta_text.to_string(),
                                    reasoning: (!delta_reasoning.is_empty()).then(|| delta_reasoning.to_string()),
                                    logprob: first_lp,
                                    finished: fr.is_some(),
                                    finish_reason: fr,
                                });
                            }
                        }
                        Ok(true)
                    };

                    'stream: loop {
                        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                            cancelled = true;
                            break;
                        }
                        let chunk_opt = match tokio::time::timeout(poll_step, resp.chunk()).await {
                            Ok(Ok(opt)) => opt,
                            Ok(Err(err)) if is_reqwest_timeout_or_wouldblock(&err) => {
                                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                                    cancelled = true;
                                    break;
                                }
                                bail!(
                                    "SSE streaming response from {url_ref} timed out after {} ms without data",
                                    stall_timeout.as_millis()
                                );
                            }
                            Ok(Err(err)) => {
                                return Err(err).with_context(|| format!("reading SSE chunk from {url_ref}"));
                            }
                            Err(_elapsed) => {
                                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                                    cancelled = true;
                                    break;
                                }
                                let active_timeout = if saw_first_token.get() {
                                    stall_timeout
                                } else {
                                    prefill_timeout
                                };
                                if last_activity.elapsed() >= active_timeout {
                                    bail!(
                                        "SSE streaming response from {url_ref} timed out after {} ms without data",
                                        active_timeout.as_millis()
                                    );
                                }
                                continue;
                            }
                        };

                        let Some(chunk) = chunk_opt else {
                            if !pending.is_empty() {
                                let line = String::from_utf8_lossy(&pending).into_owned();
                                pending.clear();
                                let _ = process_line(&line)?;
                            }
                            break;
                        };

                        if chunk.is_empty() {
                            continue;
                        }
                        last_activity = Instant::now();

                        let mut start = 0usize;
                        for (i, &b) in chunk.iter().enumerate() {
                            if b == b'\n' {
                                let seg = &chunk[start..=i];
                                if pending.len() + seg.len() > MAX_SSE_LINE_BYTES {
                                    bail!("SSE line exceeded {MAX_SSE_LINE_BYTES} byte limit");
                                }
                                pending.extend_from_slice(seg);
                                let line = String::from_utf8_lossy(&pending).into_owned();
                                pending.clear();
                                start = i + 1;
                                if !process_line(&line)? {
                                    break 'stream;
                                }
                                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                                    cancelled = true;
                                    break 'stream;
                                }
                            }
                        }
                        if start < chunk.len() {
                            let rem = &chunk[start..];
                            if pending.len() + rem.len() > MAX_SSE_LINE_BYTES {
                                bail!("SSE line exceeded {MAX_SSE_LINE_BYTES} byte limit");
                            }
                            pending.extend_from_slice(rem);
                        }
                    }
                }

                if let Some(s) = spec_stats {
                    *self.last_speculative.write().unwrap_or_else(|p| p.into_inner()) = Some(s);
                }

                let finish_reason = if cancelled {
                    "cancelled".to_string()
                } else if let Some(fr) = explicit_finish {
                    fr
                } else if saw_done {
                    "stop".to_string()
                } else if text.is_empty() && reasoning.is_empty() && chunk_tokens == 0 {
                    bail!("SSE stream from {url_ref} ended at EOF without [DONE], finish_reason, or content");
                } else {
                    "incomplete".to_string()
                };

                let (final_reasoning, final_text) = if reasoning.is_empty() {
                    split_reasoning(&text)
                } else {
                    (Some(reasoning), text)
                };
                let final_prompt_tokens = prompt_tokens.or_else(|| timings.as_ref().and_then(|t| t.prompt_n));
                let final_completion_tokens = completion_tokens
                    .or_else(|| timings.as_ref().and_then(|t| t.predicted_n))
                    .or(Some(chunk_tokens));

                Ok(GenerateResponse {
                    text: final_text,
                    reasoning: final_reasoning,
                    finish_reason,
                    prompt_tokens: final_prompt_tokens,
                    completion_tokens: final_completion_tokens,
                    logprobs,
                    timings,
                    elapsed_ms: t0.elapsed().as_millis() as u64,
                })
            };

            return block_on_stream(fut);
        }

        let mut builder = self.client.post(&url).json(&payload);
        if let Some(ref k) = self.cfg.api_key {
            builder = builder.bearer_auth(k);
        }
        let resp = builder.send().with_context(|| format!("POST {url}"))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let err_text = read_bounded_error_text(resp, MAX_STREAM_RESPONSE_BYTES);
            bail!("POST {url} failed with HTTP {status}: {err_text}");
        }

        let body: Value = read_bounded_json(resp, MAX_STREAM_RESPONSE_BYTES, &url)
            .with_context(|| format!("parsing response JSON from {url}"))?;
        if let Some(err_val) = body.get("error").filter(|e| !e.is_null()) {
            let msg = err_val
                .get("message")
                .and_then(Value::as_str)
                .map(String::from)
                .unwrap_or_else(|| err_val.to_string());
            bail!("response error from {url}: {msg}");
        }
        let choice = body
            .pointer("/choices/0")
            .ok_or_else(|| anyhow!("missing choices[0] in completion response from {url}"))?;
        let raw_text = choice
            .pointer("/message/content")
            .or_else(|| choice.get("text"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let raw_reasoning = choice
            .pointer("/message/reasoning_content")
            .or_else(|| choice.pointer("/message/reasoning"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(String::from);
        let (final_reasoning, final_text) = if raw_reasoning.is_some() {
            (raw_reasoning, raw_text)
        } else {
            split_reasoning(&raw_text)
        };
        let finish_reason = choice.get("finish_reason").and_then(Value::as_str).unwrap_or("stop").to_string();
        let timings = Self::parse_timings(&body);
        if let Some(s) = extract_speculative_stats(&body) {
            *self.last_speculative.write().unwrap_or_else(|p| p.into_inner()) = Some(s);
        }
        let prompt_tokens = body
            .pointer("/usage/prompt_tokens")
            .and_then(Value::as_u64)
            .map(|x| x as usize)
            .or_else(|| timings.as_ref().and_then(|t| t.prompt_n));
        let completion_tokens = body
            .pointer("/usage/completion_tokens")
            .and_then(Value::as_u64)
            .map(|x| x as usize)
            .or_else(|| timings.as_ref().and_then(|t| t.predicted_n));
        let logprobs = Self::parse_logprobs(choice);

        Ok(GenerateResponse {
            text: final_text,
            reasoning: final_reasoning,
            finish_reason,
            prompt_tokens,
            completion_tokens,
            logprobs,
            timings,
            elapsed_ms: t0.elapsed().as_millis() as u64,
        })
    }
}

impl ProviderModel for LlamaHyperoptModel {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn generate(&self, req: &GenerateRequest, on_chunk: Option<&mut dyn FnMut(GenerateChunk)>) -> Result<GenerateResponse> {
        self.generate_cancelable(req, None, on_chunk)
    }

    fn tokenize(&self, text: &str, add_special: bool) -> Result<Vec<u32>> {
        let url = self.root_endpoint("/tokenize");
        let mut builder = self.client.post(&url).json(&json!({
            "content": text,
            "add_special": add_special,
            "parse_special": true,
        }));
        if let Some(ref k) = self.cfg.api_key {
            builder = builder.bearer_auth(k);
        }
        let resp = builder.send().with_context(|| format!("POST {url}"))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let body = read_bounded_error_text(resp, MAX_STREAM_RESPONSE_BYTES);
            bail!("POST {url} failed with HTTP {status}: {body}");
        }
        let body: Value = read_bounded_json(resp, MAX_STREAM_RESPONSE_BYTES, &url)?;
        let arr = body
            .get("tokens")
            .and_then(Value::as_array)
            .ok_or_else(|| anyhow!("missing `tokens` array in response from {url}"))?;
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            if let Some(id) = item.as_u64() {
                out.push(id as u32);
            } else if let Some(id) = item.get("id").and_then(Value::as_u64) {
                out.push(id as u32);
            }
        }
        Ok(out)
    }

    fn detokenize(&self, ids: &[u32]) -> Result<String> {
        let url = self.root_endpoint("/detokenize");
        let mut builder = self.client.post(&url).json(&json!({ "tokens": ids }));
        if let Some(ref k) = self.cfg.api_key {
            builder = builder.bearer_auth(k);
        }
        let resp = builder.send().with_context(|| format!("POST {url}"))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let body = read_bounded_error_text(resp, MAX_STREAM_RESPONSE_BYTES);
            bail!("POST {url} failed with HTTP {status}: {body}");
        }
        let body: Value = read_bounded_json(resp, MAX_STREAM_RESPONSE_BYTES, &url)?;
        body.get("content")
            .and_then(Value::as_str)
            .map(String::from)
            .ok_or_else(|| anyhow!("missing `content` string in response from {url}"))
    }
}

fn join_v1_endpoint(base_url: &str, suffix: &str) -> String {
    if base_url.ends_with("/v1") {
        format!("{}{}", base_url, suffix.trim_start_matches("/v1"))
    } else {
        format!("{base_url}{suffix}")
    }
}

fn join_root_endpoint(base_url: &str, suffix: &str) -> String {
    let root = base_url.strip_suffix("/v1").unwrap_or(base_url);
    format!("{root}{suffix}")
}

fn clean_display_name(raw: &str) -> String {
    if (raw.contains('/') || raw.contains('\\')) && raw.to_ascii_lowercase().ends_with(".gguf") {
        let base = raw.rsplit(['/', '\\']).next().unwrap_or(raw);
        let stem = &base[..base.len().saturating_sub(5)];
        if !stem.is_empty() {
            return stem.to_string();
        }
    }
    raw.to_string()
}

fn validate_slot_filename(filename: &str) -> Result<()> {
    let trimmed = filename.trim();
    if trimmed.is_empty() {
        bail!("slot checkpoint filename must not be empty");
    }
    if trimmed.contains("..") || trimmed.contains('/') || trimmed.contains('\\') {
        bail!("slot checkpoint filename must be a bare filename without path traversal: {filename:?}");
    }
    Ok(())
}

/// Reads a blocking HTTP response body capped at `max_bytes`, failing closed if exceeded.
fn read_bounded_body(resp: reqwest::blocking::Response, max_bytes: usize) -> Result<Vec<u8>> {
    let limit = (max_bytes as u64).saturating_add(1);
    let mut buf = Vec::new();
    resp.take(limit)
        .read_to_end(&mut buf)
        .context("reading HTTP response body")?;
    if buf.len() > max_bytes {
        bail!("HTTP response body exceeded {max_bytes} byte limit");
    }
    Ok(buf)
}

fn read_bounded_text(resp: reqwest::blocking::Response, max_bytes: usize, url: &str) -> Result<String> {
    let bytes = read_bounded_body(resp, max_bytes)
        .with_context(|| format!("reading response body from {url}"))?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

fn read_bounded_error_text(resp: reqwest::blocking::Response, max_bytes: usize) -> String {
    match read_bounded_body(resp, max_bytes) {
        Ok(bytes) => String::from_utf8_lossy(&bytes).into_owned(),
        Err(err) => format!("<error body unreadable: {err}>"),
    }
}

fn read_bounded_json<T: serde::de::DeserializeOwned>(
    resp: reqwest::blocking::Response,
    max_bytes: usize,
    url: &str,
) -> Result<T> {
    let bytes = read_bounded_body(resp, max_bytes)
        .with_context(|| format!("reading response body from {url}"))?;
    serde_json::from_slice(&bytes).with_context(|| format!("parsing JSON from {url}"))
}

async fn read_bounded_async_error_text(mut resp: reqwest::Response, max_bytes: usize) -> String {
    let mut buf = Vec::new();
    while let Ok(Some(chunk)) = resp.chunk().await {
        let remaining = max_bytes.saturating_sub(buf.len());
        if remaining == 0 {
            buf.extend_from_slice(b"...[truncated]");
            break;
        }
        let take = chunk.len().min(remaining);
        buf.extend_from_slice(&chunk[..take]);
        if take < chunk.len() {
            buf.extend_from_slice(b"...[truncated]");
            break;
        }
    }
    String::from_utf8_lossy(&buf).into_owned()
}

fn block_on_stream<F, T>(fut: F) -> Result<T>
where
    F: std::future::Future<Output = Result<T>>,
{
    match tokio::runtime::Handle::try_current() {
        Ok(handle) => match handle.runtime_flavor() {
            tokio::runtime::RuntimeFlavor::MultiThread => {
                tokio::task::block_in_place(|| handle.block_on(fut))
            }
            _ => handle.block_on(fut),
        },
        Err(_) => {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .context("building tokio runtime for SSE stream")?;
            rt.block_on(fut)
        }
    }
}

fn parse_optional_json_body(resp: reqwest::blocking::Response, url: &str) -> Result<Value> {
    let text = read_bounded_text(resp, MAX_STREAM_RESPONSE_BYTES, url)?;
    if text.trim().is_empty() {
        return Ok(json!({ "ok": true }));
    }
    serde_json::from_str(&text).with_context(|| format!("parsing JSON from {url}"))
}

fn is_reqwest_timeout_or_wouldblock(err: &reqwest::Error) -> bool {
    if err.is_timeout() {
        return true;
    }
    let mut source = std::error::Error::source(err);
    while let Some(s) = source {
        if let Some(io_err) = s.downcast_ref::<io::Error>() {
            if matches!(io_err.kind(), io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock) {
                return true;
            }
        }
        source = s.source();
    }
    false
}

/// Processes one decoded SSE line for `stream_shadow`; returns `Ok(false)` when the stream should stop.
fn process_shadow_sse_line<F>(
    line: &str,
    current_event_name: &mut Option<String>,
    summary: &mut ShadowStreamSummary,
    cancel: &AtomicBool,
    on_event: &mut F,
) -> Result<bool>
where
    F: FnMut(ShadowEvent) -> bool,
{
    let trimmed = line.trim();
    if trimmed.is_empty() {
        *current_event_name = None;
        return Ok(true);
    }
    if let Some(ev_name) = trimmed.strip_prefix("event:") {
        let name = ev_name.trim();
        *current_event_name = (!name.is_empty()).then(|| name.to_string());
        return Ok(true);
    }
    if let Some(event) = parse_shadow_sse_line_with_event(current_event_name.as_deref(), trimmed)? {
        let is_done = matches!(event, ShadowEvent::Done);
        if matches!(event, ShadowEvent::Token(_)) {
            summary.tokens_seen += 1;
        }
        summary.events_received += 1;
        let keep_going = on_event(event);
        if is_done {
            summary.saw_done = true;
            return Ok(false);
        }
        if !keep_going || cancel.load(Ordering::Relaxed) {
            summary.cancelled = true;
            return Ok(false);
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat_template::ChatMessage;
    use crate::providers::Capability;
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::sync::Mutex;
    use std::thread;

    #[derive(Debug, Clone)]
    struct RecordedRequest {
        method: String,
        target: String,
        headers: HashMap<String, String>,
        body: String,
    }

    struct MockResponse {
        status: u16,
        reason: &'static str,
        content_type: &'static str,
        body: String,
    }

    impl MockResponse {
        fn json(status: u16, body: Value) -> Self {
            let reason = match status {
                200 => "OK",
                401 => "Unauthorized",
                403 => "Forbidden",
                404 => "Not Found",
                409 => "Conflict",
                503 => "Service Unavailable",
                _ => "Status",
            };
            Self {
                status,
                reason,
                content_type: "application/json",
                body: body.to_string(),
            }
        }

        fn sse(body: String) -> Self {
            Self {
                status: 200,
                reason: "OK",
                content_type: "text/event-stream",
                body,
            }
        }
    }

    struct MockServer {
        base_url: String,
        requests: Arc<Mutex<Vec<RecordedRequest>>>,
        shutdown: Arc<AtomicBool>,
        handle: Option<thread::JoinHandle<()>>,
    }

    impl MockServer {
        fn start<F>(handler: F) -> Self
        where
            F: Fn(&RecordedRequest) -> MockResponse + Send + Sync + 'static,
        {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
            let addr = listener.local_addr().expect("local addr");
            listener.set_nonblocking(true).expect("set nonblocking");

            let requests = Arc::new(Mutex::new(Vec::new()));
            let requests_bg = Arc::clone(&requests);
            let shutdown = Arc::new(AtomicBool::new(false));
            let shutdown_bg = Arc::clone(&shutdown);
            let handler = Arc::new(handler);

            let handle = thread::spawn(move || {
                while !shutdown_bg.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((mut stream, _)) => {
                            let _ = stream.set_nonblocking(false);
                            let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                            let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
                            if let Some(req) = read_http_request(&mut stream) {
                                requests_bg.lock().unwrap().push(req.clone());
                                let resp = handler(&req);
                                let wire = format!(
                                    "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                    resp.status,
                                    resp.reason,
                                    resp.content_type,
                                    resp.body.len(),
                                    resp.body
                                );
                                let _ = stream.write_all(wire.as_bytes());
                                let _ = stream.flush();
                            }
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(5));
                        }
                        Err(_) => break,
                    }
                }
            });

            Self {
                base_url: format!("http://127.0.0.1:{}", addr.port()),
                requests,
                shutdown,
                handle: Some(handle),
            }
        }

        fn recorded(&self) -> Vec<RecordedRequest> {
            self.requests.lock().unwrap().clone()
        }
    }

    impl Drop for MockServer {
        fn drop(&mut self) {
            self.shutdown.store(true, Ordering::Relaxed);
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
        }
    }

    fn read_http_request(stream: &mut std::net::TcpStream) -> Option<RecordedRequest> {
        let mut reader = BufReader::new(stream);
        let mut request_line = String::new();
        if reader.read_line(&mut request_line).ok()? == 0 {
            return None;
        }
        let mut parts = request_line.split_whitespace();
        let method = parts.next()?.to_string();
        let target = parts.next()?.to_string();

        let mut headers = HashMap::new();
        let mut content_len = 0usize;
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line).ok()? == 0 {
                break;
            }
            let trimmed = line.trim_end_matches(['\r', '\n']);
            if trimmed.is_empty() {
                break;
            }
            if let Some((k, v)) = trimmed.split_once(':') {
                let key = k.trim().to_ascii_lowercase();
                let val = v.trim().to_string();
                if key == "content-length" {
                    content_len = val.parse().unwrap_or(0);
                }
                headers.insert(key, val);
            }
        }

        let mut body_bytes = vec![0u8; content_len];
        if content_len > 0 {
            reader.read_exact(&mut body_bytes).ok()?;
        }
        let body = String::from_utf8_lossy(&body_bytes).into_owned();
        Some(RecordedRequest {
            method,
            target,
            headers,
            body,
        })
    }

    #[test]
    fn passive_health_and_models_never_wake_sleeping_proxy() {
        let server = MockServer::start(|req| match (req.method.as_str(), req.target.as_str()) {
            ("GET", "/health") => MockResponse::json(
                200,
                json!({
                    "state": "sleeping",
                    "model": "qwen4-32b-q4",
                    "slots_idle": 2,
                    "slots_processing": 0,
                    "uptime_secs": 420.5
                }),
            ),
            ("GET", "/v1/models") => MockResponse::json(
                200,
                json!({
                    "object": "list",
                    "data": [{
                        "id": "qwen4-32b-q4",
                        "owned_by": "llamacpp",
                        "meta": {
                            "n_ctx_train": 131072,
                            "n_params": 32000000000u64,
                            "ftype": "Q4_K_M"
                        }
                    }]
                }),
            ),
            _ => MockResponse::json(404, json!({"error": "unexpected wake call"})),
        });

        let provider = LlamaHyperoptProvider::new(LlamaHyperoptConfig::new("hyperopt", &server.base_url)).unwrap();
        let passive = provider.probe_passive_health().unwrap();
        assert_eq!(passive.state, ProxyHealthState::Sleeping);
        assert!(passive.is_reachable());
        assert!(!passive.is_ready());
        assert_eq!(passive.model.as_deref(), Some("qwen4-32b-q4"));
        assert_eq!(passive.slots_idle, Some(2));

        let health = provider.health();
        assert!(health.healthy);
        assert!(health.detail.contains("state=sleeping"));

        let models = provider.list_models().unwrap();
        assert_eq!(models.len(), 1);
        let desc = &models[0];
        assert_eq!(desc.id, "qwen4-32b-q4");
        assert_eq!(desc.family, "qwen4");
        assert_eq!(desc.context_length, Some(131072));
        assert_eq!(desc.params, Some(32_000_000_000));

        // Verify advertised glass-box capabilities.
        let caps = desc.capabilities;
        assert!(Capability::TextGeneration.is_supported_by(&caps));
        assert!(Capability::TopKLogprobs.is_supported_by(&caps));
        assert!(Capability::WhiteBoxProbes.is_supported_by(&caps));
        assert!(Capability::ActivationEdits.is_supported_by(&caps));
        assert!(Capability::AdapterHotSwap.is_supported_by(&caps));
        assert!(Capability::CowStateFork.is_supported_by(&caps));
        assert!(!Capability::Logits.is_supported_by(&caps));
        assert!(!Capability::WeightIntrospection.is_supported_by(&caps));

        // Ensure ONLY passive endpoints were touched (never `/props` or `/v1/completions`).
        let targets: Vec<String> = server.recorded().into_iter().map(|r| r.target).collect();
        assert!(targets.iter().all(|t| t == "/health" || t == "/v1/models"), "unexpected paths: {targets:?}");
    }

    #[test]
    fn telemetry_steering_conflict_draft_lora_and_checkpoint() {
        let server = MockServer::start(|req| match (req.method.as_str(), req.target.as_str()) {
            ("GET", "/telemetry") => MockResponse::json(
                200,
                json!({
                    "va": { "valence": 0.42, "arousal": 0.67 },
                    "turbulence": 0.19,
                    "suppression_gap": 0.08,
                    "layer_metrics": [
                        { "layer": 12, "norm": 14.5, "turbulence": 0.15, "suppression_gap": 0.06 },
                        { "layer": 24, "norm": 18.2, "turbulence": 0.23, "suppression_gap": 0.10 }
                    ],
                    "dflash2": {
                        "draft_n": 200,
                        "draft_n_accepted": 156,
                        "mean_len": 4.35,
                        "acceptance_rate": 0.78
                    },
                    "cold_kv_hit_rate": 0.91,
                    "wired_gpu_bytes": 24_159_191_040u64,
                    "timestamp_ms": 1734768000000u64
                }),
            ),
            ("GET", "/steering-vector") => MockResponse::json(
                200,
                json!({
                    "active": true,
                    "label": "calm_focus",
                    "alpha": 0.65,
                    "layers": [14, 15, 16],
                    "steering_epoch": 7,
                    "session_latched_tier4": false,
                    "steering_mutation_enabled": true
                }),
            ),
            ("POST", "/steering-vector") => {
                if req.headers.get("x-steering-token").map(String::as_str) != Some("steer-secret-42") {
                    return MockResponse::json(403, json!({"error": "invalid steering token"}));
                }
                let body: Value = serde_json::from_str(&req.body).unwrap_or(Value::Null);
                let expected = body.get("expected_epoch").and_then(Value::as_u64);
                if expected == Some(6) {
                    return MockResponse::json(
                        409,
                        json!({
                            "error": "stale steering_epoch",
                            "current_epoch": 7,
                            "current_state": {
                                "active": true,
                                "label": "calm_focus",
                                "alpha": 0.65,
                                "layers": [14, 15, 16],
                                "steering_epoch": 7,
                                "session_latched_tier4": false,
                                "steering_mutation_enabled": true
                            }
                        }),
                    );
                }
                let action = body.get("action").and_then(Value::as_str).unwrap_or("");
                match action {
                    "engage" => MockResponse::json(
                        200,
                        json!({
                            "active": true,
                            "label": body.get("label").and_then(Value::as_str).unwrap_or(""),
                            "alpha": body.get("alpha").and_then(Value::as_f64).unwrap_or(0.0),
                            "layers": body.get("layers").cloned().unwrap_or_else(|| json!([])),
                            "steering_epoch": 8,
                            "session_latched_tier4": false,
                            "steering_mutation_enabled": true
                        }),
                    ),
                    "step_down" => MockResponse::json(
                        200,
                        json!({
                            "active": true,
                            "label": "clarity",
                            "alpha": 0.55,
                            "layers": [16, 17],
                            "steering_epoch": 9,
                            "session_latched_tier4": false,
                            "steering_mutation_enabled": true
                        }),
                    ),
                    "disarm" => MockResponse::json(
                        200,
                        json!({
                            "active": false,
                            "label": null,
                            "alpha": 0.0,
                            "layers": [],
                            "steering_epoch": 10,
                            "session_latched_tier4": false,
                            "steering_mutation_enabled": true
                        }),
                    ),
                    _ => MockResponse::json(400, json!({"error": "unknown action"})),
                }
            }
            ("POST", "/draft-lora-adapters") => {
                let adapters: Value = serde_json::from_str(&req.body).unwrap_or(Value::Null);
                MockResponse::json(
                    200,
                    json!({
                        "status": "swapped",
                        "swap_ms": 11.4,
                        "count": adapters.as_array().map(|a| a.len()).unwrap_or(0)
                    }),
                )
            }
            ("POST", "/slots/0?action=save") => MockResponse::json(
                200,
                json!({ "id_slot": 0, "filename": "turn4.state", "n_saved": 1024 }),
            ),
            ("POST", "/slots/0?action=restore") => MockResponse::json(
                200,
                json!({ "id_slot": 0, "filename": "turn4.state", "n_restored": 1024 }),
            ),
            _ => MockResponse::json(404, json!({"error": "not found"})),
        });

        let cfg = LlamaHyperoptConfig::new("hyperopt", &server.base_url).with_steering_token("steer-secret-42");
        let provider = LlamaHyperoptProvider::new(cfg).unwrap();

        // 1. GET /telemetry
        let tel = provider.fetch_telemetry().unwrap();
        assert!((tel.valence.unwrap() - 0.42).abs() < 1e-6);
        assert!((tel.arousal.unwrap() - 0.67).abs() < 1e-6);
        assert!((tel.turbulence.unwrap() - 0.19).abs() < 1e-6);
        assert!((tel.suppression_gap.unwrap() - 0.08).abs() < 1e-6);
        assert_eq!(tel.layer_metrics.len(), 2);
        assert_eq!(tel.layer_metrics[0].layer, 12);
        assert!((tel.mean_len.unwrap() - 4.35).abs() < 1e-6);
        assert!((tel.acceptance_rate.unwrap() - 0.78).abs() < 1e-6);
        assert!((tel.cold_kv_hit_rate.unwrap() - 0.91).abs() < 1e-6);
        assert_eq!(tel.wired_gpu_bytes, Some(24_159_191_040));

        // 2. GET /steering-vector
        let st = provider.get_steering_state().unwrap();
        assert!(st.active);
        assert_eq!(st.label.as_deref(), Some("calm_focus"));
        assert_eq!(st.steering_epoch, 7);
        assert!(!st.session_latched_tier4);
        assert!(st.steering_mutation_enabled);

        // 3. POST /steering-vector with stale epoch -> 409 Conflict
        let stale_cmd = SteeringCommand::engage("clarity", 0.8, vec![16, 17]).with_expected_epoch(6);
        let err = provider.set_steering_vector(&stale_cmd).unwrap_err();
        let conflict = err.downcast_ref::<SteeringEpochConflict>().expect("typed SteeringEpochConflict");
        assert_eq!(conflict.expected_epoch, Some(6));
        assert_eq!(conflict.current_epoch, Some(7));
        assert_eq!(conflict.current_state.as_ref().unwrap().steering_epoch, 7);

        // 4. Atomic engage -> step_down -> disarm with current epoch
        let engaged = provider
            .set_steering_vector(&SteeringCommand::engage("clarity", 0.8, vec![16, 17]).with_expected_epoch(7))
            .unwrap();
        assert!(engaged.active);
        assert_eq!(engaged.steering_epoch, 8);
        assert_eq!(engaged.layers, vec![16, 17]);

        let stepped = provider
            .set_steering_vector(&SteeringCommand::step_down(0.25).with_expected_epoch(8))
            .unwrap();
        assert!((stepped.alpha - 0.55).abs() < 1e-6);
        assert_eq!(stepped.steering_epoch, 9);

        let disarmed = provider
            .set_steering_vector(&SteeringCommand::disarm().with_expected_epoch(9))
            .unwrap();
        assert!(!disarmed.active);
        assert_eq!(disarmed.steering_epoch, 10);

        // Verify X-Steering-Token header was sent on POST /steering-vector.
        let steering_posts: Vec<_> = server
            .recorded()
            .into_iter()
            .filter(|r| r.method == "POST" && r.target == "/steering-vector")
            .collect();
        assert_eq!(steering_posts.len(), 4);
        for req in steering_posts {
            assert_eq!(req.headers.get("x-steering-token").map(String::as_str), Some("steer-secret-42"));
        }

        // 5. POST /draft-lora-adapters
        let swap = provider
            .hot_swap_draft_lora(&[DraftLoraSpec::new("adapters/dflash-code.gguf", 0.9).with_id(0)])
            .unwrap();
        assert_eq!(swap.get("status").and_then(Value::as_str), Some("swapped"));
        assert_eq!(swap.get("count").and_then(Value::as_u64), Some(1));

        // 6. Zero-loss slot checkpoint/restore + path traversal guard
        let saved = provider.checkpoint_state(0, "turn4.state").unwrap();
        assert_eq!(saved.get("n_saved").and_then(Value::as_u64), Some(1024));
        let restored = provider.restore_state(0, "turn4.state").unwrap();
        assert_eq!(restored.get("n_restored").and_then(Value::as_u64), Some(1024));
        assert!(provider.checkpoint_state(0, "../escape.state").is_err());
    }

    #[test]
    fn shadow_stream_sse_auth_parsing_and_cancellation() {
        let sse_payload = [
            ": keepalive comment",
            "data: {\"type\":\"token\",\"token\":\"Hello\",\"token_id\":9906,\"step\":1,\"logprob\":-0.12,\"valence\":0.51,\"arousal\":0.33,\"turbulence\":0.07,\"suppression_gap\":0.02,\"mean_len\":4.8,\"acceptance_rate\":0.84}",
            "",
            "event: relief",
            "data: {\"active\":true,\"label\":\"soft_relief\",\"alpha\":0.35,\"layers\":[18,19],\"steering_epoch\":12,\"session_latched_tier4\":false,\"reason\":\"turbulence_spike\"}",
            "",
            "data: {\"type\":\"dflash2\",\"draft_n\":64,\"draft_n_accepted\":52,\"mean_len\":4.6,\"acceptance_rate\":0.8125,\"predicted_per_second\":148.5}",
            "",
            "data: {\"type\":\"heartbeat\",\"timestamp_ms\":1734768001000}",
            "",
            "data: [DONE]",
            "",
        ]
        .join("\n");

        let sse_clone = sse_payload.clone();
        let server = MockServer::start(move |req| {
            if req.method == "GET" && req.target == "/shadow/stream" {
                if req.headers.get("x-shadow-token").map(String::as_str) != Some("shadow-tok-99") {
                    return MockResponse::json(401, json!({"error": "missing or invalid X-Shadow-Token"}));
                }
                MockResponse::sse(sse_clone.clone())
            } else {
                MockResponse::json(404, json!({"error": "not found"}))
            }
        });

        let cfg = LlamaHyperoptConfig::new("hyperopt", &server.base_url).with_shadow_token("shadow-tok-99");
        let provider = LlamaHyperoptProvider::new(cfg).unwrap();

        let cancel = AtomicBool::new(false);
        let mut events = Vec::new();
        let summary = provider
            .stream_shadow(&cancel, |ev| {
                events.push(ev);
                true
            })
            .unwrap();

        assert_eq!(summary.events_received, 5);
        assert_eq!(summary.tokens_seen, 1);
        assert!(summary.saw_done);
        assert!(!summary.cancelled);

        match &events[0] {
            ShadowEvent::Token(tok) => {
                assert_eq!(tok.token, "Hello");
                assert_eq!(tok.token_id, Some(9906));
                assert!((tok.valence.unwrap() - 0.51).abs() < 1e-6);
                assert!((tok.turbulence.unwrap() - 0.07).abs() < 1e-6);
                let spec = tok.speculative.as_ref().expect("inline speculative stats");
                assert!((spec.mean_len.unwrap() - 4.8).abs() < 1e-6);
                assert!((spec.acceptance_rate.unwrap() - 0.84).abs() < 1e-6);
            }
            other => panic!("expected Token event, got {other:?}"),
        }
        match &events[1] {
            ShadowEvent::Steering(st) => {
                assert_eq!(st.event_kind, "relief");
                assert!(st.active);
                assert_eq!(st.label.as_deref(), Some("soft_relief"));
                assert_eq!(st.steering_epoch, 12);
                assert_eq!(st.reason.as_deref(), Some("turbulence_spike"));
            }
            other => panic!("expected Steering event, got {other:?}"),
        }
        match &events[2] {
            ShadowEvent::Speculative(sp) => {
                assert_eq!(sp.draft_n, Some(64));
                assert_eq!(sp.draft_n_accepted, Some(52));
                assert!((sp.mean_len.unwrap() - 4.6).abs() < 1e-6);
                assert!((sp.predicted_per_second.unwrap() - 148.5).abs() < 1e-6);
            }
            other => panic!("expected Speculative event, got {other:?}"),
        }
        assert!(matches!(events[3], ShadowEvent::Heartbeat { timestamp_ms: Some(1734768001000) }));
        assert!(matches!(events[4], ShadowEvent::Done));

        // Verify X-Shadow-Token header on wire.
        let recorded = server.recorded();
        assert_eq!(recorded.len(), 1);
        assert_eq!(recorded[0].headers.get("x-shadow-token").map(String::as_str), Some("shadow-tok-99"));

        // Verify callback cancellation stops early after 1st event.
        let mut early_count = 0usize;
        let cancel_summary = provider
            .stream_shadow(&cancel, |_| {
                early_count += 1;
                false
            })
            .unwrap();
        assert_eq!(early_count, 1);
        assert!(cancel_summary.cancelled);
        assert!(!cancel_summary.saw_done);

        // Verify standalone parse_shadow_sse_line helper.
        assert!(parse_shadow_sse_line(": comment").unwrap().is_none());
        assert!(matches!(parse_shadow_sse_line("data: [DONE]").unwrap(), Some(ShadowEvent::Done)));
    }

    #[test]
    fn provider_model_chat_and_completions_extract_speculative_timings() {
        let server = MockServer::start(|req| match (req.method.as_str(), req.target.as_str()) {
            ("POST", "/v1/chat/completions") => {
                let body: Value = serde_json::from_str(&req.body).unwrap_or(Value::Null);
                if body.get("stream").and_then(Value::as_bool) == Some(true) {
                    let sse = [
                        "data: {\"choices\":[{\"delta\":{\"content\":\"Fast \"},\"finish_reason\":null}]}",
                        "data: {\"choices\":[{\"delta\":{\"content\":\"draft!\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":2},\"timings\":{\"prompt_n\":12,\"predicted_n\":2,\"predicted_per_second\":162.4,\"draft_n\":10,\"draft_n_accepted\":8,\"mean_len\":4.5}}",
                        "data: [DONE]",
                        "",
                    ]
                    .join("\n");
                    MockResponse::sse(sse)
                } else {
                    MockResponse::json(
                        200,
                        json!({
                            "choices": [{
                                "message": {
                                    "role": "assistant",
                                    "content": "Speculative reply",
                                    "reasoning_content": "checked math"
                                },
                                "finish_reason": "stop",
                                "logprobs": {
                                    "content": [{
                                        "token": "Speculative",
                                        "logprob": -0.05,
                                        "top_logprobs": [{"token": "Speculative", "logprob": -0.05}]
                                    }]
                                }
                            }],
                            "usage": { "prompt_tokens": 16, "completion_tokens": 8 },
                            "timings": {
                                "prompt_n": 16,
                                "predicted_n": 8,
                                "predicted_per_second": 155.0,
                                "draft_n": 20,
                                "draft_n_accepted": 15,
                                "mean_len": 4.25
                            }
                        }),
                    )
                }
            }
            ("POST", "/v1/completions") => MockResponse::json(
                200,
                json!({
                    "choices": [{
                        "text": "world!",
                        "finish_reason": "stop"
                    }],
                    "usage": { "prompt_tokens": 4, "completion_tokens": 2 },
                    "timings": {
                        "predicted_n": 2,
                        "predicted_per_second": 140.0,
                        "draft_n": 4,
                        "draft_n_accepted": 3,
                        "mean_len": 3.5
                    }
                }),
            ),
            _ => MockResponse::json(404, json!({"error": "not found"})),
        });

        let provider = LlamaHyperoptProvider::new(LlamaHyperoptConfig::new("hyperopt", &server.base_url)).unwrap();
        let model = provider.load_hyperopt("qwen4-32b").unwrap();

        // Non-streaming /v1/chat/completions
        let chat_req = GenerateRequest {
            messages: vec![ChatMessage {
                role: "user".into(),
                content: "Hi".into(),
            }],
            top_logprobs: Some(5),
            ..Default::default()
        };
        let chat_resp = model.generate(&chat_req, None).unwrap();
        assert_eq!(chat_resp.text, "Speculative reply");
        assert_eq!(chat_resp.reasoning.as_deref(), Some("checked math"));
        assert_eq!(chat_resp.logprobs.len(), 1);
        let timings = chat_resp.timings.as_ref().expect("timings");
        assert_eq!(timings.draft_n, Some(20));
        assert_eq!(timings.draft_n_accepted, Some(15));
        assert!((timings.draft_accept_rate.unwrap() - 0.75).abs() < 1e-6);
        assert!((timings.predicted_per_second.unwrap() - 155.0).abs() < 1e-6);
        let spec = model.last_speculative_stats().expect("speculative stats");
        assert!((spec.mean_len.unwrap() - 4.25).abs() < 1e-6);

        // Streaming /v1/chat/completions
        let mut streamed = String::new();
        let mut cb = |chunk: GenerateChunk| streamed.push_str(&chunk.text);
        let stream_resp = model.generate(&chat_req, Some(&mut cb)).unwrap();
        assert_eq!(streamed, "Fast draft!");
        assert_eq!(stream_resp.text, "Fast draft!");
        assert_eq!(stream_resp.timings.as_ref().unwrap().draft_n_accepted, Some(8));
        assert!((model.last_speculative_stats().unwrap().mean_len.unwrap() - 4.5).abs() < 1e-6);

        // Non-streaming /v1/completions
        let comp_req = GenerateRequest {
            prompt: Some("Hello ".into()),
            ..Default::default()
        };
        let comp_resp = model.generate(&comp_req, None).unwrap();
        assert_eq!(comp_resp.text, "world!");
        assert_eq!(comp_resp.timings.as_ref().unwrap().draft_n_accepted, Some(3));
        assert!((model.last_speculative_stats().unwrap().mean_len.unwrap() - 3.5).abs() < 1e-6);
    }

    #[test]
    fn shadow_stream_exits_cleanly_on_cancel_when_server_stalls() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let addr = listener.local_addr().expect("local addr");
        let release_server = Arc::new(AtomicBool::new(false));
        let release_bg = Arc::clone(&release_server);

        let server_thread = thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                let _ = read_http_request(&mut stream);
                // Send SSE response headers and one token, then stall silently without closing.
                let initial = concat!(
                    "HTTP/1.1 200 OK\r\n",
                    "Content-Type: text/event-stream\r\n",
                    "Cache-Control: no-cache\r\n",
                    "\r\n",
                    "data: {\"type\":\"token\",\"token\":\"Hi\"}\n\n"
                );
                let _ = stream.write_all(initial.as_bytes());
                let _ = stream.flush();
                let start = Instant::now();
                while !release_bg.load(Ordering::Relaxed) && start.elapsed() < Duration::from_secs(10) {
                    thread::sleep(Duration::from_millis(10));
                }
            }
        });

        let cfg = LlamaHyperoptConfig::new("stalled", format!("http://127.0.0.1:{}", addr.port()))
            .with_stream_read_timeout(Duration::from_millis(150))
            .with_stream_max_idle(Duration::from_secs(30));
        let provider = LlamaHyperoptProvider::new(cfg).unwrap();

        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_bg = Arc::clone(&cancel);
        let cancel_thread = thread::spawn(move || {
            thread::sleep(Duration::from_millis(80));
            cancel_bg.store(true, Ordering::Relaxed);
        });

        let t0 = Instant::now();
        let mut received = Vec::new();
        let summary = provider
            .stream_shadow(&cancel, |ev| {
                received.push(ev);
                true
            })
            .expect("stalled shadow stream should exit cleanly on cancel");
        let elapsed = t0.elapsed();

        release_server.store(true, Ordering::Relaxed);
        let _ = cancel_thread.join();
        let _ = server_thread.join();

        assert!(summary.cancelled, "expected cancelled=true, got {summary:?}");
        assert!(!summary.saw_done);
        assert_eq!(summary.tokens_seen, 1);
        assert_eq!(received.len(), 1);
        assert!(
            elapsed < Duration::from_secs(2),
            "stream_shadow took too long to exit on cancel: {elapsed:?}"
        );
    }

    #[test]
    fn shadow_stream_exits_cleanly_when_idle_budget_exceeded() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let addr = listener.local_addr().expect("local addr");
        let release_server = Arc::new(AtomicBool::new(false));
        let release_bg = Arc::clone(&release_server);

        let server_thread = thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                let _ = read_http_request(&mut stream);
                let headers = concat!(
                    "HTTP/1.1 200 OK\r\n",
                    "Content-Type: text/event-stream\r\n",
                    "Cache-Control: no-cache\r\n",
                    "\r\n"
                );
                let _ = stream.write_all(headers.as_bytes());
                let _ = stream.flush();
                let start = Instant::now();
                while !release_bg.load(Ordering::Relaxed) && start.elapsed() < Duration::from_secs(10) {
                    thread::sleep(Duration::from_millis(10));
                }
            }
        });

        let cfg = LlamaHyperoptConfig::new("idle-stalled", format!("http://127.0.0.1:{}", addr.port()))
            .with_stream_read_timeout(Duration::from_millis(80))
            .with_stream_max_idle(Duration::from_millis(220));
        let provider = LlamaHyperoptProvider::new(cfg).unwrap();

        let cancel = AtomicBool::new(false);
        let t0 = Instant::now();
        let summary = provider
            .stream_shadow(&cancel, |_| true)
            .expect("silent shadow stream should exit cleanly at max_idle");
        let elapsed = t0.elapsed();

        release_server.store(true, Ordering::Relaxed);
        let _ = server_thread.join();

        assert!(!summary.cancelled);
        assert!(!summary.saw_done);
        assert_eq!(summary.events_received, 0);
        assert!(
            elapsed >= Duration::from_millis(180) && elapsed < Duration::from_secs(2),
            "unexpected idle exit duration: {elapsed:?}"
        );
    }

    #[test]
    fn streaming_completion_enforces_max_stream_response_bytes_budget() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let addr = listener.local_addr().expect("local addr");
        let stop_server = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop_server);

        let server_thread = thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                let _ = read_http_request(&mut stream);
                let headers = concat!(
                    "HTTP/1.1 200 OK\r\n",
                    "Content-Type: text/event-stream\r\n",
                    "Connection: close\r\n",
                    "\r\n"
                );
                let _ = stream.write_all(headers.as_bytes());
                let chunk_text = "A".repeat(64 * 1024);
                let frame = format!(
                    "data: {{\"choices\":[{{\"delta\":{{\"content\":\"{chunk_text}\"}},\"finish_reason\":null}}]}}\n\n"
                );
                // Stream > MAX_STREAM_RESPONSE_BYTES until client closes or cap exceeded.
                for _ in 0..320 {
                    if stop_bg.load(Ordering::Relaxed) {
                        break;
                    }
                    if stream.write_all(frame.as_bytes()).is_err() {
                        break;
                    }
                }
                let _ = stream.flush();
            }
        });

        let provider = LlamaHyperoptProvider::new(LlamaHyperoptConfig::new(
            "oom-guard",
            format!("http://127.0.0.1:{}", addr.port()),
        ))
        .unwrap();
        let model = provider.load_hyperopt("test-model").unwrap();
        let req = GenerateRequest {
            messages: vec![ChatMessage {
                role: "user".into(),
                content: "go".into(),
            }],
            ..Default::default()
        };
        let mut cb = |_chunk: GenerateChunk| {};
        let err = model
            .generate(&req, Some(&mut cb))
            .expect_err("oversized streaming completion must fail closed");
        stop_server.store(true, Ordering::Relaxed);
        let _ = server_thread.join();

        assert!(
            err.to_string().contains("byte limit"),
            "unexpected error message: {err}"
        );
    }

    #[test]
    fn read_bounded_body_enforces_limit_on_non_streaming_responses() {
        let server = MockServer::start(|req| match (req.method.as_str(), req.target.as_str()) {
            ("GET", "/small") => MockResponse::json(200, json!({"ok": true})),
            ("GET", "/huge") => MockResponse {
                status: 200,
                reason: "OK",
                content_type: "application/json",
                body: "x".repeat(4096),
            },
            _ => MockResponse::json(404, json!({"error": "not found"})),
        });

        let client = reqwest::blocking::Client::new();
        let small_resp = client.get(format!("{}/small", server.base_url)).send().unwrap();
        let bytes = read_bounded_body(small_resp, 1024).expect("small response within limit");
        assert!(String::from_utf8_lossy(&bytes).contains("\"ok\":true"));

        let huge_resp = client.get(format!("{}/huge", server.base_url)).send().unwrap();
        let err = read_bounded_body(huge_resp, 1024).expect_err("oversized body must fail closed");
        assert!(
            err.to_string().contains("byte limit"),
            "unexpected error message: {err}"
        );
    }

    #[test]
    fn streaming_generate_times_out_on_stalled_upstream_without_hanging() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let addr = listener.local_addr().expect("local addr");
        let release_server = Arc::new(AtomicBool::new(false));
        let release_bg = Arc::clone(&release_server);

        let server_thread = thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                let _ = read_http_request(&mut stream);
                let initial = concat!(
                    "HTTP/1.1 200 OK\r\n",
                    "Content-Type: text/event-stream\r\n",
                    "Cache-Control: no-cache\r\n",
                    "\r\n",
                    "data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"},\"finish_reason\":null}]}\n\n"
                );
                let _ = stream.write_all(initial.as_bytes());
                let _ = stream.flush();
                let start = Instant::now();
                while !release_bg.load(Ordering::Relaxed) && start.elapsed() < Duration::from_secs(10) {
                    thread::sleep(Duration::from_millis(10));
                }
            }
        });

        let cfg = LlamaHyperoptConfig::new("stalled-gen", format!("http://127.0.0.1:{}", addr.port()))
            .with_timeout_secs(300)
            .with_stream_read_timeout(Duration::from_millis(180))
            .with_stream_max_idle(Duration::from_secs(30));
        let provider = LlamaHyperoptProvider::new(cfg).unwrap();
        let model = provider.load_hyperopt("test-model").unwrap();
        let req = GenerateRequest {
            messages: vec![ChatMessage {
                role: "user".into(),
                content: "hi".into(),
            }],
            ..Default::default()
        };

        let t0 = Instant::now();
        let mut received = String::new();
        let mut cb = |chunk: GenerateChunk| received.push_str(&chunk.text);
        let err = model
            .generate(&req, Some(&mut cb))
            .expect_err("stalled streaming completion must time out via stream_read_timeout_ms");
        let elapsed = t0.elapsed();

        release_server.store(true, Ordering::Relaxed);
        let _ = server_thread.join();

        assert_eq!(received, "Hello");
        assert!(
            err.to_string().contains("timed out"),
            "unexpected timeout error: {err}"
        );
        assert!(
            elapsed < Duration::from_secs(2),
            "streaming generate hung past stream_read_timeout_ms: {elapsed:?}"
        );
    }

    #[test]
    fn streaming_generate_cancelable_exits_cleanly_on_cancel() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let addr = listener.local_addr().expect("local addr");
        let release_server = Arc::new(AtomicBool::new(false));
        let release_bg = Arc::clone(&release_server);

        let server_thread = thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                let _ = read_http_request(&mut stream);
                let initial = concat!(
                    "HTTP/1.1 200 OK\r\n",
                    "Content-Type: text/event-stream\r\n",
                    "Cache-Control: no-cache\r\n",
                    "\r\n",
                    "data: {\"choices\":[{\"delta\":{\"content\":\"Partial\"},\"finish_reason\":null}]}\n\n"
                );
                let _ = stream.write_all(initial.as_bytes());
                let _ = stream.flush();
                let start = Instant::now();
                while !release_bg.load(Ordering::Relaxed) && start.elapsed() < Duration::from_secs(10) {
                    thread::sleep(Duration::from_millis(10));
                }
            }
        });

        let cfg = LlamaHyperoptConfig::new("cancel-gen", format!("http://127.0.0.1:{}", addr.port()))
            .with_stream_read_timeout(Duration::from_secs(15))
            .with_stream_max_idle(Duration::from_secs(30));
        let provider = LlamaHyperoptProvider::new(cfg).unwrap();
        let model = provider.load_hyperopt("test-model").unwrap();
        let req = GenerateRequest {
            messages: vec![ChatMessage {
                role: "user".into(),
                content: "hi".into(),
            }],
            ..Default::default()
        };

        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_bg = Arc::clone(&cancel);
        let cancel_thread = thread::spawn(move || {
            thread::sleep(Duration::from_millis(80));
            cancel_bg.store(true, Ordering::Relaxed);
        });

        let t0 = Instant::now();
        let mut received = String::new();
        let mut cb = |chunk: GenerateChunk| received.push_str(&chunk.text);
        let resp = model
            .generate_cancelable(&req, Some(&cancel), Some(&mut cb))
            .expect("cancelled streaming completion should return partial response cleanly");
        let elapsed = t0.elapsed();

        release_server.store(true, Ordering::Relaxed);
        let _ = cancel_thread.join();
        let _ = server_thread.join();

        assert_eq!(resp.finish_reason, "cancelled");
        assert_eq!(resp.text, "Partial");
        assert_eq!(received, "Partial");
        assert!(
            elapsed < Duration::from_secs(2),
            "generate_cancelable took too long to honor cancel: {elapsed:?}"
        );
    }

    #[test]
    fn streaming_generate_honors_timeout_secs_during_long_prefill_before_first_token() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let addr = listener.local_addr().expect("local addr");

        let server_thread = thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                let _ = read_http_request(&mut stream);
                // Simulate prefill taking longer than stream_read_timeout_ms (80ms) before headers/token.
                thread::sleep(Duration::from_millis(240));
                let body = concat!(
                    "HTTP/1.1 200 OK\r\n",
                    "Content-Type: text/event-stream\r\n",
                    "Cache-Control: no-cache\r\n",
                    "\r\n",
                    "data: {\"choices\":[{\"delta\":{\"content\":\"Prefilled!\"},\"finish_reason\":\"stop\"}]}\n\n",
                    "data: [DONE]\n\n"
                );
                let _ = stream.write_all(body.as_bytes());
                let _ = stream.flush();
            }
        });

        let cfg = LlamaHyperoptConfig::new("long-prefill", format!("http://127.0.0.1:{}", addr.port()))
            .with_timeout_secs(5)
            .with_stream_read_timeout(Duration::from_millis(80))
            .with_stream_max_idle(Duration::from_millis(120));
        let provider = LlamaHyperoptProvider::new(cfg).unwrap();
        let model = provider.load_hyperopt("test-model").unwrap();
        let req = GenerateRequest {
            messages: vec![ChatMessage {
                role: "user".into(),
                content: "long prompt".into(),
            }],
            ..Default::default()
        };

        let mut received = String::new();
        let mut cb = |chunk: GenerateChunk| received.push_str(&chunk.text);
        let resp = model
            .generate(&req, Some(&mut cb))
            .expect("prefill exceeding stream_read_timeout_ms must still succeed within timeout_secs");
        let _ = server_thread.join();

        assert_eq!(resp.text, "Prefilled!");
        assert_eq!(received, "Prefilled!");
        assert_eq!(resp.finish_reason, "stop");
    }
}
