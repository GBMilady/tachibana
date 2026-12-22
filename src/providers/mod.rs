//! External and native `InferenceProvider` ecosystem for Tachibana.
//!
//! All inference backends—the integrated pure-Rust `tachibana-core` engine (`NativeProvider`),
//! out-of-process HTTP+SSE servers (`OpenAiHttpProvider` for vLLM / SGLang / llama-server /
//! Ollama), out-of-process stdio/Unix-socket research bridges (`SidecarProvider` for PyTorch /
//! MLX / JAX), and optional Cargo-feature-gated in-process FFI adapters (`backend-llamacpp`,
//! `backend-candle`)—implement [`InferenceProvider`] and [`ProviderModel`] with explicit
//! [`EngineCapabilities`] advertisement and structured `capability_unsupported` diagnostics.

pub mod canary;
pub mod ffi;
pub mod gpu_guard;
pub mod llama_hyperopt;
pub mod native;
pub mod openai;
pub mod sidecar;

use crate::arch::Architecture;
use crate::capabilities::{EngineCapabilities, LogitSupport, SiteDescriptor, SiteId, SiteSupport};
use crate::chat_template::ChatMessage;
use crate::model::{Probe, Trace};
use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;
use std::sync::{Arc, RwLock};

/// Individual capability flag queried before dispatching a lab, eval, or surgery operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Capability {
    TextGeneration,
    TopKLogprobs,
    Logits,
    WhiteBoxProbes,
    ActivationEdits,
    WeightIntrospection,
    QuantGrid,
    AdapterHotSwap,
    CowStateFork,
    BatchedPrefill,
    BatchedDecode,
}

impl Capability {
    pub const fn label(self) -> &'static str {
        match self {
            Capability::TextGeneration => "text_generation",
            Capability::TopKLogprobs => "top_k_logprobs",
            Capability::Logits => "logits",
            Capability::WhiteBoxProbes => "whitebox_probes",
            Capability::ActivationEdits => "activation_edits",
            Capability::WeightIntrospection => "weight_introspection",
            Capability::QuantGrid => "quant_grid",
            Capability::AdapterHotSwap => "adapter_hotswap",
            Capability::CowStateFork => "cow_state_fork",
            Capability::BatchedPrefill => "batched_prefill",
            Capability::BatchedDecode => "batched_decode",
        }
    }

    pub const fn is_supported_by(self, caps: &EngineCapabilities) -> bool {
        match self {
            Capability::TextGeneration => caps.text_generation,
            Capability::TopKLogprobs => caps.supports_top_k_logprobs(),
            Capability::Logits => caps.supports_full_logits(),
            Capability::WhiteBoxProbes => !matches!(caps.effective_probe_support(), SiteSupport::None),
            Capability::ActivationEdits => !matches!(caps.effective_edit_support(), SiteSupport::None),
            Capability::WeightIntrospection => caps.weight_introspection,
            Capability::QuantGrid => caps.quant_grid,
            Capability::AdapterHotSwap => caps.adapter_hotswap,
            Capability::CowStateFork => caps.cow_state_fork,
            Capability::BatchedPrefill => caps.batched_prefill,
            Capability::BatchedDecode => caps.batched_decode,
        }
    }
}

/// Machine-readable diagnostic returned when a requested operation requires a capability
/// not advertised by a loaded model or external provider.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CapabilityError {
    pub provider: String,
    pub model_id: String,
    pub required_capability: Capability,
    pub advertised_capabilities: EngineCapabilities,
    pub hint: String,
}

impl CapabilityError {
    pub fn new(provider: impl Into<String>, model_id: impl Into<String>, required: Capability, caps: EngineCapabilities) -> Self {
        let provider = provider.into();
        let model_id = model_id.into();
        let hint = match required {
            Capability::WhiteBoxProbes | Capability::ActivationEdits | Capability::WeightIntrospection | Capability::QuantGrid => {
                format!("Load `{model_id}` through the native pure-Rust `tachibana-core` provider or a white-box SidecarProvider bridge to use `{}`.", required.label())
            }
            Capability::Logits => match caps.effective_logit_support() {
                LogitSupport::TopK { max_k } => format!(
                    "Provider `{provider}` only exposes top-K logprobs (max_k={max_k}) for `{model_id}`, not full-vocab logits. Load locally via `tachibana-core` or a full-logit SidecarProvider."
                ),
                _ => format!("Use a native model or a full-logit SidecarProvider for `{}`.", required.label()),
            },
            Capability::TopKLogprobs => {
                format!("Enable `supports_logprobs` on `{provider}` or load `{model_id}` through `tachibana-core` for token logprobs.")
            }
            _ => format!("Provider `{provider}` does not advertise `{}` for model `{model_id}`.", required.label()),
        };
        Self { provider, model_id, required_capability: required, advertised_capabilities: caps, hint }
    }

    /// Formats the structured `capability_unsupported` JSON error envelope.
    pub fn to_json(&self) -> Value {
        json!({
            "error": "capability_unsupported",
            "message": self.to_string(),
            "provider": self.provider,
            "model_id": self.model_id,
            "required_capability": self.required_capability.label(),
            "advertised_capabilities": self.advertised_capabilities,
            "hint": self.hint,
        })
    }
}

impl fmt::Display for CapabilityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "capability_unsupported: provider '{}' (model '{}') does not support '{}' ({})",
            self.provider,
            self.model_id,
            self.required_capability.label(),
            self.hint
        )
    }
}

impl std::error::Error for CapabilityError {}

/// Verifies `caps` satisfies `required`, returning a structured [`CapabilityError`] otherwise.
pub fn require_capability(provider: &str, model_id: &str, caps: &EngineCapabilities, required: Capability) -> std::result::Result<(), CapabilityError> {
    if required.is_supported_by(caps) {
        Ok(())
    } else {
        Err(CapabilityError::new(provider, model_id, required, *caps))
    }
}

/// Discovery metadata emitted by an [`InferenceProvider`] for one available model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelDescriptor {
    pub id: String,
    pub provider_id: String,
    pub display_name: String,
    pub family: String,
    pub format: String,
    pub capabilities: EngineCapabilities,
    /// Per-site probe/edit descriptors advertised by this model (populated from
    /// `Architecture::describe_sites()` for native models or handshake metadata for sidecars).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sites: Vec<SiteDescriptor>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_length: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub params: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub location: Option<String>,
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub metadata: Value,
}

impl ModelDescriptor {
    /// Qualified identifier `provider_id:model_id`.
    pub fn qualified_id(&self) -> String {
        format!("{}:{}", self.provider_id, self.id)
    }

    /// Returns `true` if `site` is capturable on this model according to its advertised
    /// `probe_support` and per-site `sites` manifest.
    pub fn supports_probe_site(&self, site: &SiteId) -> bool {
        match self.capabilities.effective_probe_support() {
            SiteSupport::None => false,
            SiteSupport::Full => self.sites.is_empty() || self.sites.iter().any(|s| &s.id == site),
            SiteSupport::Subset => self.sites.iter().any(|s| &s.id == site),
        }
    }

    /// Returns `true` if `site` is editable on this model.
    pub fn supports_edit_site(&self, site: &SiteId) -> bool {
        match self.capabilities.effective_edit_support() {
            SiteSupport::None => false,
            SiteSupport::Full => self.sites.is_empty() || self.sites.iter().any(|s| &s.id == site && s.editable),
            SiteSupport::Subset => self.sites.iter().any(|s| &s.id == site && s.editable),
        }
    }
}

/// Health status snapshot returned by [`InferenceProvider::health`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProviderHealth {
    pub provider_id: String,
    pub kind: String,
    pub healthy: bool,
    pub detail: String,
    pub compiled_ffi: Vec<String>,
}

/// Text/chat generation request accepted by any [`ProviderModel`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerateRequest {
    #[serde(default)]
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    #[serde(default = "default_top_p")]
    pub top_p: f32,
    /// Optional top-k cap (e.g., `20` for Qwen4, `0` to disable for Inkling 2 Mini).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<usize>,
    /// Optional min-p threshold (e.g., `0.0` to disable for Inkling 2 Mini).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repeat_penalty: Option<f32>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stop: Vec<String>,
    #[serde(default)]
    pub top_logprobs: Option<usize>,
    /// Explicit Qwen3/Qwen4 thinking toggle forwarded in `chat_template_kwargs.enable_thinking`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enable_thinking: Option<bool>,
    /// Explicit reasoning depth (e.g. Inkling 2 Mini `none|minimal|low|medium|high|xhigh`)
    /// forwarded in `chat_template_kwargs.reasoning_effort` ONLY when explicitly set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    /// Arbitrary additional `chat_template_kwargs` merged into the upstream request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat_template_kwargs: Option<serde_json::Map<String, Value>>,
    /// Arbitrary top-level server extension fields (e.g. `cache_prompt`, `slot_id`, `n_probs`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra_body: Option<serde_json::Map<String, Value>>,
}

fn default_max_tokens() -> usize {
    128
}
fn default_temperature() -> f32 {
    0.7
}
fn default_top_p() -> f32 {
    0.95
}

impl Default for GenerateRequest {
    fn default() -> Self {
        Self {
            messages: Vec::new(),
            prompt: None,
            max_tokens: default_max_tokens(),
            temperature: default_temperature(),
            top_p: default_top_p(),
            top_k: None,
            min_p: None,
            repeat_penalty: None,
            seed: None,
            stop: Vec::new(),
            top_logprobs: None,
            enable_thinking: None,
            reasoning_effort: None,
            chat_template_kwargs: None,
            extra_body: None,
        }
    }
}

/// Token log-probability entry returned when `top_logprobs` is requested and supported.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenLogprob {
    pub token: String,
    pub logprob: f32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub top_alternatives: Vec<(String, f32)>,
}

/// Upstream server execution & speculative decoding telemetry (e.g., `llama-server` `timings`
/// including DFlash2 `draft_n` / `draft_n_accepted` acceptance statistics).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GenerationTimings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_n: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_n: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_per_second: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predicted_n: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predicted_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predicted_per_second: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_n: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_n_accepted: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_accept_rate: Option<f64>,
}

/// One streamed generation delta emitted to `on_chunk`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerateChunk {
    pub text: String,
    /// Incremental reasoning / thinking delta (e.g. Qwen4 / Inkling 2 Mini `reasoning_content`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logprob: Option<TokenLogprob>,
    pub finished: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
}

/// Complete generation result returned by [`ProviderModel::generate`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerateResponse {
    pub text: String,
    /// Captured chain-of-thought / reasoning trace when the model emits `reasoning_content`
    /// or inline `<think>...</think>` / `<thought>...</thought>` tags.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
    pub finish_reason: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion_tokens: Option<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub logprobs: Vec<TokenLogprob>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timings: Option<GenerationTimings>,
    pub elapsed_ms: u64,
}

/// Loaded model handle exposed by any native or external [`InferenceProvider`].
pub trait ProviderModel: Send + Sync {
    fn descriptor(&self) -> &ModelDescriptor;

    fn capabilities(&self) -> EngineCapabilities {
        self.descriptor().capabilities
    }

    /// Generates text/chat completions, optionally streaming incremental [`GenerateChunk`] deltas.
    fn generate(&self, req: &GenerateRequest, on_chunk: Option<&mut dyn FnMut(GenerateChunk)>) -> Result<GenerateResponse>;

    /// Encodes text into token IDs using the provider's tokenizer when supported (e.g. `llama-server /tokenize`).
    fn tokenize(&self, _text: &str, _add_special: bool) -> Result<Vec<u32>> {
        let d = self.descriptor();
        Err(anyhow!("provider `{}` (model `{}`) does not expose a tokenize endpoint", d.provider_id, d.id))
    }

    /// Decodes token IDs into text using the provider's tokenizer when supported (e.g. `llama-server /detokenize`).
    fn detokenize(&self, _ids: &[u32]) -> Result<String> {
        let d = self.descriptor();
        Err(anyhow!("provider `{}` (model `{}`) does not expose a detokenize endpoint", d.provider_id, d.id))
    }

    /// Returns next-token logits after feeding `tokens` (requires [`Capability::Logits`]).
    fn logits_for_tokens(&self, _tokens: &[u32]) -> Result<Vec<f32>> {
        let d = self.descriptor();
        Err(CapabilityError::new(&d.provider_id, &d.id, Capability::Logits, d.capabilities).into())
    }

    /// Executes a white-box probe/edit pass over `tokens` (requires [`Capability::WhiteBoxProbes`]).
    fn probe_step(&self, _tokens: &[u32], _probe: &Probe) -> Result<(Vec<f32>, Vec<Trace>)> {
        let d = self.descriptor();
        Err(CapabilityError::new(&d.provider_id, &d.id, Capability::WhiteBoxProbes, d.capabilities).into())
    }

    /// Returns the underlying pure-Rust [`Architecture`] when backed by `tachibana-core`.
    fn as_native_arch(&self) -> Option<Arc<dyn Architecture>> {
        None
    }
}

/// Pluggable model provider (native `tachibana-core`, HTTP+SSE OpenAI/vLLM/Ollama,
/// stdio/socket sidecar, or optional feature-gated FFI).
pub trait InferenceProvider: Send + Sync {
    fn id(&self) -> &str;
    fn kind(&self) -> &'static str;
    fn health(&self) -> ProviderHealth;
    fn discover(&self) -> Result<Vec<ModelDescriptor>>;
    fn load(&self, model_id: &str) -> Result<Arc<dyn ProviderModel>>;
}

/// Thread-safe registry unifying native and external [`InferenceProvider`] instances.
pub struct ProviderRegistry {
    providers: RwLock<BTreeMap<String, Arc<dyn InferenceProvider>>>,
}

impl Default for ProviderRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl ProviderRegistry {
    pub fn new() -> Self {
        Self { providers: RwLock::new(BTreeMap::new()) }
    }

    /// Creates a registry pre-populated with [`native::NativeProvider`] rooted at `models_root`.
    pub fn with_native(models_root: &Path) -> Self {
        let reg = Self::new();
        reg.register(Arc::new(native::NativeProvider::new("native", models_root.to_path_buf())));
        reg
    }

    pub fn register(&self, provider: Arc<dyn InferenceProvider>) {
        self.providers.write().unwrap_or_else(|p| p.into_inner()).insert(provider.id().to_string(), provider);
    }

    pub fn unregister(&self, provider_id: &str) -> Option<Arc<dyn InferenceProvider>> {
        self.providers.write().unwrap_or_else(|p| p.into_inner()).remove(provider_id)
    }

    pub fn get(&self, provider_id: &str) -> Option<Arc<dyn InferenceProvider>> {
        self.providers.read().unwrap_or_else(|p| p.into_inner()).get(provider_id).cloned()
    }

    pub fn list_providers(&self) -> Vec<ProviderHealth> {
        let list: Vec<Arc<dyn InferenceProvider>> =
            self.providers.read().unwrap_or_else(|p| p.into_inner()).values().cloned().collect();
        list.into_iter().map(|p| p.health()).collect()
    }

    /// Discovers models across every registered provider, returning `(models, warnings)` so
    /// one offline remote endpoint never blocks local or healthy peer discovery.
    pub fn discover_all(&self) -> (Vec<ModelDescriptor>, Vec<(String, String)>) {
        let list: Vec<Arc<dyn InferenceProvider>> =
            self.providers.read().unwrap_or_else(|p| p.into_inner()).values().cloned().collect();
        let mut models = Vec::new();
        let mut warnings = Vec::new();
        for p in list {
            match p.discover() {
                Ok(found) => models.extend(found),
                Err(e) => warnings.push((p.id().to_string(), format!("{e:#}"))),
            }
        }
        (models, warnings)
    }

    /// Loads a model by qualified `"provider_id:model_id"` or bare `"model_id"` (preferring
    /// `"native"` first when unqualified).
    pub fn resolve_and_load(&self, spec: &str) -> Result<Arc<dyn ProviderModel>> {
        if let Some((pid, mid)) = spec.split_once(':') {
            let p = self.get(pid).ok_or_else(|| anyhow!("unknown inference provider `{pid}`"))?;
            return p.load(mid);
        }
        let ordered: Vec<Arc<dyn InferenceProvider>> = {
            let map = self.providers.read().unwrap_or_else(|p| p.into_inner());
            let mut v = Vec::with_capacity(map.len());
            if let Some(n) = map.get("native") {
                v.push(n.clone());
            }
            for (k, p) in map.iter() {
                if k != "native" {
                    v.push(p.clone());
                }
            }
            v
        };
        let mut last_err = None;
        for p in ordered {
            match p.load(spec) {
                Ok(m) => return Ok(m),
                Err(e) => last_err = Some(e),
            }
        }
        Err(last_err.unwrap_or_else(|| anyhow!("no provider found for model `{spec}`")))
    }

    /// Capability gate helper producing structured [`CapabilityError`] diagnostics.
    pub fn require_model_capability(model: &dyn ProviderModel, required: Capability) -> std::result::Result<(), CapabilityError> {
        let d = model.descriptor();
        require_capability(&d.provider_id, &d.id, &d.capabilities, required)
    }
}
