//! `OpenAiHttpProvider`: first-class out-of-process HTTP+SSE client for `llama-server`
//! (`llama.cpp` — including Qwen4 + DFlash2 speculative decoding and Inkling 2 Mini looped MoE),
//! `vLLM`, `SGLang`, `Ollama` (`/v1`), and any OpenAI-compatible inference endpoint.
//!
//! Advertises `text_generation` (and optional top-k `logprobs`), returning structured
//! `capability_unsupported` diagnostics if a caller requests white-box probe/surgery ops.
//! Automatically probes `llama-server` `/health` & `/props` when present to discover exact
//! `n_ctx`, vision/audio modalities (`mmproj`), model family hints, and captures `reasoning_content`,
//! inline `<think>...</think>` blocks, `usage`, and `timings` (including DFlash2 `draft_n` /
//! `draft_n_accepted` acceptance rates).

use crate::capabilities::EngineCapabilities;
use crate::chat_template::split_reasoning;
use crate::providers::ffi::compiled_ffi_backends;
use crate::providers::{
    GenerateChunk, GenerateRequest, GenerateResponse, GenerationTimings, InferenceProvider, ModelDescriptor, ProviderHealth, ProviderModel, TokenLogprob,
};
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::io::{BufRead, BufReader};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

#[derive(Clone, Serialize, Deserialize)]
pub struct OpenAiProviderConfig {
    pub id: String,
    /// Base URL without trailing slash (e.g. `http://127.0.0.1:8080`, `http://127.0.0.1:8000`,
    /// or `http://127.0.0.1:11434`).
    pub base_url: String,
    #[serde(default, skip_serializing)]
    pub api_key: Option<String>,
    #[serde(default = "default_timeout_secs")]
    pub timeout_secs: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_model: Option<String>,
    /// Whether the upstream server supports OpenAI `logprobs` / `top_logprobs`.
    #[serde(default)]
    pub supports_logprobs: bool,
}

impl std::fmt::Debug for OpenAiProviderConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenAiProviderConfig")
            .field("id", &self.id)
            .field("base_url", &self.base_url)
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field("timeout_secs", &self.timeout_secs)
            .field("default_model", &self.default_model)
            .field("supports_logprobs", &self.supports_logprobs)
            .finish()
    }
}

const MAX_SSE_LINE_BYTES: usize = 4 * 1024 * 1024;

/// Validates an external HTTP provider base URL against cloud link-local/IMDS SSRF targets
/// while still allowing localhost and LAN homelab endpoints.
pub fn validate_provider_url(raw: &str) -> Result<()> {
    let trimmed = raw.trim();
    if !(trimmed.starts_with("http://") || trimmed.starts_with("https://")) {
        bail!("provider url must start with http:// or https://, got {raw:?}");
    }
    let parsed = reqwest::Url::parse(trimmed)
        .with_context(|| format!("invalid provider url {raw:?}"))?;
    let host = parsed
        .host_str()
        .map(|h| h.trim_start_matches('[').trim_end_matches(']').trim_end_matches('.').to_ascii_lowercase())
        .filter(|h| !h.is_empty())
        .ok_or_else(|| anyhow!("provider url must include a valid host: {raw:?}"))?;

    if matches!(
        host.as_str(),
        "metadata.google.internal" | "metadata.goog" | "metadata.azure.internal" | "metadata.aws.internal"
    ) || host.ends_with(".metadata.google.internal")
    {
        bail!("provider url targets blocked cloud metadata host {host:?}");
    }

    if let Ok(ip) = host.parse::<std::net::IpAddr>() {
        let blocked = match ip {
            std::net::IpAddr::V4(v4) => v4.is_link_local(),
            std::net::IpAddr::V6(v6) => {
                let ec2_imds: std::net::Ipv6Addr = "fd00:ec2::254".parse().expect("valid constant IPv6");
                let link_local_v6 = (v6.segments()[0] & 0xffc0) == 0xfe80;
                let mapped_link_local = v6.to_ipv4_mapped().map(|v4| v4.is_link_local()).unwrap_or(false);
                v6 == ec2_imds || link_local_v6 || mapped_link_local
            }
        };
        if blocked {
            bail!("provider url targets blocked link-local/metadata IP {ip}");
        }
    }
    Ok(())
}

fn read_bounded_sse_line<R: BufRead>(reader: &mut R, buf: &mut Vec<u8>) -> Result<Option<String>> {
    buf.clear();
    loop {
        let chunk = reader.fill_buf()?;
        if chunk.is_empty() {
            if buf.is_empty() {
                return Ok(None);
            }
            break;
        }
        if let Some(pos) = chunk.iter().position(|&b| b == b'\n') {
            let take = pos + 1;
            if buf.len() + take > MAX_SSE_LINE_BYTES {
                bail!("SSE line exceeded {MAX_SSE_LINE_BYTES} byte limit");
            }
            buf.extend_from_slice(&chunk[..take]);
            reader.consume(take);
            break;
        }
        if buf.len() + chunk.len() > MAX_SSE_LINE_BYTES {
            bail!("SSE line exceeded {MAX_SSE_LINE_BYTES} byte limit");
        }
        buf.extend_from_slice(chunk);
        let n = chunk.len();
        reader.consume(n);
    }
    Ok(Some(String::from_utf8_lossy(buf).into_owned()))
}

fn default_timeout_secs() -> u64 {
    300
}

impl OpenAiProviderConfig {
    pub fn new(id: impl Into<String>, base_url: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            base_url: base_url.into().trim_end_matches('/').to_string(),
            api_key: None,
            timeout_secs: default_timeout_secs(),
            default_model: None,
            supports_logprobs: false,
        }
    }
}

/// Out-of-process HTTP+SSE provider targeting `llama-server`, `vLLM`, `SGLang`, `Ollama`,
/// or OpenAI-compatible APIs.
pub struct OpenAiHttpProvider {
    cfg: OpenAiProviderConfig,
    client: reqwest::blocking::Client,
    /// Cached `llama-server` `/props` response (populated lazily once during `discover`).
    cached_props: RwLock<Option<Option<Value>>>,
    /// Cached `ModelDescriptor`s discovered from `/v1/models` so `load()` / `model_info`
    /// preserve `params` and `/v1/models` `meta` fields instead of dropping them.
    cached_descriptors: RwLock<HashMap<String, ModelDescriptor>>,
}

impl OpenAiHttpProvider {
    pub fn new(mut cfg: OpenAiProviderConfig) -> Result<Self> {
        cfg.base_url = cfg.base_url.trim_end_matches('/').to_string();
        validate_provider_url(&cfg.base_url)?;
        let client = reqwest::blocking::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(Duration::from_secs(cfg.timeout_secs.max(1)))
            .build()
            .context("building OpenAI HTTP client")?;
        Ok(Self {
            cfg,
            client,
            cached_props: RwLock::new(None),
            cached_descriptors: RwLock::new(HashMap::new()),
        })
    }

    /// Probes upstream `/v1/models` (and `llama-server` `/health`) with an explicit timeout.
    pub fn health_with_timeout(&self, timeout: Duration) -> ProviderHealth {
        let url = self.endpoint("/v1/models");
        match self.auth(self.client.get(&url).timeout(timeout)).send() {
            Ok(r) if r.status().is_success() => ProviderHealth {
                provider_id: self.cfg.id.clone(),
                kind: self.kind().into(),
                healthy: true,
                detail: format!("reachable at {}", self.cfg.base_url),
                compiled_ffi: compiled_ffi_backends().into_iter().map(String::from).collect(),
            },
            Ok(r) if r.status().as_u16() == 503 => {
                let body = r.text().unwrap_or_default();
                let detail = if body.contains("Loading model") || body.contains("unavailable") {
                    format!("server busy / loading model at {} (HTTP 503)", self.cfg.base_url)
                } else {
                    format!("HTTP 503 from {url}")
                };
                ProviderHealth {
                    provider_id: self.cfg.id.clone(),
                    kind: self.kind().into(),
                    healthy: false,
                    detail,
                    compiled_ffi: compiled_ffi_backends().into_iter().map(String::from).collect(),
                }
            }
            Ok(r) => {
                let health_url = self.root_endpoint("/health");
                if let Ok(hr) = self.auth(self.client.get(&health_url).timeout(timeout)).send() {
                    if hr.status().is_success() {
                        if let Ok(v) = hr.json::<Value>() {
                            if let Some(st) = v.get("status").and_then(Value::as_str) {
                                return ProviderHealth {
                                    provider_id: self.cfg.id.clone(),
                                    kind: self.kind().into(),
                                    healthy: st == "ok" || st == "healthy",
                                    detail: format!("llama-server status={st} at {}", self.cfg.base_url),
                                    compiled_ffi: compiled_ffi_backends().into_iter().map(String::from).collect(),
                                };
                            }
                        }
                    }
                }
                ProviderHealth {
                    provider_id: self.cfg.id.clone(),
                    kind: self.kind().into(),
                    healthy: false,
                    detail: format!("HTTP {} from {}", r.status(), url),
                    compiled_ffi: compiled_ffi_backends().into_iter().map(String::from).collect(),
                }
            }
            Err(e) => ProviderHealth {
                provider_id: self.cfg.id.clone(),
                kind: self.kind().into(),
                healthy: false,
                detail: format!("unreachable ({e})"),
                compiled_ffi: compiled_ffi_backends().into_iter().map(String::from).collect(),
            },
        }
    }

    /// Discovers models from `/v1/models` and optional `/props` with an explicit timeout.
    pub fn discover_with_timeout(&self, timeout: Duration) -> Result<Vec<ModelDescriptor>> {
        let url = self.endpoint("/v1/models");
        let resp = self
            .auth(self.client.get(&url).timeout(timeout))
            .send()
            .with_context(|| format!("GET {url}"))?;
        let props_timeout = timeout.min(Duration::from_secs(5));
        if !resp.status().is_success() {
            let props = self.fetch_llama_props_with_timeout(true, props_timeout);
            if let Some(def) = &self.cfg.default_model {
                return Ok(vec![self.descriptor_for(def, None, props.as_ref(), None)]);
            }
            if let Some(alias) = props.as_ref().and_then(|p| p.get("model_alias")).and_then(Value::as_str) {
                return Ok(vec![self.descriptor_for(alias, Some("llamacpp"), props.as_ref(), None)]);
            }
            bail!("GET {url} returned HTTP {}", resp.status());
        }
        let server_hdr_llama = resp
            .headers()
            .get(reqwest::header::SERVER)
            .and_then(|v| v.to_str().ok())
            .map(|s| s.to_ascii_lowercase().contains("llama"))
            .unwrap_or(false);
        let body: Value = resp.json().with_context(|| format!("parsing JSON from {url}"))?;
        let items: Vec<&Value> = body.get("data").and_then(Value::as_array).map(|a| a.iter().collect()).unwrap_or_default();
        let looks_like_llama = server_hdr_llama
            || items.is_empty()
            || items.iter().any(|it| {
                it.get("owned_by")
                    .and_then(Value::as_str)
                    .map(|o| o.eq_ignore_ascii_case("llamacpp"))
                    .unwrap_or(false)
                    || it.get("meta").is_some()
            });
        let props = if looks_like_llama { self.fetch_llama_props_with_timeout(true, props_timeout) } else { None };
        let mut out = Vec::new();
        for item in items {
            if let Some(id) = item.get("id").and_then(Value::as_str) {
                let owner = item.get("owned_by").and_then(Value::as_str);
                out.push(self.descriptor_for(id, owner, props.as_ref(), Some(item)));
            }
        }
        if out.is_empty() {
            if let Some(def) = &self.cfg.default_model {
                out.push(self.descriptor_for(def, None, props.as_ref(), None));
            } else if let Some(alias) = props.as_ref().and_then(|p| p.get("model_alias")).and_then(Value::as_str) {
                out.push(self.descriptor_for(alias, Some("llamacpp"), props.as_ref(), None));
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

    pub fn config(&self) -> &OpenAiProviderConfig {
        &self.cfg
    }

    fn endpoint(&self, suffix: &str) -> String {
        join_endpoint(&self.cfg.base_url, suffix)
    }

    fn root_endpoint(&self, suffix: &str) -> String {
        join_root_endpoint(&self.cfg.base_url, suffix)
    }

    fn auth(&self, req: reqwest::blocking::RequestBuilder) -> reqwest::blocking::RequestBuilder {
        if let Some(k) = &self.cfg.api_key {
            req.bearer_auth(k)
        } else {
            req
        }
    }

    fn capabilities(&self) -> EngineCapabilities {
        EngineCapabilities::remote_http(self.cfg.supports_logprobs, 20)
    }

    /// Opportunistically probes `llama-server`'s `GET /props` endpoint (cached once per provider).
    fn fetch_llama_props_with_timeout(&self, force_refresh: bool, timeout: Duration) -> Option<Value> {
        if !force_refresh {
            if let Some(cached) = self.cached_props.read().unwrap_or_else(|p| p.into_inner()).as_ref() {
                return cached.clone();
            }
        }
        let url = self.root_endpoint("/props");
        let parsed = self
            .auth(self.client.get(&url).timeout(timeout))
            .send()
            .ok()
            .filter(|r| r.status().is_success())
            .and_then(|r| r.json::<Value>().ok())
            .filter(|v| v.get("default_generation_settings").is_some() || v.get("model_alias").is_some() || v.get("total_slots").is_some());
        *self.cached_props.write().unwrap_or_else(|p| p.into_inner()) = Some(parsed.clone());
        parsed
    }

    fn cached_llama_props(&self) -> Option<Value> {
        self.cached_props
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            .and_then(|opt| opt.clone())
    }

    fn descriptor_for(&self, model_id: &str, owned_by: Option<&str>, props: Option<&Value>, raw_item: Option<&Value>) -> ModelDescriptor {
        let alias = props.and_then(|p| p.get("model_alias")).and_then(Value::as_str);
        let family = infer_model_family(model_id, alias, owned_by);
        let context_length = props
            .and_then(|p| p.pointer("/default_generation_settings/n_ctx"))
            .and_then(Value::as_u64)
            .or_else(|| raw_item.and_then(|i| i.pointer("/meta/n_ctx_train")).and_then(Value::as_u64))
            .map(|v| v as usize);
        let params = raw_item
            .and_then(|i| i.pointer("/meta/n_params"))
            .and_then(Value::as_u64);

        let mut meta = Map::new();
        meta.insert("supports_top_logprobs".into(), json!(self.cfg.supports_logprobs));
        if let Some(p) = props {
            meta.insert("server_kind".into(), json!("llama-server"));
            if let Some(m) = p.get("modalities") {
                meta.insert("modalities".into(), m.clone());
                if let Some(vis) = m.get("vision").and_then(Value::as_bool) {
                    meta.insert("supports_vision".into(), json!(vis));
                }
            }
            if let Some(slots) = p.get("total_slots").and_then(Value::as_u64) {
                meta.insert("total_slots".into(), json!(slots));
            }
            if let Some(alias) = alias {
                meta.insert("model_alias".into(), json!(alias));
            }
            if let Some(caps) = p.get("chat_template_caps") {
                meta.insert("chat_template_caps".into(), caps.clone());
            }
            if let Some(build) = p.get("build_info").and_then(Value::as_str) {
                meta.insert("build_info".into(), json!(build));
            }
        }
        if let Some(item_meta) = raw_item.and_then(|i| i.get("meta")).and_then(Value::as_object) {
            if let Some(ftype) = item_meta.get("ftype").and_then(Value::as_str) {
                meta.insert("ftype".into(), json!(ftype));
            }
            if let Some(n_vocab) = item_meta.get("n_vocab").and_then(Value::as_u64) {
                meta.insert("n_vocab".into(), json!(n_vocab));
            }
            if let Some(size) = item_meta.get("size").and_then(Value::as_u64) {
                meta.insert("file_bytes".into(), json!(size));
            }
        }
        if let Some(hints) = family_profile_hints(&family) {
            meta.insert("profile_hints".into(), hints);
        }

        let raw_display = alias.filter(|a| !a.is_empty()).unwrap_or(model_id);
        let display_name = clean_display_name(raw_display);

        ModelDescriptor {
            id: model_id.to_string(),
            provider_id: self.cfg.id.clone(),
            display_name,
            family,
            format: if props.is_some() { "llama-server".into() } else { "remote-http".into() },
            capabilities: self.capabilities(),
            sites: Vec::new(),
            context_length,
            params,
            location: Some(self.cfg.base_url.clone()),
            metadata: Value::Object(meta),
        }
    }
}

impl InferenceProvider for OpenAiHttpProvider {
    fn id(&self) -> &str {
        &self.cfg.id
    }

    fn kind(&self) -> &'static str {
        "openai_http"
    }

    fn health(&self) -> ProviderHealth {
        self.health_with_timeout(Duration::from_secs(5))
    }

    fn discover(&self) -> Result<Vec<ModelDescriptor>> {
        self.discover_with_timeout(Duration::from_secs(self.cfg.timeout_secs.max(1)))
    }

    fn load(&self, model_id: &str) -> Result<Arc<dyn ProviderModel>> {
        let descriptor = self
            .cached_descriptors
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(model_id)
            .cloned()
            .unwrap_or_else(|| {
                let props = self.cached_llama_props();
                self.descriptor_for(model_id, None, props.as_ref(), None)
            });
        Ok(Arc::new(OpenAiHttpModel {
            descriptor,
            cfg: self.cfg.clone(),
            client: self.client.clone(),
        }))
    }
}

struct OpenAiHttpModel {
    descriptor: ModelDescriptor,
    cfg: OpenAiProviderConfig,
    client: reqwest::blocking::Client,
}

impl OpenAiHttpModel {
    fn endpoint(&self, suffix: &str) -> String {
        join_endpoint(&self.cfg.base_url, suffix)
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
                out.push(TokenLogprob { token, logprob, top_alternatives: alts });
            }
            return out;
        }
        // Fallback for `/v1/completions` OpenAI logprobs or llama-server `completion_probabilities`.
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
                out.push(TokenLogprob { token, logprob, top_alternatives: alts });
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
        let draft_accept_rate = match (draft_n, draft_n_accepted) {
            (Some(n), Some(acc)) if n > 0 => Some(acc as f64 / n as f64),
            _ => None,
        };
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
}

impl ProviderModel for OpenAiHttpModel {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn generate(&self, req: &GenerateRequest, mut on_chunk: Option<&mut dyn FnMut(GenerateChunk)>) -> Result<GenerateResponse> {
        let t0 = Instant::now();
        let streaming = on_chunk.is_some();
        let use_chat = !req.messages.is_empty() || req.prompt.is_none();
        let url = self.endpoint(if use_chat { "/v1/chat/completions" } else { "/v1/completions" });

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
            // Preserve `0` explicitly (required by Inkling 2 Mini recommended sampling).
            payload["top_k"] = json!(top_k);
        }
        if let Some(min_p) = req.min_p {
            // Preserve `0.0` explicitly (required by Inkling 2 Mini recommended sampling).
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
            if self.cfg.supports_logprobs {
                if use_chat {
                    payload["logprobs"] = json!(true);
                    payload["top_logprobs"] = json!(top_n);
                } else {
                    payload["logprobs"] = json!(top_n);
                }
            }
        }
        // Build `chat_template_kwargs` ONLY when explicitly requested so servers with strict
        // Jinja validation (such as Qwen4 templates rejecting unknown `reasoning_effort` values)
        // never fail with HTTP 400 on default calls.
        let mut tmpl_kwargs = req.chat_template_kwargs.clone().unwrap_or_default();
        if let Some(et) = req.enable_thinking {
            tmpl_kwargs.insert("enable_thinking".into(), json!(et));
        }
        if let Some(ref effort) = req.reasoning_effort {
            let trimmed = effort.trim();
            if !trimmed.is_empty() {
                if use_chat {
                    validate_reasoning_effort(trimmed, self.descriptor.metadata.get("chat_template_caps"))?;
                }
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

        let mut builder = self.client.post(&url).json(&payload);
        if let Some(k) = &self.cfg.api_key {
            builder = builder.bearer_auth(k);
        }
        let resp = builder.send().with_context(|| format!("POST {url}"))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let err_text = resp.text().unwrap_or_default();
            bail!("POST {url} failed with HTTP {status}: {err_text}");
        }

        if streaming {
            let mut reader = BufReader::new(resp);
            let mut line_buf = Vec::new();
            let mut text = String::new();
            let mut reasoning = String::new();
            let mut explicit_finish: Option<String> = None;
            let mut saw_done = false;
            let mut logprobs = Vec::new();
            let mut chunk_tokens = 0usize;
            let mut prompt_tokens = None;
            let mut completion_tokens = None;
            let mut timings = None;

            loop {
                let Some(line) = read_bounded_sse_line(&mut reader, &mut line_buf)? else {
                    break;
                };
                let trimmed = line.trim();
                let Some(data) = trimmed.strip_prefix("data:") else { continue };
                let data = data.trim();
                if data == "[DONE]" {
                    saw_done = true;
                    if let Some(cb) = on_chunk.as_deref_mut() {
                        cb(GenerateChunk {
                            text: String::new(),
                            reasoning: None,
                            logprob: None,
                            finished: true,
                            finish_reason: Some(explicit_finish.clone().unwrap_or_else(|| "stop".to_string())),
                        });
                    }
                    break;
                }
                let Ok(ev) = serde_json::from_str::<Value>(data) else { continue };
                if let Some(err_val) = ev.get("error").filter(|e| !e.is_null()) {
                    let msg = err_val
                        .get("message")
                        .and_then(Value::as_str)
                        .map(String::from)
                        .unwrap_or_else(|| err_val.to_string());
                    bail!("SSE error from {url}: {msg}");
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
                let Some(choice) = ev.pointer("/choices/0") else { continue };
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
                if !delta_text.is_empty() {
                    text.push_str(delta_text);
                }
                if !delta_reasoning.is_empty() {
                    reasoning.push_str(delta_reasoning);
                }
                if !delta_text.is_empty() || !delta_reasoning.is_empty() {
                    chunk_tokens += 1;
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
            }

            let finish_reason = if let Some(fr) = explicit_finish {
                fr
            } else if saw_done {
                "stop".to_string()
            } else if text.is_empty() && reasoning.is_empty() && chunk_tokens == 0 {
                bail!("SSE stream from {url} ended at EOF without [DONE], finish_reason, or content");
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
        } else {
            let body: Value = resp.json().with_context(|| format!("parsing response JSON from {url}"))?;
            if let Some(err_val) = body.get("error").filter(|e| !e.is_null()) {
                let msg = err_val
                    .get("message")
                    .and_then(Value::as_str)
                    .map(String::from)
                    .unwrap_or_else(|| err_val.to_string());
                bail!("OpenAI response error from {url}: {msg}");
            }
            let choice = body.pointer("/choices/0").ok_or_else(|| anyhow!("missing choices[0] in OpenAI response"))?;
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

    fn tokenize(&self, text: &str, add_special: bool) -> Result<Vec<u32>> {
        let url = self.root_endpoint("/tokenize");
        let mut builder = self.client.post(&url).json(&json!({
            "content": text,
            "add_special": add_special,
            "parse_special": true,
        }));
        if let Some(k) = &self.cfg.api_key {
            builder = builder.bearer_auth(k);
        }
        let resp = builder.send().with_context(|| format!("POST {url}"))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().unwrap_or_default();
            bail!("POST {url} failed with HTTP {status}: {body}");
        }
        let body: Value = resp.json().with_context(|| format!("parsing JSON from {url}"))?;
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
        if let Some(k) = &self.cfg.api_key {
            builder = builder.bearer_auth(k);
        }
        let resp = builder.send().with_context(|| format!("POST {url}"))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().unwrap_or_default();
            bail!("POST {url} failed with HTTP {status}: {body}");
        }
        let body: Value = resp.json().with_context(|| format!("parsing JSON from {url}"))?;
        body.get("content")
            .and_then(Value::as_str)
            .map(String::from)
            .ok_or_else(|| anyhow!("missing `content` string in response from {url}"))
    }
}

fn join_endpoint(base_url: &str, suffix: &str) -> String {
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

/// Cleans a raw filesystem `.gguf` path (emitted by `llama-server` when `--alias` is unset)
/// into a readable stem for UI/CLI display while leaving the canonical `id` untouched.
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

/// Pre-flight validation of `reasoning_effort` against `llama-server`'s advertised
/// `/props` `chat_template_caps`, preventing avoidable HTTP 500 Jinja template exceptions.
fn validate_reasoning_effort(effort: &str, caps: Option<&Value>) -> Result<()> {
    let Some(caps) = caps.and_then(Value::as_object) else {
        return Ok(());
    };
    let rejected: Vec<&str> = caps
        .get("reasoning_effort_rejected")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let allowed: Vec<&str> = caps
        .get("reasoning_effort_levels")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let eff_lower = effort.to_ascii_lowercase();
    let is_rejected = rejected.iter().any(|r| r.eq_ignore_ascii_case(&eff_lower));
    let is_disallowed = !allowed.is_empty()
        && !matches!(eff_lower.as_str(), "off" | "none")
        && !allowed.iter().any(|a| a.eq_ignore_ascii_case(&eff_lower));
    if is_rejected || is_disallowed {
        let mut msg = format!("unsupported reasoning_effort {effort:?} for this server's chat template");
        if !allowed.is_empty() {
            msg.push_str(&format!(" (supported: {}", allowed.join(", ")));
            if !rejected.is_empty() {
                msg.push_str(&format!("; rejected: {}", rejected.join(", ")));
            }
            msg.push(')');
        }
        bail!("{msg}");
    }
    Ok(())
}

/// Infers canonical model family from model ID, `llama-server` `model_alias`, or `owned_by`.
pub fn infer_model_family(model_id: &str, alias: Option<&str>, owned_by: Option<&str>) -> String {
    let hay = format!(
        "{} {}",
        model_id.to_ascii_lowercase(),
        alias.unwrap_or_default().to_ascii_lowercase()
    );
    if hay.contains("qwen4") || hay.contains("qwen-4") || hay.contains("qwen4exp") {
        "qwen4".into()
    } else if hay.contains("dflash") {
        "dflash".into()
    } else if hay.contains("inkling") {
        "inkling2".into()
    } else if hay.contains("qwen3.5") || hay.contains("qwen35") || hay.contains("qwen3_5") {
        "qwen3.5".into()
    } else if hay.contains("qwen3") {
        "qwen3".into()
    } else if hay.contains("qwen2") || hay.contains("qwen") {
        "qwen2".into()
    } else if hay.contains("gemma3") || hay.contains("gemma-3") {
        "gemma3".into()
    } else if hay.contains("gemma2") || hay.contains("gemma-2") {
        "gemma2".into()
    } else if hay.contains("gemma") {
        "gemma".into()
    } else if hay.contains("mixtral") {
        "mixtral".into()
    } else if hay.contains("mistral") {
        "mistral".into()
    } else if hay.contains("llama") {
        "llama".into()
    } else {
        owned_by.unwrap_or("openai-compatible").to_string()
    }
}

/// Family-specific sampling and reasoning control hints for external servers.
fn family_profile_hints(family: &str) -> Option<Value> {
    match family {
        "qwen4" => Some(json!({
            "thinking_control": "enable_thinking",
            "avoid_default_reasoning_effort": true,
            "recommended_sampling": { "temperature": 1.0, "top_p": 0.95, "top_k": 20 },
            "speculative_timings": "timings.draft_n / timings.draft_n_accepted (DFlash2)",
        })),
        "inkling2" => Some(json!({
            "thinking_control": "reasoning_effort",
            "reasoning_effort_levels": ["none", "minimal", "low", "medium", "high", "xhigh"],
            "recommended_sampling": { "temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0 },
            "architecture_note": "24 physical layers with 12-layer looped core x3 (48 effective layers); requires llama.cpp >= b12600",
        })),
        _ => None,
    }
}
