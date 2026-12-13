//! `OpenAiHttpProvider`: first-class out-of-process HTTP+SSE client for `vLLM`, `SGLang`,
//! `llama-server`, `Ollama` (`/v1`), and any OpenAI-compatible inference endpoint.
//!
//! Advertises `text_generation` (and optional top-k `logprobs`), returning structured
//! `capability_unsupported` diagnostics if a caller requests white-box probe/surgery ops.

use crate::capabilities::EngineCapabilities;
use crate::providers::ffi::compiled_ffi_backends;
use crate::providers::{
    GenerateChunk, GenerateRequest, GenerateResponse, InferenceProvider, ModelDescriptor, ProviderHealth, ProviderModel, TokenLogprob,
};
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAiProviderConfig {
    pub id: String,
    /// Base URL without trailing slash (e.g. `http://127.0.0.1:8000` or `http://127.0.0.1:11434`).
    pub base_url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,
    #[serde(default = "default_timeout_secs")]
    pub timeout_secs: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_model: Option<String>,
    /// Whether the upstream server supports OpenAI `logprobs` / `top_logprobs`.
    #[serde(default)]
    pub supports_logprobs: bool,
}

fn default_timeout_secs() -> u64 {
    120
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

/// Out-of-process HTTP+SSE provider targeting vLLM, SGLang, llama-server, Ollama, or OpenAI APIs.
pub struct OpenAiHttpProvider {
    cfg: OpenAiProviderConfig,
    client: reqwest::blocking::Client,
}

impl OpenAiHttpProvider {
    pub fn new(mut cfg: OpenAiProviderConfig) -> Result<Self> {
        cfg.base_url = cfg.base_url.trim_end_matches('/').to_string();
        let client = reqwest::blocking::Client::builder()
            .timeout(Duration::from_secs(cfg.timeout_secs.max(1)))
            .build()
            .context("building OpenAI HTTP client")?;
        Ok(Self { cfg, client })
    }

    fn endpoint(&self, suffix: &str) -> String {
        if self.cfg.base_url.ends_with("/v1") {
            format!("{}{}", self.cfg.base_url, suffix.trim_start_matches("/v1"))
        } else {
            format!("{}{}", self.cfg.base_url, suffix)
        }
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

    fn descriptor_for(&self, model_id: &str, owned_by: Option<&str>) -> ModelDescriptor {
        ModelDescriptor {
            id: model_id.to_string(),
            provider_id: self.cfg.id.clone(),
            display_name: model_id.to_string(),
            family: owned_by.unwrap_or("openai-compatible").to_string(),
            format: "remote-http".into(),
            capabilities: self.capabilities(),
            sites: Vec::new(),
            context_length: None,
            params: None,
            location: Some(self.cfg.base_url.clone()),
            metadata: json!({
                "supports_top_logprobs": self.cfg.supports_logprobs,
            }),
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
        let url = self.endpoint("/v1/models");
        match self.auth(self.client.get(&url)).send() {
            Ok(r) if r.status().is_success() => ProviderHealth {
                provider_id: self.cfg.id.clone(),
                kind: self.kind().into(),
                healthy: true,
                detail: format!("reachable at {}", self.cfg.base_url),
                compiled_ffi: compiled_ffi_backends().into_iter().map(String::from).collect(),
            },
            Ok(r) => ProviderHealth {
                provider_id: self.cfg.id.clone(),
                kind: self.kind().into(),
                healthy: false,
                detail: format!("HTTP {} from {}", r.status(), url),
                compiled_ffi: compiled_ffi_backends().into_iter().map(String::from).collect(),
            },
            Err(e) => ProviderHealth {
                provider_id: self.cfg.id.clone(),
                kind: self.kind().into(),
                healthy: false,
                detail: format!("unreachable ({e})"),
                compiled_ffi: compiled_ffi_backends().into_iter().map(String::from).collect(),
            },
        }
    }

    fn discover(&self) -> Result<Vec<ModelDescriptor>> {
        let url = self.endpoint("/v1/models");
        let resp = self.auth(self.client.get(&url)).send().with_context(|| format!("GET {url}"))?;
        if !resp.status().is_success() {
            if let Some(def) = &self.cfg.default_model {
                return Ok(vec![self.descriptor_for(def, None)]);
            }
            bail!("GET {url} returned HTTP {}", resp.status());
        }
        let body: Value = resp.json().with_context(|| format!("parsing JSON from {url}"))?;
        let mut out = Vec::new();
        if let Some(arr) = body.get("data").and_then(Value::as_array) {
            for item in arr {
                if let Some(id) = item.get("id").and_then(Value::as_str) {
                    let owner = item.get("owned_by").and_then(Value::as_str);
                    out.push(self.descriptor_for(id, owner));
                }
            }
        }
        if out.is_empty() {
            if let Some(def) = &self.cfg.default_model {
                out.push(self.descriptor_for(def, None));
            }
        }
        Ok(out)
    }

    fn load(&self, model_id: &str) -> Result<Arc<dyn ProviderModel>> {
        Ok(Arc::new(OpenAiHttpModel {
            descriptor: self.descriptor_for(model_id, None),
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
        if self.cfg.base_url.ends_with("/v1") {
            format!("{}{}", self.cfg.base_url, suffix.trim_start_matches("/v1"))
        } else {
            format!("{}{}", self.cfg.base_url, suffix)
        }
    }

    fn parse_logprobs(v: &Value) -> Vec<TokenLogprob> {
        let mut out = Vec::new();
        let Some(items) = v.pointer("/logprobs/content").and_then(Value::as_array) else { return out };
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
        out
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
        if let Some(seed) = req.seed {
            payload["seed"] = json!(seed);
        }
        if !req.stop.is_empty() {
            payload["stop"] = json!(req.stop);
        }
        if let Some(top_n) = req.top_logprobs {
            if self.cfg.supports_logprobs && use_chat {
                payload["logprobs"] = json!(true);
                payload["top_logprobs"] = json!(top_n);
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
            let mut line = String::new();
            let mut text = String::new();
            let mut finish_reason = "stop".to_string();
            let mut logprobs = Vec::new();
            let mut completion_tokens = 0usize;

            loop {
                line.clear();
                let n = reader.read_line(&mut line)?;
                if n == 0 {
                    break;
                }
                let trimmed = line.trim();
                let Some(data) = trimmed.strip_prefix("data:") else { continue };
                let data = data.trim();
                if data == "[DONE]" {
                    if let Some(cb) = on_chunk.as_deref_mut() {
                        cb(GenerateChunk { text: String::new(), logprob: None, finished: true, finish_reason: Some(finish_reason.clone()) });
                    }
                    break;
                }
                let Ok(ev) = serde_json::from_str::<Value>(data) else { continue };
                let Some(choice) = ev.pointer("/choices/0") else { continue };
                let delta_text = choice
                    .pointer("/delta/content")
                    .or_else(|| choice.get("text"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let fr = choice.get("finish_reason").and_then(Value::as_str).map(String::from);
                if let Some(r) = &fr {
                    finish_reason = r.clone();
                }
                let mut lps = Self::parse_logprobs(choice);
                let first_lp = lps.first().cloned();
                logprobs.append(&mut lps);
                if !delta_text.is_empty() {
                    text.push_str(delta_text);
                    completion_tokens += 1;
                }
                if !delta_text.is_empty() || fr.is_some() {
                    if let Some(cb) = on_chunk.as_deref_mut() {
                        cb(GenerateChunk { text: delta_text.to_string(), logprob: first_lp, finished: fr.is_some(), finish_reason: fr });
                    }
                }
            }

            Ok(GenerateResponse {
                text,
                finish_reason,
                prompt_tokens: None,
                completion_tokens: Some(completion_tokens),
                logprobs,
                elapsed_ms: t0.elapsed().as_millis() as u64,
            })
        } else {
            let body: Value = resp.json().with_context(|| format!("parsing response JSON from {url}"))?;
            let choice = body.pointer("/choices/0").ok_or_else(|| anyhow!("missing choices[0] in OpenAI response"))?;
            let text = choice
                .pointer("/message/content")
                .or_else(|| choice.get("text"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let finish_reason = choice.get("finish_reason").and_then(Value::as_str).unwrap_or("stop").to_string();
            let prompt_tokens = body.pointer("/usage/prompt_tokens").and_then(Value::as_u64).map(|x| x as usize);
            let completion_tokens = body.pointer("/usage/completion_tokens").and_then(Value::as_u64).map(|x| x as usize);
            let logprobs = Self::parse_logprobs(choice);

            Ok(GenerateResponse {
                text,
                finish_reason,
                prompt_tokens,
                completion_tokens,
                logprobs,
                elapsed_ms: t0.elapsed().as_millis() as u64,
            })
        }
    }
}
