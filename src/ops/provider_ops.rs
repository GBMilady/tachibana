//! External inference provider management operations (`providers`, `provider_add`,
//! `provider_remove`).
//!
//! Connects Tachibana's unified operations layer to out-of-process inference engines such as
//! `llama-server` (`llama.cpp` — including Qwen4 + DFlash2 speculative decoding and Inkling 2
//! Mini looped MoE), `vLLM`, `SGLang`, and `Ollama`, alongside the built-in pure-Rust `native`
//! engine.

use super::{args, bad, Ctx, JobCtl};
use crate::providers::openai::{validate_provider_url, OpenAiHttpProvider, OpenAiProviderConfig};
use anyhow::Result;
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::Duration;

// ---- providers -----------------------------------------------------------------------------

#[derive(Debug, Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct ProvidersArgs {
    /// Also discover models from every registered provider (default true).
    #[serde(default)]
    discover: Option<bool>,
}

pub fn providers_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "discover": {
                "type": "boolean",
                "default": true,
                "description": "Probe every registered provider and list its discovered models, context lengths, modalities, and profile hints (default true)."
            }
        },
        "additionalProperties": false
    })
}

pub fn providers(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: ProvidersArgs = args(a)?;
    let healths = ctx.providers.list_providers();
    let do_discover = a.discover.unwrap_or(true);
    let (models, warnings) = if do_discover {
        ctx.providers.discover_all()
    } else {
        (Vec::new(), Vec::new())
    };
    let out = json!({
        "count": healths.len(),
        "providers": healths,
        "models": models,
        "warnings": warnings.into_iter().map(|(id, msg)| json!({"provider": id, "message": msg})).collect::<Vec<_>>(),
    });
    Ok(ctx.finish("providers", out, &[]))
}

// ---- provider_add --------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ProviderAddArgs {
    /// Short provider identifier used as the prefix in `provider_id:model_id` (e.g. `"llama"` or `"inkling"`).
    id: String,
    /// Base URL of the OpenAI-compatible or `llama-server` HTTP endpoint (e.g. `http://127.0.0.1:8080`).
    url: String,
    #[serde(default)]
    api_key: Option<String>,
    #[serde(default)]
    default_model: Option<String>,
    #[serde(default)]
    supports_logprobs: Option<bool>,
    #[serde(default)]
    timeout_secs: Option<u64>,
    /// Immediately probe health and discover models after registering (default true).
    #[serde(default)]
    probe: Option<bool>,
}

pub fn provider_add_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "id": {"type": "string", "description": "Provider ID prefix for `id:model` addressing (cannot be \"native\")."},
            "url": {"type": "string", "description": "Base URL of an OpenAI-compatible server (`llama-server`, `vLLM`, `SGLang`, `Ollama`), e.g. `http://127.0.0.1:8080`."},
            "api_key": {"type": "string", "description": "Optional Bearer API key for the upstream server."},
            "default_model": {"type": "string", "description": "Fallback model ID if `/v1/models` returns an empty list."},
            "supports_logprobs": {"type": "boolean", "default": false, "description": "Request OpenAI `logprobs` / `top_logprobs` when `per_token` is enabled (default false)."},
            "timeout_secs": {"type": "integer", "minimum": 1, "default": 300, "description": "HTTP timeout in seconds (default 300 for long-context prefills and deep reasoning)."},
            "probe": {"type": "boolean", "default": true, "description": "Probe `/health`, `/props`, and `/v1/models` immediately after registration (default true)."}
        },
        "required": ["id", "url"],
        "additionalProperties": false
    })
}

pub fn provider_add(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: ProviderAddArgs = args(a)?;
    let id = a.id.trim().to_string();
    if id.is_empty() || id == "native" || id.contains(':') || id.chars().any(|c| c.is_whitespace()) {
        return Err(bad(format!("invalid provider id {id:?} (must be non-empty, no spaces or ':', and not \"native\")")));
    }
    let url = a.url.trim().to_string();
    validate_provider_url(&url).map_err(|e| bad(format!("{e:#}")))?;
    let mut cfg = OpenAiProviderConfig::new(id.clone(), url.clone());
    cfg.api_key = a.api_key.filter(|k| !k.trim().is_empty());
    cfg.default_model = a.default_model.filter(|m| !m.trim().is_empty());
    cfg.supports_logprobs = a.supports_logprobs.unwrap_or(false);
    if let Some(t) = a.timeout_secs {
        cfg.timeout_secs = t.max(1);
    }
    let provider = Arc::new(OpenAiHttpProvider::new(cfg.clone()).map_err(|e| bad(format!("{e:#}")))?);
    let do_probe = a.probe.unwrap_or(true);
    let probe_timeout = Duration::from_secs(cfg.timeout_secs.clamp(1, 15));
    let health = if do_probe { Some(provider.health_with_timeout(probe_timeout)) } else { None };
    let (models, probe_error) = if do_probe {
        match provider.discover_with_timeout(probe_timeout) {
            Ok(m) => (m, None),
            Err(e) => (Vec::new(), Some(format!("{e:#}"))),
        }
    } else {
        (Vec::new(), None)
    };
    ctx.providers.register(provider);
    let out = json!({
        "registered": true,
        "id": id,
        "url": url,
        "health": health,
        "models": models,
        "probe_error": probe_error,
    });
    Ok(ctx.finish("provider_add", out, &[]))
}

// ---- provider_remove -----------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ProviderRemoveArgs {
    id: String,
}

pub fn provider_remove_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "id": {"type": "string", "description": "Provider ID to remove (cannot remove \"native\")."}
        },
        "required": ["id"],
        "additionalProperties": false
    })
}

pub fn provider_remove(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: ProviderRemoveArgs = args(a)?;
    let id = a.id.trim();
    if id == "native" {
        return Err(bad("cannot remove the built-in \"native\" provider"));
    }
    let removed = ctx.providers.unregister(id).is_some();
    Ok(ctx.finish("provider_remove", json!({"id": id, "removed": removed}), &[]))
}
