//! External inference provider management operations (`providers`, `provider_add`,
//! `provider_remove`).
//!
//! Connects Tachibana's unified operations layer to out-of-process inference engines such as
//! `llama-server` (`llama.cpp` — including Qwen4 + DFlash2 speculative decoding and Inkling 2
//! Mini looped MoE), `vLLM`, `SGLang`, and `Ollama`, alongside the built-in pure-Rust `native`
//! engine.

use super::{args, bad, Ctx, JobCtl};
use crate::providers::ffi::compiled_ffi_backends;
use crate::providers::llama_hyperopt::{LlamaHyperoptConfig, LlamaHyperoptProvider};
use crate::providers::openai::{validate_provider_url, OpenAiHttpProvider, OpenAiProviderConfig};
use crate::providers::{InferenceProvider, ProviderHealth};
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
    /// Provider bridge flavor (`"openai"` default, or `"llama_hyperopt"` for glass-box telemetry, live steering, and passive discovery).
    #[serde(default)]
    kind: Option<String>,
    #[serde(default)]
    api_key: Option<String>,
    #[serde(default)]
    shadow_token: Option<String>,
    #[serde(default)]
    steering_token: Option<String>,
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
            "kind": {"type": "string", "enum": ["openai", "llama_hyperopt"], "default": "openai", "description": "Provider bridge type: \"openai\" (default) or \"llama_hyperopt\" (passive health/model discovery, glass-box telemetry, live steering, and draft LoRA hot-swap)."},
            "api_key": {"type": "string", "description": "Optional Bearer API key for the upstream server."},
            "shadow_token": {"type": "string", "description": "Optional `X-Shadow-Token` header credential for `llama_hyperopt` `/shadow/stream` and `/telemetry` endpoints."},
            "steering_token": {"type": "string", "description": "Optional `X-Steering-Token` header credential for `llama_hyperopt` `/steering-vector` and `/draft-lora-adapters` endpoints."},
            "default_model": {"type": "string", "description": "Fallback model ID if `/v1/models` returns an empty list."},
            "supports_logprobs": {"type": "boolean", "default": false, "description": "Request OpenAI `logprobs` / `top_logprobs` when `per_token` is enabled (default false)."},
            "timeout_secs": {"type": "integer", "minimum": 1, "default": 300, "description": "HTTP timeout in seconds (default 300 for long-context prefills and deep reasoning)."},
            "probe": {"type": "boolean", "default": true, "description": "Probe health and `/v1/models` immediately after registration (default true; `llama_hyperopt` uses strictly passive probes and never wakes sleeping proxies)."}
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
    let kind = a.kind.as_deref().unwrap_or("openai").trim();
    let do_probe = a.probe.unwrap_or(true);
    let timeout_secs = a.timeout_secs.map(|t| t.max(1)).unwrap_or(300);
    let probe_timeout = Duration::from_secs(timeout_secs.clamp(1, 15));

    match kind {
        "openai" => {
            let mut cfg = OpenAiProviderConfig::new(id.clone(), url.clone());
            cfg.api_key = a.api_key.filter(|k| !k.trim().is_empty());
            cfg.default_model = a.default_model.filter(|m| !m.trim().is_empty());
            cfg.supports_logprobs = a.supports_logprobs.unwrap_or(false);
            cfg.timeout_secs = timeout_secs;
            let provider = Arc::new(OpenAiHttpProvider::new(cfg).map_err(|e| bad(format!("{e:#}")))?);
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
                "kind": "openai",
                "url": url,
                "health": health,
                "models": models,
                "probe_error": probe_error,
            });
            Ok(ctx.finish("provider_add", out, &[]))
        }
        "llama_hyperopt" => {
            let mut cfg = LlamaHyperoptConfig::new(id.clone(), url.clone()).with_timeout_secs(timeout_secs);
            if let Some(k) = a.api_key.filter(|k| !k.trim().is_empty()) {
                cfg = cfg.with_api_key(k);
            }
            if let Some(tok) = a.shadow_token.filter(|k| !k.trim().is_empty()) {
                cfg = cfg.with_shadow_token(tok);
            }
            if let Some(tok) = a.steering_token.filter(|k| !k.trim().is_empty()) {
                cfg = cfg.with_steering_token(tok);
            }
            if let Some(m) = a.default_model.filter(|m| !m.trim().is_empty()) {
                cfg = cfg.with_default_model(m);
            }
            let provider = Arc::new(LlamaHyperoptProvider::new(cfg).map_err(|e| bad(format!("{e:#}")))?);
            let compiled_ffi: Vec<String> = compiled_ffi_backends().into_iter().map(String::from).collect();
            let (health, passive_health) = if do_probe {
                match provider.probe_passive_health_with_timeout(probe_timeout) {
                    Ok(ph) => {
                        let h = ProviderHealth {
                            provider_id: id.clone(),
                            kind: provider.kind().into(),
                            healthy: ph.is_reachable(),
                            detail: format!("passive health state={} (HTTP {}) at {}", ph.state.as_str(), ph.http_status, url),
                            compiled_ffi,
                        };
                        (Some(h), Some(ph))
                    }
                    Err(e) => {
                        let h = ProviderHealth {
                            provider_id: id.clone(),
                            kind: provider.kind().into(),
                            healthy: false,
                            detail: format!("unreachable ({e})"),
                            compiled_ffi,
                        };
                        (Some(h), None)
                    }
                }
            } else {
                (None, None)
            };
            let (models, probe_error) = if do_probe {
                match provider.list_models_with_timeout(probe_timeout) {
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
                "kind": "llama_hyperopt",
                "url": url,
                "health": health,
                "passive_health": passive_health,
                "models": models,
                "probe_error": probe_error,
            });
            Ok(ctx.finish("provider_add", out, &[]))
        }
        other => Err(bad(format!("invalid provider kind {other:?} (expected \"openai\" or \"llama_hyperopt\")"))),
    }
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

// ---- compute_canary ------------------------------------------------------------------------

#[derive(Debug, Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct ComputeCanaryArgs {
    /// Optional deterministic PRNG seed for the test matrices.
    #[serde(default)]
    seed: Option<u64>,
    /// Optional shape overrides `{gemv: [r, c], gemm: [r, c, b], quant_matvec: [r, c]}`.
    #[serde(default)]
    shapes: Option<crate::providers::canary::CanaryShapes>,
}

pub fn compute_canary_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "seed": {
                "type": "integer",
                "minimum": 0,
                "description": "Deterministic PRNG seed for canary inputs (defaults to built-in seed)."
            },
            "shapes": {
                "type": "object",
                "description": "Optional shape overrides (`gemv: [rows, cols]`, `gemm: [rows, cols, batch]`, `quant_matvec: [rows, cols]` with `cols % 32 == 0`). Defaults exceed 524,288 MACs so GPU backends execute on-device."
            }
        },
        "additionalProperties": false
    })
}

pub fn compute_canary(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    ctl.check()?;
    let a: ComputeCanaryArgs = args(a)?;
    let seed = a.seed.unwrap_or(crate::providers::canary::DEFAULT_CANARY_SEED);
    let shapes = a.shapes.unwrap_or_default();
    let report = crate::providers::canary::run_compute_canary(&shapes, seed)
        .map_err(|e| bad(format!("compute_canary: {e:#}")))?;
    Ok(ctx.finish("compute_canary", serde_json::to_value(report)?, &[]))
}
