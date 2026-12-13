//! `models`, `model_info`, `tokenize`, and the figures of a model every list shows (`tag`,
//! `quant_line`).

use super::{args, bad, Ctx, JobCtl};
use crate::registry::{Entry, Support};
use anyhow::Result;
use serde::Deserialize;
use serde_json::{json, Value};

/// The badge of a model in a list, as a word: its architecture (`MoE`, `Dense`, `Sparse`),
/// or `unsup` for a model that cannot be run. (A front end puts its own mark before it:
/// `!` for a model that loads with a warning, `×` for one that does not run; which of the
/// two is `support.status`.)
pub fn tag(e: &Entry) -> &'static str {
    match e.support {
        Support::Unsupported(_) => "unsup",
        _ => e.tag(),
    }
}

/// What a model's config says of its quantisation and its residual wiring, as the detail
/// of a model shows it on one line (`T3-g64, scalar QK-norm, U-Net, x0, sliding KV`).
/// Empty for a model without a readable config.
pub fn quant_line(e: &Entry) -> String {
    let Some(c) = &e.cfg else { return String::new() };
    let mut feats = Vec::new();
    if c.q2_alphabet == "ternary3" && c.qat_bits_ffn == 2 {
        feats.push(if c.ternary_scalefree { "T3 scale-free" } else { "T3-g64" });
    }
    if c.act_bf8_qat {
        feats.push("BF8 act");
    }
    if c.qk_norm_scalar {
        feats.push("scalar QK-norm");
    } else if c.qk_norm {
        feats.push("QK-norm");
    }
    if c.unet_skips {
        feats.push("U-Net");
    }
    if c.x0_residual {
        feats.push("x0");
    }
    if c.kv_sliding_window > 0 {
        feats.push("sliding KV");
    }
    feats.join(", ")
}

/// The registry view of one model.
pub fn model_json(e: &Entry) -> Value {
    let (status, reason) = match &e.support {
        Support::Ok => ("ok", None),
        Support::Warn(w) => ("warn", Some(w.clone())),
        Support::Unsupported(w) => ("unsupported", Some(w.clone())),
    };
    let c = e.cfg.as_ref();
    let mut support = json!({"status": status});
    if let Some(r) = reason {
        support["reason"] = json!(r);
    }
    let ql = quant_line(e);
    let precision = e.precision();
    let quant_scheme = if !ql.is_empty() {
        ql.clone()
    } else if precision.as_ref().map(|p| p.native_quant == "n64").unwrap_or(false) {
        "QAT-int".to_string()
    } else {
        "FP32".to_string()
    };
    let target_label = e
        .target_label
        .as_deref()
        .unwrap_or(if e.n64_tps.is_some() || e.rdram_mb.is_some() { "Target" } else { "Host" });
    let memory_unit = e.memory_unit.as_deref().unwrap_or("MB");
    let target_profile = json!({
        "target_label": target_label,
        "host_label": "Host",
        "memory_unit": memory_unit,
        "est_tok_s": e.n64_tps,
        "memory_mb": e.rdram_mb,
        "quant_scheme": quant_scheme,
    });
    json!({
        "id": e.id,
        "dir": e.dir.display().to_string(),
        "display_name": e.display_name,
        "family": e.family,
        "stage": e.stage,
        "arch": e.tag(),
        "tag": tag(e),
        "geometry": e.geometry(),
        "quant_line": ql,
        "params": e.params,
        "seq_len": c.map(|c| c.seq_len),
        "is_moe": e.is_moe(),
        "n_experts": c.map(|c| c.n_experts).unwrap_or(0),
        "native_top_k": c.filter(|c| c.is_moe()).map(|c| c.n_experts_active),
        "n64_tps": e.n64_tps,
        "rdram_mb": e.rdram_mb,
        "target_profile": target_profile,
        "val_ce": e.val_ce,
        "plain_lain_ce": e.plain_lain_ce,
        "notes": e.notes,
        "support": support,
        "precision": precision.and_then(|p| serde_json::to_value(p).ok()).unwrap_or(Value::Null),
    })
}

#[derive(Debug, Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct ModelsArgs {
    /// Re-read manifest.json and the models directory first (default true).
    #[serde(default)]
    rescan: Option<bool>,
}

pub fn models_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "rescan": {"type": "boolean", "default": true, "description": "Re-read manifest.json and <root>/models first (default true)."}
        },
        "additionalProperties": false
    })
}

pub fn models(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: ModelsArgs = args(a)?;
    let entries = if a.rescan.unwrap_or(true) { ctx.rescan()? } else { ctx.entries() };
    let mut out = json!({
        "root": ctx.root.display().to_string(),
        "tokenizer": {"vocab_size": ctx.tok.vocab_size(), "sha256": ctx.tok_hash.sha256},
        "models": entries.iter().map(model_json).collect::<Vec<_>>(),
    });
    // Include external provider models whenever non-native providers are registered.
    let has_external = ctx.providers.list_providers().iter().any(|p| p.provider_id != "native");
    if has_external {
        let (all_desc, warnings) = ctx.providers.discover_all();
        let ext: Vec<Value> = all_desc
            .into_iter()
            .filter(|d| d.provider_id != "native")
            .map(|d| {
                let qid = d.qualified_id();
                json!({
                    "id": qid,
                    "model_id": d.id,
                    "provider_id": d.provider_id,
                    "display_name": d.display_name,
                    "family": d.family,
                    "format": d.format,
                    "context_length": d.context_length,
                    "params": d.params,
                    "location": d.location,
                    "capabilities": d.capabilities,
                    "metadata": d.metadata,
                })
            })
            .collect();
        out["external_models"] = Value::Array(ext);
        if !warnings.is_empty() {
            out["provider_warnings"] = Value::Array(
                warnings
                    .into_iter()
                    .map(|(provider, message)| json!({"provider": provider, "message": message}))
                    .collect(),
            );
        }
    }
    Ok(ctx.finish("models", out, &[]))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ModelInfoArgs {
    model: String,
    /// Load the model and hash its weights (default true).
    #[serde(default)]
    weights: Option<bool>,
}

pub fn model_info_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "model": {"type": "string", "description": "A model ID from `models`, a directory containing config.json and model.safetensors, a `.gguf` file path, or an external `provider:model_id`."},
            "weights": {"type": "boolean", "default": true, "description": "false: the config as scanned, without loading the model or hashing its weights (quant_summary, warnings, loaded_params, weights_sha256 and weights_bytes are then null). Default true."}
        },
        "required": ["model"],
        "additionalProperties": false
    })
}

pub fn model_info(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: ModelInfoArgs = args(a)?;
    if ctx.is_external_model(&a.model) {
        let loaded = ctx.providers.resolve_and_load(&a.model)?;
        let d = loaded.descriptor();
        let out = json!({
            "id": d.qualified_id(),
            "model_id": d.id,
            "provider_id": d.provider_id,
            "display_name": d.display_name,
            "family": d.family,
            "format": d.format,
            "context_length": d.context_length,
            "params": d.params,
            "location": d.location,
            "capabilities": d.capabilities,
            "metadata": d.metadata,
            "support": {"status": "ok"},
        });
        return Ok(ctx.finish("model_info", out, &[]));
    }
    let gguf_path = std::path::Path::new(&a.model);
    if gguf_path.extension().and_then(|e| e.to_str()).map(|e| e.eq_ignore_ascii_case("gguf")).unwrap_or(false) && gguf_path.is_file() {
        let gguf = tachibana_core::gguf::GgufFile::open(gguf_path)?;
        let summary = gguf.summary();
        let bytes = std::fs::metadata(gguf_path).map(|m| m.len()).ok();
        let out = json!({
            "id": summary.name.clone().unwrap_or_else(|| gguf_path.file_stem().and_then(|s| s.to_str()).unwrap_or("gguf").to_string()),
            "format": "gguf",
            "path": gguf_path.display().to_string(),
            "file_bytes": bytes,
            "gguf": summary,
            "support": {"status": if summary.native_runnable { "ok" } else { "warn" }, "reason": summary.recommended_reason},
        });
        return Ok(ctx.finish("model_info", out, &[]));
    }
    let e = ctx.resolve(&a.model)?;
    let mut out = model_json(&e);
    out["config"] = e.cfg.as_ref().and_then(|c| serde_json::to_value(c).ok()).unwrap_or(Value::Null);
    out["has_golden_check"] = json!(e.dir.join("golden_check.json").is_file());
    if !a.weights.unwrap_or(true) {
        // the config as scanned: nothing is loaded, nothing is hashed
        for k in ["quant_summary", "warnings", "loaded_params", "weights_sha256", "weights_bytes"] {
            out[k] = Value::Null;
        }
        return Ok(ctx.finish("model_info", out, &[]));
    }
    if e.runnable() {
        let m = ctx.load(&e)?;
        out["quant_summary"] = json!(m.quant_summary());
        out["warnings"] = json!(m.warnings);
        out["loaded_params"] = json!(m.n_params);
    } else {
        out["quant_summary"] = Value::Null;
        out["warnings"] = json!([]);
        out["loaded_params"] = Value::Null;
    }
    let h = if e.dir.join("model.safetensors").is_file() { ctx.weights_hash(&e).ok() } else { None };
    out["weights_sha256"] = json!(h.as_ref().map(|h| h.sha256.clone()));
    out["weights_bytes"] = json!(h.as_ref().map(|h| h.bytes));
    Ok(ctx.finish("model_info", out, &[]))
}

#[derive(Debug, Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct TokenizeArgs {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    ids: Option<Vec<u32>>,
    #[serde(default)]
    bos: bool,
}

pub fn tokenize_schema() -> Value {
    json!({
        "type": "object",
        "description": "Give `text` to encode it, or `ids` to decode them. Pass an external `provider:model` in `model` to use that server's tokenizer (e.g. `llama-server` `/tokenize` and `/detokenize`).",
        "properties": {
            "model": {"type": "string", "description": "Optional external `provider:model` to tokenize via an external server (default: local Lain16k tokenizer)."},
            "text": {"type": "string", "description": "Text to encode. Special tokens such as <|lain|> or <mood: are matched from the text."},
            "ids": {"type": "array", "items": {"type": "integer", "minimum": 0}, "description": "Token IDs to decode."},
            "bos": {"type": "boolean", "default": false, "description": "Prepend <|bos|> / add_special when encoding (default false)."}
        },
        "additionalProperties": false
    })
}

pub fn tokenize(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: TokenizeArgs = args(a)?;
    if let Some(ref model_spec) = a.model {
        if ctx.is_external_model(model_spec) {
            let m = ctx.providers.resolve_and_load(model_spec)?;
            return match (&a.text, &a.ids) {
                (Some(_), Some(_)) => Err(bad("give text or ids, not both")),
                (None, None) => Err(bad("give text (to encode) or ids (to decode)")),
                (Some(t), None) => {
                    let ids = m.tokenize(t, a.bos)?;
                    let decoded = m.detokenize(&ids).unwrap_or_else(|_| t.clone());
                    let out = json!({
                        "model": m.descriptor().qualified_id(),
                        "ids": ids,
                        "count": ids.len(),
                        "text": decoded,
                    });
                    Ok(ctx.finish("tokenize", out, &[]))
                }
                (None, Some(ids)) => {
                    let text = m.detokenize(ids)?;
                    let out = json!({
                        "model": m.descriptor().qualified_id(),
                        "ids": ids,
                        "count": ids.len(),
                        "text": text,
                    });
                    Ok(ctx.finish("tokenize", out, &[]))
                }
            };
        }
    }
    let ids = match (&a.text, &a.ids) {
        (Some(_), Some(_)) => return Err(bad("give text or ids, not both")),
        (None, None) => return Err(bad("give text (to encode) or ids (to decode)")),
        (Some(t), None) => ctx.tok.encode(t, a.bos, false),
        (None, Some(ids)) => {
            if let Some(b) = ids.iter().find(|&&i| i as usize >= ctx.tok.vocab_size()) {
                return Err(bad(format!("token id {b} outside the {}-token vocabulary", ctx.tok.vocab_size())));
            }
            ids.clone()
        }
    };
    let pieces: Vec<String> = ids.iter().map(|&i| String::from_utf8_lossy(&ctx.tok.pieces[i as usize].text).into_owned()).collect();
    let out = json!({"ids": ids, "pieces": pieces, "count": ids.len(), "text": ctx.tok.decode(&ids)});
    Ok(ctx.finish("tokenize", out, &[]))
}
