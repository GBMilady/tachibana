//! Unified bus operations for Wave 1 mechanistic interpretability, skeptical controls,
//! lease-bounded steering safety, flight-recorder telemetry, hybrid anatomy, warm-prefix
//! CoW state splicing, and fail-closed GPU exclusivity guard.

use super::{args, bad, forbidden, parse_quant, quant_name, Cancelled, Ctx, JobCtl};
use crate::eval::prefix_splice::{TrialArm, WarmPrefixSplicer, MAX_GEN_TOKENS};
use crate::trace::flight_recorder::{EventKind, FlightSession};
use crate::gguf::{GgufFile, GgufValue};
use crate::gpu_guard::{probe_gpu_guard, GpuGuardConfig, NodePowerState};
use crate::model::{AnySite, Edit, EditOp, ExtSite, Model, QuantMode, QuantPlan, Site, When};
use crate::steer::controls::{
    cosine_similarity, evaluate_probe_controls, export_calibrated_pair, matched_orthogonal_null,
    matched_orthogonal_null_layers, neutral_pca_denoise, paired_difference_in_means,
    summarize_dose_curve, ContrastiveSample, DoseCoherenceCriteria, DosePoint, SkepticalConfig,
    DEFAULT_PERMUTATIONS, DEFAULT_SEED, MAX_DENOISE_COMPONENTS, MAX_PERMUTATIONS,
};
use crate::steer::guard::{
    compute_rel_norm, verify_chain, EngageRequest, InteroceptionWindow, ReliefConfig, ReliefValve,
    SteeringGuard, TelemetrySample,
};
use crate::steer::xray::{
    scan_gguf_xray_with_cancel, scan_model_xray_with_cancel, scan_safetensors_xray_with_cancel,
    ConceptAxis, XraySpec,
};
use crate::trace::hybrid::{demo_hybrid_40l, HybridArchitectureMap, HybridSite, HYBRID_GRAMMAR};
use crate::trace::lens::LensSpec;
use crate::trace::tuned_lens::{
    diagnose_raw_lens, fit_tuned_lens, run_depth_projection, run_tuned_lens, ConceptBasis,
    DepthProjectionSpec, MidGenFilter, TunedLensFitConfig,
};
use crate::trace::{Common, Progress, TraceError};
use anyhow::{anyhow, Result};
use chrono::{DateTime, Utc};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn trace_err<T>(r: std::result::Result<T, TraceError>) -> Result<T> {
    r.map_err(|e| match e {
        TraceError::Cancelled => anyhow::Error::new(Cancelled),
        TraceError::Invalid(m) => bad(m),
    })
}

fn gguf_value_to_json(v: &GgufValue) -> Value {
    match v {
        GgufValue::U8(x) => json!(x),
        GgufValue::I8(x) => json!(x),
        GgufValue::U16(x) => json!(x),
        GgufValue::I16(x) => json!(x),
        GgufValue::U32(x) => json!(x),
        GgufValue::I32(x) => json!(x),
        GgufValue::U64(x) => json!(x),
        GgufValue::I64(x) => json!(x),
        GgufValue::F32(x) => json!(x),
        GgufValue::F64(x) => json!(x),
        GgufValue::Bool(x) => json!(x),
        GgufValue::String(s) => json!(s),
        GgufValue::Array(arr) => Value::Array(arr.iter().map(gguf_value_to_json).collect()),
    }
}

const MAX_NULL_AXES: usize = 64;
const MAX_XRAY_AXES: usize = 256;
const MAX_XRAY_TOP_K: usize = 4096;
const MAX_INTEROCEPTION_PRINCIPALS: usize = 1024;

fn principal_window_key() -> String {
    crate::auth::current_principal()
        .map(|p| p.id)
        .unwrap_or_else(|| "local".to_string())
}

/// Returns `true` when the active caller is local or holds `Role::Operator` / `Role::Admin`
/// and may mutate the shared global `steer_guard` relief state.
fn caller_can_mutate_global_guard() -> bool {
    match crate::auth::current_principal() {
        Some(p) => {
            (p.auth_method == "local" && p.id == "local")
                || p.role.can_satisfy(crate::auth::Role::Operator)
        }
        None => true,
    }
}

/// Requires `Role::Admin` for privileged `steer_guard` control actions and derives the
/// authoritative `admin_id` strictly from the authenticated principal, rejecting any
/// caller-supplied spoofing attempt when authenticated.
fn require_admin_identity(action: &str, supplied_admin_id: Option<&str>) -> Result<String> {
    match crate::auth::current_principal() {
        Some(p) => {
            if !p.role.can_satisfy(crate::auth::Role::Admin) {
                return Err(forbidden(format!(
                    "steer_guard ({action}) requires role admin, but {} has role {}",
                    p.name, p.role
                )));
            }
            let is_local = p.auth_method == "local" && p.id == "local";
            if let Some(supplied) = supplied_admin_id.map(str::trim).filter(|s| !s.is_empty()) {
                if !is_local && supplied != p.id && supplied != p.name {
                    return Err(forbidden(format!(
                        "steer_guard ({action}): caller-supplied admin_id {supplied:?} does not match authenticated principal {} ({})",
                        p.name, p.id
                    )));
                }
            }
            if is_local {
                Ok("local".to_string())
            } else {
                Ok(format!("{} ({})", p.name, p.id))
            }
        }
        None => Ok("local".to_string()),
    }
}

fn guard_status_json(ctx: &Ctx, guard: &SteeringGuard, now: DateTime<Utc>) -> Value {
    let active_lease = guard.active_lease_at(now).cloned();
    let mask = guard.active_layer_mask_at(now).to_vec();
    let effective_alpha = guard.effective_alpha_at(now);
    let armed = guard.is_armed_at(now);
    json!({
        "steering_mutation_enabled": guard.steering_mutation_enabled,
        "session_latched_tier4": guard.session_latched_tier4,
        "steering_epoch": guard.steering_epoch(),
        "cumulative_dose": guard.cumulative_dose,
        "armed": armed,
        "effective_alpha": effective_alpha,
        "active_layer_mask": mask,
        "active_lease": active_lease,
        "policy": guard.policy(),
        "audit_attached": guard.is_audit_attached(),
        "audit_errors": guard.audit_errors(),
        "audit_init_error": ctx.audit_init_error,
        "last_audit_warning": guard.last_audit_warning(),
    })
}

// ============================================================================
// 1. static_xray
// ============================================================================

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ConceptAxisArg {
    name: String,
    #[serde(default)]
    positive_tokens: Vec<u32>,
    #[serde(default)]
    negative_tokens: Vec<u32>,
    #[serde(default)]
    direction: Option<Vec<f32>>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct StaticXrayArgs {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    path: Option<String>,
    axes: Vec<ConceptAxisArg>,
    #[serde(default)]
    threshold: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    n_null_axes: Option<usize>,
    #[serde(default)]
    include_routed_experts: Option<bool>,
    #[serde(default)]
    layers: Option<Vec<usize>>,
}

pub fn static_xray_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "model": {
                "type": "string",
                "description": "Library model ID or model directory to scan via in-memory weights (mutually exclusive with `path`)."
            },
            "path": {
                "type": "string",
                "description": "Local .safetensors, .safetensors.index.json, model directory, or .gguf file scanned via 0-GPU local-seek streaming (mutually exclusive with `model`)."
            },
            "axes": {
                "type": "array",
                "minItems": 1,
                "maxItems": 256,
                "description": "Concept axes to project weights onto (1..=256); each provides either explicit residual `direction` or unembedding `positive_tokens`/`negative_tokens`.",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "Concept axis label."},
                        "positive_tokens": {"type": "array", "items": {"type": "integer", "minimum": 0}, "description": "Positive contrast token IDs in unembedding space."},
                        "negative_tokens": {"type": "array", "items": {"type": "integer", "minimum": 0}, "description": "Negative contrast token IDs in unembedding space."},
                        "direction": {"type": "array", "items": {"type": "number"}, "description": "Explicit residual-stream direction vector of length d_model."}
                    },
                    "required": ["name"],
                    "additionalProperties": false
                }
            },
            "threshold": {"type": "number", "minimum": 0.0, "default": 0.15, "description": "Absolute cosine similarity threshold for hit counts and layer histograms."},
            "top_k": {"type": "integer", "minimum": 0, "maximum": 4096, "default": 32, "description": "Maximum top hits kept per unit class (shared, routers, routed; 0..=4096)."},
            "seed": {"type": "integer", "minimum": 0, "default": 20261220, "description": "Deterministic PRNG seed for the matched orthogonal random null axis."},
            "n_null_axes": {"type": "integer", "minimum": 1, "maximum": 64, "default": 32, "description": "Number of calibrated empirical null axes evaluated per concept axis signature (1..=64, default 32)."},
            "include_routed_experts": {"type": "boolean", "default": false, "description": "Also stream routed MoE expert FFN down-projections."},
            "layers": {"type": "array", "items": {"type": "integer", "minimum": 0}, "description": "Optional layer indices to scan (all layers when omitted)."}
        },
        "required": ["axes"],
        "additionalProperties": false
    })
}

pub fn static_xray(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    ctl.check()?;
    let a: StaticXrayArgs = args(a)?;
    if a.axes.is_empty() {
        return Err(bad("static_xray: `axes` must contain at least one concept axis"));
    }
    if a.axes.len() > MAX_XRAY_AXES {
        return Err(bad(format!(
            "static_xray: `axes` count ({}) exceeds maximum {MAX_XRAY_AXES}",
            a.axes.len()
        )));
    }
    let top_k = a.top_k.unwrap_or(32);
    if top_k > MAX_XRAY_TOP_K {
        return Err(bad(format!(
            "static_xray: `top_k` ({top_k}) exceeds maximum {MAX_XRAY_TOP_K}"
        )));
    }
    let n_null_axes = a.n_null_axes.unwrap_or(32);
    if n_null_axes == 0 || n_null_axes > MAX_NULL_AXES {
        return Err(bad(format!(
            "static_xray: `n_null_axes` ({n_null_axes}) must be in 1..={MAX_NULL_AXES}"
        )));
    }
    let axes: Vec<ConceptAxis> = a
        .axes
        .into_iter()
        .map(|ax| ConceptAxis {
            name: ax.name,
            positive_tokens: ax.positive_tokens,
            negative_tokens: ax.negative_tokens,
            direction: ax.direction,
        })
        .collect();
    let spec = XraySpec {
        axes,
        threshold: a.threshold.unwrap_or(0.15),
        top_k,
        seed: a.seed.unwrap_or(20261220),
        n_null_axes,
        include_routed_experts: a.include_routed_experts.unwrap_or(false),
        layers: a.layers,
    };

    ctl.check()?;
    match (a.model, a.path) {
        (Some(_), Some(_)) => Err(bad("static_xray: give `model` or `path`, not both")),
        (None, None) => Err(bad("static_xray: give either `model` or `path`")),
        (Some(model_ref), None) => {
            let (entry, m) = ctx.model(&model_ref)?;
            ctl.check()?;
            let report = scan_model_xray_with_cancel(&m, &spec, &ctl.cancel).map_err(|e| {
                if ctl.cancelled() {
                    anyhow::Error::new(Cancelled)
                } else {
                    bad(format!("{e:#}"))
                }
            })?;
            ctl.check()?;
            Ok(ctx.finish(
                "static_xray",
                json!({
                    "source": "model",
                    "model": entry.id,
                    "report": report,
                }),
                &[&entry],
            ))
        }
        (None, Some(path_str)) => {
            let p = crate::registry::expand_home(path_str.trim());
            let is_gguf = p
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case("gguf"))
                .unwrap_or(false);
            ctl.check()?;
            let report = if is_gguf {
                scan_gguf_xray_with_cancel(&p, &spec, &ctl.cancel)
            } else {
                scan_safetensors_xray_with_cancel(&p, &spec, &ctl.cancel)
            }
            .map_err(|e| {
                if ctl.cancelled() {
                    anyhow::Error::new(Cancelled)
                } else {
                    bad(format!("{e:#}"))
                }
            })?;
            ctl.check()?;
            Ok(ctx.finish(
                "static_xray",
                json!({
                    "source": if is_gguf { "gguf" } else { "safetensors" },
                    "path": p.display().to_string(),
                    "report": report,
                }),
                &[],
            ))
        }
    }
}

// ============================================================================
// 2. tuned_lens
// ============================================================================

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ConceptDirArg {
    name: String,
    vector: Vec<f32>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct TunedLensArgs {
    model: String,
    mode: String,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    tokens: Option<Vec<u32>>,
    #[serde(default)]
    train_texts: Option<Vec<String>>,
    #[serde(default)]
    train_tokens: Option<Vec<Vec<u32>>>,
    #[serde(default)]
    concepts: Option<Vec<ConceptDirArg>>,
    #[serde(default)]
    orthonormalize: Option<bool>,
    #[serde(default)]
    cosine_normalize: Option<bool>,
    #[serde(default)]
    layers: Option<Vec<usize>>,
    #[serde(default)]
    include_embed: Option<bool>,
    #[serde(default)]
    include_mid: Option<bool>,
    #[serde(default)]
    positions: Option<Vec<usize>>,
    #[serde(default)]
    k: Option<usize>,
    #[serde(default)]
    rank: Option<usize>,
    #[serde(default)]
    ridge_lambda: Option<f32>,
    #[serde(default)]
    skip_first_n_positions: Option<usize>,
    #[serde(default)]
    min_unique_targets: Option<usize>,
    #[serde(default)]
    max_dominant_target_share: Option<f32>,
    #[serde(default)]
    strict_filter: Option<bool>,
    #[serde(default)]
    quant: Option<String>,
    #[serde(default)]
    top_k: Option<usize>,
}

pub fn tuned_lens_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "model": {"type": "string", "description": "Model ID or model directory to probe."},
            "mode": {"type": "string", "enum": ["diagnose", "fit_and_eval", "depth_projection"], "description": "\"diagnose\": raw logit lens + honest basis-rotation KL guard; \"fit_and_eval\": fit mid-generation Tuned Lens translators and compare raw vs tuned; \"depth_projection\": LM-head-free multi-depth concept projection with suppression_gap."},
            "text": {"type": "string", "description": "Evaluation text tokenized with a leading BOS token (mutually exclusive with `tokens`)."},
            "tokens": {"type": "array", "items": {"type": "integer", "minimum": 0}, "description": "Evaluation token IDs (mutually exclusive with `text`)."},
            "train_texts": {"type": "array", "items": {"type": "string"}, "description": "Training texts for `mode = \"fit_and_eval\"`."},
            "train_tokens": {"type": "array", "items": {"type": "array", "items": {"type": "integer", "minimum": 0}}, "description": "Training token-ID sequences for `mode = \"fit_and_eval\"`."},
            "concepts": {
                "type": "array",
                "description": "Named residual-space concept directions for `mode = \"depth_projection\"`.",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "Concept label."},
                        "vector": {"type": "array", "items": {"type": "number"}, "description": "Residual direction vector of length d_model."}
                    },
                    "required": ["name", "vector"],
                    "additionalProperties": false
                }
            },
            "orthonormalize": {"type": "boolean", "default": false, "description": "Gram-Schmidt orthonormalize `concepts` in `depth_projection` mode."},
            "cosine_normalize": {"type": "boolean", "default": true, "description": "Normalize residual vectors before concept projection in `depth_projection` mode."},
            "layers": {"type": "array", "items": {"type": "integer", "minimum": 0}, "description": "Optional layer subset for `depth_projection` mode."},
            "include_embed": {"type": "boolean", "default": false, "description": "Include `embed` prior to layer 0 in `depth_projection` mode."},
            "include_mid": {"type": "boolean", "default": false, "description": "Include `resid_mid.L` sites in `diagnose` and `fit_and_eval` modes."},
            "positions": {"type": "array", "items": {"type": "integer", "minimum": 0}, "description": "Optional token positions to evaluate (all positions when omitted)."},
            "k": {"type": "integer", "minimum": 1, "default": 5, "description": "Top-k tokens (or top-k concepts) retained per depth."},
            "rank": {"type": "integer", "minimum": 0, "default": 32, "description": "Low-rank affine bottleneck `r` for `fit_and_eval`."},
            "ridge_lambda": {"type": "number", "minimum": 0.0, "default": 0.01, "description": "L2 ridge regularization strength for `fit_and_eval`."},
            "skip_first_n_positions": {"type": "integer", "minimum": 0, "default": 1, "description": "Leading positions excluded by MidGenFilter to prevent turn-boundary collapse."},
            "min_unique_targets": {"type": "integer", "minimum": 1, "default": 4, "description": "Minimum distinct target tokens required by MidGenFilter."},
            "max_dominant_target_share": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.65, "description": "Maximum allowed frequency share of a single target token in MidGenFilter."},
            "strict_filter": {"type": "boolean", "default": true, "description": "Fail closed when MidGenFilter detects target collapse."},
            "quant": {"type": "string", "enum": ["fp32", "n64"], "default": "fp32", "description": "Quantization plan (\"fp32\" or \"n64\")."},
            "top_k": {"type": "integer", "minimum": 1, "description": "Optional MoE active expert top-k override."}
        },
        "required": ["model", "mode"],
        "additionalProperties": false
    })
}

pub fn tuned_lens(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let a: TunedLensArgs = args(a)?;
    let (entry, m) = ctx.model(&a.model)?;
    let _hold = ctx.hold_sessions(&m, 0, 1, &format!("tuned_lens on {}", entry.id))?;

    let eval_tokens = match (a.text, a.tokens) {
        (Some(_), Some(_)) => return Err(bad("tuned_lens: give `text` or `tokens`, not both")),
        (None, None) => return Err(bad("tuned_lens: give either `text` or `tokens`")),
        (Some(t), None) => ctx.tok.encode(&t, true, false),
        (None, Some(toks)) => toks,
    };

    let quant_mode = match a.quant.as_deref() {
        None => QuantMode::FP32,
        Some(s) => parse_quant(Some(s))?,
    };
    let common = Common { quant: QuantPlan::from(quant_mode), top_k: a.top_k };
    let k = a.k.unwrap_or(5);
    let mut progress = |p: Progress| {
        ctl.set_total(p.total);
        ctl.progress(p.done, &p.label);
    };

    match a.mode.as_str() {
        "diagnose" => {
            let spec = LensSpec {
                tokens: eval_tokens,
                common,
                positions: a.positions,
                k,
                include_mid: a.include_mid.unwrap_or(false),
            };
            let cap_bytes = super::interp_ops::lens_capture_bytes(&m, &spec);
            let _captures = ctx.hold_captures(
                &format!("tuned_lens diagnose captures on {}", entry.id),
                cap_bytes,
            )?;
            let report = trace_err(crate::trace::lens::run(&m, &spec, &ctl.cancel, &mut progress))?;
            let diagnostic = diagnose_raw_lens(&report);
            Ok(ctx.finish(
                "tuned_lens",
                json!({
                    "mode": "diagnose",
                    "model": entry.id,
                    "report": report,
                    "diagnostic": diagnostic,
                }),
                &[&entry],
            ))
        }
        "fit_and_eval" => {
            let mut train_seqs: Vec<Vec<u32>> = Vec::new();
            if let Some(texts) = a.train_texts {
                train_seqs.extend(texts.iter().map(|t| ctx.tok.encode(t, true, false)));
            }
            if let Some(tok_seqs) = a.train_tokens {
                train_seqs.extend(tok_seqs);
            }
            if train_seqs.is_empty() {
                return Err(bad(
                    "tuned_lens (fit_and_eval): provide `train_texts` and/or `train_tokens`",
                ));
            }
            let include_mid = a.include_mid.unwrap_or(false);
            let filter = MidGenFilter {
                skip_first_n_positions: a.skip_first_n_positions.unwrap_or(1),
                min_unique_targets: a.min_unique_targets.unwrap_or(4),
                max_dominant_target_share: a.max_dominant_target_share.unwrap_or(0.65),
                strict: a.strict_filter.unwrap_or(true),
                ..MidGenFilter::default()
            };
            let fit_cfg = TunedLensFitConfig {
                common: common.clone(),
                rank: a.rank.unwrap_or(32),
                ridge_lambda: a.ridge_lambda.unwrap_or(1e-2),
                include_mid,
                filter,
            };
            let n_sites = crate::trace::lens::lens_sites(&m, include_mid).len() as u64;
            let dim = m.cfg.dim as u64;
            let max_seq_len = train_seqs.iter().map(Vec::len).max().unwrap_or(0) as u64;
            let total_train_tokens: u64 = train_seqs.iter().map(|s| s.len() as u64).sum();
            let fit_capture_bytes = max_seq_len
                .saturating_mul(n_sites)
                .saturating_mul(dim)
                .saturating_mul(4)
                .saturating_add(
                    total_train_tokens
                        .saturating_mul(n_sites.saturating_add(1))
                        .saturating_mul(dim)
                        .saturating_mul(4),
                );
            let tl_model = {
                let _fit_captures = ctx.hold_captures(
                    &format!("tuned_lens fit captures on {}", entry.id),
                    fit_capture_bytes,
                )?;
                trace_err(fit_tuned_lens(&m, &train_seqs, &fit_cfg, &ctl.cancel, &mut progress))?
            };
            let eval_spec = LensSpec {
                tokens: eval_tokens,
                common,
                positions: a.positions,
                k,
                include_mid,
            };
            let eval_capture_bytes = super::interp_ops::lens_capture_bytes(&m, &eval_spec);
            let _eval_captures = ctx.hold_captures(
                &format!("tuned_lens eval captures on {}", entry.id),
                eval_capture_bytes,
            )?;
            let report =
                trace_err(run_tuned_lens(&m, &tl_model, &eval_spec, &ctl.cancel, &mut progress))?;
            let translator_layers: Vec<Value> = tl_model
                .layers
                .iter()
                .map(|l| {
                    let mut obj = json!({
                        "site": l.site,
                        "layer_index": l.layer_index,
                        "rank": l.rank,
                        "train_mse_raw": l.train_mse_raw,
                        "train_mse_tuned": l.train_mse_tuned,
                        "val_mse_raw": l.val_mse_raw,
                        "val_mse_tuned": l.val_mse_tuned,
                        "selected_ridge_lambda": l.selected_ridge_lambda,
                        "overfit_warning": l.overfit_warning,
                        "warnings": l.warnings,
                        "n_samples": l.n_samples,
                    });
                    if let Ok(Value::Object(raw_map)) = serde_json::to_value(l) {
                        for extra_key in ["val_kl_raw", "val_kl_tuned"] {
                            if let Some(v) = raw_map.get(extra_key) {
                                obj[extra_key] = v.clone();
                            }
                        }
                    }
                    obj
                })
                .collect();
            let selected_ridge_lambda: BTreeMap<String, f32> = tl_model
                .layers
                .iter()
                .filter_map(|l| l.selected_ridge_lambda.map(|lam| (l.site.clone(), lam)))
                .collect();
            let mut combined_warnings = tl_model.warnings.clone();
            for w in &report.warnings {
                if !combined_warnings.contains(w) {
                    combined_warnings.push(w.clone());
                }
            }
            let mut payload = json!({
                "mode": "fit_and_eval",
                "model": entry.id,
                "filter_report": tl_model.filter_report,
                "val_mse_raw": tl_model.val_mse_raw,
                "val_mse_tuned": tl_model.val_mse_tuned,
                "selected_ridge_lambda": selected_ridge_lambda,
                "overfit_warning": tl_model.overfit_warning,
                "train_eval_overlap": report.train_eval_overlap,
                "warnings": combined_warnings,
                "translator_layers": translator_layers,
                "report": report,
            });
            if let Ok(Value::Object(model_map)) = serde_json::to_value(&tl_model) {
                for extra_key in ["val_kl_raw", "val_kl_tuned"] {
                    if let Some(v) = model_map.get(extra_key) {
                        payload[extra_key] = v.clone();
                    }
                }
            }
            Ok(ctx.finish("tuned_lens", payload, &[&entry]))
        }
        "depth_projection" => {
            let concepts = a.concepts.ok_or_else(|| {
                bad("tuned_lens (depth_projection): `concepts` array is required")
            })?;
            let raw: Vec<(String, Vec<f32>)> =
                concepts.into_iter().map(|c| (c.name, c.vector)).collect();
            let basis = if a.orthonormalize.unwrap_or(false) {
                trace_err(ConceptBasis::orthonormal(m.cfg.dim, raw))?
            } else {
                trace_err(ConceptBasis::new(m.cfg.dim, raw))?
            };
            let dp_spec = DepthProjectionSpec {
                tokens: eval_tokens,
                common,
                positions: a.positions,
                layers: a.layers,
                include_embed: a.include_embed.unwrap_or(false),
                top_k_concepts: k,
                cosine_normalize: a.cosine_normalize.unwrap_or(true),
            };
            let n_layers_selected = match &dp_spec.layers {
                Some(ls) => ls.iter().filter(|&&l| l < m.cfg.n_layers).count(),
                None => m.cfg.n_layers,
            };
            let n_sites = usize::from(dp_spec.include_embed) + n_layers_selected;
            let dp_capture_bytes = (dp_spec.tokens.len() as u64)
                .saturating_mul(n_sites as u64)
                .saturating_mul(m.cfg.dim as u64)
                .saturating_mul(4);
            let _captures = ctx.hold_captures(
                &format!("tuned_lens depth_projection captures on {}", entry.id),
                dp_capture_bytes,
            )?;
            let report =
                trace_err(run_depth_projection(&m, &basis, &dp_spec, &ctl.cancel, &mut progress))?;
            Ok(ctx.finish(
                "tuned_lens",
                json!({
                    "mode": "depth_projection",
                    "model": entry.id,
                    "basis_orthogonalized": basis.orthogonalized,
                    "max_abs_off_diagonal_cosine": basis.max_abs_off_diagonal_cosine(),
                    "report": report,
                }),
                &[&entry],
            ))
        }
        other => Err(bad(format!(
            "tuned_lens: unknown mode {other:?} (expected \"diagnose\", \"fit_and_eval\", or \"depth_projection\")"
        ))),
    }
}

// ============================================================================
// 3. steer_controls
// ============================================================================

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SteerControlsArgs {
    action: String,
    #[serde(default)]
    samples: Option<Vec<ContrastiveSample>>,
    #[serde(default)]
    val_fraction: Option<f64>,
    #[serde(default)]
    n_perm: Option<usize>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    denoise_components: Option<usize>,
    #[serde(default)]
    alpha_p_value: Option<f64>,
    #[serde(default)]
    min_lodo_auroc: Option<f64>,
    #[serde(default)]
    target: Option<Vec<f32>>,
    #[serde(default)]
    subspace_basis: Option<Vec<Vec<f32>>>,
    #[serde(default)]
    target_layers: Option<BTreeMap<usize, Vec<f32>>>,
    #[serde(default)]
    null_layers: Option<BTreeMap<usize, Vec<f32>>>,
    #[serde(default)]
    points: Option<Vec<DosePoint>>,
    #[serde(default)]
    criteria: Option<DoseCoherenceCriteria>,
    #[serde(default)]
    out_dir: Option<String>,
    #[serde(default)]
    label: Option<String>,
    #[serde(default)]
    model_hint: Option<String>,
    #[serde(default)]
    calibrated_dose: Option<f32>,
    /// Step radii `rho = ||alpha * v|| / ||h||` for `curvature_audit`.
    #[serde(default)]
    rhos: Option<Vec<f64>>,
    /// Optional cosine alignment `cos(h, v)` for narrow-model general-angle damping.
    #[serde(default)]
    cos_theta: Option<f64>,
    /// Baseline margins `m(0)` for symmetric Odd/Even decomposition (`curvature_audit`).
    #[serde(default)]
    margins_zero: Option<Vec<f64>>,
    /// Positive-step margins `m(+v)` for `curvature_audit`.
    #[serde(default)]
    margins_pos: Option<Vec<f64>>,
    /// Negative-step margins `m(-v)` for `curvature_audit`.
    #[serde(default)]
    margins_neg: Option<Vec<f64>>,
    /// Calibration baseline margins for frozen scalar output-bias control (`curvature_audit`).
    #[serde(default)]
    cal_base: Option<Vec<f64>>,
    /// Calibration steered margins for frozen scalar output-bias control (`curvature_audit`).
    #[serde(default)]
    cal_steer: Option<Vec<f64>>,
    /// Held-out baseline margins for frozen scalar output-bias control (`curvature_audit`).
    #[serde(default)]
    eval_base: Option<Vec<f64>>,
    /// Held-out steered margins for frozen scalar output-bias control (`curvature_audit`).
    #[serde(default)]
    eval_steer: Option<Vec<f64>>,
}

pub fn steer_controls_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["evaluate", "orthogonal_null", "dose_curve", "export_gguf_pair", "curvature_audit"],
                "description": "Control operation: paired diff-in-means + LODO + permutation null (`evaluate`), matched orthogonal null synthesis (`orthogonal_null`), relative-norm dose-coherence window analysis (`dose_curve`), calibrated GGUF v3 target+null export (`export_gguf_pair`), or zero-autograd spherical RMSNorm damping + Odd/Even + frozen output-bias control (`curvature_audit`)."
            },
            "samples": {
                "type": "array",
                "description": "Contrastive activation samples (`{scenario_id, domain, positive, activation}`) for `evaluate`.",
                "items": {"type": "object"}
            },
            "val_fraction": {"type": "number", "minimum": 0.01, "maximum": 0.99, "default": 0.25, "description": "Scenario-disjoint validation fraction for `evaluate`."},
            "n_perm": {"type": "integer", "minimum": 1, "maximum": 10000, "default": 1000, "description": "Shuffled-label permutation count `B` for `evaluate` (1..=10000)."},
            "seed": {"type": "integer", "minimum": 0, "description": "Deterministic PRNG seed for splits, permutations, and orthogonal null synthesis."},
            "denoise_components": {"type": "integer", "minimum": 0, "maximum": 64, "default": 0, "description": "Number of neutral-activation PCA nuisance components to project out (0..=64)."},
            "alpha_p_value": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.01, "description": "Empirical p-value significance gate for `evaluate`."},
            "min_lodo_auroc": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.65, "description": "Minimum macro LODO AUROC required by the skeptical gate."},
            "target": {"type": "array", "items": {"type": "number"}, "description": "Target vector `[d_model]` for single-vector `orthogonal_null`."},
            "subspace_basis": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": "Optional nuisance basis vectors orthogonalized alongside `target`."},
            "target_layers": {"type": "object", "description": "Per-layer map `{layer_idx: [f32; dim]}` for multi-layer `orthogonal_null` or `export_gguf_pair`."},
            "null_layers": {"type": "object", "description": "Optional precomputed orthogonal null layer map for `export_gguf_pair` (auto-synthesized if omitted)."},
            "points": {"type": "array", "items": {"type": "object"}, "description": "Paired relative-norm `DosePoint` measurements for `dose_curve`."},
            "criteria": {"type": "object", "description": "Optional `DoseCoherenceCriteria` thresholds for `dose_curve`."},
            "out_dir": {"type": "string", "description": "Output directory for calibrated GGUF v3 target+null pair (`export_gguf_pair`)."},
            "label": {"type": "string", "description": "Semantic steering axis label for `export_gguf_pair`."},
            "model_hint": {"type": "string", "default": "generic", "description": "Model architecture hint written into `controlvector.model_hint`."},
            "calibrated_dose": {"type": "number", "default": 0.1, "description": "Calibrated relative steering dose written into GGUF metadata."},
            "rhos": {"type": "array", "items": {"type": "number"}, "description": "Dimensionless step radii `rho = ||alpha * v|| / ||h||` for spherical RMSNorm damping (`curvature_audit`)."},
            "cos_theta": {"type": "number", "minimum": -1.0, "maximum": 1.0, "default": 0.0, "description": "Optional alignment `cos(h, v)` for general-angle spherical damping on narrow models (`curvature_audit`)."},
            "margins_zero": {"type": "array", "items": {"type": "number"}, "description": "Baseline margins `m(0)` for symmetric Odd/Even decomposition (`curvature_audit`)."},
            "margins_pos": {"type": "array", "items": {"type": "number"}, "description": "Positive-step margins `m(+v)` for symmetric Odd/Even decomposition (`curvature_audit`)."},
            "margins_neg": {"type": "array", "items": {"type": "number"}, "description": "Negative-step margins `m(-v)` for symmetric Odd/Even decomposition (`curvature_audit`)."},
            "cal_base": {"type": "array", "items": {"type": "number"}, "description": "Calibration baseline margins for frozen scalar output-bias control (`curvature_audit`)."},
            "cal_steer": {"type": "array", "items": {"type": "number"}, "description": "Calibration steered margins for frozen scalar output-bias control (`curvature_audit`)."},
            "eval_base": {"type": "array", "items": {"type": "number"}, "description": "Held-out baseline margins for frozen scalar output-bias control (`curvature_audit`)."},
            "eval_steer": {"type": "array", "items": {"type": "number"}, "description": "Held-out steered margins for frozen scalar output-bias control (`curvature_audit`)."}
        },
        "required": ["action"],
        "additionalProperties": false
    })
}

pub fn steer_controls(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    ctl.check()?;
    let a: SteerControlsArgs = args(a)?;
    let seed = a.seed.unwrap_or(DEFAULT_SEED);

    match a.action.as_str() {
        "evaluate" => {
            let samples = a
                .samples
                .ok_or_else(|| bad("steer_controls (evaluate): `samples` array is required"))?;
            let n_perm = a.n_perm.unwrap_or(DEFAULT_PERMUTATIONS);
            if n_perm == 0 || n_perm > MAX_PERMUTATIONS {
                return Err(bad(format!(
                    "steer_controls (evaluate): `n_perm` ({n_perm}) must be in 1..={MAX_PERMUTATIONS}"
                )));
            }
            let denoise_components = a.denoise_components.unwrap_or(0);
            if denoise_components > MAX_DENOISE_COMPONENTS {
                return Err(bad(format!(
                    "steer_controls (evaluate): `denoise_components` ({denoise_components}) exceeds maximum {MAX_DENOISE_COMPONENTS}"
                )));
            }
            ctl.check()?;
            let paired =
                paired_difference_in_means(&samples).map_err(|e| bad(format!("{e:#}")))?;
            ctl.check()?;
            let denoise = if denoise_components > 0 {
                let neutrals: Vec<Vec<f32>> = samples
                    .iter()
                    .filter(|s| !s.positive)
                    .map(|s| s.activation.clone())
                    .collect();
                Some(
                    neutral_pca_denoise(&paired.direction, &neutrals, denoise_components)
                        .map_err(|e| bad(format!("{e:#}")))?,
                )
            } else {
                None
            };
            ctl.check()?;
            let cfg = SkepticalConfig {
                val_fraction: a.val_fraction.unwrap_or(0.25),
                n_perm,
                seed,
                denoise_components,
                alpha_p_value: a.alpha_p_value.unwrap_or(0.01),
                min_lodo_auroc: a.min_lodo_auroc.unwrap_or(0.65),
            };
            let skeptical =
                evaluate_probe_controls(&samples, &cfg).map_err(|e| bad(format!("{e:#}")))?;
            ctl.check()?;
            Ok(ctx.finish(
                "steer_controls",
                json!({
                    "action": "evaluate",
                    "paired_direction": paired,
                    "denoise": denoise,
                    "skeptical_report": skeptical,
                }),
                &[],
            ))
        }
        "orthogonal_null" => {
            ctl.check()?;
            match (a.target, a.target_layers) {
                (Some(_), Some(_)) => {
                    Err(bad("steer_controls (orthogonal_null): give `target` or `target_layers`, not both"))
                }
                (None, None) => {
                    Err(bad("steer_controls (orthogonal_null): give `target` or `target_layers`"))
                }
                (Some(target), None) => {
                    let basis = a.subspace_basis.unwrap_or_default();
                    let null_vec = matched_orthogonal_null(&target, &basis, seed)
                        .map_err(|e| bad(format!("{e:#}")))?;
                    let cos = cosine_similarity(&target, &null_vec);
                    Ok(ctx.finish(
                        "steer_controls",
                        json!({
                            "action": "orthogonal_null",
                            "seed": seed,
                            "null_vector": null_vec,
                            "cosine_to_target": cos,
                        }),
                        &[],
                    ))
                }
                (None, Some(target_layers)) => {
                    let null_layers = matched_orthogonal_null_layers(&target_layers, None, seed)
                        .map_err(|e| bad(format!("{e:#}")))?;
                    let max_abs_cosine = target_layers
                        .iter()
                        .filter_map(|(l, t)| null_layers.get(l).map(|n| cosine_similarity(t, n).abs()))
                        .fold(0.0f64, f64::max);
                    Ok(ctx.finish(
                        "steer_controls",
                        json!({
                            "action": "orthogonal_null",
                            "seed": seed,
                            "null_layers": null_layers,
                            "max_abs_cosine": max_abs_cosine,
                        }),
                        &[],
                    ))
                }
            }
        }
        "dose_curve" => {
            ctl.check()?;
            let points = a
                .points
                .ok_or_else(|| bad("steer_controls (dose_curve): `points` array is required"))?;
            let report = summarize_dose_curve(&points, a.criteria.as_ref())
                .map_err(|e| bad(format!("{e:#}")))?;
            Ok(ctx.finish(
                "steer_controls",
                json!({
                    "action": "dose_curve",
                    "report": report,
                }),
                &[],
            ))
        }
        "export_gguf_pair" => {
            ctl.check()?;
            let out_dir_str = a
                .out_dir
                .ok_or_else(|| bad("steer_controls (export_gguf_pair): `out_dir` is required"))?;
            let label = a
                .label
                .ok_or_else(|| bad("steer_controls (export_gguf_pair): `label` is required"))?;
            let target_layers = a.target_layers.ok_or_else(|| {
                bad("steer_controls (export_gguf_pair): `target_layers` map is required")
            })?;
            ctl.check()?;
            let null_layers = match a.null_layers {
                Some(nl) => nl,
                None => matched_orthogonal_null_layers(&target_layers, None, seed)
                    .map_err(|e| bad(format!("{e:#}")))?,
            };
            ctl.check()?;
            let out_dir = crate::registry::expand_home(out_dir_str.trim());
            let model_hint = a.model_hint.unwrap_or_else(|| "generic".to_string());
            let calibrated_dose = a.calibrated_dose.unwrap_or(0.1);
            let exported = export_calibrated_pair(
                &out_dir,
                &label,
                &model_hint,
                calibrated_dose,
                &target_layers,
                &null_layers,
            )
            .map_err(|e| bad(format!("{e:#}")))?;
            Ok(ctx.finish(
                "steer_controls",
                json!({
                    "action": "export_gguf_pair",
                    "out_dir": out_dir.display().to_string(),
                    "exported": exported,
                }),
                &[],
            ))
        }
        "curvature_audit" => {
            ctl.check()?;
            let cos_theta = a.cos_theta.unwrap_or(0.0);
            let damping = a.rhos.map(|rhos| {
                rhos.into_iter()
                    .map(|rho| {
                        json!({
                            "rho": rho,
                            "gamma_perp": crate::steer::controls::analytic_rmsnorm_damping_perp(rho),
                            "gamma_general": crate::steer::controls::analytic_rmsnorm_damping_general(rho, cos_theta),
                        })
                    })
                    .collect::<Vec<_>>()
            });
            let odd_even = match (a.margins_zero, a.margins_pos, a.margins_neg) {
                (Some(z), Some(p), Some(n)) => Some(
                    crate::steer::controls::decompose_odd_even_margins(&z, &p, &n)
                        .map_err(|e| bad(format!("steer_controls (curvature_audit): {e:#}")))?,
                ),
                (None, None, None) => None,
                _ => {
                    return Err(bad(
                        "steer_controls (curvature_audit): provide all of `margins_zero`, `margins_pos`, and `margins_neg`",
                    ));
                }
            };
            let frozen_bias = match (a.cal_base, a.cal_steer, a.eval_base, a.eval_steer) {
                (Some(cb), Some(cs), Some(eb), Some(es)) => Some(
                    crate::steer::controls::evaluate_frozen_output_bias_control(&cb, &cs, &eb, &es)
                        .map_err(|e| bad(format!("steer_controls (curvature_audit): {e:#}")))?,
                ),
                (None, None, None, None) => None,
                _ => {
                    return Err(bad(
                        "steer_controls (curvature_audit): provide all of `cal_base`, `cal_steer`, `eval_base`, and `eval_steer`",
                    ));
                }
            };
            if damping.is_none() && odd_even.is_none() && frozen_bias.is_none() {
                return Err(bad(
                    "steer_controls (curvature_audit): provide at least one of `rhos`, (`margins_zero`/`margins_pos`/`margins_neg`), or (`cal_base`/`cal_steer`/`eval_base`/`eval_steer`)",
                ));
            }
            Ok(ctx.finish(
                "steer_controls",
                json!({
                    "action": "curvature_audit",
                    "cos_theta": cos_theta,
                    "damping": damping,
                    "odd_even": odd_even,
                    "frozen_bias_control": frozen_bias,
                }),
                &[],
            ))
        }
        other => Err(bad(format!(
            "steer_controls: unknown action {other:?} (expected \"evaluate\", \"orthogonal_null\", \"dose_curve\", \"export_gguf_pair\", or \"curvature_audit\")"
        ))),
    }
}

// ============================================================================
// 4. steer_guard
// ============================================================================

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SteerGuardArgs {
    action: String,
    #[serde(default)]
    label: Option<String>,
    #[serde(default)]
    layer_mask: Option<Vec<usize>>,
    #[serde(default)]
    alpha: Option<f64>,
    #[serde(default)]
    rel_norm: Option<f64>,
    #[serde(default)]
    vector_l2: Option<f64>,
    #[serde(default)]
    residual_l2: Option<f64>,
    #[serde(default)]
    consent_opt_in: Option<bool>,
    #[serde(default)]
    offline_eval: Option<bool>,
    #[serde(default)]
    ttl_secs: Option<u64>,
    #[serde(default)]
    single_turn: Option<bool>,
    #[serde(default)]
    reason: Option<String>,
    #[serde(default)]
    expected_epoch: Option<u64>,
    #[serde(default)]
    token_id: Option<u32>,
    #[serde(default)]
    turbulence: Option<f64>,
    #[serde(default)]
    suppression_gap: Option<f64>,
    #[serde(default)]
    entropy_bits: Option<f64>,
    #[serde(default)]
    residual_norm: Option<f64>,
    #[serde(default)]
    projections: Option<BTreeMap<String, f64>>,
    #[serde(default)]
    admin_id: Option<String>,
    #[serde(default)]
    enabled: Option<bool>,
    #[serde(default)]
    path: Option<String>,
}

pub fn steer_guard_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": [
                    "status",
                    "engage",
                    "step_down",
                    "disarm",
                    "observe_token",
                    "end_turn",
                    "admin_reset_tier4",
                    "set_mutation_enabled",
                    "verify_audit"
                ],
                "description": "Stateful steering guard action."
            },
            "label": {"type": "string", "description": "Intervention label for `engage`."},
            "layer_mask": {"type": "array", "items": {"type": "integer", "minimum": 0}, "description": "Sparse non-contiguous layer indices for `engage`."},
            "alpha": {"type": "number", "description": "Signed steering multiplier `alpha` for `engage`."},
            "rel_norm": {"type": "number", "minimum": 0.0, "description": "Relative perturbation norm `||alpha * v|| / ||h_l||` for `engage` (or supply `vector_l2` + `residual_l2`)."},
            "vector_l2": {"type": "number", "minimum": 0.0, "description": "Vector L2 norm used with `residual_l2` when `rel_norm` is omitted."},
            "residual_l2": {"type": "number", "description": "Residual L2 norm (> 0) used with `vector_l2` when `rel_norm` is omitted."},
            "consent_opt_in": {"type": "boolean", "default": false, "description": "Explicit interactive opt-in consent flag for `engage`."},
            "offline_eval": {"type": "boolean", "default": false, "description": "Offline evaluation mode flag for `engage`."},
            "ttl_secs": {"type": "integer", "minimum": 1, "default": 60, "description": "Bounded lease TTL in seconds for `engage`."},
            "single_turn": {"type": "boolean", "default": true, "description": "Auto-disarm lease at turn end."},
            "reason": {"type": "string", "description": "Audit reason string for state transitions."},
            "expected_epoch": {"type": "integer", "minimum": 0, "description": "Optional CAS precondition checked against `steering_epoch` on `engage`."},
            "token_id": {"type": "integer", "minimum": 0, "description": "Generated token ID for `observe_token`."},
            "turbulence": {"type": "number", "description": "Per-token turbulence metric for `observe_token`."},
            "suppression_gap": {"type": "number", "description": "Per-token suppression gap metric for `observe_token`."},
            "entropy_bits": {"type": "number", "default": 0.0, "description": "Per-token Shannon entropy (bits) recorded in interoception during `observe_token`."},
            "residual_norm": {"type": "number", "default": 1.0, "description": "Per-token residual L2 norm recorded in interoception during `observe_token`."},
            "projections": {"type": "object", "description": "Optional map of custom probe projection scalars recorded during `observe_token`."},
            "admin_id": {"type": "string", "description": "Optional admin identifier (derived strictly from the authenticated admin principal; caller spoofing is rejected)."},
            "enabled": {"type": "boolean", "description": "Target state for `set_mutation_enabled` kill-switch (requires admin role)."},
            "path": {"type": "string", "description": "Hash-chained JSONL audit log to verify for `verify_audit`."}
        },
        "required": ["action"],
        "additionalProperties": false
    })
}

pub fn steer_guard(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: SteerGuardArgs = args(a)?;
    let now = Utc::now();

    match a.action.as_str() {
        "status" => {
            let mut guard = ctx.steer_guard.lock().unwrap_or_else(|p| p.into_inner());
            let _ = guard.check_expiry(now);
            let status = guard_status_json(ctx, &guard, now);
            Ok(ctx.finish("steer_guard", json!({"action": "status", "status": status}), &[]))
        }
        "engage" => {
            let label = a
                .label
                .ok_or_else(|| bad("steer_guard (engage): `label` is required"))?;
            let layer_mask = a
                .layer_mask
                .ok_or_else(|| bad("steer_guard (engage): `layer_mask` is required"))?;
            let alpha = a
                .alpha
                .ok_or_else(|| bad("steer_guard (engage): `alpha` is required"))?;
            let rel_norm = match (a.rel_norm, a.vector_l2, a.residual_l2) {
                (Some(r), _, _) => r,
                (None, Some(vl2), Some(rl2)) => {
                    compute_rel_norm(alpha, vl2, rl2).map_err(|e| bad(format!("{e:#}")))?
                }
                _ => {
                    return Err(bad(
                        "steer_guard (engage): supply `rel_norm` or both `vector_l2` and `residual_l2`",
                    ));
                }
            };
            let req = EngageRequest {
                label,
                layer_mask,
                alpha,
                rel_norm,
                consent_opt_in: a.consent_opt_in.unwrap_or(false),
                offline_eval: a.offline_eval.unwrap_or(false),
                ttl_secs: a.ttl_secs.unwrap_or(60),
                single_turn: a.single_turn.unwrap_or(true),
                reason: a.reason.unwrap_or_else(|| "bus_engage".to_string()),
                expected_epoch: a.expected_epoch,
            };
            let mut guard = ctx.steer_guard.lock().unwrap_or_else(|p| p.into_inner());
            let lease = guard.engage_at(req, now).map_err(|e| bad(format!("{e:#}")))?;
            let status = guard_status_json(ctx, &guard, now);
            Ok(ctx.finish(
                "steer_guard",
                json!({
                    "action": "engage",
                    "lease": lease,
                    "status": status,
                }),
                &[],
            ))
        }
        "step_down" => {
            let reason = a.reason.unwrap_or_else(|| "manual_step_down".to_string());
            let mut guard = ctx.steer_guard.lock().unwrap_or_else(|p| p.into_inner());
            let new_alpha = guard.step_down(&reason, now).map_err(|e| bad(format!("{e:#}")))?;
            let status = guard_status_json(ctx, &guard, now);
            Ok(ctx.finish(
                "steer_guard",
                json!({
                    "action": "step_down",
                    "new_alpha": new_alpha,
                    "status": status,
                }),
                &[],
            ))
        }
        "disarm" => {
            let reason = a.reason.unwrap_or_else(|| "manual_disarm".to_string());
            let mut guard = ctx.steer_guard.lock().unwrap_or_else(|p| p.into_inner());
            guard.disarm_at(&reason, now).map_err(|e| bad(format!("{e:#}")))?;
            let audit_warning = guard.last_audit_warning().map(str::to_string);
            let status = guard_status_json(ctx, &guard, now);
            let mut payload = json!({"action": "disarm", "status": status});
            if let Some(w) = audit_warning {
                payload["audit_warning"] = json!(w);
            }
            Ok(ctx.finish("steer_guard", payload, &[]))
        }
        "observe_token" => {
            let token_id = a
                .token_id
                .ok_or_else(|| bad("steer_guard (observe_token): `token_id` is required"))?;
            let turbulence = a
                .turbulence
                .ok_or_else(|| bad("steer_guard (observe_token): `turbulence` is required"))?;
            let suppression_gap = a.suppression_gap.ok_or_else(|| {
                bad("steer_guard (observe_token): `suppression_gap` is required")
            })?;
            let entropy_bits = a.entropy_bits.unwrap_or(0.0);
            let residual_norm = a.residual_norm.unwrap_or(1.0);
            let projections = a.projections.unwrap_or_default();

            let can_mutate_global = caller_can_mutate_global_guard();
            let principal_key = principal_window_key();

            let (relief_event, status, token_index, window_tokens) = if can_mutate_global {
                let (ev, st, tok_idx) = {
                    let mut guard = ctx.steer_guard.lock().unwrap_or_else(|p| p.into_inner());
                    let mut valve = ctx.relief_valve.lock().unwrap_or_else(|p| p.into_inner());
                    let ev = guard
                        .observe_token(&mut valve, token_id, turbulence, suppression_gap, now)
                        .map_err(|e| bad(format!("{e:#}")))?;
                    let st = guard_status_json(ctx, &guard, now);
                    (ev, st, valve.tokens_seen())
                };
                let win_len = {
                    let mut map = ctx.interoception.lock().unwrap_or_else(|p| p.into_inner());
                    if !map.contains_key(&principal_key) && map.len() >= MAX_INTEROCEPTION_PRINCIPALS
                    {
                        if let Some(evict_key) = map.keys().next().cloned() {
                            map.remove(&evict_key);
                        }
                    }
                    let win = map
                        .entry(principal_key)
                        .or_insert_with(InteroceptionWindow::default);
                    win.push(TelemetrySample {
                        token_index: tok_idx,
                        token_id,
                        ts_utc: now,
                        turbulence,
                        suppression_gap,
                        entropy_bits,
                        residual_norm,
                        projections,
                    });
                    win.len()
                };
                (ev, st, tok_idx, win_len)
            } else {
                // Non-Operator/Admin callers record into their own per-principal interoception
                // window only; they cannot trip or mutate the shared global Tier-4 steer_guard.
                let (tok_idx, win_len) = {
                    let mut map = ctx.interoception.lock().unwrap_or_else(|p| p.into_inner());
                    if !map.contains_key(&principal_key) && map.len() >= MAX_INTEROCEPTION_PRINCIPALS
                    {
                        if let Some(evict_key) = map.keys().next().cloned() {
                            map.remove(&evict_key);
                        }
                    }
                    let win = map
                        .entry(principal_key)
                        .or_insert_with(InteroceptionWindow::default);
                    let tok_idx = (win.len() as u64) + 1;
                    win.push(TelemetrySample {
                        token_index: tok_idx,
                        token_id,
                        ts_utc: now,
                        turbulence,
                        suppression_gap,
                        entropy_bits,
                        residual_norm,
                        projections,
                    });
                    (tok_idx, win.len())
                };
                let advisory_ev = ReliefValve::new(ReliefConfig::default())
                    .observe_at(token_id, turbulence, suppression_gap, now);
                let st = {
                    let guard = ctx.steer_guard.lock().unwrap_or_else(|p| p.into_inner());
                    guard_status_json(ctx, &guard, now)
                };
                (advisory_ev, st, tok_idx, win_len)
            };

            let mut payload = json!({
                "action": "observe_token",
                "token_index": token_index,
                "relief_event": relief_event,
                "global_guard_applied": can_mutate_global,
                "interoception_window_tokens": window_tokens,
                "status": status,
            });
            if !can_mutate_global {
                payload["note"] = json!(
                    "telemetry recorded in caller's per-principal interoception window only; Operator or Admin role required to mutate global steer_guard state"
                );
            }
            Ok(ctx.finish("steer_guard", payload, &[]))
        }
        "end_turn" => {
            let mut guard = ctx.steer_guard.lock().unwrap_or_else(|p| p.into_inner());
            let mut valve = ctx.relief_valve.lock().unwrap_or_else(|p| p.into_inner());
            guard.end_turn(now).map_err(|e| bad(format!("{e:#}")))?;
            valve.reset_turn();
            let status = guard_status_json(ctx, &guard, now);
            Ok(ctx.finish("steer_guard", json!({"action": "end_turn", "status": status}), &[]))
        }
        "admin_reset_tier4" => {
            let admin_id = require_admin_identity("admin_reset_tier4", a.admin_id.as_deref())?;
            let reason = a
                .reason
                .ok_or_else(|| bad("steer_guard (admin_reset_tier4): `reason` is required"))?;
            let mut guard = ctx.steer_guard.lock().unwrap_or_else(|p| p.into_inner());
            guard
                .admin_reset_tier4_latch(&admin_id, &reason, now)
                .map_err(|e| bad(format!("{e:#}")))?;
            let status = guard_status_json(ctx, &guard, now);
            Ok(ctx.finish(
                "steer_guard",
                json!({
                    "action": "admin_reset_tier4",
                    "admin_id": admin_id,
                    "status": status,
                }),
                &[],
            ))
        }
        "set_mutation_enabled" => {
            let admin_id = require_admin_identity("set_mutation_enabled", a.admin_id.as_deref())?;
            let enabled = a.enabled.ok_or_else(|| {
                bad("steer_guard (set_mutation_enabled): `enabled` boolean is required")
            })?;
            let reason = a
                .reason
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| "admin_toggle".to_string());
            let mut guard = ctx.steer_guard.lock().unwrap_or_else(|p| p.into_inner());
            let audit_warning = guard
                .set_mutation_enabled_audited(enabled, &admin_id, &reason, now)
                .map_err(|e| bad(format!("{e:#}")))?;
            let status = guard_status_json(ctx, &guard, now);
            let mut payload = json!({
                "action": "set_mutation_enabled",
                "admin_id": admin_id,
                "enabled": enabled,
                "status": status,
            });
            if let Some(w) = audit_warning {
                payload["audit_warning"] = json!(w);
            }
            Ok(ctx.finish("steer_guard", payload, &[]))
        }
        "verify_audit" => {
            let path_str = a
                .path
                .ok_or_else(|| bad("steer_guard (verify_audit): `path` is required"))?;
            let p = crate::registry::expand_home(path_str.trim());
            let entries = verify_chain(&p).map_err(|e| anyhow!("{e:#}"))?;
            Ok(ctx.finish(
                "steer_guard",
                json!({
                    "action": "verify_audit",
                    "valid": true,
                    "entries": entries,
                    "path": p.display().to_string(),
                }),
                &[],
            ))
        }
        other => Err(bad(format!("steer_guard: unknown action {other:?}"))),
    }
}

// ============================================================================
// 5. interocept (Viewer read-only)
// ============================================================================

#[derive(Debug, Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct InteroceptArgs {
    #[serde(default)]
    min_window_tokens: Option<usize>,
}

pub fn interocept_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "min_window_tokens": {
                "type": "integer",
                "minimum": 1,
                "description": "Optional read-only minimum sample window threshold override for stability classification (does not mutate server state)."
            }
        },
        "additionalProperties": false
    })
}

pub fn interocept(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: InteroceptArgs = args(a)?;
    let now = Utc::now();
    let principal_key = principal_window_key();

    let mut snapshot = {
        let map = ctx.interoception.lock().unwrap_or_else(|p| p.into_inner());
        match map.get(&principal_key) {
            Some(win) => win.snapshot_at(now),
            None => InteroceptionWindow::default().snapshot_at(now),
        }
    };
    if let Some(min_w) = a.min_window_tokens {
        let min_w = min_w.max(1);
        if min_w != snapshot.min_window_tokens {
            snapshot.min_window_tokens = min_w;
            snapshot.stable_window = snapshot.window_tokens >= min_w;
            snapshot.low_sample_warning = if snapshot.stable_window {
                None
            } else if snapshot.window_tokens == 0 {
                Some(format!(
                    "LOW_SAMPLE_WARNING: 0 tokens buffered (minimum {min_w} required); no stable state available."
                ))
            } else if snapshot.window_tokens == 1 {
                Some(format!(
                    "LOW_SAMPLE_WARNING: only 1 token buffered (minimum {min_w} required); treat as unaveraged single-token noise, never as stable state."
                ))
            } else {
                Some(format!(
                    "LOW_SAMPLE_WARNING: {} tokens buffered (minimum {min_w} required); interpret conservatively against baselines.",
                    snapshot.window_tokens
                ))
            };
            for m in &mut snapshot.metrics {
                m.stable = m.stats.n >= min_w;
            }
        }
    }

    let guard_status = {
        let guard = ctx.steer_guard.lock().unwrap_or_else(|p| p.into_inner());
        guard_status_json(ctx, &guard, now)
    };

    Ok(ctx.finish(
        "interocept",
        json!({
            "principal_id": principal_key,
            "snapshot": snapshot,
            "guard_status": guard_status,
        }),
        &[],
    ))
}

// ============================================================================
// 6. flight_recorder
// ============================================================================

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct FlightRecorderArgs {
    action: String,
    #[serde(default)]
    dir: Option<String>,
    #[serde(default)]
    out_dir: Option<String>,
    #[serde(default)]
    session: Option<FlightSession>,
    #[serde(default)]
    direction: Option<String>,
    #[serde(default)]
    current_idx: Option<usize>,
    #[serde(default)]
    kind: Option<EventKind>,
    /// Incoming frames for bounded `record`.
    #[serde(default)]
    frames: Option<Vec<crate::trace::flight_recorder::NeuralFrame>>,
    /// Optional event pins for bounded `record`.
    #[serde(default)]
    events: Option<Vec<crate::trace::flight_recorder::EventPin>>,
    /// Ring-buffer summary frame capacity for `record` (default 4096).
    #[serde(default)]
    max_frames: Option<usize>,
    /// Optional session identifier for `record`.
    #[serde(default)]
    session_id: Option<String>,
    /// Optional model identifier for `record`.
    #[serde(default)]
    model_id: Option<String>,
    /// Optional quant label for `record`.
    #[serde(default)]
    quant_label: Option<String>,
    /// Optional prompt label for `record`.
    #[serde(default)]
    prompt: Option<String>,
    /// Optional count of dropped vector-cache entries for `record`.
    #[serde(default)]
    dropped_vectors: Option<usize>,
    /// Optional count of lagged bus events for `record`.
    #[serde(default)]
    bus_lagged: Option<usize>,
    /// Optional measured no-op parity discrepancy for `record`.
    #[serde(default)]
    noop_parity: Option<f64>,
}

pub fn flight_recorder_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["demo", "load", "save", "jump", "record"],
                "description": "Flight-recorder operation: synthetic demo session (`demo`), load archive directory (`load`), persist session directory (`save`), jump to next/previous event pin (`jump`), or ingest a bounded ring-buffer live capture (`record`, schema v2)."
            },
            "dir": {"type": "string", "description": "Existing flight-recorder archive directory to read (`load` or `jump`)."},
            "out_dir": {"type": "string", "description": "Output directory where `manifest.json`, `neural.jsonl`, `events.jsonl`, and optional `logit_lens_replay.jsonl` are written (`save`, or optional persistence on `record`)."},
            "session": {"type": "object", "description": "Inline `FlightSession` object (required for `save`; optional alternative to `dir` for `jump`)."},
            "direction": {"type": "string", "enum": ["next", "prev"], "default": "next", "description": "Jump direction (`next` or `prev`) for `jump`."},
            "current_idx": {"type": "integer", "minimum": 0, "default": 0, "description": "Current frame index for `jump`."},
            "kind": {"type": "string", "enum": ["steering", "relief_alarm", "tool_call", "suppression_spike", "checkpoint"], "description": "Optional event pin kind filter for `jump`."},
            "frames": {"type": "array", "items": {"type": "object"}, "description": "Incoming `NeuralFrame` records for bounded `record` (unmeasured/non-finite floats stored as `null`)."},
            "events": {"type": "array", "items": {"type": "object"}, "description": "Optional synchronized `EventPin` records for `record`."},
            "max_frames": {"type": "integer", "minimum": 1, "default": 4096, "description": "Bounded summary ring capacity for `record` (older frames are evicted and tallied in `dropped_summary`)."},
            "session_id": {"type": "string", "description": "Optional session identifier for `record`."},
            "model_id": {"type": "string", "description": "Optional model identifier for `record`."},
            "quant_label": {"type": "string", "description": "Optional quantization label for `record`."},
            "prompt": {"type": "string", "description": "Optional prompt string for `record`."},
            "dropped_vectors": {"type": "integer", "minimum": 0, "default": 0, "description": "Optional vector-cache drop count recorded in the manifest (`record`)."},
            "bus_lagged": {"type": "integer", "minimum": 0, "default": 0, "description": "Optional lagged event-bus count recorded in the manifest (`record`)."},
            "noop_parity": {"type": "number", "description": "Optional recorded no-op hook parity discrepancy (`record`)."}
        },
        "required": ["action"],
        "additionalProperties": false
    })
}

pub fn flight_recorder(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: FlightRecorderArgs = args(a)?;
    match a.action.as_str() {
        "demo" => {
            let session = FlightSession::synthetic_demo_session();
            let lens_layers = session.lens_layers();
            let duration_s = session.duration_s();
            let has_offline_lens = session.has_offline_lens();
            Ok(ctx.finish(
                "flight_recorder",
                json!({
                    "action": "demo",
                    "session": session,
                    "lens_layers": lens_layers,
                    "duration_s": duration_s,
                    "has_offline_lens": has_offline_lens,
                }),
                &[],
            ))
        }
        "load" => {
            let dir_str = a
                .dir
                .ok_or_else(|| bad("flight_recorder (load): `dir` is required"))?;
            let p = crate::registry::expand_home(dir_str.trim());
            let session = FlightSession::load_session_dir(&p).map_err(|e| bad(format!("{e:#}")))?;
            let lens_layers = session.lens_layers();
            let duration_s = session.duration_s();
            let has_offline_lens = session.has_offline_lens();
            Ok(ctx.finish(
                "flight_recorder",
                json!({
                    "action": "load",
                    "dir": p.display().to_string(),
                    "session": session,
                    "lens_layers": lens_layers,
                    "duration_s": duration_s,
                    "has_offline_lens": has_offline_lens,
                }),
                &[],
            ))
        }
        "save" => {
            let out_dir_str = a
                .out_dir
                .ok_or_else(|| bad("flight_recorder (save): `out_dir` is required"))?;
            let session = a.session.ok_or_else(|| {
                bad("flight_recorder (save): explicit `session` object is required (never silently writes synthetic demo data)")
            })?;
            let p = crate::registry::expand_home(out_dir_str.trim());
            session.write_session_dir(&p).map_err(|e| bad(format!("{e:#}")))?;
            Ok(ctx.finish(
                "flight_recorder",
                json!({
                    "action": "save",
                    "out_dir": p.display().to_string(),
                    "manifest": session.manifest,
                    "frames_written": session.frames.len(),
                    "events_written": session.events.len(),
                    "offline_lens_written": session.offline_lens.len(),
                }),
                &[],
            ))
        }
        "jump" => {
            let session = match (a.dir, a.session) {
                (Some(_), Some(_)) => {
                    return Err(bad("flight_recorder (jump): give `dir` or `session`, not both"));
                }
                (Some(dir_str), None) => {
                    let p = crate::registry::expand_home(dir_str.trim());
                    FlightSession::load_session_dir(&p).map_err(|e| bad(format!("{e:#}")))?
                }
                (None, Some(s)) => s,
                (None, None) => {
                    return Err(bad("flight_recorder (jump): give either `dir` or `session`"));
                }
            };
            let current_idx = a.current_idx.unwrap_or(0);
            let direction = a.direction.as_deref().unwrap_or("next");
            let target_idx = match direction {
                "next" => session.jump_next_event(current_idx, a.kind),
                "prev" => session.jump_prev_event(current_idx, a.kind),
                other => {
                    return Err(bad(format!(
                        "flight_recorder (jump): direction must be \"next\" or \"prev\", got {other:?}"
                    )));
                }
            };
            let frame = target_idx.and_then(|idx| session.frames.get(idx).cloned());
            let matching_events: Vec<_> = target_idx
                .map(|idx| {
                    session
                        .events
                        .iter()
                        .filter(|ev| {
                            a.kind.map(|k| ev.kind == k).unwrap_or(true)
                                && session.frame_index_for_event(ev) == idx
                        })
                        .cloned()
                        .collect()
                })
                .unwrap_or_default();
            Ok(ctx.finish(
                "flight_recorder",
                json!({
                    "action": "jump",
                    "direction": direction,
                    "current_idx": current_idx,
                    "kind": a.kind,
                    "target_idx": target_idx,
                    "frame": frame,
                    "matching_events": matching_events,
                }),
                &[],
            ))
        }
        "record" => {
            let frames = a
                .frames
                .ok_or_else(|| bad("flight_recorder (record): `frames` array is required"))?;
            let max_frames = a.max_frames.unwrap_or(4096);
            if max_frames == 0 {
                return Err(bad("flight_recorder (record): `max_frames` must be >= 1"));
            }
            let session = FlightSession::record_bounded(
                a.session_id.unwrap_or_else(|| "live-record".to_string()),
                a.model_id.unwrap_or_default(),
                a.quant_label.unwrap_or_default(),
                a.prompt.unwrap_or_default(),
                frames,
                a.events.unwrap_or_default(),
                max_frames,
                a.dropped_vectors.unwrap_or(0),
                a.bus_lagged.unwrap_or(0),
                a.noop_parity,
            );
            let out_dir = if let Some(out_dir_str) = a.out_dir {
                let p = crate::registry::expand_home(out_dir_str.trim());
                session
                    .write_session_dir(&p)
                    .map_err(|e| bad(format!("{e:#}")))?;
                Some(p.display().to_string())
            } else {
                None
            };
            Ok(ctx.finish(
                "flight_recorder",
                json!({
                    "action": "record",
                    "out_dir": out_dir,
                    "manifest": session.manifest,
                    "session": session,
                }),
                &[],
            ))
        }
        other => Err(bad(format!(
            "flight_recorder: unknown action {other:?} (expected \"demo\", \"load\", \"save\", \"jump\", or \"record\")"
        ))),
    }
}

// ============================================================================
// 7. hybrid_anatomy (Viewer read-only)
// ============================================================================

#[derive(Debug, Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct HybridAnatomyArgs {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    demo: Option<bool>,
    #[serde(default)]
    site: Option<String>,
}

pub fn hybrid_anatomy_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "model": {"type": "string", "description": "Library model ID or model directory whose config is mapped to a HybridArchitectureMap."},
            "path": {"type": "string", "description": "Local GGUF checkpoint whose header metadata is mapped to a HybridArchitectureMap."},
            "demo": {"type": "boolean", "default": false, "description": "Return the reference 40-layer hybrid blueprint (30 GDN/SSM + 10 SparseAttn/QSA + PLE + 4 HC streams + Shared/Routed MoE)."},
            "site": {"type": "string", "description": "Optional HybridSite string (e.g. `ssm_state.0.0`, `qsa_indexer.3`, `hc_stream.0.2`) to parse and validate against the resolved anatomy."}
        },
        "additionalProperties": false
    })
}

pub fn hybrid_anatomy(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: HybridAnatomyArgs = args(a)?;
    let demo = a.demo.unwrap_or(false);
    let selected = usize::from(a.model.is_some()) + usize::from(a.path.is_some()) + usize::from(demo);
    if selected == 0 {
        return Err(bad(
            "hybrid_anatomy: provide one of `model`, `path`, or `demo: true`",
        ));
    }
    if selected > 1 {
        return Err(bad(
            "hybrid_anatomy: `model`, `path`, and `demo: true` are mutually exclusive",
        ));
    }

    let (source, anatomy, models_prov): (&str, HybridArchitectureMap, Option<crate::registry::Entry>) =
        if demo {
            ("demo", demo_hybrid_40l(), None)
        } else if let Some(model_ref) = a.model {
            let entry = ctx.resolve(&model_ref)?;
            let cfg = entry.cfg.as_ref().ok_or_else(|| {
                bad(format!(
                    "hybrid_anatomy: model {} has no readable config.json",
                    entry.id
                ))
            })?;
            ("model", HybridArchitectureMap::from_model_config(cfg), Some(entry))
        } else {
            let path_str = a.path.expect("checked above");
            let p = crate::registry::expand_home(path_str.trim());
            let gguf = GgufFile::open(&p).map_err(|e| bad(format!("{e:#}")))?;
            let meta: BTreeMap<String, Value> = gguf
                .metadata
                .iter()
                .map(|(k, v)| (k.clone(), gguf_value_to_json(v)))
                .collect();
            let anatomy = HybridArchitectureMap::try_from_gguf_metadata(&meta)
                .map_err(|e| bad(format!("{e:#}")))?;
            ("gguf", anatomy, None)
        };

    let valid_sites_sample: Vec<String> = anatomy
        .layers
        .iter()
        .take(4)
        .flat_map(|l| l.valid_hybrid_sites())
        .collect();

    let site_check = a.site.map(|s| match HybridSite::parse(&s) {
        Some(parsed) => json!({
            "input": s,
            "parsed": parsed.label(),
            "pattern": parsed.pattern(),
            "layer": parsed.layer(),
            "valid": parsed.is_valid_for(&anatomy),
        }),
        None => json!({
            "input": s,
            "parsed": Value::Null,
            "valid": false,
        }),
    });

    let mut payload = json!({
        "source": source,
        "anatomy": anatomy,
        "grammar": HYBRID_GRAMMAR,
        "valid_sites_sample": valid_sites_sample,
    });
    if let Some(sc) = site_check {
        payload["site_check"] = sc;
    }

    match models_prov {
        Some(ref e) => Ok(ctx.finish("hybrid_anatomy", payload, &[e])),
        None => Ok(ctx.finish("hybrid_anatomy", payload, &[])),
    }
}

// ============================================================================
// 8. prefix_splice_eval
// ============================================================================

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SpliceArmEditArg {
    #[serde(default)]
    site: Option<String>,
    op: String,
    #[serde(default)]
    vector: Option<Vec<f32>>,
    #[serde(default)]
    scale: Option<f32>,
    #[serde(default)]
    index: Option<usize>,
    #[serde(default)]
    factor: Option<f32>,
    #[serde(default)]
    value: Option<f32>,
    #[serde(default)]
    indices: Option<Vec<usize>>,
    #[serde(default)]
    layer: Option<usize>,
    #[serde(default)]
    experts: Option<Vec<usize>>,
    #[serde(default)]
    when: Option<When>,
}

fn validate_splice_arm_edit(model: &Model, arm_id: &str, arg: SpliceArmEditArg) -> Result<Edit> {
    let when = arg.when.unwrap_or(When::Always);
    let cfg = &model.cfg;
    let op = arg.op.as_str();
    match op {
        "force_experts" | "ban_experts" => {
            if !cfg.is_moe() {
                return Err(bad(format!(
                    "prefix_splice_eval: arm {arm_id:?} edit op {op:?} requires a MoE model"
                )));
            }
            let layer = arg.layer.ok_or_else(|| {
                bad(format!("prefix_splice_eval: arm {arm_id:?} edit op {op:?} requires `layer`"))
            })?;
            if layer >= cfg.n_layers {
                return Err(bad(format!(
                    "prefix_splice_eval: arm {arm_id:?} edit layer {layer} out of range (n_layers={})",
                    cfg.n_layers
                )));
            }
            let experts = arg.experts.ok_or_else(|| {
                bad(format!("prefix_splice_eval: arm {arm_id:?} edit op {op:?} requires `experts`"))
            })?;
            if experts.is_empty() {
                return Err(bad(format!(
                    "prefix_splice_eval: arm {arm_id:?} edit op {op:?} requires non-empty `experts`"
                )));
            }
            for &e in &experts {
                if e >= cfg.n_experts {
                    return Err(bad(format!(
                        "prefix_splice_eval: arm {arm_id:?} expert {e} out of range (n_experts={})",
                        cfg.n_experts
                    )));
                }
            }
            Ok(if op == "force_experts" {
                Edit::ForceExperts { layer, experts, when }
            } else {
                Edit::BanExperts { layer, experts, when }
            })
        }
        "add" | "scale" | "set" | "zero" | "replace" => {
            let site_str = arg.site.as_deref().ok_or_else(|| {
                bad(format!("prefix_splice_eval: arm {arm_id:?} edit op {op:?} requires `site`"))
            })?;
            let any_site = AnySite::parse(site_str).ok_or_else(|| {
                bad(format!("prefix_splice_eval: arm {arm_id:?} unknown probe site {site_str:?}"))
            })?;
            if any_site.capture_only() {
                return Err(bad(format!(
                    "prefix_splice_eval: arm {arm_id:?} site {site_str:?} is capture-only and cannot be edited"
                )));
            }
            if let Some(l) = any_site.layer() {
                if l >= cfg.n_layers {
                    return Err(bad(format!(
                        "prefix_splice_eval: arm {arm_id:?} site {site_str:?} layer {l} out of range (n_layers={})",
                        cfg.n_layers
                    )));
                }
            }
            match any_site {
                AnySite::Base(Site::ExpertHidden(_, e)) | AnySite::Ext(ExtSite::ExpertGained(_, e)) => {
                    if !cfg.is_moe() || e >= cfg.n_experts {
                        return Err(bad(format!(
                            "prefix_splice_eval: arm {arm_id:?} site {site_str:?} expert {e} is invalid for this model"
                        )));
                    }
                }
                AnySite::Base(Site::AttnPattern(_, h)) | AnySite::Ext(ExtSite::HeadOut(_, h)) => {
                    if h >= cfg.n_heads {
                        return Err(bad(format!(
                            "prefix_splice_eval: arm {arm_id:?} site {site_str:?} head {h} out of range (n_heads={})",
                            cfg.n_heads
                        )));
                    }
                }
                _ => {}
            }

            let validate_vec = |v: Option<Vec<f32>>| -> Result<Vec<f32>> {
                let vec = v.ok_or_else(|| {
                    bad(format!("prefix_splice_eval: arm {arm_id:?} edit op {op:?} requires `vector`"))
                })?;
                if vec.is_empty() || vec.iter().any(|x| !x.is_finite()) {
                    return Err(bad(format!(
                        "prefix_splice_eval: arm {arm_id:?} edit op {op:?} `vector` must be non-empty and finite"
                    )));
                }
                Ok(vec)
            };

            match any_site {
                AnySite::Base(site) => match op {
                    "add" => {
                        let vector = validate_vec(arg.vector)?;
                        let scale = arg.scale.unwrap_or(1.0);
                        if !scale.is_finite() {
                            return Err(bad(format!(
                                "prefix_splice_eval: arm {arm_id:?} edit scale must be finite"
                            )));
                        }
                        Ok(Edit::Add { site, vector, scale, when })
                    }
                    "scale" => {
                        let index = arg.index.ok_or_else(|| {
                            bad(format!("prefix_splice_eval: arm {arm_id:?} edit op \"scale\" requires `index`"))
                        })?;
                        let factor = arg.factor.ok_or_else(|| {
                            bad(format!("prefix_splice_eval: arm {arm_id:?} edit op \"scale\" requires `factor`"))
                        })?;
                        if !factor.is_finite() {
                            return Err(bad(format!(
                                "prefix_splice_eval: arm {arm_id:?} edit factor must be finite"
                            )));
                        }
                        Ok(Edit::Scale { site, index, factor, when })
                    }
                    "set" => {
                        let index = arg.index.ok_or_else(|| {
                            bad(format!("prefix_splice_eval: arm {arm_id:?} edit op \"set\" requires `index`"))
                        })?;
                        let value = arg.value.ok_or_else(|| {
                            bad(format!("prefix_splice_eval: arm {arm_id:?} edit op \"set\" requires `value`"))
                        })?;
                        if !value.is_finite() {
                            return Err(bad(format!(
                                "prefix_splice_eval: arm {arm_id:?} edit value must be finite"
                            )));
                        }
                        Ok(Edit::Set { site, index, value, when })
                    }
                    "zero" => {
                        let indices = arg.indices.ok_or_else(|| {
                            bad(format!("prefix_splice_eval: arm {arm_id:?} edit op \"zero\" requires `indices`"))
                        })?;
                        if indices.is_empty() {
                            return Err(bad(format!(
                                "prefix_splice_eval: arm {arm_id:?} edit op \"zero\" requires non-empty `indices`"
                            )));
                        }
                        Ok(Edit::Zero { site, indices, when })
                    }
                    "replace" => {
                        let vector = validate_vec(arg.vector)?;
                        Ok(Edit::Replace { site, vector, when })
                    }
                    _ => unreachable!(),
                },
                AnySite::Ext(site) => {
                    let edit_op = match op {
                        "add" => {
                            let vector = validate_vec(arg.vector)?;
                            let scale = arg.scale.unwrap_or(1.0);
                            if !scale.is_finite() {
                                return Err(bad(format!(
                                    "prefix_splice_eval: arm {arm_id:?} edit scale must be finite"
                                )));
                            }
                            EditOp::Add { vector, scale }
                        }
                        "scale" => {
                            let index = arg.index.ok_or_else(|| {
                                bad(format!("prefix_splice_eval: arm {arm_id:?} edit op \"scale\" requires `index`"))
                            })?;
                            let factor = arg.factor.ok_or_else(|| {
                                bad(format!("prefix_splice_eval: arm {arm_id:?} edit op \"scale\" requires `factor`"))
                            })?;
                            if !factor.is_finite() {
                                return Err(bad(format!(
                                    "prefix_splice_eval: arm {arm_id:?} edit factor must be finite"
                                )));
                            }
                            EditOp::Scale { index, factor }
                        }
                        "set" => {
                            let index = arg.index.ok_or_else(|| {
                                bad(format!("prefix_splice_eval: arm {arm_id:?} edit op \"set\" requires `index`"))
                            })?;
                            let value = arg.value.ok_or_else(|| {
                                bad(format!("prefix_splice_eval: arm {arm_id:?} edit op \"set\" requires `value`"))
                            })?;
                            if !value.is_finite() {
                                return Err(bad(format!(
                                    "prefix_splice_eval: arm {arm_id:?} edit value must be finite"
                                )));
                            }
                            EditOp::Set { index, value }
                        }
                        "zero" => {
                            let indices = arg.indices.ok_or_else(|| {
                                bad(format!("prefix_splice_eval: arm {arm_id:?} edit op \"zero\" requires `indices`"))
                            })?;
                            if indices.is_empty() {
                                return Err(bad(format!(
                                    "prefix_splice_eval: arm {arm_id:?} edit op \"zero\" requires non-empty `indices`"
                                )));
                            }
                            EditOp::Zero { indices }
                        }
                        "replace" => {
                            let vector = validate_vec(arg.vector)?;
                            EditOp::Replace { vector }
                        }
                        _ => unreachable!(),
                    };
                    Ok(Edit::Ext { site, op: edit_op, when })
                }
            }
        }
        other => Err(bad(format!(
            "prefix_splice_eval: arm {arm_id:?} unknown edit op {other:?} (expected \"add\", \"scale\", \"set\", \"zero\", \"replace\", \"force_experts\", or \"ban_experts\")"
        ))),
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SpliceArmArg {
    id: String,
    #[serde(default)]
    suffix_text: Option<String>,
    #[serde(default)]
    suffix_tokens: Option<Vec<u32>>,
    #[serde(default)]
    edits: Option<Vec<SpliceArmEditArg>>,
    #[serde(default)]
    max_gen_tokens: Option<usize>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PrefixSpliceEvalArgs {
    model: String,
    #[serde(default)]
    prefix_text: Option<String>,
    #[serde(default)]
    prefix_tokens: Option<Vec<u32>>,
    arms: Vec<SpliceArmArg>,
    #[serde(default)]
    baseline_id: Option<String>,
    #[serde(default)]
    quant: Option<String>,
    #[serde(default)]
    capacity: Option<usize>,
}

pub fn prefix_splice_eval_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "model": {"type": "string", "description": "Model ID or model directory to evaluate."},
            "prefix_text": {"type": "string", "description": "Shared prompt prefix text tokenized with leading BOS (mutually exclusive with `prefix_tokens`)."},
            "prefix_tokens": {"type": "array", "items": {"type": "integer", "minimum": 0}, "description": "Shared prompt prefix token IDs (mutually exclusive with `prefix_text`)."},
            "arms": {
                "type": "array",
                "minItems": 1,
                "description": "Isolated suffix trial arms evaluated on CoW forks of the warm prefix checkpoint.",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string", "description": "Unique arm identifier."},
                        "suffix_text": {"type": "string", "description": "Suffix continuation text (mutually exclusive with `suffix_tokens`)."},
                        "suffix_tokens": {"type": "array", "items": {"type": "integer", "minimum": 0}, "description": "Suffix token IDs (mutually exclusive with `suffix_text`)."},
                        "edits": {
                            "type": "array",
                            "description": "Optional activation/routing edits applied strictly to this arm's forked suffix and generation steps.",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "site": {"type": "string", "description": "Probe site name (e.g. `resid_post.0`, `ffn_hidden.1`, `head_out.0.0`) for site edits."},
                                    "op": {"type": "string", "enum": ["add", "scale", "set", "zero", "replace", "force_experts", "ban_experts"], "description": "Edit operation."},
                                    "vector": {"type": "array", "items": {"type": "number"}, "description": "Vector payload for `add` or `replace`."},
                                    "scale": {"type": "number", "default": 1.0, "description": "Multiplier for `add`."},
                                    "index": {"type": "integer", "minimum": 0, "description": "Unit index for `scale` or `set`."},
                                    "factor": {"type": "number", "description": "Multiplier for `scale`."},
                                    "value": {"type": "number", "description": "Replacement value for `set`."},
                                    "indices": {"type": "array", "items": {"type": "integer", "minimum": 0}, "description": "Unit indices to zero out for `zero` (ablation)."},
                                    "layer": {"type": "integer", "minimum": 0, "description": "Layer index for `force_experts` or `ban_experts`."},
                                    "experts": {"type": "array", "items": {"type": "integer", "minimum": 0}, "description": "Expert indices for `force_experts` or `ban_experts`."},
                                    "when": {"description": "Position filter: \"always\" (default), {\"from\": pos}, or {\"at\": pos}."}
                                },
                                "required": ["op"],
                                "additionalProperties": false
                            }
                        },
                        "max_gen_tokens": {"type": "integer", "minimum": 0, "maximum": 65536, "description": "Optional continuation tokens to generate after scoring the suffix (0..=65536)."},
                        "seed": {"type": "integer", "minimum": 0, "default": 0, "description": "Deterministic PRNG seed for sampled generation."},
                        "temperature": {"type": "number", "minimum": 0.0, "description": "Optional sampling temperature (0 or omitted uses deterministic tie-broken argmax)."},
                        "top_p": {"type": "number", "minimum": 0.0, "maximum": 1.0, "description": "Optional nucleus sampling cutoff."}
                    },
                    "required": ["id"],
                    "additionalProperties": false
                }
            },
            "baseline_id": {"type": "string", "description": "Optional baseline arm ID for `delta_ce` computation (defaults to first finite-CE arm)."},
            "quant": {"type": "string", "enum": ["fp32", "n64"], "default": "fp32", "description": "Quantization mode (\"fp32\" or \"n64\")."},
            "capacity": {"type": "integer", "minimum": 1, "description": "Optional explicit KV cache capacity override."}
        },
        "required": ["model", "arms"],
        "additionalProperties": false
    })
}

pub fn prefix_splice_eval(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    ctl.check()?;
    let a: PrefixSpliceEvalArgs = args(a)?;
    if a.arms.is_empty() {
        return Err(bad("prefix_splice_eval: `arms` must contain at least one trial arm"));
    }
    if a.arms
        .iter()
        .any(|arm| arm.edits.as_ref().is_some_and(|e| !e.is_empty()))
    {
        ctx.enforce_steer_guard()?;
    }
    let prefix_tokens = match (a.prefix_text, a.prefix_tokens) {
        (Some(_), Some(_)) => {
            return Err(bad("prefix_splice_eval: give `prefix_text` or `prefix_tokens`, not both"));
        }
        (Some(t), None) => ctx.tok.encode(&t, true, false),
        (None, Some(toks)) => toks,
        (None, None) => Vec::new(),
    };
    let quant = match a.quant.as_deref() {
        None => QuantMode::FP32,
        Some(s) => parse_quant(Some(s))?,
    };

    let (entry, m) = ctx.model(&a.model)?;
    let _hold = ctx.hold_sessions(
        &m,
        a.capacity.unwrap_or(0),
        2,
        &format!("prefix_splice_eval on {}", entry.id),
    )?;

    let mut trial_arms = Vec::with_capacity(a.arms.len());
    let has_prefix = !prefix_tokens.is_empty();
    for arm in a.arms {
        let arm_id = arm.id.clone();
        let suffix_tokens = match (arm.suffix_text, arm.suffix_tokens) {
            (Some(_), Some(_)) => {
                return Err(bad(format!(
                    "prefix_splice_eval: arm {:?} cannot specify both `suffix_text` and `suffix_tokens`",
                    arm_id
                )));
            }
            (Some(t), None) => ctx.tok.encode(&t, !has_prefix, false),
            (None, Some(toks)) => toks,
            (None, None) => Vec::new(),
        };
        let mut ta = TrialArm::new(arm.id, suffix_tokens).with_seed(arm.seed.unwrap_or(0));
        if let Some(mg) = arm.max_gen_tokens {
            if mg > MAX_GEN_TOKENS {
                return Err(bad(format!(
                    "prefix_splice_eval: arm {:?} `max_gen_tokens` ({mg}) exceeds maximum {MAX_GEN_TOKENS}",
                    arm_id
                )));
            }
            ta = ta.with_max_gen_tokens(mg);
        }
        ta.temperature = arm.temperature;
        ta.top_p = arm.top_p;
        if let Some(raw_edits) = arm.edits {
            let mut validated = Vec::with_capacity(raw_edits.len());
            for raw_edit in raw_edits {
                validated.push(validate_splice_arm_edit(&m, &arm_id, raw_edit)?);
            }
            ta = ta.with_edits(validated);
        }
        trial_arms.push(ta);
    }

    ctl.check()?;
    let splicer = match a.capacity {
        Some(cap) => WarmPrefixSplicer::with_capacity(m.clone(), quant, cap, &prefix_tokens),
        None => WarmPrefixSplicer::new(m.clone(), quant, &prefix_tokens),
    }
    .map_err(|e| bad(format!("{e:#}")))?;

    let report = match a.baseline_id.as_deref() {
        Some(base) => splicer.evaluate_with_baseline_and_cancel(&trial_arms, base, &ctl.cancel),
        None => splicer.evaluate_with_cancel(&trial_arms, &ctl.cancel),
    }
    .map_err(|e| bad(format!("{e:#}")))?;

    if report.cancelled || ctl.cancelled() {
        return Err(anyhow::Error::new(Cancelled));
    }

    Ok(ctx.finish(
        "prefix_splice_eval",
        json!({
            "model": entry.id,
            "quant": quant_name(quant),
            "report": report,
        }),
        &[&entry],
    ))
}

// ============================================================================
// 9. gpu_guard_status (Viewer read-only)
// ============================================================================

#[derive(Debug, Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct GpuGuardStatusArgs {
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    scan_processes: Option<bool>,
    #[serde(default)]
    watched_processes: Option<Vec<String>>,
}

pub fn gpu_guard_status_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Optional advisory flock lock file to probe (defaults to system temp lock)."
            },
            "scan_processes": {
                "type": "boolean",
                "default": true,
                "description": "Scan host processes for live and ?E/Z kernel-zombie GPU engines (default true)."
            },
            "watched_processes": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional override list of watched GPU engine binary names."
            }
        },
        "additionalProperties": false
    })
}

pub fn gpu_guard_status(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: GpuGuardStatusArgs = args(a)?;
    let mut cfg = GpuGuardConfig::default();
    if let Some(p) = a.path {
        cfg.lock_path = crate::registry::expand_home(p.trim());
    }
    if let Some(scan) = a.scan_processes {
        cfg.scan_processes = scan;
    }
    if let Some(watched) = a.watched_processes {
        cfg.watched_processes = watched;
    }
    let gpu_status = probe_gpu_guard(&cfg);

    let lifecycle = {
        let lc = ctx.node_lifecycle.lock().unwrap_or_else(|p| p.into_inner());
        let lifecycle_active = ctx.is_node_lifecycle_managed()
            || lc.state() != NodePowerState::Cold
            || lc.wake_count() > 0
            || lc.yield_count() > 0
            || lc.shutdown_count() > 0
            || lc.passive_probes_handled() > 0;
        if lifecycle_active {
            json!({
                "lifecycle_active": true,
                "state": lc.state(),
                "is_zero_memory": lc.state().is_zero_memory(),
                "is_resident": lc.state().is_resident(),
                "kv_cache_intact": lc.kv_cache_intact(),
                "passive_probes_handled": lc.passive_probes_handled(),
                "wake_count": lc.wake_count(),
                "yield_count": lc.yield_count(),
                "shutdown_count": lc.shutdown_count(),
                "policy": lc.policy(),
            })
        } else {
            json!({
                "lifecycle_active": false,
                "state": "unmanaged",
                "note": "node_lifecycle has not been activated by a managed node in this context; external GPU servers are not tracked by this state machine",
                "is_zero_memory": Value::Null,
                "is_resident": Value::Null,
                "kv_cache_intact": false,
                "passive_probes_handled": 0,
                "wake_count": 0,
                "yield_count": 0,
                "shutdown_count": 0,
                "policy": lc.policy(),
            })
        }
    };

    Ok(ctx.finish(
        "gpu_guard_status",
        json!({
            "gpu_guard": gpu_status,
            "node_lifecycle": lifecycle,
        }),
        &[],
    ))
}

// ============================================================================
// 10. trace_diverge (full-dimension pairwise residual divergence)
// ============================================================================

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct TraceDivergeArgs {
    model: String,
    #[serde(default)]
    a_tokens: Option<Vec<u32>>,
    #[serde(default)]
    b_tokens: Option<Vec<u32>>,
    #[serde(default)]
    a_text: Option<String>,
    #[serde(default)]
    b_text: Option<String>,
    #[serde(default)]
    references: Vec<(Vec<u32>, Vec<u32>)>,
    #[serde(default)]
    sites: Option<Vec<String>>,
    #[serde(default)]
    align: Option<crate::trace::diverge::AlignMode>,
    #[serde(default)]
    quant: Option<String>,
    #[serde(default)]
    top_k: Option<usize>,
}

pub fn trace_diverge_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "model": {"type": "string", "description": "Model ID or checkpoint directory."},
            "a_tokens": {"type": "array", "items": {"type": "integer", "minimum": 0}, "description": "Token IDs for input A (alternative to `a_text`)."},
            "b_tokens": {"type": "array", "items": {"type": "integer", "minimum": 0}, "description": "Token IDs for input B (alternative to `b_text`)."},
            "a_text": {"type": "string", "description": "Text for input A (tokenized with the model's tokenizer)."},
            "b_text": {"type": "string", "description": "Text for input B (tokenized with the model's tokenizer)."},
            "references": {"type": "array", "description": "Optional background reference token pairs `[[ref_a, ref_b], ...]` for excess `x` (`null` if < 10 pairs)."},
            "sites": {"type": "array", "items": {"type": "string"}, "description": "Optional residual-width sites (default: `embed` + all `resid_post.L`)."},
            "align": {"type": "string", "enum": ["position", "last"], "default": "position", "description": "Alignment rule across inputs A and B."},
            "quant": {"type": "string", "enum": ["fp32", "n64"], "default": "fp32", "description": "Quantization mode (`fp32` or `n64`)."},
            "top_k": {"type": "integer", "minimum": 1, "description": "Optional MoE top-k override."}
        },
        "required": ["model"],
        "additionalProperties": false
    })
}

pub fn trace_diverge(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    ctl.check()?;
    let a: TraceDivergeArgs = args(a)?;
    let entry = ctx.resolve(&a.model)?;
    let m = ctx.load(&entry)?;
    let resolve_toks = |toks: Option<Vec<u32>>, text: Option<String>, label: &str| -> Result<Vec<u32>> {
        match (toks, text) {
            (Some(t), None) => Ok(t),
            (None, Some(s)) => Ok(ctx.tok.encode(&s, true, false)),
            (Some(_), Some(_)) => Err(bad(format!("trace_diverge: give `{label}_tokens` or `{label}_text`, not both"))),
            (None, None) => Err(bad(format!("trace_diverge: give `{label}_tokens` or `{label}_text`"))),
        }
    };
    let tok_a = resolve_toks(a.a_tokens, a.a_text, "a")?;
    let tok_b = resolve_toks(a.b_tokens, a.b_text, "b")?;
    let quant = match a.quant.as_deref().unwrap_or("fp32") {
        "fp32" => crate::model::QuantPlan::FP32,
        "n64" => crate::model::QuantPlan::N64,
        other => return Err(bad(format!("trace_diverge: invalid quant {other:?} (expected fp32 or n64)"))),
    };
    let spec = crate::trace::diverge::DivergeSpec {
        a: tok_a,
        b: tok_b,
        references: a.references,
        sites: a.sites,
        align: a.align.unwrap_or_default(),
        common: crate::trace::Common { quant, top_k: a.top_k },
    };
    let report = crate::trace::diverge::run(&m, &spec, &ctl.cancel, &mut |p| {
        ctl.set_total(p.total);
        ctl.progress(p.done, &p.label);
    })
    .map_err(|e| bad(format!("{e}")))?;
    Ok(ctx.finish("trace_diverge", serde_json::to_value(report)?, &[&entry]))
}

// ============================================================================
// 11. causal_sweep (pre-committed, tamper-refusing causal sweeps)
// ============================================================================

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CausalSweepArgs {
    action: String,
    #[serde(default)]
    store: Option<String>,
    #[serde(default)]
    spec: Option<crate::steer::causal::SweepSpec>,
    #[serde(default)]
    forecast: Option<Vec<crate::steer::causal::ForecastItem>>,
    #[serde(default)]
    gold_hash: Option<String>,
    #[serde(default)]
    commitment_id: Option<String>,
    #[serde(default)]
    base: Option<Vec<crate::steer::causal::ArmItemOutcome>>,
    #[serde(default)]
    intervention: Option<Vec<crate::steer::causal::ArmItemOutcome>>,
    #[serde(default)]
    sham: Option<Vec<crate::steer::causal::ArmItemOutcome>>,
    #[serde(default)]
    matched_orthogonal_null: Option<Vec<crate::steer::causal::ArmItemOutcome>>,
    #[serde(default)]
    session_state_before_sha256: Option<String>,
    #[serde(default)]
    session_state_after_sha256: Option<String>,
    #[serde(default)]
    gold: Option<Vec<crate::steer::causal::GoldItem>>,
}

fn default_causal_store(ctx: &Ctx, store: Option<&str>) -> std::path::PathBuf {
    match store.map(str::trim).filter(|s| !s.is_empty()) {
        Some(s) => crate::registry::expand_home(s),
        None => ctx.root.join(".tachibana").join("causal_sweeps"),
    }
}

pub fn causal_sweep_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["commit", "run", "score", "graph"],
                "description": "Causal sweep stage: `commit` (fsync hash-chained pre-commitment), `run` (one-shot execution checking sham bit-parity & restoration hash), `score` (gold-hash-verified 4-way FIX/BREAK + Holm-Bonferroni), or `graph` (receipt-only Feature->Error edges)."
            },
            "store": {"type": "string", "description": "Optional causal-sweep ledger directory (defaults to `<root>/.tachibana/causal_sweeps`)."},
            "spec": {"type": "object", "description": "Pre-intervention `SweepSpec` (`commit`)."},
            "forecast": {"type": "array", "items": {"type": "object"}, "description": "Pre-intervention per-item forecasts (`commit`)."},
            "gold_hash": {"type": "string", "description": "64-char hex SHA-256 of canonical gold labels committed prior to running (`commit`)."},
            "commitment_id": {"type": "string", "description": "Commitment identifier (`run` or `score`)."},
            "base": {"type": "array", "items": {"type": "object"}, "description": "Base arm item outcomes (`run`)."},
            "intervention": {"type": "array", "items": {"type": "object"}, "description": "Intervention arm item outcomes (`run`)."},
            "sham": {"type": "array", "items": {"type": "object"}, "description": "Sham arm item outcomes — verified bit-identical to `base` (`run`)."},
            "matched_orthogonal_null": {"type": "array", "items": {"type": "object"}, "description": "Matched orthogonal null arm item outcomes (`run`)."},
            "session_state_before_sha256": {"type": "string", "description": "Measured session state SHA-256 prior to intervention (`run`)."},
            "session_state_after_sha256": {"type": "string", "description": "Measured session state SHA-256 after restoration (`run`)."},
            "gold": {"type": "array", "items": {"type": "object"}, "description": "Revealed gold labels verified against committed `gold_hash` (`score`)."}
        },
        "required": ["action"],
        "additionalProperties": false
    })
}

pub fn causal_sweep(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    ctl.check()?;
    let a: CausalSweepArgs = args(a)?;
    let store_dir = default_causal_store(ctx, a.store.as_deref());
    match a.action.as_str() {
        "commit" => {
            if let Some(p) = crate::auth::current_principal() {
                p.paths.check_write(&store_dir)?;
            }
            let spec = a.spec.ok_or_else(|| bad("causal_sweep (commit): `spec` is required"))?;
            let forecast = a.forecast.ok_or_else(|| bad("causal_sweep (commit): `forecast` is required"))?;
            let gold_hash = a.gold_hash.ok_or_else(|| bad("causal_sweep (commit): `gold_hash` is required"))?;
            let rec = crate::steer::causal::commit_sweep(&store_dir, spec, forecast, gold_hash)
                .map_err(|e| bad(format!("{e:#}")))?;
            Ok(ctx.finish("causal_sweep", json!({"action": "commit", "commitment": rec}), &[]))
        }
        "run" => {
            if let Some(p) = crate::auth::current_principal() {
                p.paths.check_write(&store_dir)?;
            }
            let cid = a.commitment_id.ok_or_else(|| bad("causal_sweep (run): `commitment_id` is required"))?;
            let base = a.base.ok_or_else(|| bad("causal_sweep (run): `base` is required"))?;
            let intervention = a.intervention.ok_or_else(|| bad("causal_sweep (run): `intervention` is required"))?;
            let sham = a.sham.ok_or_else(|| bad("causal_sweep (run): `sham` is required"))?;
            let null_arm = a.matched_orthogonal_null.ok_or_else(|| bad("causal_sweep (run): `matched_orthogonal_null` is required"))?;
            let before = a.session_state_before_sha256.unwrap_or_default();
            let after = a.session_state_after_sha256.unwrap_or_default();
            let rec = crate::steer::causal::record_sweep_run(
                &store_dir,
                &cid,
                base,
                intervention,
                sham,
                null_arm,
                before,
                after,
            )
            .map_err(|e| bad(format!("{e:#}")))?;
            Ok(ctx.finish("causal_sweep", json!({"action": "run", "run": rec}), &[]))
        }
        "score" => {
            if let Some(p) = crate::auth::current_principal() {
                p.paths.check_write(&store_dir)?;
            }
            let cid = a.commitment_id.ok_or_else(|| bad("causal_sweep (score): `commitment_id` is required"))?;
            let gold = a.gold.ok_or_else(|| bad("causal_sweep (score): `gold` is required"))?;
            let rec = crate::steer::causal::score_sweep(&store_dir, &cid, gold)
                .map_err(|e| bad(format!("{e:#}")))?;
            Ok(ctx.finish("causal_sweep", json!({"action": "score", "score": rec}), &[]))
        }
        "graph" => {
            if let Some(p) = crate::auth::current_principal() {
                p.paths.check_read(&store_dir, &ctx.root)?;
            }
            let g = crate::steer::causal::build_causal_graph(&store_dir)
                .map_err(|e| bad(format!("{e:#}")))?;
            Ok(ctx.finish("causal_sweep", json!({"action": "graph", "graph": g}), &[]))
        }
        other => Err(bad(format!(
            "causal_sweep: unknown action {other:?} (expected \"commit\", \"run\", \"score\", or \"graph\")"
        ))),
    }
}

// ============================================================================
// Integration Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auth::{required_role, Principal, Role};
    use crate::bus::Caller;
    use crate::resources::{FixedProbe, Governor};
    use crate::steer::guard::HashChainAuditLog;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;

    static CALL_SEQ: AtomicU64 = AtomicU64::new(1);

    fn tiny_ctx() -> Arc<Ctx> {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join("fixtures")
            .join("root_tiny");
        let probe = Arc::new(FixedProbe::machine(64 << 30, 32 << 30, 8));
        let gov = Governor::new(probe, Default::default(), None);
        Ctx::open_with(root, gov).expect("open root_tiny Ctx")
    }

    fn call_op(ctx: &Arc<Ctx>, caller: &Caller, op: &str, args: Value) -> Result<Value> {
        let id = format!("mech-test-{}", CALL_SEQ.fetch_add(1, Ordering::Relaxed));
        ctx.call(caller, &id, op, args)
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tachibana-mechinterp-ops-{tag}-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn all_nine_mechinterp_ops_run_cleanly_through_ctx_call() {
        let ctx = tiny_ctx();
        let admin = Caller::cli();
        let viewer = Caller::cli().with_principal(Principal {
            id: "viewer:test".into(),
            name: "viewer".into(),
            role: Role::Viewer,
            ..Principal::local_admin()
        });
        let work = temp_dir("all9");

        // 1. static_xray on library model
        let xray_res = call_op(
            &ctx,
            &admin,
            "static_xray",
            json!({
                "model": "tiny-dense",
                "axes": [{"name": "axis_a", "positive_tokens": [1, 2], "negative_tokens": [3, 4]}],
                "threshold": 0.1,
                "top_k": 4,
                "seed": 42
            }),
        )
        .expect("static_xray");
        assert_eq!(xray_res["source"], "model");
        assert_eq!(xray_res["report"]["axes"].as_array().unwrap().len(), 1);
        assert!(xray_res["report"]["total_units_scanned"].as_u64().unwrap() > 0);

        // 2. tuned_lens: diagnose, fit_and_eval, depth_projection
        let diag_res = call_op(
            &ctx,
            &admin,
            "tuned_lens",
            json!({
                "model": "tiny-dense",
                "mode": "diagnose",
                "tokens": [1, 4, 5, 6, 7],
                "k": 3
            }),
        )
        .expect("tuned_lens diagnose");
        assert_eq!(diag_res["mode"], "diagnose");
        assert!(diag_res["diagnostic"]["layers"].is_array());

        let fit_res = call_op(
            &ctx,
            &admin,
            "tuned_lens",
            json!({
                "model": "tiny-dense",
                "mode": "fit_and_eval",
                "tokens": [1, 4, 5, 6, 7],
                "train_tokens": [
                    [1, 2, 3, 4, 5, 6, 7, 8],
                    [1, 9, 10, 11, 12, 13, 14, 15]
                ],
                "rank": 4,
                "k": 3
            }),
        )
        .expect("tuned_lens fit_and_eval");
        assert_eq!(fit_res["mode"], "fit_and_eval");
        assert_eq!(fit_res["filter_report"]["passed"], true);
        assert!(fit_res["report"]["layer_summary"].is_array());

        let dim = ctx.resolve("tiny-dense").unwrap().cfg.unwrap().dim;
        let mut c1 = vec![0.0f32; dim];
        let mut c2 = vec![0.0f32; dim];
        c1[0] = 1.0;
        c2[1] = 1.0;
        let dp_res = call_op(
            &ctx,
            &admin,
            "tuned_lens",
            json!({
                "model": "tiny-dense",
                "mode": "depth_projection",
                "tokens": [1, 4, 5, 6],
                "concepts": [
                    {"name": "c_alpha", "vector": c1},
                    {"name": "c_beta", "vector": c2}
                ],
                "orthonormalize": true,
                "k": 2
            }),
        )
        .expect("tuned_lens depth_projection");
        assert_eq!(dp_res["mode"], "depth_projection");
        assert_eq!(dp_res["report"]["trajectories"].as_array().unwrap().len(), 2);

        // 3. steer_controls: evaluate, orthogonal_null, dose_curve, export_gguf_pair
        let mut samples = Vec::new();
        for (d_idx, dom) in ["d0", "d1"].iter().enumerate() {
            for s in 0..6 {
                let sid = format!("{dom}_s{s}");
                let base = vec![(d_idx as f32) * 5.0, (s as f32) * 0.1, 0.0, 0.0];
                let pos = vec![base[0], base[1], 2.0, 0.5];
                samples.push(json!({"scenario_id": sid, "domain": dom, "positive": false, "activation": base}));
                samples.push(json!({"scenario_id": sid, "domain": dom, "positive": true, "activation": pos}));
            }
        }
        let ctrl_eval = call_op(
            &ctx,
            &admin,
            "steer_controls",
            json!({"action": "evaluate", "samples": samples, "n_perm": 50, "seed": 7}),
        )
        .expect("steer_controls evaluate");
        assert_eq!(ctrl_eval["skeptical_report"]["scenario_leakage_count"], 0);

        let ctrl_null = call_op(
            &ctx,
            &admin,
            "steer_controls",
            json!({"action": "orthogonal_null", "target": [1.0, 2.0, 3.0, 4.0], "seed": 9}),
        )
        .expect("steer_controls orthogonal_null");
        assert!(ctrl_null["cosine_to_target"].as_f64().unwrap().abs() < 1e-5);

        let ctrl_dose = call_op(
            &ctx,
            &admin,
            "steer_controls",
            json!({
                "action": "dose_curve",
                "points": [
                    {"alpha": 0.0, "rel_norm": 0.0, "target_shift": 0.0, "perplexity": 10.0, "ppl_ratio": 1.0, "repetition_rate": 0.01, "task_accuracy": 0.90, "null_target_shift": 0.0},
                    {"alpha": 0.5, "rel_norm": 0.05, "target_shift": 0.25, "perplexity": 10.3, "ppl_ratio": 1.03, "repetition_rate": 0.02, "task_accuracy": 0.89, "null_target_shift": 0.02}
                ]
            }),
        )
        .expect("steer_controls dose_curve");
        assert!(ctrl_dose["report"]["safe_window"].is_object());

        let gguf_out = work.join("gguf_pair");
        let ctrl_export = call_op(
            &ctx,
            &admin,
            "steer_controls",
            json!({
                "action": "export_gguf_pair",
                "out_dir": gguf_out.to_str().unwrap(),
                "label": "calm_focus",
                "model_hint": "tiny-dense",
                "calibrated_dose": 0.08,
                "target_layers": {"1": [0.5, -0.5, 0.25, 0.1]}
            }),
        )
        .expect("steer_controls export_gguf_pair");
        assert_eq!(ctrl_export["exported"]["layer_count"], 1);

        // 4. steer_guard + 5. interocept (Viewer read-only)
        let engage_res = call_op(
            &ctx,
            &admin,
            "steer_guard",
            json!({
                "action": "engage",
                "label": "calm_focus",
                "layer_mask": [0, 1],
                "alpha": 0.1,
                "rel_norm": 0.05,
                "consent_opt_in": true,
                "ttl_secs": 60,
                "single_turn": true
            }),
        )
        .expect("steer_guard engage");
        assert_eq!(engage_res["status"]["armed"], true);
        assert_eq!(engage_res["status"]["audit_attached"], true);

        let obs_res = call_op(
            &ctx,
            &admin,
            "steer_guard",
            json!({
                "action": "observe_token",
                "token_id": 42,
                "turbulence": 0.4,
                "suppression_gap": 0.1,
                "entropy_bits": 1.8,
                "residual_norm": 2.5
            }),
        )
        .expect("steer_guard observe_token");
        assert_eq!(obs_res["interoception_window_tokens"], 1);

        // Interoception windows are isolated per principal: admin sees its 1 token, viewer sees 0.
        let admin_inter = call_op(&ctx, &admin, "interocept", json!({"min_window_tokens": 4}))
            .expect("admin interocept");
        assert_eq!(admin_inter["snapshot"]["window_tokens"], 1);
        assert_eq!(admin_inter["snapshot"]["stable_window"], false);
        assert_eq!(admin_inter["guard_status"]["armed"], true);

        let viewer_inter = call_op(&ctx, &viewer, "interocept", json!({"min_window_tokens": 4}))
            .expect("viewer interocept");
        assert_eq!(viewer_inter["snapshot"]["window_tokens"], 0);
        assert_eq!(viewer_inter["snapshot"]["stable_window"], false);
        assert_eq!(viewer_inter["guard_status"]["armed"], true);

        let step_res = call_op(
            &ctx,
            &admin,
            "steer_guard",
            json!({"action": "step_down", "reason": "test"}),
        )
        .expect("steer_guard step_down");
        assert!((step_res["new_alpha"].as_f64().unwrap() - 0.05).abs() < 1e-9);

        let end_res = call_op(&ctx, &admin, "steer_guard", json!({"action": "end_turn"}))
            .expect("steer_guard end_turn");
        assert_eq!(end_res["status"]["armed"], false);

        // Audit chain verification via steer_guard
        let audit_path = work.join("audit.jsonl");
        let mut log = HashChainAuditLog::open(&audit_path, true).unwrap();
        log.append("test_event", 1, json!({"ok": true})).unwrap();
        let audit_res = call_op(
            &ctx,
            &admin,
            "steer_guard",
            json!({"action": "verify_audit", "path": audit_path.to_str().unwrap()}),
        )
        .expect("steer_guard verify_audit");
        assert_eq!(audit_res["valid"], true);
        assert_eq!(audit_res["entries"], 1);

        // 6. flight_recorder: demo, save (requires explicit session), load, jump
        let fr_demo = call_op(&ctx, &admin, "flight_recorder", json!({"action": "demo"}))
            .expect("flight_recorder demo");
        assert_eq!(fr_demo["has_offline_lens"], true);

        let fr_dir = work.join("flight_session");
        // Omitting `session` must fail closed instead of silently writing synthetic demo data.
        assert!(call_op(
            &ctx,
            &admin,
            "flight_recorder",
            json!({"action": "save", "out_dir": fr_dir.to_str().unwrap()}),
        )
        .is_err());

        let fr_save = call_op(
            &ctx,
            &admin,
            "flight_recorder",
            json!({
                "action": "save",
                "out_dir": fr_dir.to_str().unwrap(),
                "session": fr_demo["session"]
            }),
        )
        .expect("flight_recorder save");
        assert!(fr_save["frames_written"].as_u64().unwrap() >= 40);

        let fr_load = call_op(
            &ctx,
            &admin,
            "flight_recorder",
            json!({"action": "load", "dir": fr_dir.to_str().unwrap()}),
        )
        .expect("flight_recorder load");
        assert_eq!(fr_load["session"]["warnings"], 0);

        let fr_jump = call_op(
            &ctx,
            &admin,
            "flight_recorder",
            json!({"action": "jump", "dir": fr_dir.to_str().unwrap(), "current_idx": 0, "direction": "next", "kind": "steering"}),
        )
        .expect("flight_recorder jump");
        assert_eq!(fr_jump["target_idx"], 12);

        // 7. hybrid_anatomy (Viewer read-only): demo & model
        let ha_demo = call_op(
            &ctx,
            &viewer,
            "hybrid_anatomy",
            json!({"demo": true, "site": "qsa_indexer.3"}),
        )
        .expect("viewer hybrid_anatomy demo");
        assert_eq!(ha_demo["anatomy"]["n_recurrent"], 30);
        assert_eq!(ha_demo["anatomy"]["n_sparse_attn"], 10);
        assert_eq!(ha_demo["site_check"]["valid"], true);

        let ha_model = call_op(&ctx, &viewer, "hybrid_anatomy", json!({"model": "tiny-moe"}))
            .expect("viewer hybrid_anatomy model");
        assert_eq!(ha_model["source"], "model");

        // 8. prefix_splice_eval
        let splice_res = call_op(
            &ctx,
            &admin,
            "prefix_splice_eval",
            json!({
                "model": "tiny-dense",
                "prefix_tokens": [1, 2, 3, 4],
                "arms": [
                    {"id": "arm_a", "suffix_tokens": [5, 6], "max_gen_tokens": 2, "seed": 1},
                    {"id": "arm_b", "suffix_tokens": [7, 8], "max_gen_tokens": 2, "seed": 1}
                ],
                "quant": "fp32"
            }),
        )
        .expect("prefix_splice_eval");
        assert_eq!(splice_res["report"]["all_arms_isolated"], true);
        assert_eq!(splice_res["report"]["arms"].as_array().unwrap().len(), 2);

        // 9. gpu_guard_status (Viewer read-only)
        let gpu_res = call_op(
            &ctx,
            &viewer,
            "gpu_guard_status",
            json!({"scan_processes": false}),
        )
        .expect("viewer gpu_guard_status");
        assert_eq!(gpu_res["gpu_guard"]["process_scan_performed"], false);
        if gpu_res["gpu_guard"]["override_active"] == false {
            assert_eq!(gpu_res["gpu_guard"]["safe_to_acquire"], false);
        }
        assert_eq!(gpu_res["node_lifecycle"]["lifecycle_active"], false);
        assert_eq!(gpu_res["node_lifecycle"]["state"], "unmanaged");

        // Verify fail-closed RBAC blocks Viewer from Researcher ops
        assert_eq!(required_role("interocept"), Some(Role::Viewer));
        assert_eq!(required_role("hybrid_anatomy"), Some(Role::Viewer));
        assert_eq!(required_role("gpu_guard_status"), Some(Role::Viewer));
        assert!(call_op(&ctx, &viewer, "steer_guard", json!({"action": "status"})).is_err());

        // Verify provider_add supports kind = "llama_hyperopt"
        let prov_res = call_op(
            &ctx,
            &admin,
            "provider_add",
            json!({
                "id": "hyper-test",
                "url": "http://127.0.0.1:18089",
                "kind": "llama_hyperopt",
                "shadow_token": "sh-tok",
                "steering_token": "st-tok",
                "probe": false
            }),
        )
        .expect("provider_add llama_hyperopt");
        assert_eq!(prov_res["registered"], true);
        assert_eq!(prov_res["kind"], "llama_hyperopt");
        assert_eq!(
            ctx.providers.get("hyper-test").expect("registered provider").kind(),
            "llama_hyperopt"
        );

        let _ = std::fs::remove_dir_all(&work);
    }

    #[test]
    fn steer_guard_enforces_admin_rbac_identity_and_audit_chain() {
        let ctx = tiny_ctx();
        let researcher = Caller::cli().with_principal(Principal {
            id: "user:bob".into(),
            name: "bob".into(),
            role: Role::Researcher,
            auth_method: "session".into(),
            ..Principal::local_admin()
        });
        let operator = Caller::cli().with_principal(Principal {
            id: "user:op".into(),
            name: "op".into(),
            role: Role::Operator,
            auth_method: "session".into(),
            ..Principal::local_admin()
        });
        let auth_admin = Caller::cli().with_principal(Principal {
            id: "user:alice".into(),
            name: "alice".into(),
            role: Role::Admin,
            auth_method: "session".into(),
            ..Principal::local_admin()
        });

        // Latch Tier-4 directly for testing admin_reset_tier4.
        {
            let mut g = ctx.steer_guard.lock().unwrap();
            g.latch_tier4("test incident", Utc::now()).unwrap();
        }

        // Researcher & Operator MUST be forbidden on both admin_reset_tier4 and set_mutation_enabled.
        for caller in [&researcher, &operator] {
            let e1 = call_op(
                &ctx,
                caller,
                "steer_guard",
                json!({"action": "admin_reset_tier4", "reason": "attempt"}),
            )
            .unwrap_err();
            assert!(crate::ops::is_forbidden(&e1), "expected Forbidden, got: {e1:#}");

            let e2 = call_op(
                &ctx,
                caller,
                "steer_guard",
                json!({"action": "set_mutation_enabled", "enabled": false}),
            )
            .unwrap_err();
            assert!(crate::ops::is_forbidden(&e2), "expected Forbidden, got: {e2:#}");
        }

        // Authenticated Admin attempting to spoof another admin_id MUST be rejected.
        let spoof_err = call_op(
            &ctx,
            &auth_admin,
            "steer_guard",
            json!({
                "action": "admin_reset_tier4",
                "admin_id": "mallory",
                "reason": "spoof test"
            }),
        )
        .unwrap_err();
        assert!(crate::ops::is_forbidden(&spoof_err), "expected Forbidden on spoofed admin_id");

        // Authenticated Admin succeeds without passing admin_id; identity is derived from principal.
        let reset_ok = call_op(
            &ctx,
            &auth_admin,
            "steer_guard",
            json!({"action": "admin_reset_tier4", "reason": "reviewed telemetry"}),
        )
        .expect("admin reset succeeds");
        assert_eq!(reset_ok["admin_id"], "alice (user:alice)");
        assert_eq!(reset_ok["status"]["session_latched_tier4"], false);

        // set_mutation_enabled by authenticated Admin is audited to the hash-chained log.
        let mut_off = call_op(
            &ctx,
            &auth_admin,
            "steer_guard",
            json!({
                "action": "set_mutation_enabled",
                "enabled": false,
                "reason": "maintenance window"
            }),
        )
        .expect("admin set_mutation_enabled false");
        assert_eq!(mut_off["admin_id"], "alice (user:alice)");
        assert_eq!(mut_off["status"]["steering_mutation_enabled"], false);
        assert_eq!(mut_off["status"]["audit_attached"], true);

        let audit_path = ctx
            .steer_guard
            .lock()
            .unwrap()
            .audit_log()
            .expect("attached audit log")
            .path()
            .display()
            .to_string();
        let verified = call_op(
            &ctx,
            &auth_admin,
            "steer_guard",
            json!({"action": "verify_audit", "path": audit_path}),
        )
        .expect("verify_audit on live ctx audit log");
        assert_eq!(verified["valid"], true);
        assert!(verified["entries"].as_u64().unwrap() >= 3);
        let log_raw = std::fs::read_to_string(&audit_path).unwrap();
        assert!(log_raw.contains("\"action\":\"set_mutation_enabled\""));
        assert!(log_raw.contains("alice (user:alice)"));
        let _ = std::fs::remove_file(&audit_path);
    }

    #[test]
    fn interoception_windows_are_isolated_per_principal() {
        let ctx = tiny_ctx();
        let alice = Caller::cli().with_principal(Principal {
            id: "user:alice".into(),
            name: "alice".into(),
            role: Role::Researcher,
            auth_method: "session".into(),
            ..Principal::local_admin()
        });
        let bob = Caller::cli().with_principal(Principal {
            id: "user:bob".into(),
            name: "bob".into(),
            role: Role::Researcher,
            auth_method: "session".into(),
            ..Principal::local_admin()
        });

        for tok in [10u32, 11, 12] {
            call_op(
                &ctx,
                &alice,
                "steer_guard",
                json!({
                    "action": "observe_token",
                    "token_id": tok,
                    "turbulence": 0.2,
                    "suppression_gap": 0.05
                }),
            )
            .expect("alice observe_token");
        }
        call_op(
            &ctx,
            &bob,
            "steer_guard",
            json!({
                "action": "observe_token",
                "token_id": 99,
                "turbulence": 0.9,
                "suppression_gap": 0.3
            }),
        )
        .expect("bob observe_token");

        let a_snap = call_op(&ctx, &alice, "interocept", json!({})).expect("alice interocept");
        let b_snap = call_op(&ctx, &bob, "interocept", json!({})).expect("bob interocept");
        assert_eq!(a_snap["principal_id"], "user:alice");
        assert_eq!(b_snap["principal_id"], "user:bob");
        assert_eq!(a_snap["snapshot"]["window_tokens"], 3);
        assert_eq!(b_snap["snapshot"]["window_tokens"], 1);
    }

    #[test]
    fn prefix_splice_eval_supports_validated_edits_and_cancellation() {
        let ctx = tiny_ctx();
        let admin = Caller::cli();
        let dim = ctx.resolve("tiny-dense").unwrap().cfg.unwrap().dim;
        let steer_vec = vec![2.5f32; dim];

        // Arm with steering + ablation edits runs cleanly and changes logits while preserving isolation.
        let res = call_op(
            &ctx,
            &admin,
            "prefix_splice_eval",
            json!({
                "model": "tiny-dense",
                "prefix_tokens": [1, 2, 3],
                "arms": [
                    {"id": "base", "suffix_tokens": [4, 5], "seed": 1},
                    {
                        "id": "steered",
                        "suffix_tokens": [4, 5],
                        "seed": 1,
                        "edits": [
                            {"site": "resid_post.0", "op": "add", "vector": steer_vec, "scale": 1.0},
                            {"site": "ffn_hidden.0", "op": "zero", "indices": [0, 1]}
                        ]
                    }
                ],
                "baseline_id": "base",
                "quant": "fp32"
            }),
        )
        .expect("prefix_splice_eval with edits");
        assert_eq!(res["report"]["all_arms_isolated"], true);
        let arms = res["report"]["arms"].as_array().unwrap();
        assert_eq!(arms.len(), 2);
        assert_ne!(arms[0]["final_logits_sha256"], arms[1]["final_logits_sha256"]);

        // Invalid probe site or out-of-range layer is rejected cleanly.
        assert!(call_op(
            &ctx,
            &admin,
            "prefix_splice_eval",
            json!({
                "model": "tiny-dense",
                "prefix_tokens": [1, 2],
                "arms": [{
                    "id": "bad_layer",
                    "suffix_tokens": [3],
                    "edits": [{"site": "resid_post.999", "op": "zero", "indices": [0]}]
                }]
            }),
        )
        .is_err());

        // Pre-cancelled JobCtl aborts prefix_splice_eval, static_xray, and steer_controls with Cancelled.
        let ctl = JobCtl::new("cancel-test");
        ctl.cancel.store(true, Ordering::SeqCst);
        let err_splice = prefix_splice_eval(
            &ctx,
            json!({
                "model": "tiny-dense",
                "prefix_tokens": [1, 2],
                "arms": [{"id": "a", "suffix_tokens": [3]}]
            }),
            &ctl,
        )
        .unwrap_err();
        assert!(crate::ops::is_cancelled(&err_splice));

        let err_xray = static_xray(
            &ctx,
            json!({
                "model": "tiny-dense",
                "axes": [{"name": "a", "positive_tokens": [1], "negative_tokens": [2]}]
            }),
            &ctl,
        )
        .unwrap_err();
        assert!(crate::ops::is_cancelled(&err_xray));

        let err_ctrl = steer_controls(
            &ctx,
            json!({"action": "orthogonal_null", "target": [1.0, 2.0, 3.0]}),
            &ctl,
        )
        .unwrap_err();
        assert!(crate::ops::is_cancelled(&err_ctrl));
    }

    #[test]
    fn schema_caps_and_tuned_lens_capture_governor_are_enforced() {
        // Verify JSON Schema maximum bounds match code caps.
        let sc_schema = steer_controls_schema();
        assert_eq!(sc_schema["properties"]["n_perm"]["maximum"], 10000);
        assert_eq!(sc_schema["properties"]["denoise_components"]["maximum"], 64);

        let ps_schema = prefix_splice_eval_schema();
        assert_eq!(
            ps_schema["properties"]["arms"]["items"]["properties"]["max_gen_tokens"]["maximum"],
            65536
        );

        let xr_schema = static_xray_schema();
        assert_eq!(xr_schema["properties"]["axes"]["maxItems"], 256);
        assert_eq!(xr_schema["properties"]["top_k"]["maximum"], 4096);
        assert_eq!(xr_schema["properties"]["n_null_axes"]["minimum"], 1);
        assert_eq!(xr_schema["properties"]["n_null_axes"]["maximum"], 64);

        // Verify handler enforces static_xray axes and top_k caps.
        let ctx_caps = tiny_ctx();
        let admin_caps = Caller::cli();
        let too_many_axes: Vec<Value> = (0..257)
            .map(|i| json!({"name": format!("ax_{i}"), "positive_tokens": [1], "negative_tokens": [2]}))
            .collect();
        assert!(call_op(
            &ctx_caps,
            &admin_caps,
            "static_xray",
            json!({"model": "tiny-dense", "axes": too_many_axes}),
        )
        .is_err());
        assert!(call_op(
            &ctx_caps,
            &admin_caps,
            "static_xray",
            json!({
                "model": "tiny-dense",
                "axes": [{"name": "a", "positive_tokens": [1], "negative_tokens": [2]}],
                "top_k": 4097
            }),
        )
        .is_err());

        // Verify tuned_lens fit_and_eval exposes full validation & overfit diagnostics.
        let fit_diag = call_op(
            &ctx_caps,
            &admin_caps,
            "tuned_lens",
            json!({
                "model": "tiny-dense",
                "mode": "fit_and_eval",
                "tokens": [1, 2, 3, 4, 5, 6, 7, 8],
                "train_tokens": [
                    [1, 2, 3, 4, 5, 6, 7, 8],
                    [1, 9, 10, 11, 12, 13, 14, 15]
                ],
                "rank": 4,
                "k": 3
            }),
        )
        .expect("tuned_lens fit_and_eval diagnostics");
        assert!(fit_diag.get("val_mse_raw").is_some());
        assert!(fit_diag.get("val_mse_tuned").is_some());
        assert!(fit_diag.get("selected_ridge_lambda").is_some());
        assert!(fit_diag.get("overfit_warning").is_some());
        assert_eq!(fit_diag["train_eval_overlap"], true);
        assert!(fit_diag["warnings"].is_array());
        let first_layer = &fit_diag["translator_layers"][0];
        assert!(first_layer.get("val_mse_raw").is_some());
        assert!(first_layer.get("val_mse_tuned").is_some());
        assert!(first_layer.get("selected_ridge_lambda").is_some());
        assert!(first_layer.get("overfit_warning").is_some());
        assert!(first_layer.get("warnings").is_some());

        // Verify prefix_splice_eval passes top_p through even when temperature is omitted.
        let splice_top_p = call_op(
            &ctx_caps,
            &admin_caps,
            "prefix_splice_eval",
            json!({
                "model": "tiny-dense",
                "prefix_tokens": [1, 2, 3],
                "arms": [{
                    "id": "nucleus_only",
                    "suffix_tokens": [4],
                    "max_gen_tokens": 3,
                    "seed": 7,
                    "top_p": 0.8
                }]
            }),
        )
        .expect("prefix_splice_eval top_p without temperature");
        assert_eq!(splice_top_p["report"]["arms"][0]["generated_tokens"].as_array().unwrap().len(), 3);

        // Verify non-Operator Researcher cannot trip global Tier-4 latch via observe_token.
        let researcher = Caller::cli().with_principal(Principal {
            id: "user:researcher_obs".into(),
            name: "res".into(),
            role: Role::Researcher,
            auth_method: "session".into(),
            ..Principal::local_admin()
        });
        let operator = Caller::cli().with_principal(Principal {
            id: "user:operator_obs".into(),
            name: "op".into(),
            role: Role::Operator,
            auth_method: "session".into(),
            ..Principal::local_admin()
        });
        let res_obs = call_op(
            &ctx_caps,
            &researcher,
            "steer_guard",
            json!({
                "action": "observe_token",
                "token_id": 42,
                "turbulence": 99.0,
                "suppression_gap": 0.99
            }),
        )
        .expect("researcher observe_token");
        assert_eq!(res_obs["global_guard_applied"], false);
        assert_eq!(res_obs["status"]["session_latched_tier4"], false);
        assert_eq!(res_obs["interoception_window_tokens"], 1);

        let op_obs = call_op(
            &ctx_caps,
            &operator,
            "steer_guard",
            json!({
                "action": "observe_token",
                "token_id": 42,
                "turbulence": 99.0,
                "suppression_gap": 0.99
            }),
        )
        .expect("operator observe_token");
        assert_eq!(op_obs["global_guard_applied"], true);
        assert_eq!(op_obs["status"]["session_latched_tier4"], true);

        // Verify tuned_lens reserves capture bytes against the memory governor.
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join("fixtures")
            .join("root_tiny");
        // First load the model with ample room, then verify a tight budget refuses captures.
        let tiny_probe = Arc::new(FixedProbe::machine(16 << 20, 1 << 20, 4));
        let gov = Governor::new(tiny_probe, Default::default(), None);
        let tight_ctx = Ctx::open_with(root, gov).expect("open tight Ctx");
        let admin = Caller::cli();
        let res = call_op(
            &tight_ctx,
            &admin,
            "tuned_lens",
            json!({
                "model": "tiny-dense",
                "mode": "diagnose",
                "tokens": [1, 2, 3, 4, 5, 6, 7, 8],
                "mem_guard": "enforce"
            }),
        );
        assert!(res.is_err(), "expected tight memory governor to refuse tuned_lens");
    }
}
