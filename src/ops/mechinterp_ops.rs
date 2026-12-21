//! Unified bus operations for Wave 1 mechanistic interpretability, skeptical controls,
//! lease-bounded steering safety, flight-recorder telemetry, hybrid anatomy, warm-prefix
//! CoW state splicing, and fail-closed GPU exclusivity guard.

use super::{args, bad, parse_quant, quant_name, Cancelled, Ctx, JobCtl};
use crate::eval::prefix_splice::{TrialArm, WarmPrefixSplicer};
use crate::trace::flight_recorder::{EventKind, FlightSession};
use crate::gguf::{GgufFile, GgufValue};
use crate::gpu_guard::{probe_gpu_guard, GpuGuardConfig};
use crate::model::{QuantMode, QuantPlan};
use crate::steer::controls::{
    cosine_similarity, evaluate_probe_controls, export_calibrated_pair, matched_orthogonal_null,
    matched_orthogonal_null_layers, neutral_pca_denoise, paired_difference_in_means,
    summarize_dose_curve, ContrastiveSample, DoseCoherenceCriteria, DosePoint, SkepticalConfig,
    DEFAULT_PERMUTATIONS, DEFAULT_SEED,
};
use crate::steer::guard::{
    compute_rel_norm, verify_chain, EngageRequest, SteeringGuard, TelemetrySample,
};
use crate::steer::xray::{
    scan_gguf_xray, scan_model_xray, scan_safetensors_xray, ConceptAxis, XraySpec,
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

fn guard_status_json(guard: &SteeringGuard, now: DateTime<Utc>) -> Value {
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
        "audit_errors": guard.audit_errors(),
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
                "description": "Concept axes to project weights onto; each provides either explicit residual `direction` or unembedding `positive_tokens`/`negative_tokens`.",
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
            "top_k": {"type": "integer", "minimum": 0, "default": 32, "description": "Maximum top hits kept per unit class (shared, routers, routed)."},
            "seed": {"type": "integer", "minimum": 0, "default": 20261220, "description": "Deterministic PRNG seed for the matched orthogonal random null axis."},
            "include_routed_experts": {"type": "boolean", "default": false, "description": "Also stream routed MoE expert FFN down-projections."},
            "layers": {"type": "array", "items": {"type": "integer", "minimum": 0}, "description": "Optional layer indices to scan (all layers when omitted)."}
        },
        "required": ["axes"],
        "additionalProperties": false
    })
}

pub fn static_xray(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: StaticXrayArgs = args(a)?;
    if a.axes.is_empty() {
        return Err(bad("static_xray: `axes` must contain at least one concept axis"));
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
        top_k: a.top_k.unwrap_or(32),
        seed: a.seed.unwrap_or(20261220),
        include_routed_experts: a.include_routed_experts.unwrap_or(false),
        layers: a.layers,
    };

    match (a.model, a.path) {
        (Some(_), Some(_)) => Err(bad("static_xray: give `model` or `path`, not both")),
        (None, None) => Err(bad("static_xray: give either `model` or `path`")),
        (Some(model_ref), None) => {
            let (entry, m) = ctx.model(&model_ref)?;
            let report = scan_model_xray(&m, &spec).map_err(|e| bad(format!("{e:#}")))?;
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
            let report = if is_gguf {
                scan_gguf_xray(&p, &spec)
            } else {
                scan_safetensors_xray(&p, &spec)
            }
            .map_err(|e| bad(format!("{e:#}")))?;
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
                include_mid: a.include_mid.unwrap_or(false),
                filter,
            };
            let tl_model =
                trace_err(fit_tuned_lens(&m, &train_seqs, &fit_cfg, &ctl.cancel, &mut progress))?;
            let eval_spec = LensSpec {
                tokens: eval_tokens,
                common,
                positions: a.positions,
                k,
                include_mid: a.include_mid.unwrap_or(false),
            };
            let report =
                trace_err(run_tuned_lens(&m, &tl_model, &eval_spec, &ctl.cancel, &mut progress))?;
            let translator_layers: Vec<Value> = tl_model
                .layers
                .iter()
                .map(|l| {
                    json!({
                        "site": l.site,
                        "layer_index": l.layer_index,
                        "rank": l.rank,
                        "train_mse_raw": l.train_mse_raw,
                        "train_mse_tuned": l.train_mse_tuned,
                        "n_samples": l.n_samples,
                    })
                })
                .collect();
            Ok(ctx.finish(
                "tuned_lens",
                json!({
                    "mode": "fit_and_eval",
                    "model": entry.id,
                    "filter_report": tl_model.filter_report,
                    "translator_layers": translator_layers,
                    "report": report,
                }),
                &[&entry],
            ))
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
}

pub fn steer_controls_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["evaluate", "orthogonal_null", "dose_curve", "export_gguf_pair"],
                "description": "Control operation: paired diff-in-means + LODO + permutation null (`evaluate`), matched orthogonal null synthesis (`orthogonal_null`), relative-norm dose-coherence window analysis (`dose_curve`), or calibrated GGUF v3 target+null export (`export_gguf_pair`)."
            },
            "samples": {
                "type": "array",
                "description": "Contrastive activation samples (`{scenario_id, domain, positive, activation}`) for `evaluate`.",
                "items": {"type": "object"}
            },
            "val_fraction": {"type": "number", "minimum": 0.01, "maximum": 0.99, "default": 0.25, "description": "Scenario-disjoint validation fraction for `evaluate`."},
            "n_perm": {"type": "integer", "minimum": 1, "default": 1000, "description": "Shuffled-label permutation count `B` for `evaluate`."},
            "seed": {"type": "integer", "minimum": 0, "description": "Deterministic PRNG seed for splits, permutations, and orthogonal null synthesis."},
            "denoise_components": {"type": "integer", "minimum": 0, "default": 0, "description": "Number of neutral-activation PCA nuisance components to project out."},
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
            "calibrated_dose": {"type": "number", "default": 0.1, "description": "Calibrated relative steering dose written into GGUF metadata."}
        },
        "required": ["action"],
        "additionalProperties": false
    })
}

pub fn steer_controls(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: SteerControlsArgs = args(a)?;
    let seed = a.seed.unwrap_or(DEFAULT_SEED);

    match a.action.as_str() {
        "evaluate" => {
            let samples = a
                .samples
                .ok_or_else(|| bad("steer_controls (evaluate): `samples` array is required"))?;
            let paired =
                paired_difference_in_means(&samples).map_err(|e| bad(format!("{e:#}")))?;
            let denoise_components = a.denoise_components.unwrap_or(0);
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
            let cfg = SkepticalConfig {
                val_fraction: a.val_fraction.unwrap_or(0.25),
                n_perm: a.n_perm.unwrap_or(DEFAULT_PERMUTATIONS),
                seed,
                denoise_components,
                alpha_p_value: a.alpha_p_value.unwrap_or(0.01),
                min_lodo_auroc: a.min_lodo_auroc.unwrap_or(0.65),
            };
            let skeptical =
                evaluate_probe_controls(&samples, &cfg).map_err(|e| bad(format!("{e:#}")))?;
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
        "orthogonal_null" => match (a.target, a.target_layers) {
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
        },
        "dose_curve" => {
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
            let out_dir_str = a
                .out_dir
                .ok_or_else(|| bad("steer_controls (export_gguf_pair): `out_dir` is required"))?;
            let label = a
                .label
                .ok_or_else(|| bad("steer_controls (export_gguf_pair): `label` is required"))?;
            let target_layers = a.target_layers.ok_or_else(|| {
                bad("steer_controls (export_gguf_pair): `target_layers` map is required")
            })?;
            let null_layers = match a.null_layers {
                Some(nl) => nl,
                None => matched_orthogonal_null_layers(&target_layers, None, seed)
                    .map_err(|e| bad(format!("{e:#}")))?,
            };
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
        other => Err(bad(format!(
            "steer_controls: unknown action {other:?} (expected \"evaluate\", \"orthogonal_null\", \"dose_curve\", or \"export_gguf_pair\")"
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
            "admin_id": {"type": "string", "description": "Operator/admin identifier required for `admin_reset_tier4`."},
            "enabled": {"type": "boolean", "description": "Target state for `set_mutation_enabled` kill-switch."},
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
            let status = guard_status_json(&guard, now);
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
            let status = guard_status_json(&guard, now);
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
            let status = guard_status_json(&guard, now);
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
            let status = guard_status_json(&guard, now);
            Ok(ctx.finish("steer_guard", json!({"action": "disarm", "status": status}), &[]))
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

            let (relief_event, status, token_index) = {
                let mut guard = ctx.steer_guard.lock().unwrap_or_else(|p| p.into_inner());
                let mut valve = ctx.relief_valve.lock().unwrap_or_else(|p| p.into_inner());
                let ev = guard
                    .observe_token(&mut valve, token_id, turbulence, suppression_gap, now)
                    .map_err(|e| bad(format!("{e:#}")))?;
                let st = guard_status_json(&guard, now);
                (ev, st, valve.tokens_seen())
            };

            let window_tokens = {
                let mut win = ctx.interoception.lock().unwrap_or_else(|p| p.into_inner());
                win.push(TelemetrySample {
                    token_index,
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

            Ok(ctx.finish(
                "steer_guard",
                json!({
                    "action": "observe_token",
                    "token_index": token_index,
                    "relief_event": relief_event,
                    "interoception_window_tokens": window_tokens,
                    "status": status,
                }),
                &[],
            ))
        }
        "end_turn" => {
            let mut guard = ctx.steer_guard.lock().unwrap_or_else(|p| p.into_inner());
            let mut valve = ctx.relief_valve.lock().unwrap_or_else(|p| p.into_inner());
            guard.end_turn(now).map_err(|e| bad(format!("{e:#}")))?;
            valve.reset_turn();
            let status = guard_status_json(&guard, now);
            Ok(ctx.finish("steer_guard", json!({"action": "end_turn", "status": status}), &[]))
        }
        "admin_reset_tier4" => {
            let admin_id = a.admin_id.ok_or_else(|| {
                bad("steer_guard (admin_reset_tier4): `admin_id` is required")
            })?;
            let reason = a
                .reason
                .ok_or_else(|| bad("steer_guard (admin_reset_tier4): `reason` is required"))?;
            let mut guard = ctx.steer_guard.lock().unwrap_or_else(|p| p.into_inner());
            guard
                .admin_reset_tier4_latch(&admin_id, &reason, now)
                .map_err(|e| bad(format!("{e:#}")))?;
            let status = guard_status_json(&guard, now);
            Ok(ctx.finish(
                "steer_guard",
                json!({"action": "admin_reset_tier4", "status": status}),
                &[],
            ))
        }
        "set_mutation_enabled" => {
            let enabled = a.enabled.ok_or_else(|| {
                bad("steer_guard (set_mutation_enabled): `enabled` boolean is required")
            })?;
            let mut guard = ctx.steer_guard.lock().unwrap_or_else(|p| p.into_inner());
            guard.set_mutation_enabled(enabled);
            let status = guard_status_json(&guard, now);
            Ok(ctx.finish(
                "steer_guard",
                json!({
                    "action": "set_mutation_enabled",
                    "enabled": enabled,
                    "status": status,
                }),
                &[],
            ))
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

    let mut snapshot = {
        let win = ctx.interoception.lock().unwrap_or_else(|p| p.into_inner());
        win.snapshot_at(now)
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
        guard_status_json(&guard, now)
    };

    Ok(ctx.finish(
        "interocept",
        json!({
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
}

pub fn flight_recorder_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["demo", "load", "save", "jump"],
                "description": "Flight-recorder operation: synthetic demo session (`demo`), load archive directory (`load`), persist session directory (`save`), or jump to next/previous event pin (`jump`)."
            },
            "dir": {"type": "string", "description": "Existing flight-recorder archive directory to read (`load` or `jump`)."},
            "out_dir": {"type": "string", "description": "Output directory where `manifest.json`, `neural.jsonl`, `events.jsonl`, and optional `logit_lens_replay.jsonl` are written (`save`)."},
            "session": {"type": "object", "description": "Inline `FlightSession` object for `save` (defaults to synthetic demo when omitted) or `jump`."},
            "direction": {"type": "string", "enum": ["next", "prev"], "default": "next", "description": "Jump direction (`next` or `prev`) for `jump`."},
            "current_idx": {"type": "integer", "minimum": 0, "default": 0, "description": "Current frame index for `jump`."},
            "kind": {"type": "string", "enum": ["steering", "relief_alarm", "tool_call", "suppression_spike", "checkpoint"], "description": "Optional event pin kind filter for `jump`."}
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
            let p = crate::registry::expand_home(out_dir_str.trim());
            let session = a.session.unwrap_or_else(FlightSession::synthetic_demo_session);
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
        other => Err(bad(format!(
            "flight_recorder: unknown action {other:?} (expected \"demo\", \"load\", \"save\", or \"jump\")"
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
            ("gguf", HybridArchitectureMap::from_gguf_metadata(&meta), None)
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
struct SpliceArmArg {
    id: String,
    #[serde(default)]
    suffix_text: Option<String>,
    #[serde(default)]
    suffix_tokens: Option<Vec<u32>>,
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
                        "max_gen_tokens": {"type": "integer", "minimum": 0, "description": "Optional continuation tokens to generate after scoring the suffix."},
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

pub fn prefix_splice_eval(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: PrefixSpliceEvalArgs = args(a)?;
    if a.arms.is_empty() {
        return Err(bad("prefix_splice_eval: `arms` must contain at least one trial arm"));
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
        let suffix_tokens = match (arm.suffix_text, arm.suffix_tokens) {
            (Some(_), Some(_)) => {
                return Err(bad(format!(
                    "prefix_splice_eval: arm {:?} cannot specify both `suffix_text` and `suffix_tokens`",
                    arm.id
                )));
            }
            (Some(t), None) => ctx.tok.encode(&t, !has_prefix, false),
            (None, Some(toks)) => toks,
            (None, None) => Vec::new(),
        };
        let mut ta = TrialArm::new(arm.id, suffix_tokens).with_seed(arm.seed.unwrap_or(0));
        if let Some(mg) = arm.max_gen_tokens {
            ta = ta.with_max_gen_tokens(mg);
        }
        if let Some(temp) = arm.temperature {
            ta = ta.with_sampling(temp, arm.top_p.unwrap_or(1.0));
        }
        trial_arms.push(ta);
    }

    let splicer = match a.capacity {
        Some(cap) => WarmPrefixSplicer::with_capacity(m.clone(), quant, cap, &prefix_tokens),
        None => WarmPrefixSplicer::new(m.clone(), quant, &prefix_tokens),
    }
    .map_err(|e| bad(format!("{e:#}")))?;

    let report = match a.baseline_id.as_deref() {
        Some(base) => splicer.evaluate_with_baseline(&trial_arms, base),
        None => splicer.evaluate(&trial_arms),
    }
    .map_err(|e| bad(format!("{e:#}")))?;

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
        json!({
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
                "target_layers": {"0": [0.5, -0.5, 0.25, 0.1]}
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

        let inter_res = call_op(&ctx, &viewer, "interocept", json!({"min_window_tokens": 4}))
            .expect("viewer interocept");
        assert_eq!(inter_res["snapshot"]["window_tokens"], 1);
        assert_eq!(inter_res["snapshot"]["stable_window"], false);
        assert_eq!(inter_res["guard_status"]["armed"], true);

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

        // 6. flight_recorder: demo, save, load, jump
        let fr_demo = call_op(&ctx, &admin, "flight_recorder", json!({"action": "demo"}))
            .expect("flight_recorder demo");
        assert_eq!(fr_demo["has_offline_lens"], true);

        let fr_dir = work.join("flight_session");
        let fr_save = call_op(
            &ctx,
            &admin,
            "flight_recorder",
            json!({"action": "save", "out_dir": fr_dir.to_str().unwrap()}),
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
        assert_eq!(gpu_res["gpu_guard"]["safe_to_acquire"], true);
        assert_eq!(gpu_res["node_lifecycle"]["state"], "cold");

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
}
