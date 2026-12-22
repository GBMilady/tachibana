//! Read-only spectral weight & adapter X-Ray operations (`xray_lora`).
//!
//! Computes exact factored singular-value spectra of LoRA / `LNLR` Cart-LoRA adapters via
//! thin Householder QR + small-core Jacobi SVD (`tachibana_core::spectral`), matrix-free
//! multi-adapter overlap/collision matrices, and FP32-vs-packed quantization damage
//! without ever materializing dense `[out_dim, in_dim]` weight deltas.

use super::{args, bad, Ctx, JobCtl};
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::Path;
use tachibana_core::lora::{Adapter as LnlrAdapter, WeightFmt, SCRATCH_MAX, TARGETS};
use tachibana_core::peft::PeftAdapter;
use tachibana_core::spectral::{
    factored_lora_overlap, factored_lora_spectrum, FactoredSpectrum, MAX_FACTORED_RANK,
};

pub const SCHEMA_XRAY_LORA: &str = "tachibana/xray-lora/v1";

fn default_energy() -> f64 {
    0.99
}

#[derive(Debug, Clone)]
struct LoadedPair {
    layer: usize,
    target: String,
    a: Vec<f32>,
    b: Vec<f32>,
    rank: usize,
    in_dim: usize,
    out_dim: usize,
    gain: f64,
    gain_rule: String,
}

#[derive(Debug, Clone)]
struct LoadedAdapter {
    name: String,
    format: String,
    weight_fmt: Option<WeightFmt>,
    lnlr_payload_bytes: Option<usize>,
    pairs: Vec<LoadedPair>,
    lnlr_meta: Option<LnlrMeta>,
}

#[derive(Debug, Clone)]
struct LnlrMeta {
    n_layers: usize,
    rank: usize,
    fmt: WeightFmt,
    payload_bytes_current: usize,
    per_rank_bytes_fp32: usize,
    per_rank_bytes_int8: usize,
    per_rank_bytes_q4: usize,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct InlinePairSpec {
    layer: usize,
    target: String,
    in_dim: usize,
    out_dim: usize,
    #[serde(default)]
    rank: Option<usize>,
    #[serde(default)]
    a: Option<Vec<f32>>,
    #[serde(default)]
    b: Option<Vec<f32>>,
    /// Optional rank-1 `{u, v, sigma}` shorthand (`ΔW = sigma * u * v^T`, `u: [out_dim]`, `v: [in_dim]`).
    #[serde(default)]
    u: Option<Vec<f32>>,
    #[serde(default)]
    v: Option<Vec<f32>>,
    #[serde(default)]
    sigma: Option<f64>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct InlineAdapterSpec {
    name: String,
    #[serde(default)]
    rank: Option<usize>,
    #[serde(default)]
    alpha: Option<f32>,
    #[serde(default)]
    use_rslora: bool,
    pairs: Vec<InlinePairSpec>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum AdapterInput {
    Path(String),
    Inline(InlineAdapterSpec),
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct XrayLoraArgs {
    /// One or more adapter paths (LNLR binary, PEFT directory, or `.safetensors`) or inline specs.
    adapters: Vec<AdapterInput>,
    /// Optional FP32 reference adapter (path or inline spec) to compute `quant_damage` against.
    #[serde(default)]
    reference: Option<AdapterInput>,
    /// Cumulative squared singular-value energy threshold for `rank_at_energy` (default `0.99`).
    #[serde(default = "default_energy")]
    energy: f64,
}

#[derive(Debug, Clone, Serialize)]
struct PairReport {
    layer: usize,
    target: String,
    in_dim: usize,
    out_dim: usize,
    gain: f64,
    gain_rule: String,
    spectrum: FactoredSpectrum,
}

#[derive(Debug, Clone, Serialize)]
struct CartridgeBudgetReport {
    weight_fmt: String,
    current_rank: usize,
    current_payload_bytes: usize,
    fits_n64_scratch: bool,
    scratch_max_bytes: usize,
    max_rank_at_energy: usize,
    projected_bytes_at_energy_fp32: usize,
    projected_bytes_at_energy_int8: usize,
    projected_bytes_at_energy_q4_0: usize,
}

#[derive(Debug, Clone, Serialize)]
struct AdapterReport {
    name: String,
    format: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    weight_fmt: Option<String>,
    pair_count: usize,
    total_frob: f64,
    mean_stable_rank: f64,
    mean_shannon_rank: f64,
    mean_top1_share: f64,
    max_rank_at_energy: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    cartridge_budget: Option<CartridgeBudgetReport>,
    pairs: Vec<PairReport>,
}

#[derive(Debug, Clone, Serialize)]
struct QuantDamageEntry {
    adapter: String,
    compared_pairs: usize,
    aggregate_rel_frob_error: Option<f64>,
    max_pair_rel_frob_error: Option<f64>,
    mean_cosine_to_ref: Option<f64>,
    per_pair: Vec<Value>,
}

fn canonical_target(raw: &str) -> String {
    match raw {
        "q_proj" | "wq" => "q".to_string(),
        "k_proj" | "wk" => "k".to_string(),
        "v_proj" | "wv" => "v".to_string(),
        "o_proj" | "wo" => "o".to_string(),
        "gate_proj" => "w1".to_string(),
        "down_proj" => "w2".to_string(),
        "up_proj" => "w3".to_string(),
        other => other.to_string(),
    }
}

fn load_adapter_from_path(ctx: &Ctx, raw: &str) -> Result<LoadedAdapter> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("adapter path must not be empty");
    }
    let path = crate::registry::expand_home(trimmed);
    if let Some(principal) = crate::auth::current_principal() {
        principal.paths.check_read(&path, &ctx.root)?;
    }
    if path.is_dir() {
        return load_peft_adapter(&path);
    }
    let bytes = std::fs::read(&path).with_context(|| format!("reading adapter {}", path.display()))?;
    if bytes.len() >= 4 && &bytes[..4] == b"LNLR" {
        let lnlr = LnlrAdapter::from_lnlr(&bytes)
            .with_context(|| format!("parsing LNLR {}", path.display()))?;
        return Ok(from_lnlr(lnlr, "lnlr_v1"));
    }
    // Check if it is a PEFT safetensors file first (supports rsLoRA/alpha_pattern/DoRA guard);
    // fall back to Tachibana's LNLR safetensors layout (`layers.{i}.{target}.lora_{A,B}`).
    match load_peft_adapter(&path) {
        Ok(loaded) => Ok(loaded),
        Err(peft_err) => {
            if peft_err.to_string().contains("DoRA") {
                return Err(peft_err);
            }
            let stem = path
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "adapter".into());
            let lnlr = LnlrAdapter::from_safetensors(&bytes, &stem, None, None).with_context(|| {
                format!(
                    "failed to load {} as PEFT ({peft_err}) or LNLR safetensors",
                    path.display()
                )
            })?;
            Ok(from_lnlr(lnlr, "lnlr_safetensors"))
        }
    }
}

fn load_peft_adapter(path: &Path) -> Result<LoadedAdapter> {
    let peft = PeftAdapter::load(path)?;
    let mut pairs = Vec::new();
    for (layer, target, a, b, rank, in_dim, out_dim, gain, rule) in peft.iter_pairs() {
        pairs.push(LoadedPair {
            layer,
            target: target.to_string(),
            a: a.to_vec(),
            b: b.to_vec(),
            rank,
            in_dim,
            out_dim,
            gain: gain as f64,
            gain_rule: rule.to_string(),
        });
    }
    Ok(LoadedAdapter {
        name: peft.name,
        format: if peft.use_rslora {
            "peft_rslora".to_string()
        } else {
            "peft_lora".to_string()
        },
        weight_fmt: Some(WeightFmt::Fp32),
        lnlr_payload_bytes: None,
        pairs,
        lnlr_meta: None,
    })
}

fn from_lnlr(lnlr: LnlrAdapter, format: &str) -> LoadedAdapter {
    let gain = lnlr.gain() as f64;
    let mut pairs = Vec::new();
    for l in 0..lnlr.n_layers {
        for (t_idx, &t_name) in TARGETS.iter().enumerate() {
            if let Some((a, b, rank, in_dim, out_dim)) = lnlr.layer_matrices_with_dims(l, t_idx) {
                pairs.push(LoadedPair {
                    layer: l,
                    target: t_name.to_string(),
                    a: a.to_vec(),
                    b: b.to_vec(),
                    rank,
                    in_dim,
                    out_dim,
                    gain,
                    gain_rule: "lora:alpha/r".to_string(),
                });
            }
        }
    }
    let payload_current = lnlr.payload_bytes(lnlr.weight_fmt);
    let meta = LnlrMeta {
        n_layers: lnlr.n_layers,
        rank: lnlr.rank,
        fmt: lnlr.weight_fmt,
        payload_bytes_current: payload_current,
        per_rank_bytes_fp32: lnlr.payload_bytes_for_rank(1, WeightFmt::Fp32),
        per_rank_bytes_int8: lnlr.payload_bytes_for_rank(1, WeightFmt::Int8),
        per_rank_bytes_q4: lnlr.payload_bytes_for_rank(1, WeightFmt::Q4_0),
    };
    LoadedAdapter {
        name: lnlr.name,
        format: format.to_string(),
        weight_fmt: Some(lnlr.weight_fmt),
        lnlr_payload_bytes: Some(payload_current),
        pairs,
        lnlr_meta: Some(meta),
    }
}

fn load_inline_adapter(spec: InlineAdapterSpec) -> Result<LoadedAdapter> {
    if spec.pairs.is_empty() {
        bail!("inline adapter {:?} must contain at least one pair", spec.name);
    }
    let mut pairs = Vec::with_capacity(spec.pairs.len());
    for p in spec.pairs {
        if let (Some(u), Some(v)) = (p.u, p.v) {
            if u.len() != p.out_dim || v.len() != p.in_dim {
                bail!(
                    "rank-1 pair at layer {} target {} expected u[{}] and v[{}], got {} and {}",
                    p.layer,
                    p.target,
                    p.out_dim,
                    p.in_dim,
                    u.len(),
                    v.len()
                );
            }
            let sigma = p.sigma.unwrap_or(1.0);
            pairs.push(LoadedPair {
                layer: p.layer,
                target: p.target,
                a: v,
                b: u,
                rank: 1,
                in_dim: p.in_dim,
                out_dim: p.out_dim,
                gain: sigma,
                gain_rule: "rank1:sigma".to_string(),
            });
            continue;
        }
        let a = p.a.ok_or_else(|| anyhow::anyhow!("pair at layer {} target {} requires `a`/`b` or `u`/`v`", p.layer, p.target))?;
        let b = p.b.ok_or_else(|| anyhow::anyhow!("pair at layer {} target {} requires `b` alongside `a`", p.layer, p.target))?;
        let rank = p.rank.or(spec.rank).unwrap_or(0);
        if rank == 0 || rank > MAX_FACTORED_RANK {
            bail!("inline adapter {:?} rank {rank} outside 1..={MAX_FACTORED_RANK}", spec.name);
        }
        if a.len() != rank * p.in_dim || b.len() != p.out_dim * rank {
            bail!(
                "inline adapter {:?} layer {} target {} matrix shape mismatch",
                spec.name,
                p.layer,
                p.target
            );
        }
        let alpha = spec.alpha.unwrap_or(rank as f32);
        let (gain, rule) = if spec.use_rslora {
            ((alpha as f64) / (rank as f64).sqrt(), "rslora:alpha/sqrt(r)")
        } else {
            ((alpha as f64) / (rank as f64), "lora:alpha/r")
        };
        pairs.push(LoadedPair {
            layer: p.layer,
            target: p.target,
            a,
            b,
            rank,
            in_dim: p.in_dim,
            out_dim: p.out_dim,
            gain,
            gain_rule: rule.to_string(),
        });
    }
    Ok(LoadedAdapter {
        name: spec.name,
        format: if spec.use_rslora {
            "inline_rslora".to_string()
        } else {
            "inline_lora".to_string()
        },
        weight_fmt: Some(WeightFmt::Fp32),
        lnlr_payload_bytes: None,
        pairs,
        lnlr_meta: None,
    })
}

fn load_input(ctx: &Ctx, input: AdapterInput) -> Result<LoadedAdapter> {
    match input {
        AdapterInput::Path(p) => load_adapter_from_path(ctx, &p),
        AdapterInput::Inline(spec) => load_inline_adapter(spec),
    }
}

pub fn xray_lora_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "adapters": {
                "type": "array",
                "minItems": 1,
                "description": "One or more adapters to inspect: file/directory paths (LNLR v1 cartridge, HuggingFace PEFT dir, or .safetensors) or inline `{name, rank, alpha, use_rslora?, pairs}` / rank-1 `{u, v, sigma}` specs.",
                "items": {
                    "oneOf": [
                        {"type": "string"},
                        {"type": "object"}
                    ]
                }
            },
            "reference": {
                "oneOf": [
                    {"type": "string"},
                    {"type": "object"}
                ],
                "description": "Optional FP32 reference adapter (path or inline spec) used to measure exact quantization damage (`quant_damage`) against packed INT8/Q4_0 LNLR cartridges."
            },
            "energy": {
                "type": "number",
                "minimum": 0.01,
                "maximum": 1.0,
                "default": 0.99,
                "description": "Cumulative squared singular-value energy threshold for `rank_at_energy` (default 0.99)."
            }
        },
        "required": ["adapters"],
        "additionalProperties": false
    })
}

pub fn xray_lora(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    ctl.check()?;
    let a: XrayLoraArgs = args(a)?;
    if a.adapters.is_empty() {
        return Err(bad("xray_lora: `adapters` must contain at least one entry"));
    }
    if !a.energy.is_finite() || a.energy <= 0.0 || a.energy > 1.0 {
        return Err(bad(format!(
            "xray_lora: `energy` ({}) must be in (0.0, 1.0]",
            a.energy
        )));
    }

    let mut loaded = Vec::with_capacity(a.adapters.len());
    for item in a.adapters {
        ctl.check()?;
        loaded.push(load_input(ctx, item).map_err(|e| bad(format!("xray_lora: {e:#}")))?);
    }
    let reference = match a.reference {
        Some(r) => Some(load_input(ctx, r).map_err(|e| bad(format!("xray_lora reference: {e:#}")))?),
        None => None,
    };

    let mut reports = Vec::with_capacity(loaded.len());
    let mut warnings: Vec<String> = Vec::new();

    for ad in &loaded {
        ctl.check()?;
        let mut pair_reports = Vec::with_capacity(ad.pairs.len());
        let mut total_e = 0.0f64;
        let mut stable_sum = 0.0f64;
        let mut shannon_sum = 0.0f64;
        let mut top1_sum = 0.0f64;
        let mut max_rank_at_e = 0usize;

        for p in &ad.pairs {
            let spec = factored_lora_spectrum(&p.a, &p.b, p.rank, p.in_dim, p.out_dim, p.gain, a.energy)
                .map_err(|e| bad(format!("xray_lora ({} L{}.{}): {e:#}", ad.name, p.layer, p.target)))?;
            total_e += spec.frob * spec.frob;
            stable_sum += spec.stable_rank;
            shannon_sum += spec.shannon_rank;
            top1_sum += spec.top1_share;
            max_rank_at_e = max_rank_at_e.max(spec.rank_at_energy);
            pair_reports.push(PairReport {
                layer: p.layer,
                target: p.target.clone(),
                in_dim: p.in_dim,
                out_dim: p.out_dim,
                gain: p.gain,
                gain_rule: p.gain_rule.clone(),
                spectrum: spec,
            });
        }
        let n = pair_reports.len().max(1) as f64;
        let cartridge_budget = ad.lnlr_meta.as_ref().map(|meta| {
            let k = max_rank_at_e.max(1);
            if meta.payload_bytes_current > SCRATCH_MAX {
                warnings.push(format!(
                    "adapter {:?} current {} payload ({} B) exceeds N64 SCRATCH_MAX ({} B)",
                    ad.name,
                    meta.fmt.label(),
                    meta.payload_bytes_current,
                    SCRATCH_MAX
                ));
            }
            if meta.fmt == WeightFmt::Q4_0 && max_rank_at_e > 0 {
                warnings.push(format!(
                    "adapter {:?} uses Q4_0 payload: orthogonal subspace edits suffer elevated rounding leak vs INT8/FP32",
                    ad.name
                ));
            }
            let _ = meta.n_layers;
            CartridgeBudgetReport {
                weight_fmt: meta.fmt.label().to_string(),
                current_rank: meta.rank,
                current_payload_bytes: meta.payload_bytes_current,
                fits_n64_scratch: meta.payload_bytes_current <= SCRATCH_MAX,
                scratch_max_bytes: SCRATCH_MAX,
                max_rank_at_energy: max_rank_at_e,
                projected_bytes_at_energy_fp32: meta.per_rank_bytes_fp32.saturating_mul(k),
                projected_bytes_at_energy_int8: meta.per_rank_bytes_int8.saturating_mul(k),
                projected_bytes_at_energy_q4_0: meta.per_rank_bytes_q4.saturating_mul(k),
            }
        });
        reports.push(AdapterReport {
            name: ad.name.clone(),
            format: ad.format.clone(),
            weight_fmt: ad.weight_fmt.map(|f| f.label().to_string()),
            pair_count: pair_reports.len(),
            total_frob: total_e.sqrt(),
            mean_stable_rank: stable_sum / n,
            mean_shannon_rank: shannon_sum / n,
            mean_top1_share: top1_sum / n,
            max_rank_at_energy: max_rank_at_e,
            cartridge_budget,
            pairs: pair_reports,
        });
    }

    // Matrix-free pairwise bank/adapter overlap matrix across shared `(layer, canonical_target)`.
    let m = loaded.len();
    let mut overlap: Vec<Vec<Option<f64>>> = vec![vec![None; m]; m];
    let maps: Vec<BTreeMap<(usize, String), &LoadedPair>> = loaded
        .iter()
        .map(|ad| {
            ad.pairs
                .iter()
                .map(|p| ((p.layer, canonical_target(&p.target)), p))
                .collect()
        })
        .collect();
    for i in 0..m {
        overlap[i][i] = Some(1.0);
        for j in (i + 1)..m {
            ctl.check()?;
            let (mut inner_sum, mut e1_sum, mut e2_sum, mut shared) = (0.0f64, 0.0f64, 0.0f64, 0usize);
            for (key, p1) in &maps[i] {
                if let Some(p2) = maps[j].get(key) {
                    if p1.in_dim == p2.in_dim && p1.out_dim == p2.out_dim {
                        let ov = factored_lora_overlap(
                            &p1.a, &p1.b, p1.rank, p1.gain, &p2.a, &p2.b, p2.rank, p2.gain, p1.in_dim, p1.out_dim,
                        )
                        .map_err(|e| bad(format!("xray_lora overlap: {e:#}")))?;
                        inner_sum += ov.frob_inner;
                        e1_sum += ov.frob_a * ov.frob_a;
                        e2_sum += ov.frob_b * ov.frob_b;
                        shared += 1;
                    }
                }
            }
            let cos = if shared > 0 && e1_sum > 0.0 && e2_sum > 0.0 {
                Some((inner_sum / (e1_sum.sqrt() * e2_sum.sqrt())).clamp(-1.0, 1.0))
            } else {
                None
            };
            overlap[i][j] = cos;
            overlap[j][i] = cos;
        }
    }

    // Optional quantization-damage comparison against an FP32 reference adapter.
    let quant_damage: Vec<QuantDamageEntry> = if let Some(ref ref_ad) = reference {
        let ref_map: BTreeMap<(usize, String), &LoadedPair> = ref_ad
            .pairs
            .iter()
            .map(|p| ((p.layer, canonical_target(&p.target)), p))
            .collect();
        let mut entries = Vec::with_capacity(loaded.len());
        for ad in &loaded {
            let (mut diff_e, mut ref_e, mut max_rel, mut cos_sum, mut compared) =
                (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0usize);
            let mut per_pair = Vec::new();
            for p in &ad.pairs {
                let key = (p.layer, canonical_target(&p.target));
                if let Some(rp) = ref_map.get(&key) {
                    if p.in_dim == rp.in_dim && p.out_dim == rp.out_dim {
                        let ov = factored_lora_overlap(
                            &p.a, &p.b, p.rank, p.gain, &rp.a, &rp.b, rp.rank, rp.gain, p.in_dim, p.out_dim,
                        )
                        .map_err(|e| bad(format!("xray_lora quant_damage: {e:#}")))?;
                        diff_e += ov.diff_frob * ov.diff_frob;
                        ref_e += ov.frob_b * ov.frob_b;
                        if let Some(rel) = ov.rel_diff_to_b {
                            if rel > max_rel {
                                max_rel = rel;
                            }
                        }
                        if let Some(c) = ov.cosine {
                            cos_sum += c;
                        }
                        compared += 1;
                        per_pair.push(json!({
                            "layer": p.layer,
                            "target": p.target,
                            "diff_frob": ov.diff_frob,
                            "rel_frob_error": ov.rel_diff_to_b,
                            "cosine_to_ref": ov.cosine,
                        }));
                    }
                }
            }
            entries.push(QuantDamageEntry {
                adapter: ad.name.clone(),
                compared_pairs: compared,
                aggregate_rel_frob_error: if ref_e > 0.0 {
                    Some((diff_e / ref_e).sqrt())
                } else {
                    None
                },
                max_pair_rel_frob_error: if compared > 0 { Some(max_rel) } else { None },
                mean_cosine_to_ref: if compared > 0 {
                    Some(cos_sum / compared as f64)
                } else {
                    None
                },
                per_pair,
            });
        }
        entries
    } else {
        Vec::new()
    };

    let _ = loaded.iter().map(|a| a.lnlr_payload_bytes).count();

    Ok(ctx.finish(
        "xray_lora",
        json!({
            "schema": SCHEMA_XRAY_LORA,
            "energy_target": a.energy,
            "adapter_names": loaded.iter().map(|a| a.name.as_str()).collect::<Vec<_>>(),
            "adapters": reports,
            "overlap": overlap,
            "quant_damage": quant_damage,
            "warnings": warnings,
        }),
        &[],
    ))
}

// ============================================================================
// xray_probe & xray_diff
// ============================================================================

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct XrayProbeArgs {
    /// Local path / model ID string, or `{path}` / `{repo, revision?, file}`.
    source: crate::steer::xray_catalog::XraySourceInput,
    /// Optional cumulative byte cap for remote HTTP 206 Range reads (default 64 MiB).
    #[serde(default)]
    max_bytes: Option<u64>,
}

pub fn xray_probe_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "source": {
                "oneOf": [
                    {"type": "string"},
                    {"type": "object"}
                ],
                "description": "Local checkpoint path / model ID, or `{path}` / remote `{repo, revision?, file}` (requires `TACHIBANA_XRAY_REMOTE=allowlist` under `serve`)."
            },
            "max_bytes": {
                "type": "integer",
                "minimum": 1,
                "default": 67108864,
                "description": "Hard cumulative byte budget for remote HTTP 206 Range reads (default 64 MiB)."
            }
        },
        "required": ["source"],
        "additionalProperties": false
    })
}

pub fn xray_probe(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    ctl.check()?;
    let a: XrayProbeArgs = args(a)?;
    let is_auth_serve = crate::auth::current_principal().is_some();
    let policy = crate::steer::xray_remote::RemotePolicy::from_env(is_auth_serve);
    let resolve_model = |s: &str| ctx.resolve(s).ok().map(|e| e.dir);
    let check_read = |p: &Path| -> Result<()> {
        if let Some(principal) = crate::auth::current_principal() {
            principal.paths.check_read(p, &ctx.root)?;
        }
        Ok(())
    };
    let cat = crate::steer::xray_catalog::open_catalog(
        &a.source,
        &resolve_model,
        &check_read,
        a.max_bytes,
        policy,
    )
    .map_err(|e| bad(format!("xray_probe: {e:#}")))?;
    let summary = crate::steer::xray_catalog::summarize_probe(&cat);
    Ok(ctx.finish("xray_probe", summary, &[]))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct XrayDiffArgs {
    base: crate::steer::xray_catalog::XraySourceInput,
    target: crate::steer::xray_catalog::XraySourceInput,
    /// `"headers"`, `"sampled"` (default), or `"full"`. Sampled coverage never claims `"identical"`.
    #[serde(default = "default_diff_coverage")]
    coverage: String,
    #[serde(default)]
    tensors: Option<Vec<String>>,
    #[serde(default = "default_max_diff_tensors")]
    max_tensors: usize,
    #[serde(default)]
    max_bytes: Option<u64>,
}

fn default_diff_coverage() -> String {
    "sampled".to_string()
}
fn default_max_diff_tensors() -> usize {
    64
}

pub fn xray_diff_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "base": {"oneOf": [{"type": "string"}, {"type": "object"}], "description": "Base checkpoint path / model ID or remote `{repo, revision?, file}`."},
            "target": {"oneOf": [{"type": "string"}, {"type": "object"}], "description": "Target checkpoint path / model ID or remote `{repo, revision?, file}`."},
            "coverage": {"type": "string", "enum": ["headers", "sampled", "full"], "default": "sampled", "description": "Inspection depth: `headers` (metadata only), `sampled` (first 64 rows/tensor, never claims `identical`), or `full` (all rows)."},
            "tensors": {"type": "array", "items": {"type": "string"}, "description": "Optional tensor name filter (exact or canonical name)."},
            "max_tensors": {"type": "integer", "minimum": 1, "maximum": 4096, "default": 64, "description": "Maximum shared tensors to decode and diff (default 64)."},
            "max_bytes": {"type": "integer", "minimum": 1, "default": 67108864, "description": "Hard cumulative byte budget per remote source (default 64 MiB)."}
        },
        "required": ["base", "target"],
        "additionalProperties": false
    })
}

pub fn xray_diff(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    ctl.check()?;
    let a: XrayDiffArgs = args(a)?;
    let is_auth_serve = crate::auth::current_principal().is_some();
    let policy = crate::steer::xray_remote::RemotePolicy::from_env(is_auth_serve);
    let resolve_model = |s: &str| ctx.resolve(s).ok().map(|e| e.dir);
    let check_read = |p: &Path| -> Result<()> {
        if let Some(principal) = crate::auth::current_principal() {
            principal.paths.check_read(p, &ctx.root)?;
        }
        Ok(())
    };
    let base_cat = crate::steer::xray_catalog::open_catalog(
        &a.base,
        &resolve_model,
        &check_read,
        a.max_bytes,
        policy.clone(),
    )
    .map_err(|e| bad(format!("xray_diff (base): {e:#}")))?;
    ctl.check()?;
    let target_cat = crate::steer::xray_catalog::open_catalog(
        &a.target,
        &resolve_model,
        &check_read,
        a.max_bytes,
        policy,
    )
    .map_err(|e| bad(format!("xray_diff (target): {e:#}")))?;
    ctl.check()?;
    let report = crate::steer::xray_catalog::diff_catalogs(
        &base_cat,
        &target_cat,
        &a.coverage,
        a.tensors.as_deref(),
        a.max_tensors,
    )
    .map_err(|e| bad(format!("xray_diff: {e:#}")))?;
    Ok(ctx.finish("xray_diff", report, &[]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bus::Caller;
    use crate::resources::{FixedProbe, Governor};
    use std::path::PathBuf;
    use std::sync::Arc;

    fn test_ctx() -> Arc<Ctx> {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/root_tiny");
        let probe = Arc::new(FixedProbe::machine(64 << 30, 32 << 30, 8));
        let gov = Governor::new(probe, Default::default(), None);
        Ctx::open_with(root, gov).expect("open root_tiny Ctx")
    }

    #[test]
    fn xray_lora_measures_real_n64_lnlr_cartridge_spectra_and_quant_damage() {
        let ctx = test_ctx();
        let caller = Caller::cli();
        let lora_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/lora");
        let fp32 = lora_dir.join("tiny__tiny-l1.fp32.lnlr");
        let int8 = lora_dir.join("tiny__tiny-l1.int8.lnlr");
        let q4 = lora_dir.join("tiny__tiny-l1.q4_0.lnlr");

        let res = ctx
            .call(
                &caller,
                "xray-lnlr",
                "xray_lora",
                json!({
                    "adapters": [
                        fp32.display().to_string(),
                        int8.display().to_string(),
                        q4.display().to_string()
                    ],
                    "reference": fp32.display().to_string(),
                    "energy": 0.99
                }),
            )
            .expect("xray_lora on LNLR cartridges");

        assert_eq!(res["schema"], "lain-eval/xray_lora/v1");
        let adapters = res["adapters"].as_array().expect("adapters array");
        assert_eq!(adapters.len(), 3);
        for ad in adapters {
            assert_eq!(ad["format"], "lnlr_v1");
            assert!(ad["total_frob"].as_f64().unwrap() > 0.0);
            assert_eq!(ad["cartridge_budget"]["fits_n64_scratch"], json!(true));
        }

        let qd = res["quant_damage"].as_array().expect("quant_damage array");
        let err_fp32 = qd[0]["aggregate_rel_frob_error"].as_f64().unwrap();
        let err_int8 = qd[1]["aggregate_rel_frob_error"].as_f64().unwrap();
        let err_q4 = qd[2]["aggregate_rel_frob_error"].as_f64().unwrap();
        assert!(err_fp32 < 1e-6, "fp32 self-damage {err_fp32}");
        assert!(err_int8 > 0.0 && err_int8 < err_q4, "expected 0 < int8 ({err_int8}) < q4 ({err_q4})");

        let warnings = res["warnings"].as_array().expect("warnings");
        assert!(
            warnings.iter().any(|w| w.as_str().unwrap_or("").contains("Q4_0")),
            "expected Q4_0 rounding-leak warning, got {warnings:?}"
        );
    }

    #[test]
    fn xray_lora_honors_rslora_and_refuses_dora_configs() {
        let ctx = test_ctx();
        let caller = Caller::cli();
        let res = ctx
            .call(
                &caller,
                "xray-rslora",
                "xray_lora",
                json!({
                    "adapters": [{
                        "name": "rslora-inline",
                        "rank": 4,
                        "alpha": 8.0,
                        "use_rslora": true,
                        "pairs": [{
                            "layer": 0,
                            "target": "w2",
                            "in_dim": 4,
                            "out_dim": 4,
                            "a": [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                            "b": [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
                        }]
                    }]
                }),
            )
            .expect("inline rslora");
        let pair = &res["adapters"][0]["pairs"][0];
        assert_eq!(pair["gain_rule"], "rslora:alpha/sqrt(r)");
        // alpha=8, rank=4 -> gain = 8 / sqrt(4) = 4.0 (NOT alpha/r = 2.0!)
        assert!((pair["gain"].as_f64().unwrap() - 4.0).abs() < 1e-9);

        // Verify PeftAdapter::load explicitly refuses use_dora: true.
        let tmp = std::env::temp_dir().join(format!("tachibana_dora_refuse_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp);
        std::fs::write(tmp.join("adapter_config.json"), r#"{"r":4,"lora_alpha":8,"use_dora":true}"#).unwrap();
        let err = PeftAdapter::load(&tmp).unwrap_err();
        assert!(err.to_string().contains("use_dora"), "unexpected err: {err}");
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn resources_brief_compute_canary_and_curvature_audit_work_over_bus() {
        let ctx = test_ctx();
        let caller = Caller::cli();

        let brief = ctx
            .call(&caller, "res-brief", "resources", json!({"brief": true}))
            .expect("resources brief");
        assert_eq!(brief["agent_brief"]["schema"], "tachibana/agent-brief/v1");
        assert!(brief["agent_brief"]["can_start"].as_bool().unwrap());
        assert!(brief["agent_brief"]["max_new_bytes"].as_u64().unwrap() > 0);

        let canary = ctx
            .call(
                &caller,
                "canary-bus",
                "compute_canary",
                json!({"seed": 42, "shapes": {"gemv": [32, 64], "gemm": [32, 32, 2], "quant_matvec": [32, 64]}}),
            )
            .expect("compute_canary");
        assert_eq!(canary["verdict"], "pass");
        assert_eq!(canary["cases"].as_array().unwrap().len(), 3);

        let curv = ctx
            .call(
                &caller,
                "curv-bus",
                "steer_controls",
                json!({
                    "action": "curvature_audit",
                    "rhos": [0.0, 0.5, 1.0],
                    "margins_zero": [0.0, 1.0],
                    "margins_pos": [2.0, 3.0],
                    "margins_neg": [-2.0, -1.0],
                    "cal_base": [-1.0, 1.0],
                    "cal_steer": [1.0, 3.0],
                    "eval_base": [-0.5, 0.5],
                    "eval_steer": [1.5, 2.5]
                }),
            )
            .expect("curvature_audit");
        assert_eq!(curv["damping"].as_array().unwrap().len(), 3);
        assert_eq!(curv["frozen_bias_control"]["passes_non_trivial_computation_check"], json!(false));

        let rec = ctx
            .call(
                &caller,
                "fr-rec",
                "flight_recorder",
                json!({
                    "action": "record",
                    "max_frames": 2,
                    "frames": [
                        {"t_mono_s": 0.1, "n_gen": 1, "turn_id": 1, "token": "a", "valence": 0.2},
                        {"t_mono_s": 0.2, "n_gen": 2, "turn_id": 1, "token": "b", "valence": null},
                        {"t_mono_s": 0.3, "n_gen": 3, "turn_id": 1, "token": "c", "arousal": 0.7}
                    ]
                }),
            )
            .expect("flight_recorder record");
        assert_eq!(rec["manifest"]["received_frames"], 3);
        assert_eq!(rec["manifest"]["written_frames"], 2);
        assert_eq!(rec["manifest"]["dropped_summary"], 1);
        assert!(rec["session"]["frames"][0]["valence"].is_null());
    }
}
