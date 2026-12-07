//! What-if requantization: one role under another quantizer, everything else at the
//! trained plan.
//!
//! Every row is **post-training quantization** (`ptq: true`): the weights were trained
//! under another quantizer and are requantized from their FP32 values with no retraining.
//! A row bounds what the alternative precision would lose without retraining; it is not what
//! QAT at that precision would reach. The row for the trained quantizer is the baseline
//! (`trained: true`, delta 0, not scored).
//!
//! Every row says what stands behind it in `reference`: the requantized weights are
//! bit-identical to the reference quantizers, and the scores computed on them have no
//! PyTorch counterpart (`RefCheck::requantized`).
//!
//! Roles are `Requant`'s: `emb`, `attn_qk`, `attn_vo`, `ffn` (up and down projections
//! together), `anchor_shared`, `router`. Candidates per role: FP (no quantizer), Q4-g32,
//! Q4-g64, P4-g64, T3-g64; scale-free ternary (per-row up, per-column down) for `ffn`;
//! per-head ternary for `attn_qk`. A candidate the reference would not accept is skipped
//! with the reason: a group that does not divide the tensor's columns
//! (`fake_quant_q4_0_ste` asserts it), scale-free ternary without a gain vector
//! (`ReLU2FFN` only creates `expert_gain` when it is trained scale-free).
//!
//! Models are requantized and dropped one at a time, so a run holds one extra QAT weight
//! set per model in flight (`extra_bytes`).

use super::roles::{self, bits_per_weight, FfnSide, TensorInfo, WHATIF_ROLES};
use super::{notes_markdown, paired, pool, score_groups, signed, strip_timing, Group, PrecisionProgress, RefCheck, RefNote};
use crate::eval::data::Dataset;
use crate::eval::score::Mask;
use crate::eval::stats::BootstrapSpec;
use crate::eval::suite;
use crate::eval::utc_now;
use crate::model::{Model, QuantPlan, Requant};
use crate::quant::WeightQuant;
use crate::registry::Entry;
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Instant;

pub const SCHEMA: &str = "lain-eval/precision-whatif/v1";
pub const SKIP_GROUP: &str = "columns not divisible by the group size";
pub const SKIP_GAIN: &str = "scale-free ternary needs expert_gain";
pub const SKIP_HEAD: &str = "rows not divisible by head_dim";

fn d_one() -> f64 {
    1.0
}
fn d_mask() -> Mask {
    Mask::All
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WhatIfSpec {
    /// Roles to vary; `None` is all of `WHATIF_ROLES`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roles: Option<Vec<String>>,
    /// Quantizer labels to try (`FP`, `Q4-g32`, `Q4-g64`, `P4-g64`, `T3-g64`, `T3-row/col`,
    /// `T3-head`); `None` is every one that applies to the role.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantizers: Option<Vec<String>>,
    #[serde(default = "d_mask")]
    pub mask: Mask,
    #[serde(default = "d_one")]
    pub action_weight: f64,
    /// MoE top-k; `None` is the model's own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub threads: usize,
    #[serde(default)]
    pub bootstrap: BootstrapSpec,
}

impl Default for WhatIfSpec {
    fn default() -> Self {
        Self { roles: None, quantizers: None, mask: Mask::All, action_weight: 1.0, top_k: None, threads: 0, bootstrap: BootstrapSpec::default() }
    }
}

/// One (role, quantizer) a model could be requantized to.
#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    pub role: &'static str,
    /// `WeightQuant::label`, or `T3-row/col` for the scale-free pair.
    pub quantizer: String,
    /// This is what the role was trained under.
    pub trained: bool,
    pub requant: Requant,
    pub bits_per_weight: f64,
    /// N64 bytes of the role at this precision.
    pub bytes: u64,
    /// Why the reference would not accept it.
    pub skipped: Option<&'static str>,
}

/// The quantizer of one tensor under a candidate.
fn quant_for(t: &TensorInfo, up: WeightQuant, down: WeightQuant) -> WeightQuant {
    match t.ffn_side {
        Some(FfnSide::Down) => down,
        _ => up,
    }
}

/// Every candidate for a model, by role, in a fixed order. Roles the model does not have
/// (a router on a dense model, an anchor that was not trained) produce nothing.
pub fn candidates(model: &Model) -> Vec<Candidate> {
    let all = roles::tensors(model);
    let hd = model.cfg.head_dim();
    let mut out = Vec::new();
    for role in WHATIF_ROLES {
        let ts: Vec<&TensorInfo> = all.iter().filter(|t| roles::whatif_role_of(&t.key) == Some(role)).collect();
        if ts.is_empty() {
            continue;
        }
        // (label, quantizer of up / plain tensors, quantizer of down projections)
        let mut list: Vec<(String, WeightQuant, WeightQuant)> = [WeightQuant::None, WeightQuant::Q4(32), WeightQuant::Q4(64), WeightQuant::Pareto4(64), WeightQuant::TernaryGroup(64)].into_iter().map(|q| (q.label(), q, q)).collect();
        if role == "ffn" {
            list.push(("T3-row/col".into(), WeightQuant::TernaryRow, WeightQuant::TernaryCol));
        }
        if role == "attn_qk" {
            let q = WeightQuant::TernaryHead(hd);
            list.push((q.label(), q, q));
        }
        for (label, up, down) in list {
            let skipped = ts.iter().find_map(|t| match quant_for(t, up, down) {
                WeightQuant::Q4(g) | WeightQuant::Pareto4(g) | WeightQuant::TernaryGroup(g) if t.cols % g != 0 => Some(SKIP_GROUP),
                WeightQuant::TernaryRow | WeightQuant::TernaryCol if !t.has_gain => Some(SKIP_GAIN),
                WeightQuant::TernaryHead(h) if h == 0 || t.rows % h != 0 => Some(SKIP_HEAD),
                _ => None,
            });
            let trained = ts.iter().all(|t| t.quant == quant_for(t, up, down));
            let bits: f64 = ts.iter().map(|t| (t.rows * t.cols) as f64 * bits_per_weight(quant_for(t, up, down))).sum();
            let weights: f64 = ts.iter().map(|t| (t.rows * t.cols) as f64).sum();
            let requant = match role {
                "emb" => Requant { emb: Some(up), ..Default::default() },
                "attn_qk" => Requant { attn_qk: Some(up), ..Default::default() },
                "attn_vo" => Requant { attn_vo: Some(up), ..Default::default() },
                "ffn" => Requant { ffn_up: Some(up), ffn_down: Some(down), ..Default::default() },
                "anchor_shared" => Requant { anchor_shared: Some(up), ..Default::default() },
                _ => Requant { router: Some(up), ..Default::default() },
            };
            out.push(Candidate { role, quantizer: label, trained, requant, bits_per_weight: bits / weights, bytes: (bits / 8.0).ceil() as u64, skipped });
        }
    }
    out
}

/// Bytes a what-if model adds while it is alive: one rebuilt QAT weight set, at most half
/// of what the model holds (the FP32 set is shared with the original).
pub fn extra_bytes(model: &Model) -> usize {
    model.resident_bytes() / 2
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WhatIfRow {
    pub model_id: String,
    pub dataset: String,
    pub role: String,
    pub quantizer: String,
    /// Post-training quantization of weights trained under another quantizer. Always true
    /// except on the trained row.
    pub ptq: bool,
    /// The quantizer the role was trained under: the baseline, delta 0.
    pub trained: bool,
    pub bits_per_weight: f64,
    pub bytes: u64,
    /// `CE(requantized) - CE(trained plan)`, paired, signed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_nats: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ci95: Option<[f64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub significant: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ce: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skipped: Option<String>,
    /// What the tests compare with the PyTorch reference for this row. A scored PTQ row:
    /// `weights: bit_identical` (the requantized tensors equal `fake_quant_weight_ste`),
    /// `logits: none` and `scores: none` (the forward pass under them was never compared, so
    /// `ce` and `delta_nats` have no counterpart). The trained row: the N64-QAT plan's
    /// label. A skipped row: `not_run`.
    #[serde(default)]
    pub reference: RefCheck,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Baseline {
    pub model_id: String,
    pub dataset: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<usize>,
    /// The plan everything is scored under.
    pub plan: QuantPlan,
    pub ce: f64,
    pub ci95: [f64; 2],
    pub tokens: u64,
    /// What the tests compare with the PyTorch reference for the trained plan.
    #[serde(default)]
    pub reference: RefCheck,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WhatIfReport {
    pub schema: String,
    pub tool: String,
    pub generated_utc: String,
    pub spec: WhatIfSpec,
    pub baselines: Vec<Baseline>,
    pub rows: Vec<WhatIfRow>,
    pub method: Vec<String>,
    /// What stands behind the numbers: which were compared with the PyTorch reference in
    /// the tests and which were not. Each row also carries its own `reference`.
    #[serde(default)]
    pub reference_notes: Vec<RefNote>,
    pub threads: usize,
    pub seconds: f64,
}

/// `reference_notes` of a what-if report.
pub fn reference_notes() -> Vec<RefNote> {
    vec![
        RefNote::legend("rows[].reference, baselines[].reference", "The trained row and the baseline are the N64-QAT plan on the trained weights."),
        RefNote::new("rows[] with ptq: true: ce, delta_nats, ci95, significant", RefNote::PARTIAL, "The requantized weights are bit-identical to fake_quant_weight_ste with the same arguments (tests/precision.rs whatif_weights_match_the_reference, 310 weight sets on the tiny models). The forward pass under them was never compared with PyTorch, so ce and delta_nats have no counterpart; delta_nats and its interval are a difference and a paired bootstrap computed here."),
        RefNote::new("rows[].skipped", RefNote::PARTIAL, "The expert_gain reason is the reference's own rule on the tiny models (9 cases, whatif_weights_match_the_reference). The group-size and head-size reasons are not exercised by any fixture."),
        RefNote::new("rows[]: bits_per_weight, bytes", RefNote::SELF_CONSISTENCY, "bits_per_weight are the figures of training's estimate_hot_rdram_mib held as constants (unit test bits_per_weight_match_training_figures); bytes is arithmetic on them. Neither was compared with an export or with the reference."),
    ]
}

fn wanted(model: &Model, spec: &WhatIfSpec) -> Result<Vec<Candidate>> {
    if let Some(rs) = &spec.roles {
        if let Some(bad) = rs.iter().find(|r| !WHATIF_ROLES.contains(&r.as_str())) {
            bail!("unknown what-if role {bad:?}; roles are {}", WHATIF_ROLES.join(", "));
        }
    }
    Ok(candidates(model)
        .into_iter()
        .filter(|c| spec.roles.as_ref().map(|rs| rs.iter().any(|r| r == c.role)).unwrap_or(true))
        .filter(|c| c.trained || spec.quantizers.as_ref().map(|qs| qs.iter().any(|q| q.eq_ignore_ascii_case(&c.quantizer))).unwrap_or(true))
        .collect())
}

/// Runs the what-if table for every model over every dataset. `Ok(None)` when cancelled.
pub fn run(models: &[(Entry, Arc<Model>)], datasets: &[Dataset], spec: &WhatIfSpec, cancel: &AtomicBool, progress: &mut dyn FnMut(PrecisionProgress)) -> Result<Option<WhatIfReport>> {
    suite::check(models, datasets)?;
    let t0 = Instant::now();
    let plan = QuantPlan::N64;
    let mut todo: Vec<(usize, Vec<Candidate>)> = Vec::new();
    let mut tokens_total = 0usize;
    for (mi, (_, model)) in models.iter().enumerate() {
        if let Some(k) = spec.top_k {
            if model.cfg.is_moe() && (k == 0 || k > model.cfg.n_experts) {
                bail!("{}: top_k {k} is outside 1..={}", model.id, model.cfg.n_experts);
            }
        }
        let cands = wanted(model, spec)?;
        let per: usize = datasets.iter().map(|ds| Group { model: model.clone(), plan, top_k: None, dataset: ds }.targets()).sum();
        tokens_total += per * (1 + cands.iter().filter(|c| !c.trained && c.skipped.is_none()).count());
        todo.push((mi, cands));
    }
    let mut tokens_done = 0usize;
    let (mut baselines, mut rows) = (Vec::new(), Vec::new());
    for (mi, cands) in todo {
        let (_, model) = &models[mi];
        let top_k = spec.top_k.filter(|_| model.cfg.is_moe());
        // the trained weights under the trained plan: the baseline and the trained rows
        let trained_ref = RefCheck::of_plan(model, plan, top_k);
        let mut score = |m: &Arc<Model>, label: &str, tokens_done: &mut usize| {
            let groups: Vec<Group> = datasets.iter().map(|ds| Group { model: m.clone(), plan, top_k, dataset: ds }).collect();
            score_groups(&groups, spec.action_weight, spec.threads, cancel, &mut |_, targets| {
                *tokens_done += targets;
                progress(PrecisionProgress { stage: "whatif".into(), model_id: model.id.clone(), label: label.to_string(), tokens_done: *tokens_done, tokens_total });
            })
            .map(|scored| scored.iter().map(|s| pool(m, plan, top_k, s, spec.mask, &spec.bootstrap)).collect::<Vec<_>>())
        };
        let Some(base) = score(model, "trained", &mut tokens_done) else { return Ok(None) };
        for (ds, b) in datasets.iter().zip(&base) {
            baselines.push(Baseline { model_id: model.id.clone(), dataset: ds.name.clone(), top_k: b.row.moe_health.as_ref().map(|h| h.top_k), plan, ce: b.row.ce, ci95: b.row.ci95, tokens: b.row.tokens, reference: trained_ref.clone() });
        }
        for c in &cands {
            let row = |ds: &Dataset| WhatIfRow {
                model_id: model.id.clone(),
                dataset: ds.name.clone(),
                role: c.role.to_string(),
                quantizer: c.quantizer.clone(),
                ptq: !c.trained,
                trained: c.trained,
                bits_per_weight: c.bits_per_weight,
                bytes: c.bytes,
                delta_nats: None,
                ci95: None,
                significant: None,
                ce: None,
                skipped: None,
                // nothing computed until a branch below says otherwise
                reference: RefCheck::not_run(),
            };
            if c.trained {
                for (ds, b) in datasets.iter().zip(&base) {
                    rows.push(WhatIfRow { delta_nats: Some(0.0), ci95: Some([0.0, 0.0]), significant: Some(false), ce: Some(b.row.ce), reference: trained_ref.clone(), ..row(ds) });
                }
                continue;
            }
            let built = match c.skipped {
                Some(reason) => Err(reason.to_string()),
                None => model.requantized(&c.requant).map(Arc::new).map_err(|e| format!("{e:#}")),
            };
            match built {
                Err(reason) => {
                    for ds in datasets {
                        rows.push(WhatIfRow { skipped: Some(reason.clone()), ..row(ds) });
                    }
                }
                Ok(m) => {
                    let Some(got) = score(&m, &format!("{} {}", c.role, c.quantizer), &mut tokens_done) else { return Ok(None) };
                    for ((ds, b), g) in datasets.iter().zip(&base).zip(&got) {
                        let d = paired(&b.per_doc, &g.per_doc, &spec.bootstrap);
                        rows.push(WhatIfRow { delta_nats: d.map(|d| d.nats), ci95: d.map(|d| d.ci95), significant: d.map(|d| d.significant), ce: Some(g.row.ce), reference: RefCheck::requantized(), ..row(ds) });
                    }
                }
            }
        }
    }
    Ok(Some(WhatIfReport {
        schema: SCHEMA.into(),
        tool: format!("lain-eval-tui {}", env!("CARGO_PKG_VERSION")),
        generated_utc: utc_now().0,
        spec: spec.clone(),
        baselines,
        rows,
        method: vec![
            "Every row with ptq: true is post-training quantization: the role's FP32 weights are requantized with no retraining, everything else stays at the trained N64-QAT plan. It bounds the loss without retraining; it is not what QAT at that precision would reach.".into(),
            "delta_nats = CE(requantized) - CE(trained plan), paired over documents, signed. The trained quantizer's row is the baseline (delta 0, not scored).".into(),
            "bits_per_weight: level bits plus one 16-bit scale per group (Q4-g64 4.25, Q4-g32 4.50, 2-bit g64 2.25, scale-free and per-head ternary 2.00, FP stored as 16-bit), as estimate_hot_rdram_mib counts them; bytes is the whole role at that precision.".into(),
            "Skipped rows are quantizers the reference would not accept for the role: a group that does not divide the columns, or scale-free ternary on an FFN trained without expert_gain.".into(),
        ],
        reference_notes: reference_notes(),
        threads: super::threads_for(spec.threads),
        seconds: t0.elapsed().as_secs_f64(),
    }))
}

impl WhatIfReport {
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".into())
    }

    pub fn without_timing(&self) -> serde_json::Value {
        strip_timing(serde_json::to_value(self).unwrap_or_default())
    }

    pub fn to_markdown(&self) -> String {
        let mut s = String::from("## What-if requantization (post-training, no retraining)\n\n");
        for b in &self.baselines {
            s.push_str(&format!("### {} on `{}`: trained plan CE {:.4} [{:.4}, {:.4}]\n\n| Role | Quantizer | bits/weight | N64 bytes | Δ CE (nats) | 95 % | | Reference check |\n|---|---|---:|---:|---:|---|---|---|\n", b.model_id, b.dataset, b.ce, b.ci95[0], b.ci95[1]));
            for r in self.rows.iter().filter(|r| r.model_id == b.model_id && r.dataset == b.dataset) {
                let (d, ci, tag) = match (&r.skipped, r.trained) {
                    (Some(why), _) => ("—".to_string(), String::new(), format!("skipped: {why}")),
                    (None, true) => ("0".to_string(), String::new(), "trained".to_string()),
                    (None, false) => (r.delta_nats.map(|x| signed(x, 4)).unwrap_or_else(|| "—".into()), r.ci95.map(|c| format!("[{}, {}]", signed(c[0], 4), signed(c[1], 4))).unwrap_or_default(), "PTQ".to_string()),
                };
                s.push_str(&format!("| {} | {} | {:.2} | {} | {} | {} | {} | {} |\n", r.role, r.quantizer, r.bits_per_weight, r.bytes, d, ci, tag, r.reference.short()));
            }
            s.push('\n');
        }
        for m in &self.method {
            s.push_str(&format!("- {m}\n"));
        }
        s.push_str(&notes_markdown(&self.reference_notes));
        s
    }
}
