//! The joined precision report: component matrix, what-if table, KV table, training's QAT
//! gate per model, and a row export with training's key names.

use super::kv::{self, KvReport, KvSpec};
use super::matrix::{self, MatrixReport, MatrixSpec, QatGate};
use super::roles::{self, RoleInfo};
use super::whatif::{self, WhatIfReport, WhatIfSpec};
use super::{notes_markdown, strip_timing, PrecisionProgress, RefNote};
use crate::eval::data::Dataset;
use crate::eval::score::Mask;
use crate::eval::stats::BootstrapSpec;
use crate::eval::utc_now;
use crate::model::{Model, QuantPlan};
use crate::registry::Entry;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Instant;

pub const SCHEMA: &str = "lain-eval/precision/v1";

/// Which tables to run; a missing one is skipped.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrecisionSpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matrix: Option<MatrixSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub whatif: Option<WhatIfSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv: Option<KvSpec>,
}

impl Default for PrecisionSpec {
    fn default() -> Self {
        Self { matrix: Some(MatrixSpec::default()), whatif: Some(WhatIfSpec::default()), kv: Some(KvSpec::default()) }
    }
}

impl PrecisionSpec {
    /// All three tables with the same mask, action weight, thread count and bootstrap.
    pub fn uniform(mask: Mask, action_weight: f64, threads: usize, bootstrap: BootstrapSpec) -> Self {
        Self {
            matrix: Some(MatrixSpec { mask, action_weight, threads, bootstrap, ..Default::default() }),
            whatif: Some(WhatIfSpec { mask, action_weight, threads, bootstrap, ..Default::default() }),
            kv: Some(KvSpec { mask, action_weight, threads, bootstrap, ..Default::default() }),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelSummary {
    pub model_id: String,
    pub display_name: String,
    pub params: u64,
    pub roles: Vec<RoleInfo>,
    /// The corner the config says the weights were trained at.
    pub trained_plan: QuantPlan,
    /// `estimate_hot_rdram_mib` of the config (`ablate_codesign.py`).
    pub hot_rdram_mib: f64,
    /// Training's numbers from `config.json`, measured on training's data.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub train_val_ce: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub train_plain_lain_ce: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetSummary {
    pub name: String,
    pub kind: String,
    pub source: String,
    pub docs: usize,
    pub tokens: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateRow {
    pub model_id: String,
    pub dataset: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<usize>,
    #[serde(flatten)]
    pub gate: QatGate,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrecisionReport {
    pub schema: String,
    pub tool: String,
    pub generated_utc: String,
    pub spec: PrecisionSpec,
    pub models: Vec<ModelSummary>,
    pub datasets: Vec<DatasetSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matrix: Option<MatrixReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub whatif: Option<WhatIfReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv: Option<KvReport>,
    /// G-QAT per model, dataset and top-k (from the matrix's FP32 and N64-QAT rows).
    pub gates: Vec<GateRow>,
    /// What stands behind the numbers of this level (models, gates, `training_rows`). Each
    /// table carries its own `reference_notes` and a `reference` on every scored row.
    #[serde(default)]
    pub reference_notes: Vec<RefNote>,
    pub seconds: f64,
}

/// `reference_notes` of the joined report.
pub fn reference_notes() -> Vec<RefNote> {
    let [roles, storage] = RefNote::roles("models[].roles[]");
    vec![
        RefNote::new("matrix, whatif, kv", RefNote::PER_ROW, "Each table carries its own reference_notes, and every scored row its own `reference`."),
        RefNote::new("models[].hot_rdram_mib", RefNote::REFERENCE, "Equal to training's estimate_hot_rdram_mib on every tiny config and on the config of every exported model the fixture was generated from (tests/precision.rs hot_rdram_matches_training)."),
        roles,
        storage,
        RefNote::gate("gates[]"),
        RefNote::new("training_rows()", RefNote::PER_ROW, "Each row carries the `reference` of its plan. The keys are training's ablation-row names; the numbers are this engine's on `dataset`, not training's."),
    ]
}

pub fn summarize(entry: &Entry, model: &Model) -> ModelSummary {
    ModelSummary {
        model_id: model.id.clone(),
        display_name: entry.display_name.clone(),
        params: model.n_params,
        roles: roles::describe(model),
        trained_plan: roles::trained_plan(model),
        hot_rdram_mib: roles::hot_rdram_mib(&model.cfg),
        train_val_ce: entry.val_ce,
        train_plain_lain_ce: entry.plain_lain_ce,
    }
}

/// Runs the tables the spec asks for, for any number of models. `Ok(None)` when cancelled.
pub fn run(models: &[(Entry, Arc<Model>)], datasets: &[Dataset], spec: &PrecisionSpec, cancel: &AtomicBool, progress: &mut dyn FnMut(PrecisionProgress)) -> Result<Option<PrecisionReport>> {
    let t0 = Instant::now();
    let matrix = match &spec.matrix {
        Some(s) => match matrix::run(models, datasets, s, cancel, progress)? {
            Some(r) => Some(r),
            None => return Ok(None),
        },
        None => None,
    };
    let kv = match &spec.kv {
        Some(s) => match kv::run(models, datasets, s, cancel, progress)? {
            Some(r) => Some(r),
            None => return Ok(None),
        },
        None => None,
    };
    let whatif = match &spec.whatif {
        Some(s) => match whatif::run(models, datasets, s, cancel, progress)? {
            Some(r) => Some(r),
            None => return Ok(None),
        },
        None => None,
    };
    let gates = matrix.iter().flat_map(|m| m.cells.iter()).map(|c| GateRow { model_id: c.model_id.clone(), dataset: c.dataset.clone(), top_k: c.top_k, gate: c.gate_qat.clone() }).collect();
    Ok(Some(PrecisionReport {
        schema: SCHEMA.into(),
        tool: format!("lain-eval-tui {}", env!("CARGO_PKG_VERSION")),
        generated_utc: utc_now().0,
        spec: spec.clone(),
        models: models.iter().map(|(e, m)| summarize(e, m)).collect(),
        datasets: datasets.iter().map(|d| DatasetSummary { name: d.name.clone(), kind: d.kind.clone(), source: d.source.clone(), docs: d.docs.len(), tokens: d.tokens() }).collect(),
        matrix,
        whatif,
        kv,
        gates,
        reference_notes: reference_notes(),
        seconds: t0.elapsed().as_secs_f64(),
    }))
}

fn round(x: f64, d: i32) -> f64 {
    let m = 10f64.powi(d);
    (x * m).round() / m
}

impl PrecisionReport {
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".into())
    }

    /// The report without timing fields, for comparing runs.
    pub fn without_timing(&self) -> serde_json::Value {
        strip_timing(serde_json::to_value(self).unwrap_or_default())
    }

    /// One row per scored plan with the key names of training's ablation rows
    /// (`ablate_codesign.py`: `ablation`, `label`, `total_params`, `hot_rdram_mib`, `val_ce`,
    /// `val_ppl`, `val_bpb`, `lain_val_ce`, `lain_buckets`, `moe_health`), so one consumer
    /// can read both. `ablation` is the plan, `label` the model; `dataset` and `top_k` are
    /// added. `val_ce` is the all-token CE on `dataset`, not training's shard sample.
    /// `reference` is the plan row's: the names are training's, the numbers this engine's.
    pub fn training_rows(&self) -> Vec<serde_json::Value> {
        let mut out = Vec::new();
        for c in self.matrix.iter().flat_map(|m| m.cells.iter()) {
            let summary = self.models.iter().find(|m| m.model_id == c.model_id);
            for p in &c.plans {
                out.push(json!({
                    "ablation": p.label,
                    "label": c.model_id,
                    "dataset": c.dataset,
                    "top_k": c.top_k,
                    "total_params": summary.map(|s| s.params),
                    "hot_rdram_mib": summary.map(|s| s.hot_rdram_mib),
                    "val_ce": round(p.all_ce, 4),
                    "val_ppl": round(p.all_ce.min(20.0).exp(), 2),
                    "val_bpb": p.bpb.map(|b| round(b, 4)),
                    "lain_val_ce": p.lain_ce.map(|x| round(x, 4)),
                    "lain_buckets": {
                        "total": round(p.all_ce, 4),
                        "special": p.buckets[0].map(|x| round(x, 4)),
                        "post_special": p.buckets[1].map(|x| round(x, 4)),
                        "plain": p.buckets[2].map(|x| round(x, 4)),
                    },
                    "moe_health": p.moe_health.as_ref().map(|h| json!({"min_share": round(h.min_share, 4), "max_share": round(h.max_share, 4), "healthy": h.healthy})).unwrap_or_else(|| json!({})),
                    "reference": p.reference,
                }));
            }
        }
        out
    }

    pub fn to_markdown(&self) -> String {
        let mut s = format!("# Lain64 precision report\n\nGenerated {} by {}. {} models, {} datasets.\n\n", self.generated_utc, self.tool, self.models.len(), self.datasets.len());
        s.push_str("## Models\n\n| Model | Params | Trained at | hot RDRAM MiB (training's estimate) | train val CE | train plain-Lain CE |\n|---|---:|---|---:|---:|---:|\n");
        for m in &self.models {
            s.push_str(&format!("| {} | {} | {} | {:.2} | {} | {} |\n", m.model_id, m.params, m.trained_plan.label(), m.hot_rdram_mib, super::fnum(m.train_val_ce, 4), super::fnum(m.train_plain_lain_ce, 4)));
        }
        s.push_str("\ntrain val CE and train plain-Lain CE come from `config.json` and were measured on training's data.\n\n## Datasets\n\n| Name | Kind | Source | Docs | Tokens |\n|---|---|---|---:|---:|\n");
        for d in &self.datasets {
            s.push_str(&format!("| {} | {} | {} | {} | {} |\n", d.name, d.kind, d.source, d.docs, d.tokens));
        }
        s.push('\n');
        if !self.gates.is_empty() {
            s.push_str("## G-QAT gate\n\n| Model | Dataset | Basis | PPL FP32 | PPL N64-QAT | Δ % | 95 % | Verdict |\n|---|---|---|---:|---:|---:|---|---|\n");
            for g in &self.gates {
                s.push_str(&format!("| {} | {} | {}{} | {:.3} | {:.3} | {:+.2} | [{:+.2}, {:+.2}] | {} |\n", g.model_id, g.dataset, g.gate.basis, if g.gate.as_training { "" } else { " (not training's gate)" }, g.gate.ppl_fp32, g.gate.ppl_n64, g.gate.ppl_delta_pct, g.gate.ci95_pct[0], g.gate.ci95_pct[1], g.gate.verdict));
            }
            s.push('\n');
        }
        if let Some(m) = &self.matrix {
            s.push_str(&m.to_markdown());
            s.push('\n');
        }
        if let Some(k) = &self.kv {
            s.push_str(&k.to_markdown());
            s.push('\n');
        }
        if let Some(w) = &self.whatif {
            s.push_str(&w.to_markdown());
        }
        s.push_str(&notes_markdown(&self.reference_notes));
        s
    }
}
