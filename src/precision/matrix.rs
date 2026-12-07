//! The component ablation matrix: which quantized component costs how many nats.
//!
//! Per model and dataset the same documents are scored under: all off (FP32), all on
//! (N64-QAT), each present component alone on (leave-one-in) and all on except each
//! component (leave-one-out). That is 2 + 2 x (present components) scorings, 16 for a model
//! with all seven. Every delta is signed and paired over documents:
//!
//! * `cost_in  = CE(only this component) - CE(FP32)`
//! * `cost_out = CE(N64-QAT) - CE(N64-QAT without this component)`: what quantizing this
//!   component costs given everything else is quantized, i.e. relative to the corner the
//!   weights were trained at. This is the headline.
//! * `total = CE(N64-QAT) - CE(FP32)`, `interaction = total - sum(cost_in)`.
//!
//! Exports trained under QAT are *worse* in FP32, so `total` and several `cost_in` are
//! negative: the model has learned to rely on the quantized weights. `trained_plan` names
//! the corner the config says the weights were trained at.

use super::roles::{self, RoleInfo};
use super::{fnum, notes_markdown, paired, pool, score_groups, signed, strip_timing, Delta, Group, PlanRow, Pooled, PrecisionProgress, RefCheck, RefNote};
use crate::eval::data::Dataset;
use crate::eval::score::Mask;
use crate::eval::stats::BootstrapSpec;
use crate::eval::suite;
use crate::eval::utc_now;
use crate::model::{Model, QuantPlan};
use crate::registry::Entry;
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Instant;

pub const SCHEMA: &str = "lain-eval/precision-matrix/v1";

fn d_true() -> bool {
    true
}
fn d_one() -> f64 {
    1.0
}
fn d_gate() -> f64 {
    3.0
}
fn d_mask() -> Mask {
    Mask::All
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MatrixSpec {
    /// Which targets the headline CE is over.
    #[serde(default = "d_mask")]
    pub mask: Mask,
    /// Weight on action-token targets inside Lain turns. The G-QAT gate is training's only
    /// at 1.0 (`eval_lain.py` builds its examples with `action_weight=1.0`).
    #[serde(default = "d_one")]
    pub action_weight: f64,
    /// Each component alone on.
    #[serde(default = "d_true")]
    pub leave_one_in: bool,
    /// All on except each component.
    #[serde(default = "d_true")]
    pub leave_one_out: bool,
    /// MoE top-k values to cross the matrix with; empty is the model's own. Ignored by
    /// dense models.
    #[serde(default)]
    pub top_k: Vec<usize>,
    /// A role x layer grid. Not available: it needs a per-layer plan in the engine.
    #[serde(default)]
    pub per_layer: bool,
    /// G-QAT threshold: `100 * (ppl_n64 - ppl_fp32) / ppl_fp32 <= this`.
    #[serde(default = "d_gate")]
    pub qat_ppl_delta_pct: f64,
    /// Worker threads; 0 is every core.
    #[serde(default)]
    pub threads: usize,
    #[serde(default)]
    pub bootstrap: BootstrapSpec,
}

impl Default for MatrixSpec {
    fn default() -> Self {
        Self { mask: Mask::All, action_weight: 1.0, leave_one_in: true, leave_one_out: true, top_k: Vec::new(), per_layer: false, qat_ppl_delta_pct: 3.0, threads: 0, bootstrap: BootstrapSpec::default() }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComponentCost {
    #[serde(flatten)]
    pub info: RoleInfo,
    /// `CE(only this) - CE(FP32)`; absent for a component the model does not have.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_in: Option<Delta>,
    /// `CE(N64-QAT) - CE(N64-QAT without this)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_out: Option<Delta>,
}

/// Training's G-QAT gate (`eval_lain.py`): the signed PPL change from FP32 to
/// Q4 + INT8 KV must be at most 3 %.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QatGate {
    /// `lain_turns` (training's mask) or `all_tokens` (the dataset has no Lain turns).
    pub basis: String,
    /// The gate exactly as training computes it: Lain-turn mask, action weight 1.0.
    pub as_training: bool,
    pub ppl_fp32: f64,
    pub ppl_n64: f64,
    /// `100 * (ppl_n64 - ppl_fp32) / ppl_fp32`, signed.
    pub ppl_delta_pct: f64,
    /// The interval of the paired CE delta, carried through `100 * (exp(d) - 1)`.
    pub ci95_pct: [f64; 2],
    pub threshold_pct: f64,
    /// `pass`, `fail`, or `inconclusive` when the interval straddles the threshold.
    pub verdict: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatrixCell {
    pub model_id: String,
    pub display_name: String,
    pub dataset: String,
    /// MoE experts active per token in this cell.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<usize>,
    pub tokens: u64,
    pub docs: usize,
    /// The corner the config says the weights were trained at.
    pub trained_plan: QuantPlan,
    pub trained_plan_label: String,
    pub fp32_ce: f64,
    pub n64_ce: f64,
    /// `CE(N64-QAT) - CE(FP32)`.
    pub total: Delta,
    /// `total - sum(cost_in)`: how far the components are from adding up.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interaction: Option<f64>,
    pub components: Vec<ComponentCost>,
    /// Every plan that was scored, in scoring order.
    pub plans: Vec<PlanRow>,
    pub gate_qat: QatGate,
    /// Training's own numbers from `config.json`, for reading beside the measured CE. They
    /// were measured on training's data, not on `dataset`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub train_val_ce: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub train_plain_lain_ce: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatrixReport {
    pub schema: String,
    pub tool: String,
    pub generated_utc: String,
    pub spec: MatrixSpec,
    pub cells: Vec<MatrixCell>,
    pub method: Vec<String>,
    /// What stands behind the numbers: which were compared with the PyTorch reference in
    /// the tests and which are self-consistency only. Each row of `plans` also carries its
    /// own `reference`.
    #[serde(default)]
    pub reference_notes: Vec<RefNote>,
    pub threads: usize,
    pub seconds: f64,
}

/// `reference_notes` of a matrix report.
pub fn reference_notes() -> Vec<RefNote> {
    let [roles, storage] = RefNote::roles("cells[].components[]");
    vec![
        RefNote::legend("cells[].plans[].reference", "fp32_ce and n64_ce are the FP32 and N64-QAT rows of plans."),
        RefNote::deltas("cells[]: total, interaction, components[].cost_in, components[].cost_out", "tests/precision.rs matrix_identities: each delta is the difference of its two plans, interaction = total - sum(cost_in), a plan against itself is 0"),
        RefNote::gate("cells[].gate_qat"),
        RefNote::new("cells[].plans[].moe_health", RefNote::PARTIAL, "Expert selection counts equal the reference's in FP32 on the fixture sequences (tests/parity.rs check_stats); under any plan with a quantized part they are not compared, because they drift after a rounding flip. The shares on these documents have no counterpart; the [0.03, 0.30] bounds are moe_health_report's."),
        roles,
        storage,
    ]
}

/// The plans one model is scored under, in order: FP32, N64-QAT, then leave-one-in and
/// leave-one-out per present component.
pub fn plans_for(model: &Model, spec: &MatrixSpec) -> Vec<QuantPlan> {
    let present = roles::present(model);
    let mut out = vec![QuantPlan::FP32, QuantPlan::N64];
    for c in QuantPlan::COMPONENTS {
        if present.get(c) != Some(true) {
            continue;
        }
        if spec.leave_one_in {
            out.push(QuantPlan::only(c).unwrap());
        }
        if spec.leave_one_out {
            out.push(QuantPlan::without(c).unwrap());
        }
    }
    out
}

fn top_ks(model: &Model, spec: &MatrixSpec) -> Result<Vec<Option<usize>>> {
    if !model.cfg.is_moe() || spec.top_k.is_empty() {
        return Ok(vec![None]);
    }
    let mut out = Vec::new();
    for &k in &spec.top_k {
        if k == 0 || k > model.cfg.n_experts {
            bail!("{}: top_k {k} is outside 1..={}", model.id, model.cfg.n_experts);
        }
        if !out.contains(&Some(k)) {
            out.push(Some(k));
        }
    }
    Ok(out)
}

fn gate(fp: &Pooled, n64: &Pooled, spec: &MatrixSpec) -> QatGate {
    let has_lain = fp.lain_per_doc.iter().any(|d| d.1 > 0.0);
    let (a, b, basis) = if has_lain { (&fp.lain_per_doc, &n64.lain_per_doc, "lain_turns") } else { (&fp.all_per_doc, &n64.all_per_doc, "all_tokens") };
    let ce = |x: &[(f64, f64)]| {
        let (n, d) = x.iter().fold((0.0, 0.0), |(n, d), v| (n + v.0, d + v.1));
        if d > 0.0 {
            n / d
        } else {
            f64::NAN
        }
    };
    let (ce_fp, ce_n64) = (ce(a), ce(b));
    let delta = paired(a, b, &spec.bootstrap).unwrap_or(Delta { nats: ce_n64 - ce_fp, ci95: [ce_n64 - ce_fp; 2], significant: false });
    let pct = |d: f64| 100.0 * (d.exp() - 1.0);
    let ci = [pct(delta.ci95[0]), pct(delta.ci95[1])];
    let t = spec.qat_ppl_delta_pct;
    let verdict = if ci[1] <= t {
        "pass"
    } else if ci[0] > t {
        "fail"
    } else {
        "inconclusive"
    };
    let as_training = has_lain && spec.action_weight == 1.0;
    let mut notes = Vec::new();
    if pct(delta.nats) < 0.0 {
        notes.push("FP32 is the worse side: these weights were trained under QAT, so the gate passes without measuring quantization loss".to_string());
    }
    if !has_lain {
        notes.push("the dataset has no Lain turns, so this is over every token and is not training's gate".to_string());
    } else if spec.action_weight != 1.0 {
        notes.push(format!("action weight {} is not training's 1.0", spec.action_weight));
    }
    QatGate { basis: basis.into(), as_training, ppl_fp32: ce_fp.exp(), ppl_n64: ce_n64.exp(), ppl_delta_pct: pct(delta.nats), ci95_pct: ci, threshold_pct: t, verdict: verdict.into(), note: (!notes.is_empty()).then(|| notes.join("; ")) }
}

/// Runs the matrix for every model over every dataset. `Ok(None)` when cancelled; `Err`
/// for data a model cannot score.
pub fn run(models: &[(Entry, Arc<Model>)], datasets: &[Dataset], spec: &MatrixSpec, cancel: &AtomicBool, progress: &mut dyn FnMut(PrecisionProgress)) -> Result<Option<MatrixReport>> {
    suite::check(models, datasets)?;
    let t0 = Instant::now();
    // one group per (model, top-k, dataset, plan), in report order
    struct Slot {
        model: usize,
        top_k: Option<usize>,
        dataset: usize,
        plans: Vec<QuantPlan>,
        first_group: usize,
    }
    let mut groups: Vec<Group> = Vec::new();
    let mut slots: Vec<Slot> = Vec::new();
    for (mi, (_, model)) in models.iter().enumerate() {
        let plans = plans_for(model, spec);
        for k in top_ks(model, spec)? {
            for (di, ds) in datasets.iter().enumerate() {
                slots.push(Slot { model: mi, top_k: k, dataset: di, plans: plans.clone(), first_group: groups.len() });
                for &plan in &plans {
                    groups.push(Group { model: model.clone(), plan, top_k: k, dataset: ds });
                }
            }
        }
    }
    let tokens_total: usize = groups.iter().map(|g| g.targets()).sum();
    let mut tokens_done = 0usize;
    let labels: Vec<(String, String)> = groups.iter().map(|g| (g.model.id.clone(), g.plan.label())).collect();
    let scored = score_groups(&groups, spec.action_weight, spec.threads, cancel, &mut |g, targets| {
        tokens_done += targets;
        progress(PrecisionProgress { stage: "matrix".into(), model_id: labels[g].0.clone(), label: labels[g].1.clone(), tokens_done, tokens_total });
    });
    let Some(scored) = scored else { return Ok(None) };

    let mut cells = Vec::new();
    for slot in &slots {
        let (entry, model) = &models[slot.model];
        let mut pooled: Vec<Pooled> = slot.plans.iter().enumerate().map(|(i, &plan)| pool(model, plan, slot.top_k, &scored[slot.first_group + i], spec.mask, &spec.bootstrap)).collect();
        for p in &mut pooled {
            p.row.reference = RefCheck::of_plan(model, p.row.plan, slot.top_k);
        }
        let find = |plan: QuantPlan| slot.plans.iter().position(|p| *p == plan).map(|i| &pooled[i]);
        let (fp, n64) = (find(QuantPlan::FP32).unwrap(), find(QuantPlan::N64).unwrap());
        let total = paired(&fp.per_doc, &n64.per_doc, &spec.bootstrap).unwrap_or(Delta { nats: n64.row.ce - fp.row.ce, ci95: [n64.row.ce - fp.row.ce; 2], significant: false });
        let mut components = Vec::new();
        let mut sum_in = Some(0.0);
        for info in roles::describe(model) {
            let (mut cost_in, mut cost_out) = (None, None);
            if info.present {
                if spec.leave_one_in {
                    cost_in = find(QuantPlan::only(&info.role).unwrap()).and_then(|only| paired(&fp.per_doc, &only.per_doc, &spec.bootstrap));
                }
                if spec.leave_one_out {
                    cost_out = find(QuantPlan::without(&info.role).unwrap()).and_then(|wout| paired(&wout.per_doc, &n64.per_doc, &spec.bootstrap));
                }
                sum_in = match (sum_in, cost_in) {
                    (Some(s), Some(c)) => Some(s + c.nats),
                    _ => None,
                };
            }
            components.push(ComponentCost { info, cost_in, cost_out });
        }
        cells.push(MatrixCell {
            model_id: model.id.clone(),
            display_name: entry.display_name.clone(),
            dataset: datasets[slot.dataset].name.clone(),
            top_k: fp.row.moe_health.as_ref().map(|h| h.top_k),
            tokens: fp.row.tokens,
            docs: fp.row.docs,
            trained_plan: roles::trained_plan(model),
            trained_plan_label: roles::trained_plan(model).label(),
            fp32_ce: fp.row.ce,
            n64_ce: n64.row.ce,
            total,
            interaction: sum_in.map(|s| total.nats - s),
            components,
            gate_qat: gate(fp, n64, spec),
            plans: pooled.into_iter().map(|p| p.row).collect(),
            train_val_ce: entry.val_ce,
            train_plain_lain_ce: entry.plain_lain_ce,
        });
    }
    let mut method = vec![
        match spec.mask {
            Mask::All => "CE: mean NLL in nats over every scored target (teacher-forced, f64 over f32 logits).".to_string(),
            Mask::LainTurns => format!("CE: Lain turns only, as build_sft_examples masks them, action-token targets weighted {}.", spec.action_weight),
        },
        "cost_in = CE(only this component) - CE(FP32). cost_out = CE(N64-QAT) - CE(N64-QAT without this component): the cost of quantizing it relative to the trained corner. total = CE(N64-QAT) - CE(FP32). interaction = total - sum(cost_in). All signed; a negative cost means the quantized side scores better.".into(),
        format!("Deltas are paired over documents (the same documents are resampled for both sides): percentile bootstrap, {} resamples, seed {}.", spec.bootstrap.resamples, spec.bootstrap.seed),
        "Components follow the engine's QuantPlan: emb (tok_emb, emb_proj, wcls), attn (wq wk wv wo), ffn (main FFN and routed experts), anchor_shared (anchor spine, MoE shared expert), router, act_bf8, kv_int8. A component the model was not trained with is absent and not scored.".into(),
        "gate_qat: training's G-QAT, 100 * (ppl_n64 - ppl_fp32) / ppl_fp32 <= threshold on the Lain-turn mask. The interval is the paired CE interval through 100 * (exp(d) - 1); `inconclusive` means it straddles the threshold (3 % of PPL is 0.0296 nats).".into(),
        "moe_health per plan: smallest and largest per-layer share of selections any expert took on these documents, healthy inside [0.03, 0.30] as moe_health_report.".into(),
        "train_val_ce and train_plain_lain_ce are training's numbers from config.json, on training's data; a difference from the measured CE is a difference in data before it is one in precision.".into(),
    ];
    if spec.per_layer {
        method.push("per_layer was requested and is not available: the engine's plan is per component, not per layer.".into());
    }
    Ok(Some(MatrixReport { schema: SCHEMA.into(), tool: format!("lain-eval-tui {}", env!("CARGO_PKG_VERSION")), generated_utc: utc_now().0, spec: spec.clone(), cells, method, reference_notes: reference_notes(), threads: super::threads_for(spec.threads), seconds: t0.elapsed().as_secs_f64() }))
}

/// Two plans on the same documents.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanDelta {
    pub model_id: String,
    pub dataset: String,
    /// Each side carries its own `reference`: a plan the matrix does not list has no
    /// reference logits.
    pub a: PlanRow,
    pub b: PlanRow,
    /// `CE(b) - CE(a)`, paired, signed. Arithmetic on the two rows: it stands on the weaker
    /// `reference` of the two and was itself never compared with PyTorch.
    pub delta: Delta,
}

/// The paired difference between any two plans of one model, per dataset: the matrix's
/// building block, for a pair the matrix does not list. `Ok(None)` when cancelled.
pub fn compare(model: &Arc<Model>, datasets: &[Dataset], a: QuantPlan, b: QuantPlan, spec: &MatrixSpec, cancel: &AtomicBool) -> Result<Option<Vec<PlanDelta>>> {
    for ds in datasets {
        if ds.docs.iter().flat_map(|d| d.tokens.iter().copied()).max().unwrap_or(0) as usize >= model.cfg.vocab_size {
            bail!("dataset {:?} has a token outside the {}-token vocabulary of {}", ds.name, model.cfg.vocab_size, model.id);
        }
    }
    let top_k = spec.top_k.first().copied().filter(|_| model.cfg.is_moe());
    let groups: Vec<Group> = datasets.iter().flat_map(|ds| [a, b].map(|plan| Group { model: model.clone(), plan, top_k, dataset: ds })).collect();
    let Some(scored) = score_groups(&groups, spec.action_weight, spec.threads, cancel, &mut |_, _| {}) else { return Ok(None) };
    let mut out = Vec::new();
    for (di, ds) in datasets.iter().enumerate() {
        let mut pa = pool(model, a, top_k, &scored[2 * di], spec.mask, &spec.bootstrap);
        let mut pb = pool(model, b, top_k, &scored[2 * di + 1], spec.mask, &spec.bootstrap);
        pa.row.reference = RefCheck::of_plan(model, a, top_k);
        pb.row.reference = RefCheck::of_plan(model, b, top_k);
        let delta = paired(&pa.per_doc, &pb.per_doc, &spec.bootstrap).unwrap_or(Delta { nats: pb.row.ce - pa.row.ce, ci95: [pb.row.ce - pa.row.ce; 2], significant: false });
        out.push(PlanDelta { model_id: model.id.clone(), dataset: ds.name.clone(), a: pa.row, b: pb.row, delta });
    }
    Ok(Some(out))
}

impl MatrixReport {
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".into())
    }

    /// The report without timing fields, for comparing runs.
    pub fn without_timing(&self) -> serde_json::Value {
        strip_timing(serde_json::to_value(self).unwrap_or_default())
    }

    pub fn to_markdown(&self) -> String {
        let mut s = String::from("## Component ablation matrix\n\n");
        for c in &self.cells {
            s.push_str(&format!(
                "### {} on `{}`{} ({} targets, {} docs)\n\nFP32 CE {:.4} · N64-QAT CE {:.4} · total {} [{}, {}] nats · interaction {} · trained at `{}`\n\n",
                c.model_id,
                c.dataset,
                c.top_k.map(|k| format!(", top-k {k}")).unwrap_or_default(),
                c.tokens,
                c.docs,
                c.fp32_ce,
                c.n64_ce,
                signed(c.total.nats, 4),
                signed(c.total.ci95[0], 4),
                signed(c.total.ci95[1], 4),
                c.interaction.map(|x| signed(x, 4)).unwrap_or_else(|| "—".into()),
                c.trained_plan_label
            ));
            s.push_str("| Component | Quantizer | bits/weight | N64 bytes | cost_out (nats) | 95 % | cost_in (nats) | 95 % |\n|---|---|---:|---:|---:|---|---:|---|\n");
            for k in &c.components {
                let d = |x: &Option<Delta>| match x {
                    Some(d) => (signed(d.nats, 4), format!("[{}, {}]", signed(d.ci95[0], 4), signed(d.ci95[1], 4))),
                    None => ("—".into(), String::new()),
                };
                let (out, out_ci) = d(&k.cost_out);
                let (inn, in_ci) = d(&k.cost_in);
                s.push_str(&format!(
                    "| {} | {} | {} | {} | {} | {} | {} | {} |\n",
                    k.info.role,
                    if k.info.present { k.info.quantizer.clone() } else { "absent".into() },
                    fnum(k.info.bits_per_weight, 2),
                    k.info.bytes.map(|b| b.to_string()).unwrap_or_else(|| "—".into()),
                    out,
                    out_ci,
                    inn,
                    in_ci
                ));
            }
            let g = &c.gate_qat;
            s.push_str(&format!(
                "\nG-QAT ({}{}): PPL {:.3} -> {:.3}, {}% [{}, {}], threshold {}%: **{}**{}\n\n",
                g.basis,
                if g.as_training { ", as training" } else { "" },
                g.ppl_fp32,
                g.ppl_n64,
                signed(g.ppl_delta_pct, 2),
                signed(g.ci95_pct[0], 2),
                signed(g.ci95_pct[1], 2),
                g.threshold_pct,
                g.verdict,
                g.note.as_ref().map(|n| format!(" ({n})")).unwrap_or_default()
            ));
            if c.plans.iter().any(|p| p.moe_health.is_some()) {
                s.push_str("| Plan | CE | expert share min | max | healthy |\n|---|---:|---:|---:|---|\n");
                for p in &c.plans {
                    if let Some(h) = &p.moe_health {
                        s.push_str(&format!("| {} | {:.4} | {:.3} | {:.3} | {} |\n", p.label, p.ce, h.min_share, h.max_share, if h.healthy { "yes" } else { "NO" }));
                    }
                }
                s.push('\n');
            }
        }
        for m in &self.method {
            s.push_str(&format!("- {m}\n"));
        }
        s.push_str(&notes_markdown(&self.reference_notes));
        s
    }
}
