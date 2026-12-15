//! Autonomous Agent Harness & Structured Artifact Registry operations.

use super::{args, bad, Ctx, JobCtl};
use crate::auth::Role;
use crate::bus::{self, Caller};
use crate::harness::{builtin_templates, PlaybookSpec};
use anyhow::Result;
use serde::Deserialize;
use serde_json::{json, Value};

fn current_caller() -> Caller {
    bus::caller().unwrap_or_else(Caller::cli)
}

// ---- harness_run ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct HarnessRunArgs {
    #[serde(flatten)]
    spec: PlaybookSpec,
    #[serde(default)]
    wait_ms: u64,
}

pub fn harness_run_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "Optional name for this autonomous research run."},
            "goal": {"type": "string", "description": "Research objective recorded in the run metadata and summary artifact."},
            "template": {"type": "string", "enum": ["circuit_discovery", "steering_calibration", "cluster_eval_matrix"], "description": "Built-in autonomous playbook recipe. Omit to supply `workflow_id`, `notebook_id`, or custom `steps`."},
            "workflow_id": {"type": "string", "description": "Launch any saved or built-in Lab DAG workflow by ID under harness approval gates and budgets."},
            "notebook_id": {"type": "string", "description": "Launch any saved or built-in TachibanaScript notebook cell-by-cell under harness approval gates and budgets."},
            "model": {"type": "string", "description": "Model ID used by built-in templates."},
            "prompt": {"type": "string", "description": "Prompt text used by built-in templates."},
            "positive_prompts": {"type": "array", "items": {"type": "string"}, "description": "Contrastive positive prompts for steering templates."},
            "negative_prompts": {"type": "array", "items": {"type": "string"}, "description": "Contrastive negative prompts for steering templates."},
            "approval_policy": {"type": "string", "enum": ["auto", "gate_destructive", "gate_each"], "default": "gate_destructive", "description": "Human-in-the-loop approval policy for playbook steps."},
            "budget": {
                "type": "object",
                "properties": {
                    "max_calls": {"type": "integer", "minimum": 1},
                    "max_wall_s": {"type": "integer", "minimum": 1}
                },
                "description": "Execution guardrails (max calls and max wall seconds)."
            },
            "steps": {
                "type": "array",
                "items": {"type": "object"},
                "description": "Custom step DAG: [{id, op, arguments?, node?, approval_required?, when?, continue_on_error?}]. Supports `$steps.<id>.<pointer>` argument templating."
            },
            "wait_ms": {"type": "integer", "minimum": 0, "maximum": 25000, "default": 0, "description": "Optionally wait up to this many ms for completion or an approval pause before returning."}
        },
        "additionalProperties": false
    })
}

pub fn harness_run(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: HarnessRunArgs = args(a)?;
    let Some(arc_ctx) = ctx.self_arc() else {
        return Err(bad("harness_run requires a live context handle"));
    };
    let caller = current_caller();
    let view = ctx.harness.start_playbook(&arc_ctx, caller, a.spec, a.wait_ms)?;
    Ok(ctx.finish("harness_run", json!({"run": view}), &[]))
}

// ---- harness_status ------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct HarnessStatusArgs {
    run_id: String,
    #[serde(default = "default_true")]
    include_results: bool,
}

fn default_true() -> bool {
    true
}

pub fn harness_status_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "run_id": {"type": "string", "description": "Harness run ID returned by `harness_run`."},
            "include_results": {"type": "boolean", "default": true, "description": "Include per-step full result payloads (default true)."}
        },
        "required": ["run_id"],
        "additionalProperties": false
    })
}

pub fn harness_status(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: HarnessStatusArgs = args(a)?;
    let caller = current_caller();
    let is_admin = caller.principal.role == Role::Admin;
    let mut view = ctx
        .harness
        .get_run_for(&a.run_id, &caller.principal.id, is_admin)?
        .ok_or_else(|| bad(format!("unknown harness run {:?}", a.run_id)))?;
    if !a.include_results {
        for step in &mut view.steps {
            step.result = None;
        }
    }
    Ok(ctx.finish("harness_status", json!({"run": view}), &[]))
}

// ---- harness_list --------------------------------------------------------------------------

pub fn harness_list_schema() -> Value {
    json!({"type": "object", "properties": {}, "additionalProperties": false})
}

pub fn harness_list(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    if a.as_object().map(|o| !o.is_empty()).unwrap_or(!a.is_null()) {
        return Err(bad("harness_list takes no arguments (besides mem_guard)"));
    }
    let caller = current_caller();
    let is_admin = caller.principal.role == Role::Admin;
    let mut runs = ctx.harness.list_runs_for(&caller.principal.id, is_admin);
    for r in &mut runs {
        for s in &mut r.steps {
            s.result = None;
        }
    }
    Ok(ctx.finish(
        "harness_list",
        json!({
            "count": runs.len(),
            "runs": runs,
            "templates": builtin_templates(),
        }),
        &[],
    ))
}

// ---- harness_control -----------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct HarnessControlArgs {
    run_id: String,
    action: String,
}

pub fn harness_control_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "run_id": {"type": "string", "description": "Harness run ID to control."},
            "action": {"type": "string", "enum": ["approve", "reject", "pause", "resume", "cancel"], "description": "Control command (`approve` and `reject` require operator/admin role)."}
        },
        "required": ["run_id", "action"],
        "additionalProperties": false
    })
}

pub fn harness_control(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: HarnessControlArgs = args(a)?;
    let caller = current_caller();
    let view = ctx.harness.control(&a.run_id, &a.action, &caller)?;
    Ok(ctx.finish("harness_control", json!({"run": view}), &[]))
}

// ---- artifacts_list ------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ArtifactsListArgs {
    #[serde(default = "default_limit")]
    limit: usize,
    #[serde(default)]
    op: Option<String>,
}

fn default_limit() -> usize {
    50
}

pub fn artifacts_list_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "limit": {"type": "integer", "minimum": 1, "maximum": 512, "default": 50, "description": "Maximum artifacts to return (newest first, default 50)."},
            "op": {"type": "string", "description": "Filter artifacts by producing operation name."}
        },
        "additionalProperties": false
    })
}

pub fn artifacts_list(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: ArtifactsListArgs = args(a)?;
    let caller = current_caller();
    let is_admin = caller.principal.role == Role::Admin;
    let items: Vec<Value> = ctx
        .harness
        .list_artifacts_for(&caller.principal.id, is_admin)
        .into_iter()
        .filter(|r| a.op.as_deref().map(|o| r.op == o).unwrap_or(true))
        .take(a.limit.clamp(1, 512))
        .map(|r| r.meta_json())
        .collect();
    Ok(ctx.finish("artifacts_list", json!({"count": items.len(), "artifacts": items}), &[]))
}

// ---- artifact_read -------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ArtifactReadArgs {
    id: String,
}

pub fn artifact_read_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "id": {"type": "string", "description": "Artifact ID (`art-<id>`) or full URI (`tachibana://artifact/art-<id>`)."}
        },
        "required": ["id"],
        "additionalProperties": false
    })
}

pub fn artifact_read(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: ArtifactReadArgs = args(a)?;
    let caller = current_caller();
    let is_admin = caller.principal.role == Role::Admin;
    let rec = ctx
        .harness
        .get_artifact_for(&a.id, &caller.principal.id, is_admin)?
        .ok_or_else(|| bad(format!("unknown artifact {:?}", a.id)))?;
    Ok(ctx.finish("artifact_read", json!({"artifact": rec}), &[]))
}
