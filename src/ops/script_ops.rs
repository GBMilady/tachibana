//! TachibanaScript, Jupyter-style Notebooks, Bi-directional Script<->Workflow compilation,
//! and Cron / Interval / One-Shot Timer Scheduler operations.

use super::{args, bad, Ctx, JobCtl};
use crate::auth::Role;
use crate::bus::{self, Caller};
use crate::scheduler::{ScheduleTarget, ScheduleTrigger};
use crate::script::{script_to_workflow, workflow_to_script, NotebookDoc};
use crate::workflow::WorkflowGraph;
use anyhow::Result;
use chrono::{Duration as ChronoDuration, Utc};
use serde::Deserialize;
use serde_json::{json, Map, Value};

fn current_caller() -> Caller {
    bus::caller().unwrap_or_else(Caller::cli)
}

// ---- script_run ----------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ScriptRunArgs {
    source: String,
    #[serde(default)]
    kernel_id: Option<String>,
    #[serde(default)]
    reset: bool,
    #[serde(default)]
    vars: Option<Map<String, Value>>,
}

pub fn script_run_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "source": {"type": "string", "description": "TachibanaScript source code (supports `let`, `@op(k: v)`, `@op@node(k: v)`, `for`, `if`, `|>`, `${expr}`, `emit()`, `artifact()`)."},
            "kernel_id": {"type": "string", "description": "Optional persistent Jupyter-style notebook kernel ID; variables persist across cell runs."},
            "reset": {"type": "boolean", "default": false, "description": "Reset the kernel's variable scope before evaluating (default false)."},
            "vars": {"type": "object", "description": "Optional initial variables injected into scope before evaluating."}
        },
        "required": ["source"],
        "additionalProperties": false
    })
}

pub fn script_run(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: ScriptRunArgs = args(a)?;
    let Some(arc_ctx) = ctx.self_arc() else {
        return Err(bad("script_run requires a live context handle"));
    };
    let res = ctx.scripts.eval_script(
        &arc_ctx,
        &current_caller(),
        &a.source,
        a.kernel_id.as_deref(),
        a.reset,
        a.vars,
    )?;
    Ok(ctx.finish("script_run", json!(res), &[]))
}

// ---- script_compile ------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ScriptCompileArgs {
    #[serde(default)]
    source: Option<String>,
    #[serde(default)]
    graph: Option<WorkflowGraph>,
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    name: Option<String>,
}

pub fn script_compile_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "source": {"type": "string", "description": "TachibanaScript source to compile into a Lab Visual DAG WorkflowGraph."},
            "graph": {"type": "object", "description": "WorkflowGraph object to decompile into clean TachibanaScript code."},
            "id": {"type": "string", "description": "Workflow ID when compiling from `source`."},
            "name": {"type": "string", "description": "Workflow display name when compiling from `source`."}
        },
        "additionalProperties": false
    })
}

pub fn script_compile(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: ScriptCompileArgs = args(a)?;
    match (a.source, a.graph) {
        (Some(src), None) => {
            let id = a.id.unwrap_or_else(|| format!("wf-{}", &uuid::Uuid::new_v4().simple().to_string()[..8]));
            let name = a.name.unwrap_or_else(|| "Compiled Script".into());
            let wf = script_to_workflow(&id, &name, &src)?;
            Ok(ctx.finish("script_compile", json!({"direction": "script_to_workflow", "workflow": wf}), &[]))
        }
        (None, Some(g)) => {
            let code = workflow_to_script(&g);
            Ok(ctx.finish("script_compile", json!({"direction": "workflow_to_script", "source": code}), &[]))
        }
        _ => Err(bad("give exactly one of `source` (script -> workflow) or `graph` (workflow -> script)")),
    }
}

// ---- notebook_list / save / load -----------------------------------------------------------

pub fn notebook_list_schema() -> Value {
    json!({"type": "object", "properties": {}, "additionalProperties": false})
}

pub fn notebook_list(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    if a.as_object().map(|o| !o.is_empty()).unwrap_or(!a.is_null()) {
        return Err(bad("notebook_list takes no arguments (besides mem_guard)"));
    }
    let caller = current_caller();
    let is_admin = caller.principal.role == Role::Admin;
    let (notebooks, kernels) = ctx.scripts.list_notebooks_for(&caller.principal.id, is_admin);
    Ok(ctx.finish("notebook_list", json!({"count": notebooks.len(), "notebooks": notebooks, "kernels": kernels}), &[]))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct NotebookSaveArgs {
    notebook: NotebookDoc,
}

pub fn notebook_save_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "notebook": {"type": "object", "description": "NotebookDoc ({id, name, description?, tags?, cells: [{id, kind, source}]}) to save."}
        },
        "required": ["notebook"],
        "additionalProperties": false
    })
}

pub fn notebook_save(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: NotebookSaveArgs = args(a)?;
    let caller = current_caller();
    let saved = ctx.scripts.save_notebook(&caller, a.notebook)?;
    Ok(ctx.finish("notebook_save", json!({"notebook": saved}), &[]))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct NotebookLoadArgs {
    id: String,
}

pub fn notebook_load_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "id": {"type": "string", "description": "Saved or built-in notebook ID to load."}
        },
        "required": ["id"],
        "additionalProperties": false
    })
}

pub fn notebook_load(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: NotebookLoadArgs = args(a)?;
    let nb = ctx.scripts.load_notebook(&a.id)?;
    Ok(ctx.finish("notebook_load", json!({"notebook": nb}), &[]))
}

// ---- schedule_create / list / control ------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ScheduleCreateArgs {
    name: String,
    /// Trigger: `{type: "interval", every_s}`, `{type: "once", run_at_utc}`, or `{type: "cron", expr}`
    #[serde(default)]
    trigger: Option<ScheduleTrigger>,
    /// Shorthand one-shot delay in seconds from now (alternative to `trigger`).
    #[serde(default)]
    delay_s: Option<u64>,
    /// Shorthand recurring interval in seconds (alternative to `trigger`).
    #[serde(default)]
    every_s: Option<u64>,
    /// Shorthand 5-field cron expression (alternative to `trigger`).
    #[serde(default)]
    cron: Option<String>,
    target: ScheduleTarget,
    #[serde(default = "default_true")]
    enabled: bool,
    #[serde(default)]
    max_runs: Option<u64>,
}

fn default_true() -> bool {
    true
}

pub fn schedule_create_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "Human-readable schedule label."},
            "trigger": {"type": "object", "description": "Structured trigger: {type:'interval', every_s} | {type:'once', run_at_utc} | {type:'cron', expr}."},
            "delay_s": {"type": "integer", "minimum": 1, "description": "Shorthand one-shot timer: run once after this many seconds."},
            "every_s": {"type": "integer", "minimum": 5, "description": "Shorthand recurring timer: run every N seconds (min 5)."},
            "cron": {"type": "string", "description": "Shorthand 5-field cron expression (e.g. '*/15 * * * *')."},
            "target": {"type": "object", "description": "What to execute: {kind:'workflow', id|graph, inputs?} | {kind:'script', source|notebook_id} | {kind:'harness', spec} | {kind:'op', op, arguments?, node?}."},
            "enabled": {"type": "boolean", "default": true, "description": "Start armed immediately (default true)."},
            "max_runs": {"type": "integer", "minimum": 1, "description": "Optional maximum trigger count before auto-disabling."}
        },
        "required": ["name", "target"],
        "additionalProperties": false
    })
}

pub fn schedule_create(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: ScheduleCreateArgs = args(a)?;
    let trigger = match (a.trigger, a.delay_s, a.every_s, a.cron) {
        (Some(t), None, None, None) => t,
        (None, Some(d), None, None) => ScheduleTrigger::Once {
            run_at_utc: (Utc::now() + ChronoDuration::seconds(d as i64))
                .to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
        },
        (None, None, Some(e), None) => ScheduleTrigger::Interval { every_s: e },
        (None, None, None, Some(c)) => ScheduleTrigger::Cron { expr: c },
        _ => return Err(bad("give exactly one of `trigger`, `delay_s`, `every_s`, or `cron`")),
    };
    let Some(arc_ctx) = ctx.self_arc() else {
        return Err(bad("schedule_create requires a live context handle"));
    };
    let caller = current_caller();
    let rec = ctx.scheduler.create(
        &arc_ctx,
        a.name,
        trigger,
        a.target,
        a.enabled,
        a.max_runs,
        caller.principal,
    )?;
    Ok(ctx.finish("schedule_create", json!({"schedule": rec}), &[]))
}

pub fn schedule_list_schema() -> Value {
    json!({"type": "object", "properties": {}, "additionalProperties": false})
}

pub fn schedule_list(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    if a.as_object().map(|o| !o.is_empty()).unwrap_or(!a.is_null()) {
        return Err(bad("schedule_list takes no arguments (besides mem_guard)"));
    }
    let caller = current_caller();
    let is_admin = caller.principal.role == Role::Admin;
    let items: Vec<_> = ctx
        .scheduler
        .list()
        .into_iter()
        .filter(|rec| is_admin || rec.principal.id == caller.principal.id)
        .collect();
    Ok(ctx.finish("schedule_list", json!({"count": items.len(), "schedules": items}), &[]))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ScheduleControlArgs {
    id: String,
    action: String,
}

pub fn schedule_control_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "id": {"type": "string", "description": "Schedule ID (`sch-<id>`)."},
            "action": {"type": "string", "enum": ["enable", "disable", "run_now", "delete"], "description": "Action to perform on the schedule."}
        },
        "required": ["id", "action"],
        "additionalProperties": false
    })
}

pub fn schedule_control(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: ScheduleControlArgs = args(a)?;
    let Some(arc_ctx) = ctx.self_arc() else {
        return Err(bad("schedule_control requires a live context handle"));
    };
    let caller = current_caller();
    let res = ctx.scheduler.control(&arc_ctx, &caller, &a.id, &a.action)?;
    Ok(ctx.finish("schedule_control", res, &[]))
}
