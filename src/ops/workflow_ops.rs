//! Lab DAG Workflow Compositor & Expanded Dataflow Operations:
//! `workflow_run`, `workflow_status`, `workflow_cancel`, `workflow_save`, `workflow_load`,
//! `workflow_list`, `workflow_delete`, `workflow_validate`, `data_transform`, `prompt_template`,
//! `batch_fanout`.

use super::{args, bad, Ctx, JobCtl};
use crate::bus::{self, Caller};
use crate::workflow::{eval_transform, set_path, validate_graph, WorkflowGraph};
use anyhow::Result;
use serde::Deserialize;
use serde_json::{json, Value};

fn current_caller() -> Caller {
    bus::caller().unwrap_or_else(Caller::cli)
}

// ---- workflow_validate ---------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkflowValidateArgs {
    graph: WorkflowGraph,
}

pub fn workflow_validate_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "graph": {"type": "object", "description": "WorkflowGraph object ({id, name, nodes, edges}) to validate for acyclicity, valid op names, and topological wave plan."}
        },
        "required": ["graph"],
        "additionalProperties": false
    })
}

pub fn workflow_validate(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: WorkflowValidateArgs = args(a)?;
    let report = validate_graph(&a.graph);
    Ok(ctx.finish("workflow_validate", json!({"report": report}), &[]))
}

// ---- workflow_run --------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkflowRunArgs {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    graph: Option<WorkflowGraph>,
    #[serde(default)]
    inputs: Value,
    #[serde(default = "default_true")]
    wait: bool,
}

fn default_true() -> bool {
    true
}

pub fn workflow_run_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "id": {"type": "string", "description": "Saved or built-in workflow ID to run (mutually exclusive with inline `graph`)."},
            "graph": {"type": "object", "description": "Inline WorkflowGraph JSON ({id, name, nodes, edges}) to execute immediately."},
            "inputs": {"type": "object", "description": "Runtime input overrides passed into Input nodes."},
            "wait": {"type": "boolean", "default": true, "description": "Wait for the workflow DAG to finish before returning (default true; false runs asynchronously and streams on `workflow:<run_id>`)."}
        },
        "additionalProperties": false
    })
}

pub fn workflow_run(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: WorkflowRunArgs = args(a)?;
    let graph = match (a.graph, a.id) {
        (Some(g), None) => g,
        (None, Some(id)) => ctx.workflows.load(&id)?,
        _ => return Err(bad("give exactly one of `id` or `graph`")),
    };
    let Some(arc_ctx) = ctx.self_arc() else {
        return Err(bad("workflow_run requires a live context handle"));
    };
    let inputs = if a.inputs.is_null() { json!({}) } else { a.inputs };
    let view = ctx.workflows.run_graph(&arc_ctx, current_caller(), graph, inputs, a.wait)?;
    Ok(ctx.finish("workflow_run", json!({"run": view}), &[]))
}

// ---- workflow_status -----------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkflowStatusArgs {
    run_id: String,
}

pub fn workflow_status_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "run_id": {"type": "string", "description": "Workflow run ID returned by `workflow_run`."}
        },
        "required": ["run_id"],
        "additionalProperties": false
    })
}

pub fn workflow_status(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: WorkflowStatusArgs = args(a)?;
    let view = ctx
        .workflows
        .get_run(&a.run_id)
        .ok_or_else(|| bad(format!("unknown workflow run {:?}", a.run_id)))?;
    Ok(ctx.finish("workflow_status", json!({"run": view}), &[]))
}

// ---- workflow_cancel -----------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkflowCancelArgs {
    run_id: String,
}

pub fn workflow_cancel_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "run_id": {"type": "string", "description": "Active workflow run ID returned by `workflow_run` to cancel mid-flight."}
        },
        "required": ["run_id"],
        "additionalProperties": false
    })
}

pub fn workflow_cancel(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: WorkflowCancelArgs = args(a)?;
    let view = ctx.workflows.cancel_run(ctx, &a.run_id, &current_caller())?;
    Ok(ctx.finish("workflow_cancel", json!({"run": view}), &[]))
}

// ---- workflow_save -------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkflowSaveArgs {
    graph: WorkflowGraph,
}

pub fn workflow_save_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "graph": {"type": "object", "description": "WorkflowGraph to validate and save into the reusable workflow library."}
        },
        "required": ["graph"],
        "additionalProperties": false
    })
}

pub fn workflow_save(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: WorkflowSaveArgs = args(a)?;
    let saved = ctx.workflows.save(a.graph)?;
    Ok(ctx.finish("workflow_save", json!({"workflow": saved}), &[]))
}

// ---- workflow_load -------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkflowLoadArgs {
    id: String,
}

pub fn workflow_load_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "id": {"type": "string", "description": "Workflow ID (saved or built-in template) to load."}
        },
        "required": ["id"],
        "additionalProperties": false
    })
}

pub fn workflow_load(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: WorkflowLoadArgs = args(a)?;
    let wf = ctx.workflows.load(&a.id)?;
    Ok(ctx.finish("workflow_load", json!({"workflow": wf}), &[]))
}

// ---- workflow_list -------------------------------------------------------------------------

#[derive(Debug, Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct WorkflowListArgs {
    #[serde(default)]
    include_catalog: bool,
}

pub fn workflow_list_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "include_catalog": {
                "type": "boolean",
                "default": false,
                "description": "Include the full typed descriptor catalog (inputs, outputs, defaults, groups, RBAC roles) for all flow nodes and every registered operation."
            }
        },
        "additionalProperties": false
    })
}

pub fn workflow_list(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: WorkflowListArgs = if a.is_null() { WorkflowListArgs::default() } else { args(a)? };
    let items = ctx.workflows.list();
    let mut out = json!({"count": items.len(), "workflows": items});
    if a.include_catalog {
        let catalog = crate::workflow::node_catalog();
        out["catalog_count"] = json!(catalog.len());
        out["catalog"] = json!(catalog);
    }
    Ok(ctx.finish("workflow_list", out, &[]))
}

// ---- workflow_delete -----------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkflowDeleteArgs {
    id: String,
}

pub fn workflow_delete_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "id": {"type": "string", "description": "Saved workflow ID to delete from the library."}
        },
        "required": ["id"],
        "additionalProperties": false
    })
}

pub fn workflow_delete(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: WorkflowDeleteArgs = args(a)?;
    let deleted = ctx.workflows.delete(&a.id)?;
    Ok(ctx.finish("workflow_delete", json!({"id": a.id, "deleted": deleted}), &[]))
}

// ---- data_transform ------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct DataTransformArgs {
    mode: String,
    #[serde(default)]
    config: Value,
}

pub fn data_transform_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "mode": {"type": "string", "enum": ["extract", "merge", "template", "math", "filter", "sort_top", "diff_json", "switch"], "description": "Pure data transformation mode for shuttling and shaping JSON between Lab operations."},
            "config": {"type": "object", "description": "Mode-specific parameters (e.g. `{input, path}` for extract, `{template, vars}` for template, `{items, field, limit}` for sort_top, `{a, b}` for diff_json)."}
        },
        "required": ["mode"],
        "additionalProperties": false
    })
}

pub fn data_transform(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: DataTransformArgs = args(a)?;
    let cfg = if a.config.is_null() { json!({}) } else { a.config };
    let output = eval_transform(&a.mode, &cfg)?;
    Ok(ctx.finish("data_transform", json!({"mode": a.mode, "output": output}), &[]))
}

// ---- prompt_template -----------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PromptTemplateArgs {
    template: String,
    #[serde(default)]
    vars: Value,
    #[serde(default)]
    sweep_key: Option<String>,
    #[serde(default)]
    sweep_values: Option<Vec<Value>>,
}

pub fn prompt_template_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "template": {"type": "string", "description": "Prompt string with `{{key}}` placeholders."},
            "vars": {"type": "object", "description": "Key-value map substituted into `{{key}}` placeholders."},
            "sweep_key": {"type": "string", "description": "Optional placeholder key to expand across `sweep_values` into a prompt batch."},
            "sweep_values": {"type": "array", "items": {}, "description": "Array of values for `sweep_key`, producing one rendered prompt per item."}
        },
        "required": ["template"],
        "additionalProperties": false
    })
}

pub fn prompt_template(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: PromptTemplateArgs = args(a)?;
    let base_vars = a.vars.as_object().cloned().unwrap_or_default();
    let render = |extra: Option<(&str, &Value)>| -> String {
        let mut s = a.template.clone();
        for (k, v) in &base_vars {
            let rep = v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string());
            s = s.replace(&format!("{{{{{k}}}}}"), &rep);
        }
        if let Some((k, v)) = extra {
            let rep = v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string());
            s = s.replace(&format!("{{{{{k}}}}}"), &rep);
        }
        s
    };
    let prompts: Vec<String> = match (a.sweep_key.as_deref(), a.sweep_values.as_deref()) {
        (Some(k), Some(vals)) if !vals.is_empty() => vals.iter().map(|v| render(Some((k, v)))).collect(),
        _ => vec![render(None)],
    };
    let first = prompts.first().cloned().unwrap_or_default();
    Ok(ctx.finish("prompt_template", json!({"text": first, "count": prompts.len(), "prompts": prompts}), &[]))
}

// ---- batch_fanout --------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct BatchFanoutArgs {
    op: String,
    items: Vec<Value>,
    #[serde(default = "default_item_arg")]
    item_arg: String,
    #[serde(default)]
    base_arguments: Value,
    #[serde(default = "default_local")]
    node: String,
}

fn default_item_arg() -> String {
    "prompt".into()
}
fn default_local() -> String {
    "local".into()
}

pub fn batch_fanout_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "op": {"type": "string", "description": "Registered operation name to map over `items` in parallel."},
            "items": {"type": "array", "items": {}, "description": "Values injected one by one into `item_arg` for each parallel invocation."},
            "item_arg": {"type": "string", "default": "prompt", "description": "Dot-path argument to bind each item to (e.g. 'prompt', 'model', 'spec.prompt', 'seed')."},
            "base_arguments": {"type": "object", "description": "Shared baseline arguments cloned for every item."},
            "node": {"type": "string", "default": "local", "description": "Target cluster node ('local', peer name, or 'auto')."}
        },
        "required": ["op", "items"],
        "additionalProperties": false
    })
}

pub fn batch_fanout(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: BatchFanoutArgs = args(a)?;
    if super::find_op(&a.op).is_none() {
        return Err(bad(format!("unknown operation {:?}", a.op)));
    }
    let Some(arc_ctx) = ctx.self_arc() else {
        return Err(bad("batch_fanout requires a live context handle"));
    };
    let caller = current_caller();
    let base = if a.base_arguments.is_object() { a.base_arguments } else { json!({}) };
    let mut handles = Vec::with_capacity(a.items.len());
    for item in a.items {
        let mut call_args = base.clone();
        set_path(&mut call_args, &a.item_arg, item.clone());
        let ctx_c = arc_ctx.clone();
        let caller_c = caller.clone();
        let op_c = a.op.clone();
        let node_c = a.node.clone();
        handles.push(std::thread::spawn(move || {
            match ctx_c.cluster.dispatch(&ctx_c, &caller_c, &node_c, &op_c, call_args, 120) {
                Ok((resolved, result)) => json!({"item": item, "node": resolved, "ok": true, "result": result}),
                Err(e) => json!({"item": item, "ok": false, "error": format!("{e:#}")}),
            }
        }));
    }
    let mut results = Vec::with_capacity(handles.len());
    for h in handles {
        if let Ok(v) = h.join() {
            results.push(v);
        }
    }
    let ok = results.iter().filter(|r| r["ok"] == true).count();
    Ok(ctx.finish(
        "batch_fanout",
        json!({
            "op": a.op,
            "total": results.len(),
            "succeeded": ok,
            "failed": results.len().saturating_sub(ok),
            "results": results,
        }),
        &[],
    ))
}
