//! Autonomous Agent Harness: declarative multi-step research playbooks, built-in
//! interpretability recipes, `$steps.<id>.<pointer>` templating, conditional branches,
//! execution budgets, human-in-the-loop approval gates, and a structured Artifact Registry
//! exposed both through ops (`artifacts_list` / `artifact_read`) and MCP `resources`.

use crate::auth::Role;
use crate::bus::Caller;
use crate::ops::{self, Ctx};
use anyhow::Result;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

pub const TOPIC_HARNESS_PREFIX: &str = "harness:";
const MAX_ARTIFACTS: usize = 512;
const MAX_RUNS: usize = 128;

pub fn harness_topic(run_id: &str) -> String {
    format!("{TOPIC_HARNESS_PREFIX}{run_id}")
}

fn now_utc() -> String {
    Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true)
}

// ---- artifacts -----------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtifactRecord {
    pub id: String,
    pub uri: String,
    pub kind: String,
    pub title: String,
    pub op: String,
    pub created_utc: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    pub payload: Value,
}

impl ArtifactRecord {
    pub fn meta_json(&self) -> Value {
        json!({
            "id": self.id,
            "uri": self.uri,
            "kind": self.kind,
            "title": self.title,
            "op": self.op,
            "created_utc": self.created_utc,
            "run_id": self.run_id,
            "summary": self.summary,
        })
    }
}

// ---- playbook schema -----------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalPolicy {
    Auto,
    GateDestructive,
    GateEach,
}

impl Default for ApprovalPolicy {
    fn default() -> Self {
        Self::GateDestructive
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PlaybookBudget {
    #[serde(default)]
    pub max_calls: Option<u64>,
    #[serde(default)]
    pub max_wall_s: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepCondition {
    /// Source step id.
    pub step: String,
    /// RFC-6901 JSON Pointer inside that step's result (e.g. `"/report/summary/max_kl"`).
    pub pointer: String,
    /// Comparator: `"exists"`, `"eq"`, `"ne"`, `"gt"`, `"gte"`, `"lt"`, `"lte"`.
    pub op: String,
    #[serde(default)]
    pub value: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlaybookStep {
    pub id: String,
    pub op: String,
    #[serde(default)]
    pub arguments: Value,
    /// Optional target cluster node (`"local"`, peer name, or `"auto"`).
    #[serde(default)]
    pub node: Option<String>,
    #[serde(default)]
    pub approval_required: bool,
    #[serde(default)]
    pub when: Option<StepCondition>,
    #[serde(default)]
    pub continue_on_error: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlaybookSpec {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub goal: Option<String>,
    /// Built-in template: `"circuit_discovery"`, `"steering_calibration"`, `"cluster_eval_matrix"`.
    #[serde(default)]
    pub template: Option<String>,
    /// Launch any saved or built-in Lab DAG workflow as an approval-gated playbook.
    #[serde(default)]
    pub workflow_id: Option<String>,
    /// Launch any saved or built-in TachibanaScript notebook cell-by-cell as an approval-gated playbook.
    #[serde(default)]
    pub notebook_id: Option<String>,
    /// Convenience inputs used by built-in templates.
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default)]
    pub positive_prompts: Option<Vec<String>>,
    #[serde(default)]
    pub negative_prompts: Option<Vec<String>>,
    #[serde(default)]
    pub approval_policy: ApprovalPolicy,
    #[serde(default)]
    pub budget: PlaybookBudget,
    #[serde(default)]
    pub steps: Vec<PlaybookStep>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunState {
    Running,
    WaitingApproval,
    Paused,
    Done,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepOutcome {
    pub id: String,
    pub op: String,
    pub node: String,
    pub status: String,
    pub started_utc: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finished_utc: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact_uri: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PendingApproval {
    pub step_id: String,
    pub op: String,
    pub node: String,
    pub arguments: Value,
    pub reason: String,
    pub requested_utc: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HarnessRunView {
    pub run_id: String,
    pub name: String,
    pub goal: String,
    pub state: RunState,
    pub owner: String,
    pub approval_policy: ApprovalPolicy,
    pub created_utc: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finished_utc: Option<String>,
    pub steps_total: usize,
    pub steps_done: usize,
    pub calls_used: u64,
    pub elapsed_ms: u64,
    pub budget: PlaybookBudget,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pending_approval: Option<PendingApproval>,
    pub steps: Vec<StepOutcome>,
    pub artifacts: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

// ---- internal synchronization per run ------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum GateDecision {
    Pending,
    Approved,
    Rejected,
}

struct RunControl {
    state: RunState,
    paused: bool,
    cancelled: bool,
    gate: GateDecision,
    pending_approval: Option<PendingApproval>,
    view: HarnessRunView,
}

struct ActiveRun {
    inner: Mutex<RunControl>,
    cv: Condvar,
}

// ---- built-in templates --------------------------------------------------------------------

pub fn builtin_templates() -> Value {
    json!([
        {
            "id": "circuit_discovery",
            "title": "Circuit Discovery",
            "description": "Probes model sites, runs logit lens, direct logit attribution, and captures a full 3D residual-stream flow trace.",
            "inputs": ["model", "prompt"]
        },
        {
            "id": "steering_calibration",
            "title": "Steering Calibration",
            "description": "Fits a steering direction from contrastive prompts, sweeps scales, and captures a 3D baseline trace.",
            "inputs": ["model", "prompt", "positive_prompts", "negative_prompts"]
        },
        {
            "id": "cluster_eval_matrix",
            "title": "Cluster Health Broadcast",
            "description": "Lists online cluster nodes and broadcasts a probe or generation across them.",
            "inputs": ["model", "prompt"]
        }
    ])
}

fn expand_template(spec: &PlaybookSpec, default_model: &str) -> Result<(String, String, Vec<PlaybookStep>)> {
    let model = spec.model.as_deref().filter(|s| !s.is_empty()).unwrap_or(default_model);
    let prompt = spec
        .prompt
        .as_deref()
        .filter(|s| !s.is_empty())
        .unwrap_or("Map the residual-stream circuit for the attention layers.");

    match spec.template.as_deref() {
        Some("circuit_discovery") => {
            let name = spec.name.clone().unwrap_or_else(|| format!("circuit_discovery:{model}"));
            let goal = spec.goal.clone().unwrap_or_else(|| format!("Map residual-stream circuit for {model} on prompt"));
            let steps = vec![
                PlaybookStep {
                    id: "sites".into(),
                    op: "probe_sites".into(),
                    arguments: json!({"model": model}),
                    node: None,
                    approval_required: false,
                    when: None,
                    continue_on_error: false,
                },
                PlaybookStep {
                    id: "lens".into(),
                    op: "trace_lens".into(),
                    arguments: json!({"model": model, "spec": {"prompt": prompt, "top_k": 5}, "wait_ms": 20000}),
                    node: None,
                    approval_required: false,
                    when: None,
                    continue_on_error: false,
                },
                PlaybookStep {
                    id: "dla".into(),
                    op: "trace_dla".into(),
                    arguments: json!({"model": model, "spec": {"prompt": prompt}, "wait_ms": 20000}),
                    node: None,
                    approval_required: false,
                    when: None,
                    continue_on_error: true,
                },
                PlaybookStep {
                    id: "flow3d".into(),
                    op: "trace_flow".into(),
                    arguments: json!({"model": model, "spec": {"prompt": prompt, "top_neurons": 16, "top_attn": 8, "top_k_logits": 5}, "wait_ms": 20000}),
                    node: None,
                    approval_required: false,
                    when: None,
                    continue_on_error: false,
                },
            ];
            Ok((name, goal, steps))
        }
        Some("steering_calibration") => {
            let name = spec.name.clone().unwrap_or_else(|| format!("steering_calibration:{model}"));
            let goal = spec.goal.clone().unwrap_or_else(|| format!("Calibrate steering vector and capture baseline 3D flow for {model}"));
            let pos = spec.positive_prompts.clone().unwrap_or_else(|| vec!["The network carries every signal.".into(), "Every node forwards the message.".into()]);
            let neg = spec.negative_prompts.clone().unwrap_or_else(|| vec!["The room was quiet.".into(), "A wooden chair stood by the window.".into()]);
            let steps = vec![
                PlaybookStep {
                    id: "sites".into(),
                    op: "probe_sites".into(),
                    arguments: json!({"model": model}),
                    node: None,
                    approval_required: false,
                    when: None,
                    continue_on_error: false,
                },
                PlaybookStep {
                    id: "score_pos".into(),
                    op: "score".into(),
                    arguments: json!({"model": model, "prompt": pos.first().cloned().unwrap_or_else(|| prompt.to_string())}),
                    node: None,
                    approval_required: false,
                    when: None,
                    continue_on_error: true,
                },
                PlaybookStep {
                    id: "score_neg".into(),
                    op: "score".into(),
                    arguments: json!({"model": model, "prompt": neg.first().cloned().unwrap_or_else(|| prompt.to_string())}),
                    node: None,
                    approval_required: false,
                    when: None,
                    continue_on_error: true,
                },
                PlaybookStep {
                    id: "flow3d".into(),
                    op: "trace_flow".into(),
                    arguments: json!({"model": model, "spec": {"prompt": prompt, "top_neurons": 16, "top_attn": 8, "top_k_logits": 5}, "wait_ms": 20000}),
                    node: None,
                    approval_required: false,
                    when: None,
                    continue_on_error: false,
                },
            ];
            Ok((name, goal, steps))
        }
        Some("cluster_eval_matrix") => {
            let name = spec.name.clone().unwrap_or_else(|| "cluster_eval_matrix".into());
            let goal = spec.goal.clone().unwrap_or_else(|| "Inspect all online cluster nodes and broadcast synchronized generation".into());
            let steps = vec![
                PlaybookStep {
                    id: "nodes".into(),
                    op: "cluster_nodes".into(),
                    arguments: json!({"refresh": true}),
                    node: None,
                    approval_required: false,
                    when: None,
                    continue_on_error: false,
                },
                PlaybookStep {
                    id: "broadcast_gen".into(),
                    op: "cluster_broadcast".into(),
                    arguments: json!({"op": "generate", "arguments": {"model": model, "prompt": prompt, "max_new": 24, "seed": 42}}),
                    node: None,
                    approval_required: false,
                    when: None,
                    continue_on_error: false,
                },
            ];
            Ok((name, goal, steps))
        }
        Some(other) => Err(ops::bad(format!(
            "unknown playbook template {other:?} (expected circuit_discovery, steering_calibration, or cluster_eval_matrix)"
        ))),
        None => {
            if spec.steps.is_empty() {
                return Err(ops::bad("give `template`, `workflow_id`, `notebook_id`, or at least one entry in `steps`"));
            }
            let name = spec.name.clone().unwrap_or_else(|| "custom-playbook".into());
            let goal = spec.goal.clone().unwrap_or_else(|| "Run a custom playbook".into());
            Ok((name, goal, spec.steps.clone()))
        }
    }
}

/// Materializes any saved or built-in Lab DAG workflow into a gated sequence of `PlaybookStep`s.
fn expand_workflow_playbook(
    ctx: &Ctx,
    spec: &PlaybookSpec,
    workflow_id: &str,
    default_model: &str,
) -> Result<(String, String, Vec<PlaybookStep>)> {
    use crate::workflow::{extract_path, set_path, validate_graph, NodeKind};

    let wf = ctx.workflows.load(workflow_id)?;
    let report = validate_graph(&wf);
    if !report.valid {
        return Err(ops::bad(format!("workflow {workflow_id:?} is invalid: {}", report.errors.join("; "))));
    }

    let name = spec.name.clone().unwrap_or_else(|| format!("workflow:{}", wf.name));
    let goal = spec.goal.clone().unwrap_or_else(|| {
        if wf.description.is_empty() {
            format!("Execute workflow `{}` under harness approval gates and budget", wf.id)
        } else {
            wf.description.clone()
        }
    });

    // If the DAG contains Fanout or Branch control-flow nodes, run it via a single gated `workflow_run` step
    let has_control_flow = wf.nodes.iter().any(|n| matches!(n.kind, NodeKind::Fanout | NodeKind::Branch));
    if has_control_flow {
        let mut inputs = serde_json::Map::new();
        if let Some(m) = spec.model.as_deref().filter(|s| !s.is_empty()) {
            inputs.insert("model".into(), json!(m));
        }
        if let Some(p) = spec.prompt.as_deref().filter(|s| !s.is_empty()) {
            inputs.insert("prompt".into(), json!(p));
        }
        return Ok((
            name,
            goal,
            vec![PlaybookStep {
                id: format!("wf_{}", wf.id.replace('-', "_")),
                op: "workflow_run".into(),
                arguments: json!({"id": wf.id, "inputs": Value::Object(inputs), "wait": true}),
                node: None,
                approval_required: false,
                when: None,
                continue_on_error: false,
            }],
        ));
    }

    // Collect static Input node values (with spec.model / spec.prompt overrides)
    let mut input_vals: HashMap<String, Value> = HashMap::new();
    let model_override = spec.model.as_deref().filter(|s| !s.is_empty()).unwrap_or(default_model);
    for n in &wf.nodes {
        if n.kind == NodeKind::Input {
            let mut v = if n.arguments.is_object() { n.arguments.clone() } else { json!({}) };
            if let Some(obj) = v.as_object_mut() {
                if obj.contains_key("model") && spec.model.as_deref().map(|s| !s.is_empty()).unwrap_or(false) {
                    obj.insert("model".into(), json!(model_override));
                }
                if obj.contains_key("prompt") && spec.prompt.as_deref().map(|s| !s.is_empty()).unwrap_or(false) {
                    obj.insert("prompt".into(), json!(spec.prompt.as_deref().unwrap_or("")));
                }
            }
            input_vals.insert(n.id.clone(), v);
        }
    }

    let node_map: HashMap<&str, &crate::workflow::GraphNode> = wf.nodes.iter().map(|n| (n.id.as_str(), n)).collect();
    let mut steps = Vec::new();
    for wave in &report.waves {
        for node_id in wave {
            let Some(node) = node_map.get(node_id.as_str()) else { continue };
            let (op_name, mut call_args) = match node.kind {
                NodeKind::Op => {
                    let Some(op) = node.op.clone().filter(|s| !s.is_empty()) else { continue };
                    (op, if node.arguments.is_object() { node.arguments.clone() } else { json!({}) })
                }
                NodeKind::Transform => {
                    let mode = node.arguments.get("mode").and_then(|v| v.as_str()).unwrap_or("merge");
                    ("data_transform".into(), json!({"mode": mode, "config": node.arguments}))
                }
                NodeKind::Script => (
                    "script_run".into(),
                    json!({"source": node.arguments.get("source").and_then(|v| v.as_str()).unwrap_or("")}),
                ),
                NodeKind::Input | NodeKind::Output | NodeKind::Fanout | NodeKind::Branch => continue,
            };

            // Wire incoming edges: resolve Input nodes directly, or `$steps.<from>.<path>` for upstream steps.
            // For `Transform` nodes mapped to `data_transform`, wire targets go under `config.<to_arg>`.
            let is_transform = node.kind == NodeKind::Transform;
            for edge in wf.edges.iter().filter(|e| e.to_node == node.id) {
                let dst_path = if is_transform {
                    if edge.to_arg.is_empty() {
                        "config.value".to_string()
                    } else if edge.to_arg.starts_with("config.") {
                        edge.to_arg.clone()
                    } else {
                        format!("config.{}", edge.to_arg)
                    }
                } else {
                    edge.to_arg.clone()
                };
                if let Some(in_val) = input_vals.get(&edge.from_node) {
                    if let Some(extracted) = extract_path(in_val, &edge.from_path) {
                        set_path(&mut call_args, &dst_path, extracted);
                    }
                } else {
                    let ptr = if edge.from_path.is_empty() {
                        format!("$steps.{}.result", edge.from_node)
                    } else {
                        format!("$steps.{}.{}", edge.from_node, edge.from_path.trim_start_matches('/'))
                    };
                    set_path(&mut call_args, &dst_path, json!(ptr));
                }
            }

            steps.push(PlaybookStep {
                id: node.id.clone(),
                op: op_name,
                arguments: call_args,
                node: node.node.clone(),
                approval_required: false,
                when: None,
                continue_on_error: node.continue_on_error,
            });
        }
    }

    if steps.is_empty() {
        return Err(ops::bad(format!("workflow {workflow_id:?} has no executable operation nodes")));
    }
    Ok((name, goal, steps))
}

/// Materializes any saved or built-in TachibanaScript notebook cell-by-cell into gated `script_run` steps.
fn expand_notebook_playbook(
    ctx: &Ctx,
    spec: &PlaybookSpec,
    notebook_id: &str,
    run_id: &str,
) -> Result<(String, String, Vec<PlaybookStep>)> {
    let nb = ctx.scripts.load_notebook(notebook_id)?;
    let name = spec.name.clone().unwrap_or_else(|| format!("notebook:{}", nb.name));
    let goal = spec.goal.clone().unwrap_or_else(|| {
        if nb.description.is_empty() {
            format!("Execute notebook `{}` cell-by-cell under harness approval gates", nb.id)
        } else {
            nb.description.clone()
        }
    });
    let kernel_id = format!("hrn-nb-{run_id}");
    let mut vars = serde_json::Map::new();
    if let Some(m) = spec.model.as_deref().filter(|s| !s.is_empty()) {
        vars.insert("model".into(), json!(m));
    }
    if let Some(p) = spec.prompt.as_deref().filter(|s| !s.is_empty()) {
        vars.insert("prompt".into(), json!(p));
    }
    let mut steps = Vec::new();
    for (idx, cell) in nb.cells.iter().enumerate() {
        if cell.kind != "code" || cell.source.trim().is_empty() {
            continue;
        }
        let mut args = json!({
            "source": cell.source,
            "kernel_id": kernel_id,
            "reset": steps.is_empty(),
        });
        if !vars.is_empty() {
            args["vars"] = Value::Object(vars.clone());
        }
        steps.push(PlaybookStep {
            id: if cell.id.is_empty() { format!("cell_{}", idx + 1) } else { cell.id.clone() },
            op: "script_run".into(),
            arguments: args,
            node: None,
            approval_required: false,
            when: None,
            continue_on_error: false,
        });
    }
    if steps.is_empty() {
        return Err(ops::bad(format!("notebook {notebook_id:?} has no executable code cells")));
    }
    Ok((name, goal, steps))
}

// ---- template substitution & condition evaluation ------------------------------------------

fn resolve_templates(v: &Value, outputs: &HashMap<String, Value>) -> Value {
    match v {
        Value::String(s) => {
            if let Some(rest) = s.strip_prefix("$steps.") {
                if let Some((step_id, ptr)) = rest.split_once('.') {
                    if let Some(res) = outputs.get(step_id) {
                        let pointer = if ptr.starts_with('/') { ptr.to_string() } else { format!("/{}", ptr.replace('.', "/")) };
                        if let Some(found) = res.pointer(&pointer) {
                            return found.clone();
                        }
                    }
                }
            }
            Value::String(s.clone())
        }
        Value::Array(arr) => Value::Array(arr.iter().map(|x| resolve_templates(x, outputs)).collect()),
        Value::Object(map) => {
            let mut out = serde_json::Map::new();
            for (k, val) in map {
                out.insert(k.clone(), resolve_templates(val, outputs));
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

fn eval_condition(cond: &StepCondition, outputs: &HashMap<String, Value>) -> bool {
    let Some(src) = outputs.get(&cond.step) else { return false };
    let ptr = if cond.pointer.starts_with('/') { cond.pointer.clone() } else { format!("/{}", cond.pointer) };
    let found = src.pointer(&ptr);
    match cond.op.as_str() {
        "exists" => found.is_some() && !found.unwrap().is_null(),
        "eq" => found.map(|f| f == &cond.value).unwrap_or(false),
        "ne" => found.map(|f| f != &cond.value).unwrap_or(true),
        "gt" => match (found.and_then(|f| f.as_f64()), cond.value.as_f64()) {
            (Some(a), Some(b)) => a > b,
            _ => false,
        },
        "gte" => match (found.and_then(|f| f.as_f64()), cond.value.as_f64()) {
            (Some(a), Some(b)) => a >= b,
            _ => false,
        },
        "lt" => match (found.and_then(|f| f.as_f64()), cond.value.as_f64()) {
            (Some(a), Some(b)) => a < b,
            _ => false,
        },
        "lte" => match (found.and_then(|f| f.as_f64()), cond.value.as_f64()) {
            (Some(a), Some(b)) => a <= b,
            _ => false,
        },
        _ => false,
    }
}

// ---- HarnessManager ------------------------------------------------------------------------

struct HarnessState {
    runs: Vec<(String, Arc<ActiveRun>)>,
    artifacts: Vec<ArtifactRecord>,
}

pub struct HarnessManager {
    state: Mutex<HarnessState>,
}

impl Default for HarnessManager {
    fn default() -> Self {
        Self {
            state: Mutex::new(HarnessState { runs: Vec::new(), artifacts: Vec::new() }),
        }
    }
}

impl HarnessManager {
    pub fn record_artifact(
        &self,
        kind: &str,
        title: String,
        op: &str,
        run_id: Option<String>,
        summary: Option<String>,
        payload: Value,
    ) -> ArtifactRecord {
        let id = format!("art-{}", &uuid::Uuid::new_v4().simple().to_string()[..12]);
        let uri = format!("tachibana://artifact/{id}");
        let rec = ArtifactRecord {
            id,
            uri,
            kind: kind.to_string(),
            title,
            op: op.to_string(),
            created_utc: now_utc(),
            run_id,
            summary,
            payload,
        };
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if st.artifacts.len() >= MAX_ARTIFACTS {
            st.artifacts.remove(0);
        }
        st.artifacts.push(rec.clone());
        rec
    }

    pub fn list_artifacts(&self, limit: usize, op_filter: Option<&str>) -> Vec<ArtifactRecord> {
        let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        st.artifacts
            .iter()
            .rev()
            .filter(|a| op_filter.map(|o| a.op == o).unwrap_or(true))
            .take(limit)
            .cloned()
            .collect()
    }

    pub fn get_artifact(&self, id_or_uri: &str) -> Option<ArtifactRecord> {
        let id = id_or_uri.strip_prefix("tachibana://artifact/").unwrap_or(id_or_uri);
        let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        st.artifacts.iter().find(|a| a.id == id || a.uri == id_or_uri).cloned()
    }

    pub fn list_runs(&self) -> Vec<HarnessRunView> {
        let runs: Vec<Arc<ActiveRun>> = {
            let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            st.runs.iter().rev().map(|(_, r)| r.clone()).collect()
        };
        runs.into_iter()
            .map(|r| r.inner.lock().unwrap_or_else(|p| p.into_inner()).view.clone())
            .collect()
    }

    pub fn get_run(&self, run_id: &str) -> Option<HarnessRunView> {
        let run = {
            let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            st.runs.iter().find(|(id, _)| id == run_id).map(|(_, r)| r.clone())
        }?;
        let v = run.inner.lock().unwrap_or_else(|p| p.into_inner()).view.clone();
        Some(v)
    }

    pub fn control(&self, run_id: &str, action: &str, caller: &Caller) -> Result<HarnessRunView> {
        if matches!(action, "approve" | "reject") && !caller.principal.role.can_satisfy(Role::Operator) {
            return Err(ops::forbidden(format!(
                "harness {action} requires role operator or admin (current role: {})",
                caller.principal.role
            )));
        }
        let run = {
            let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            st.runs.iter().find(|(id, _)| id == run_id).map(|(_, r)| r.clone())
        }
        .ok_or_else(|| ops::bad(format!("unknown harness run {run_id:?}")))?;

        let mut ctl = run.inner.lock().unwrap_or_else(|p| p.into_inner());
        match action {
            "approve" => {
                if ctl.state != RunState::WaitingApproval {
                    return Err(ops::bad("run is not waiting for approval"));
                }
                ctl.gate = GateDecision::Approved;
                ctl.pending_approval = None;
                ctl.state = RunState::Running;
                ctl.view.state = RunState::Running;
                ctl.view.pending_approval = None;
            }
            "reject" => {
                if ctl.state != RunState::WaitingApproval {
                    return Err(ops::bad("run is not waiting for approval"));
                }
                ctl.gate = GateDecision::Rejected;
                ctl.pending_approval = None;
                ctl.state = RunState::Cancelled;
                ctl.view.state = RunState::Cancelled;
                ctl.view.pending_approval = None;
                ctl.view.error = Some("step rejected by operator".into());
            }
            "pause" => {
                if matches!(ctl.state, RunState::Running) {
                    ctl.paused = true;
                    ctl.state = RunState::Paused;
                    ctl.view.state = RunState::Paused;
                }
            }
            "resume" => {
                if ctl.paused {
                    ctl.paused = false;
                    ctl.state = RunState::Running;
                    ctl.view.state = RunState::Running;
                }
            }
            "cancel" => {
                ctl.cancelled = true;
                ctl.paused = false;
                ctl.gate = GateDecision::Rejected;
                ctl.pending_approval = None;
                if !matches!(ctl.state, RunState::Done | RunState::Failed | RunState::Cancelled) {
                    ctl.state = RunState::Cancelled;
                    ctl.view.state = RunState::Cancelled;
                    ctl.view.pending_approval = None;
                    ctl.view.finished_utc = Some(now_utc());
                }
            }
            other => {
                return Err(ops::bad(format!(
                    "unknown harness_control action {other:?} (expected approve, reject, pause, resume, or cancel)"
                )));
            }
        }
        let view = ctl.view.clone();
        run.cv.notify_all();
        Ok(view)
    }

    pub fn start_playbook(
        &self,
        ctx: &Arc<Ctx>,
        caller: Caller,
        spec: PlaybookSpec,
        wait_ms: u64,
    ) -> Result<HarnessRunView> {
        let default_model = ctx
            .entries()
            .into_iter()
            .find(|e| e.runnable())
            .map(|e| e.id)
            .unwrap_or_else(|| "tiny-dense".into());
        let run_id = format!("hrn-{}", &uuid::Uuid::new_v4().simple().to_string()[..10]);
        let (name, goal, steps) = if let Some(wf_id) = spec.workflow_id.as_deref().filter(|s| !s.trim().is_empty()) {
            expand_workflow_playbook(ctx, &spec, wf_id, &default_model)?
        } else if let Some(nb_id) = spec.notebook_id.as_deref().filter(|s| !s.trim().is_empty()) {
            expand_notebook_playbook(ctx, &spec, nb_id, &run_id)?
        } else {
            expand_template(&spec, &default_model)?
        };

        let view = HarnessRunView {
            run_id: run_id.clone(),
            name: name.clone(),
            goal: goal.clone(),
            state: RunState::Running,
            owner: caller.principal.name.clone(),
            approval_policy: spec.approval_policy,
            created_utc: now_utc(),
            finished_utc: None,
            steps_total: steps.len(),
            steps_done: 0,
            calls_used: 0,
            elapsed_ms: 0,
            budget: spec.budget.clone(),
            pending_approval: None,
            steps: Vec::new(),
            artifacts: Vec::new(),
            error: None,
        };
        let active = Arc::new(ActiveRun {
            inner: Mutex::new(RunControl {
                state: RunState::Running,
                paused: false,
                cancelled: false,
                gate: GateDecision::Pending,
                pending_approval: None,
                view: view.clone(),
            }),
            cv: Condvar::new(),
        });
        {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if st.runs.len() >= MAX_RUNS {
                st.runs.remove(0);
            }
            st.runs.push((run_id.clone(), active.clone()));
        }

        let ctx_bg = ctx.clone();
        let active_bg = active.clone();
        let run_id_bg = run_id.clone();
        let policy = spec.approval_policy;
        let budget = spec.budget.clone();

        std::thread::Builder::new()
            .name(format!("harness-{run_id_bg}"))
            .spawn(move || {
                run_playbook_thread(ctx_bg, caller, active_bg, run_id_bg, steps, policy, budget);
            })?;

        if wait_ms > 0 {
            let deadline = Instant::now() + Duration::from_millis(wait_ms.min(25_000));
            let mut ctl = active.inner.lock().unwrap_or_else(|p| p.into_inner());
            while matches!(ctl.state, RunState::Running) && Instant::now() < deadline {
                let rem = deadline.saturating_duration_since(Instant::now());
                let (guard, _) = active.cv.wait_timeout(ctl, rem).unwrap_or_else(|p| p.into_inner());
                ctl = guard;
            }
            return Ok(ctl.view.clone());
        }

        let out = active.inner.lock().unwrap_or_else(|p| p.into_inner()).view.clone();
        Ok(out)
    }
}

fn run_playbook_thread(
    ctx: Arc<Ctx>,
    caller: Caller,
    active: Arc<ActiveRun>,
    run_id: String,
    steps: Vec<PlaybookStep>,
    policy: ApprovalPolicy,
    budget: PlaybookBudget,
) {
    let topic = harness_topic(&run_id);
    let started = Instant::now();
    ctx.bus.publish(&topic, "started", json!({"run_id": run_id, "steps": steps.len()}));

    let mut outputs: HashMap<String, Value> = HashMap::new();
    let mut final_error: Option<String> = None;

    for step in steps {
        // Check pause / cancel before each step
        {
            let mut ctl = active.inner.lock().unwrap_or_else(|p| p.into_inner());
            while ctl.paused && !ctl.cancelled {
                ctl = active.cv.wait(ctl).unwrap_or_else(|p| p.into_inner());
            }
            if ctl.cancelled {
                final_error = Some("cancelled".into());
                break;
            }
            ctl.view.elapsed_ms = started.elapsed().as_millis() as u64;
            if let Some(max_calls) = budget.max_calls {
                if ctl.view.calls_used >= max_calls {
                    final_error = Some(format!("playbook budget exceeded: max_calls ({max_calls})"));
                    break;
                }
            }
            if let Some(max_wall_s) = budget.max_wall_s {
                if started.elapsed().as_secs() >= max_wall_s {
                    final_error = Some(format!("playbook budget exceeded: max_wall_s ({max_wall_s}s)"));
                    break;
                }
            }
        }

        // Conditional branch check
        if let Some(cond) = &step.when {
            if !eval_condition(cond, &outputs) {
                let mut ctl = active.inner.lock().unwrap_or_else(|p| p.into_inner());
                ctl.view.steps.push(StepOutcome {
                    id: step.id.clone(),
                    op: step.op.clone(),
                    node: step.node.clone().unwrap_or_else(|| "local".into()),
                    status: "skipped".into(),
                    started_utc: now_utc(),
                    finished_utc: Some(now_utc()),
                    duration_ms: Some(0),
                    artifact_uri: None,
                    error: None,
                    result: None,
                });
                ctl.view.steps_done += 1;
                ctx.bus.publish(&topic, "step_skipped", json!({"step_id": step.id, "op": step.op}));
                continue;
            }
        }

        let resolved_args = resolve_templates(&step.arguments, &outputs);
        let node_target = step.node.clone().unwrap_or_else(|| "local".into());

        // Approval gate check
        let ann = crate::auth::tool_annotations(&step.op);
        let needs_gate = step.approval_required
            || matches!(policy, ApprovalPolicy::GateEach)
            || (matches!(policy, ApprovalPolicy::GateDestructive) && ann.destructive);

        if needs_gate {
            let reason = if step.approval_required {
                "step marked approval_required".to_string()
            } else if matches!(policy, ApprovalPolicy::GateEach) {
                "playbook policy is gate_each".to_string()
            } else {
                format!("operation {} is marked destructive", step.op)
            };
            let pending = PendingApproval {
                step_id: step.id.clone(),
                op: step.op.clone(),
                node: node_target.clone(),
                arguments: resolved_args.clone(),
                reason: reason.clone(),
                requested_utc: now_utc(),
            };
            let decision = {
                let mut ctl = active.inner.lock().unwrap_or_else(|p| p.into_inner());
                ctl.gate = GateDecision::Pending;
                ctl.state = RunState::WaitingApproval;
                ctl.pending_approval = Some(pending.clone());
                ctl.view.state = RunState::WaitingApproval;
                ctl.view.pending_approval = Some(pending);
                ctx.bus.publish(&topic, "approval_needed", json!({"run_id": run_id, "step_id": step.id, "op": step.op, "reason": reason}));
                active.cv.notify_all();
                while ctl.gate == GateDecision::Pending && !ctl.cancelled {
                    ctl = active.cv.wait(ctl).unwrap_or_else(|p| p.into_inner());
                }
                if ctl.cancelled { GateDecision::Rejected } else { ctl.gate }
            };
            if decision != GateDecision::Approved {
                final_error = Some(format!("step {} rejected or cancelled at approval gate", step.id));
                break;
            }
        }

        let step_t0 = Instant::now();
        let step_started_utc = now_utc();
        ctx.bus.publish(&topic, "step_started", json!({"run_id": run_id, "step_id": step.id, "op": step.op, "node": node_target}));

        // Dispatch locally or across the cluster mesh
        let exec = ctx.cluster.dispatch(&ctx, &caller, &node_target, &step.op, resolved_args, 120);
        // If a local job op returned a running job_status, wait up to 60s for completion
        let exec = exec.and_then(|(resolved_node, val)| {
            if val.get("schema").and_then(|s| s.as_str()) == Some("lain-eval/job-status/v1") {
                if let Some(job_id) = val.get("job_id").and_then(|j| j.as_str()).map(str::to_string) {
                    let st = val.get("state").and_then(|s| s.as_str()).unwrap_or("").to_string();
                    if st == "queued" || st == "running" {
                        let poll_deadline = Instant::now() + Duration::from_secs(60);
                        let mut latest = val;
                        while Instant::now() < poll_deadline {
                            let call_id = ctx.bus.new_call_id(&caller.client);
                            if let Ok(polled) = ctx.call(&caller, &call_id, "job_status", json!({"job_id": job_id, "wait_ms": 2000, "include_result": true})) {
                                let done = matches!(
                                    polled.get("state").and_then(|s| s.as_str()).unwrap_or(""),
                                    "done" | "failed" | "cancelled"
                                );
                                latest = polled;
                                if done {
                                    break;
                                }
                            } else {
                                break;
                            }
                        }
                        if let Some(res) = latest.get("result").filter(|r| !r.is_null()) {
                            return Ok((resolved_node, res.clone()));
                        }
                        return Ok((resolved_node, latest));
                    }
                    if let Some(res) = val.get("result").filter(|r| !r.is_null()) {
                        return Ok((resolved_node, res.clone()));
                    }
                }
            }
            Ok((resolved_node, val))
        });

        let dur = step_t0.elapsed().as_millis() as u64;
        match exec {
            Ok((resolved_node, val)) => {
                let art = ctx.harness.record_artifact(
                    "step_result",
                    format!("{run_id} / {} ({})", step.id, step.op),
                    &step.op,
                    Some(run_id.clone()),
                    Some(format!("completed on {resolved_node} in {dur} ms")),
                    val.clone(),
                );
                outputs.insert(step.id.clone(), val.clone());
                let mut ctl = active.inner.lock().unwrap_or_else(|p| p.into_inner());
                ctl.view.calls_used += 1;
                ctl.view.steps_done += 1;
                ctl.view.elapsed_ms = started.elapsed().as_millis() as u64;
                ctl.view.artifacts.push(art.uri.clone());
                ctl.view.steps.push(StepOutcome {
                    id: step.id.clone(),
                    op: step.op.clone(),
                    node: resolved_node.clone(),
                    status: "done".into(),
                    started_utc: step_started_utc,
                    finished_utc: Some(now_utc()),
                    duration_ms: Some(dur),
                    artifact_uri: Some(art.uri.clone()),
                    error: None,
                    result: Some(val),
                });
                ctx.bus.publish(&topic, "step_done", json!({"run_id": run_id, "step_id": step.id, "op": step.op, "node": resolved_node, "duration_ms": dur, "artifact_uri": art.uri}));
            }
            Err(e) => {
                let msg = format!("{e:#}");
                let mut ctl = active.inner.lock().unwrap_or_else(|p| p.into_inner());
                ctl.view.calls_used += 1;
                ctl.view.elapsed_ms = started.elapsed().as_millis() as u64;
                ctl.view.steps.push(StepOutcome {
                    id: step.id.clone(),
                    op: step.op.clone(),
                    node: node_target.clone(),
                    status: "failed".into(),
                    started_utc: step_started_utc,
                    finished_utc: Some(now_utc()),
                    duration_ms: Some(dur),
                    artifact_uri: None,
                    error: Some(msg.clone()),
                    result: None,
                });
                ctx.bus.publish(&topic, "step_failed", json!({"run_id": run_id, "step_id": step.id, "op": step.op, "error": msg}));
                if !step.continue_on_error {
                    final_error = Some(format!("step {} ({}) failed: {msg}", step.id, step.op));
                    break;
                }
            }
        }
    }

    // Record summary artifact & finalize run state
    let summary_payload = {
        let ctl = active.inner.lock().unwrap_or_else(|p| p.into_inner());
        json!({
            "run_id": run_id,
            "name": ctl.view.name,
            "goal": ctl.view.goal,
            "steps_done": ctl.view.steps_done,
            "steps_total": ctl.view.steps_total,
            "artifacts": ctl.view.artifacts,
            "error": final_error,
        })
    };
    let final_art = ctx.harness.record_artifact(
        "playbook_summary",
        format!("Playbook summary: {run_id}"),
        "harness_run",
        Some(run_id.clone()),
        Some(if final_error.is_none() { "completed successfully".into() } else { "ended with error".into() }),
        summary_payload,
    );

    let final_state = {
        let mut ctl = active.inner.lock().unwrap_or_else(|p| p.into_inner());
        ctl.view.elapsed_ms = started.elapsed().as_millis() as u64;
        ctl.view.finished_utc = Some(now_utc());
        ctl.view.artifacts.push(final_art.uri);
        if ctl.cancelled {
            ctl.state = RunState::Cancelled;
            ctl.view.state = RunState::Cancelled;
        } else if let Some(err) = final_error {
            ctl.state = RunState::Failed;
            ctl.view.state = RunState::Failed;
            ctl.view.error = Some(err);
        } else {
            ctl.state = RunState::Done;
            ctl.view.state = RunState::Done;
        }
        active.cv.notify_all();
        ctl.state
    };

    ctx.bus.publish(&topic, "finished", json!({"run_id": run_id, "state": final_state}));
}
