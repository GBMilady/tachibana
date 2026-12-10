//! Visual DAG / Node-Graph Workflow Compositor engine for Lab and Autonomous Agents.
//!
//! Users (via the Web Lab Compositor) and agents (via MCP/CLI) assemble, validate, save,
//! reuse, and export portable directed acyclic graphs (`WorkflowGraph`) whose nodes invoke
//! any Tachibana operation (locally or on a cluster peer), transform/shuttle JSON data,
//! fan out batches, or pause at human approval gates. Edges bind any upstream JSON pointer
//! directly into any downstream argument path.

use crate::bus::Caller;
use crate::ops::{self, Ctx};
use anyhow::{Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub const WORKFLOW_SCHEMA: &str = "tachibana/workflow/v1";
pub const TOPIC_WORKFLOW_PREFIX: &str = "workflow:";
const MAX_WF_RUNS: usize = 128;

pub fn workflow_topic(run_id: &str) -> String {
    format!("{TOPIC_WORKFLOW_PREFIX}{run_id}")
}

fn now_utc() -> String {
    Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true)
}

// ---- graph data model ----------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodePos {
    pub x: f64,
    pub y: f64,
}

impl Default for NodePos {
    fn default() -> Self {
        Self { x: 80.0, y: 80.0 }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeKind {
    /// Workflow input parameter / constant provider.
    Input,
    /// Invokes any registered Tachibana op (locally or on a cluster peer).
    Op,
    /// Pure JSON data-shuttling / transform node (`extract`, `merge`, `template`, `math`, `filter`, `sort_top`, `switch`).
    Transform,
    /// Maps an op over an input array in parallel.
    Fanout,
    /// Named output sink that registers a `tachibana://artifact/<id>`.
    Output,
}

impl Default for NodeKind {
    fn default() -> Self {
        Self::Op
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphNode {
    pub id: String,
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub kind: NodeKind,
    /// For `Op` or `Fanout`: registered op name.
    #[serde(default)]
    pub op: Option<String>,
    /// Optional cluster target (`"local"`, peer name, or `"auto"`).
    #[serde(default)]
    pub node: Option<String>,
    /// Static default arguments (for `Op`/`Fanout`) or configuration (for `Input`/`Transform`/`Output`).
    #[serde(default = "default_obj")]
    pub arguments: Value,
    #[serde(default)]
    pub position: NodePos,
    #[serde(default)]
    pub continue_on_error: bool,
}

fn default_obj() -> Value {
    json!({})
}

/// Directed wire shuttling data from an upstream node output into a downstream node argument.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphEdge {
    pub id: String,
    pub from_node: String,
    /// RFC-6901 JSON Pointer or dot-path inside the upstream result (empty / `"/"` = whole result).
    #[serde(default)]
    pub from_path: String,
    pub to_node: String,
    /// Target argument path on the downstream node (dot-separated, e.g. `"prompt"`, `"spec.prompt"`, `"values.a"`).
    /// Empty means merge into the root arguments object when the value is an object, else `"value"`.
    #[serde(default)]
    pub to_arg: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkflowGraph {
    #[serde(default = "default_wf_schema")]
    pub schema: String,
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub nodes: Vec<GraphNode>,
    #[serde(default)]
    pub edges: Vec<GraphEdge>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub updated_utc: Option<String>,
}

fn default_wf_schema() -> String {
    WORKFLOW_SCHEMA.into()
}

// ---- execution status ----------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeExecResult {
    pub node_id: String,
    pub label: String,
    pub kind: NodeKind,
    pub op: Option<String>,
    pub target_node: String,
    pub status: String,
    pub duration_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact_uri: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkflowRunView {
    pub run_id: String,
    pub workflow_id: String,
    pub workflow_name: String,
    pub state: String,
    pub created_utc: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finished_utc: Option<String>,
    pub elapsed_ms: u64,
    pub waves_total: usize,
    pub nodes_total: usize,
    pub nodes_done: usize,
    pub node_results: HashMap<String, NodeExecResult>,
    pub outputs: HashMap<String, Value>,
    pub artifacts: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

// ---- pure data transforms ------------------------------------------------------------------

/// Extracts a value from `src` by JSON Pointer (`/a/b/0`) or dot-path (`a.b.0`).
pub fn extract_path(src: &Value, path: &str) -> Option<Value> {
    let p = path.trim();
    if p.is_empty() || p == "/" || p == "." || p == "$" {
        return Some(src.clone());
    }
    if p.starts_with('/') {
        return src.pointer(p).cloned();
    }
    let mut cur = src;
    for seg in p.split('.') {
        if seg.is_empty() {
            continue;
        }
        cur = match cur {
            Value::Object(map) => map.get(seg)?,
            Value::Array(arr) => {
                let idx: usize = seg.parse().ok()?;
                arr.get(idx)?
            }
            _ => return None,
        };
    }
    Some(cur.clone())
}

/// Inserts `val` into `root` along a dot-separated path (`"spec.prompt"`, `"model"`, etc.).
pub fn set_path(root: &mut Value, path: &str, val: Value) {
    let p = path.trim().trim_start_matches('/').replace('/', ".");
    if p.is_empty() {
        if let (Some(dst), Value::Object(src)) = (root.as_object_mut(), val.clone()) {
            for (k, v) in src {
                dst.insert(k, v);
            }
            return;
        }
        if let Some(dst) = root.as_object_mut() {
            dst.insert("value".into(), val);
        }
        return;
    }
    let parts: Vec<&str> = p.split('.').filter(|s| !s.is_empty()).collect();
    if parts.is_empty() {
        return;
    }
    if !root.is_object() {
        *root = json!({});
    }
    let mut cur = root;
    for seg in &parts[..parts.len() - 1] {
        let obj = cur.as_object_mut().unwrap();
        if !obj.get(*seg).map(|v| v.is_object()).unwrap_or(false) {
            obj.insert((*seg).to_string(), json!({}));
        }
        cur = obj.get_mut(*seg).unwrap();
    }
    if let Some(obj) = cur.as_object_mut() {
        obj.insert(parts[parts.len() - 1].to_string(), val);
    }
}

/// Evaluates pure data transformations (`extract`, `merge`, `template`, `math`, `filter`, `sort_top`, `diff_json`, `switch`).
pub fn eval_transform(mode: &str, cfg: &Value) -> Result<Value> {
    match mode {
        "extract" => {
            let input = cfg.get("input").unwrap_or(&Value::Null);
            let path = cfg.get("path").and_then(|v| v.as_str()).unwrap_or("");
            Ok(extract_path(input, path).unwrap_or_else(|| cfg.get("default").cloned().unwrap_or(Value::Null)))
        }
        "merge" => {
            let mut out = Map::new();
            if let Some(items) = cfg.get("items").and_then(|v| v.as_array()) {
                for item in items {
                    if let Some(o) = item.as_object() {
                        for (k, v) in o {
                            out.insert(k.clone(), v.clone());
                        }
                    }
                }
            }
            if let Some(map) = cfg.as_object() {
                for (k, v) in map {
                    if !matches!(k.as_str(), "mode" | "items") {
                        out.insert(k.clone(), v.clone());
                    }
                }
            }
            Ok(Value::Object(out))
        }
        "template" => {
            let mut text = cfg
                .get("template")
                .and_then(|v| v.as_str())
                .ok_or_else(|| ops::bad("transform mode 'template' requires string field `template`"))?
                .to_string();
            let vars = cfg.get("vars").and_then(|v| v.as_object());
            let mut replace_kv = |k: &str, v: &Value| {
                let rep = match v {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                };
                text = text.replace(&format!("{{{{{k}}}}}"), &rep);
            };
            if let Some(m) = vars {
                for (k, v) in m {
                    replace_kv(k, v);
                }
            }
            if let Some(m) = cfg.as_object() {
                for (k, v) in m {
                    if !matches!(k.as_str(), "mode" | "template" | "vars") {
                        replace_kv(k, v);
                    }
                }
            }
            Ok(json!({"text": text}))
        }
        "math" => {
            let a = cfg.get("a").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let b = cfg.get("b").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let op = cfg.get("op").and_then(|v| v.as_str()).unwrap_or("sub");
            let value = match op {
                "add" => a + b,
                "sub" => a - b,
                "mul" => a * b,
                "div" => if b.abs() > f64::EPSILON { a / b } else { 0.0 },
                "abs_diff" => (a - b).abs(),
                "min" => a.min(b),
                "max" => a.max(b),
                other => return Err(ops::bad(format!("unknown math op {other:?}"))),
            };
            Ok(json!({"value": value, "a": a, "b": b, "op": op}))
        }
        "filter" => {
            let arr = cfg
                .get("items")
                .and_then(|v| v.as_array())
                .ok_or_else(|| ops::bad("transform mode 'filter' requires array `items`"))?;
            let field = cfg.get("field").and_then(|v| v.as_str()).unwrap_or("");
            let op = cfg.get("op").and_then(|v| v.as_str()).unwrap_or("exists");
            let target = cfg.get("value").unwrap_or(&Value::Null);
            let kept: Vec<Value> = arr
                .iter()
                .filter(|item| {
                    let val = extract_path(item, field);
                    match op {
                        "exists" => val.as_ref().map(|v| !v.is_null()).unwrap_or(false),
                        "eq" => val.as_ref().map(|v| v == target).unwrap_or(false),
                        "ne" => val.as_ref().map(|v| v != target).unwrap_or(true),
                        "gt" => match (val.and_then(|v| v.as_f64()), target.as_f64()) {
                            (Some(x), Some(y)) => x > y,
                            _ => false,
                        },
                        "lt" => match (val.and_then(|v| v.as_f64()), target.as_f64()) {
                            (Some(x), Some(y)) => x < y,
                            _ => false,
                        },
                        "contains" => match (val.and_then(|v| v.as_str().map(str::to_string)), target.as_str()) {
                            (Some(hay), Some(needle)) => hay.contains(needle),
                            _ => false,
                        },
                        _ => true,
                    }
                })
                .cloned()
                .collect();
            Ok(json!({"count": kept.len(), "items": kept}))
        }
        "sort_top" => {
            let mut arr = cfg
                .get("items")
                .and_then(|v| v.as_array())
                .cloned()
                .ok_or_else(|| ops::bad("transform mode 'sort_top' requires array `items`"))?;
            let field = cfg.get("field").and_then(|v| v.as_str()).unwrap_or("");
            let desc = cfg.get("descending").and_then(|v| v.as_bool()).unwrap_or(true);
            let limit = cfg.get("limit").and_then(|v| v.as_u64()).unwrap_or(10) as usize;
            arr.sort_by(|a, b| {
                let va = extract_path(a, field).and_then(|v| v.as_f64()).unwrap_or(f64::NEG_INFINITY);
                let vb = extract_path(b, field).and_then(|v| v.as_f64()).unwrap_or(f64::NEG_INFINITY);
                if desc {
                    vb.partial_cmp(&va).unwrap_or(std::cmp::Ordering::Equal)
                } else {
                    va.partial_cmp(&vb).unwrap_or(std::cmp::Ordering::Equal)
                }
            });
            arr.truncate(limit);
            Ok(json!({"count": arr.len(), "items": arr}))
        }
        "diff_json" => {
            let a = cfg.get("a").unwrap_or(&Value::Null);
            let b = cfg.get("b").unwrap_or(&Value::Null);
            let mut changed = Vec::new();
            if let (Some(oa), Some(ob)) = (a.as_object(), b.as_object()) {
                let mut keys: HashSet<&String> = oa.keys().collect();
                keys.extend(ob.keys());
                for k in keys {
                    let va = oa.get(k);
                    let vb = ob.get(k);
                    if va != vb {
                        let delta = match (va.and_then(|v| v.as_f64()), vb.and_then(|v| v.as_f64())) {
                            (Some(x), Some(y)) => Some(y - x),
                            _ => None,
                        };
                        changed.push(json!({"key": k, "a": va, "b": vb, "delta": delta}));
                    }
                }
            }
            Ok(json!({"equal": a == b, "diff_count": changed.len(), "changes": changed}))
        }
        "switch" => {
            let cond = cfg.get("condition").and_then(|v| v.as_bool()).unwrap_or(false);
            let chosen = if cond {
                cfg.get("when_true").cloned().unwrap_or(Value::Null)
            } else {
                cfg.get("when_false").cloned().unwrap_or(Value::Null)
            };
            Ok(json!({"condition": cond, "value": chosen}))
        }
        other => Err(ops::bad(format!(
            "unknown transform mode {other:?} (expected extract, merge, template, math, filter, sort_top, diff_json, or switch)"
        ))),
    }
}

// ---- topological validation & wave planner -------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct ValidationReport {
    pub valid: bool,
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
    pub waves: Vec<Vec<String>>,
    pub node_count: usize,
    pub edge_count: usize,
}

pub fn validate_graph(graph: &WorkflowGraph) -> ValidationReport {
    let mut errors = Vec::new();
    let mut warnings = Vec::new();
    let mut seen_ids = HashSet::new();
    for n in &graph.nodes {
        if n.id.trim().is_empty() {
            errors.push("a node has an empty id".into());
        } else if !seen_ids.insert(n.id.clone()) {
            errors.push(format!("duplicate node id {:?}", n.id));
        }
        match n.kind {
            NodeKind::Op | NodeKind::Fanout => {
                match n.op.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                    Some(op_name) => {
                        if ops::find_op(op_name).is_none() {
                            errors.push(format!("node {:?} references unknown operation {:?}", n.id, op_name));
                        }
                    }
                    None => errors.push(format!("node {:?} ({:?}) is missing `op`", n.id, n.kind)),
                }
            }
            _ => {}
        }
    }

    let mut in_deg: HashMap<String, usize> = graph.nodes.iter().map(|n| (n.id.clone(), 0)).collect();
    let mut adj: HashMap<String, Vec<String>> = graph.nodes.iter().map(|n| (n.id.clone(), Vec::new())).collect();

    for e in &graph.edges {
        if !seen_ids.contains(&e.from_node) {
            errors.push(format!("edge {:?} references unknown from_node {:?}", e.id, e.from_node));
            continue;
        }
        if !seen_ids.contains(&e.to_node) {
            errors.push(format!("edge {:?} references unknown to_node {:?}", e.id, e.to_node));
            continue;
        }
        if e.from_node == e.to_node {
            errors.push(format!("edge {:?} forms a self-loop on {:?}", e.id, e.from_node));
            continue;
        }
        adj.entry(e.from_node.clone()).or_default().push(e.to_node.clone());
        *in_deg.entry(e.to_node.clone()).or_default() += 1;
    }

    // Kahn's algorithm grouped into parallel execution waves
    let mut waves: Vec<Vec<String>> = Vec::new();
    let mut ready: VecDeque<String> = graph
        .nodes
        .iter()
        .filter(|n| in_deg.get(&n.id).copied().unwrap_or(0) == 0)
        .map(|n| n.id.clone())
        .collect();
    let mut visited = 0usize;

    while !ready.is_empty() {
        let wave: Vec<String> = ready.drain(..).collect();
        visited += wave.len();
        for id in &wave {
            if let Some(nexts) = adj.get(id) {
                for dst in nexts {
                    if let Some(d) = in_deg.get_mut(dst) {
                        *d = d.saturating_sub(1);
                        if *d == 0 {
                            ready.push_back(dst.clone());
                        }
                    }
                }
            }
        }
        waves.push(wave);
    }

    if visited < graph.nodes.len() {
        errors.push("workflow contains a cycle; graphs must be acyclic (DAG)".into());
    }
    if graph.nodes.is_empty() {
        warnings.push("workflow has no nodes".into());
    }

    ValidationReport {
        valid: errors.is_empty(),
        errors,
        warnings,
        waves,
        node_count: graph.nodes.len(),
        edge_count: graph.edges.len(),
    }
}

// ---- built-in reusable starter graphs ------------------------------------------------------

pub fn builtin_workflows() -> Vec<WorkflowGraph> {
    vec![
        WorkflowGraph {
            schema: WORKFLOW_SCHEMA.into(),
            id: "tpl-circuit-observatory".into(),
            name: "Circuit Observatory 3D Pipeline".into(),
            description: "Feeds a model and prompt into parallel Logit Lens + Direct Logit Attribution + 3D Trace Flow capture, then bundles the findings into an artifact.".into(),
            tags: vec!["interpretability".into(), "3d".into(), "trace".into()],
            nodes: vec![
                GraphNode {
                    id: "in_params".into(),
                    label: "Model & Prompt".into(),
                    kind: NodeKind::Input,
                    op: None,
                    node: None,
                    arguments: json!({"model": "tiny-dense", "prompt": "Present day, present time. Who is Lain?"}),
                    position: NodePos { x: 60.0, y: 170.0 },
                    continue_on_error: false,
                },
                GraphNode {
                    id: "sites".into(),
                    label: "Probe Sites".into(),
                    kind: NodeKind::Op,
                    op: Some("probe_sites".into()),
                    node: Some("local".into()),
                    arguments: json!({}),
                    position: NodePos { x: 340.0, y: 50.0 },
                    continue_on_error: false,
                },
                GraphNode {
                    id: "lens".into(),
                    label: "Logit Lens".into(),
                    kind: NodeKind::Op,
                    op: Some("trace_lens".into()),
                    node: Some("local".into()),
                    arguments: json!({"spec": {"top_k": 5}, "wait_ms": 20000}),
                    position: NodePos { x: 340.0, y: 185.0 },
                    continue_on_error: true,
                },
                GraphNode {
                    id: "flow3d".into(),
                    label: "3D Residual Flow".into(),
                    kind: NodeKind::Op,
                    op: Some("trace_flow".into()),
                    node: Some("local".into()),
                    arguments: json!({"spec": {"top_neurons": 16, "top_attn": 8, "top_k_logits": 5}, "wait_ms": 20000}),
                    position: NodePos { x: 340.0, y: 325.0 },
                    continue_on_error: false,
                },
                GraphNode {
                    id: "bundle".into(),
                    label: "Merge Telemetry".into(),
                    kind: NodeKind::Transform,
                    op: None,
                    node: None,
                    arguments: json!({"mode": "merge"}),
                    position: NodePos { x: 650.0, y: 185.0 },
                    continue_on_error: false,
                },
                GraphNode {
                    id: "out_report".into(),
                    label: "Circuit Artifact".into(),
                    kind: NodeKind::Output,
                    op: None,
                    node: None,
                    arguments: json!({"name": "circuit_bundle"}),
                    position: NodePos { x: 920.0, y: 185.0 },
                    continue_on_error: false,
                },
            ],
            edges: vec![
                GraphEdge { id: "e1".into(), from_node: "in_params".into(), from_path: "model".into(), to_node: "sites".into(), to_arg: "model".into() },
                GraphEdge { id: "e2".into(), from_node: "in_params".into(), from_path: "model".into(), to_node: "lens".into(), to_arg: "model".into() },
                GraphEdge { id: "e3".into(), from_node: "in_params".into(), from_path: "prompt".into(), to_node: "lens".into(), to_arg: "spec.prompt".into() },
                GraphEdge { id: "e4".into(), from_node: "in_params".into(), from_path: "model".into(), to_node: "flow3d".into(), to_arg: "model".into() },
                GraphEdge { id: "e5".into(), from_node: "in_params".into(), from_path: "prompt".into(), to_node: "flow3d".into(), to_arg: "spec.prompt".into() },
                GraphEdge { id: "e6".into(), from_node: "sites".into(), from_path: "".into(), to_node: "bundle".into(), to_arg: "sites".into() },
                GraphEdge { id: "e7".into(), from_node: "lens".into(), from_path: "".into(), to_node: "bundle".into(), to_arg: "lens".into() },
                GraphEdge { id: "e8".into(), from_node: "flow3d".into(), from_path: "".into(), to_node: "bundle".into(), to_arg: "flow3d".into() },
                GraphEdge { id: "e9".into(), from_node: "bundle".into(), from_path: "".into(), to_node: "out_report".into(), to_arg: "value".into() },
            ],
            updated_utc: None,
        },
        WorkflowGraph {
            schema: WORKFLOW_SCHEMA.into(),
            id: "tpl-ab-prompt-compare".into(),
            name: "A/B Generation & Perplexity Diff".into(),
            description: "Builds a formatted prompt, runs generation + logprob scoring in parallel, and diffs outputs.".into(),
            tags: vec!["compare".into(), "generation".into()],
            nodes: vec![
                GraphNode {
                    id: "in_seed".into(),
                    label: "Prompt & Model".into(),
                    kind: NodeKind::Input,
                    op: None,
                    node: None,
                    arguments: json!({"model": "tiny-dense", "topic": "the Wired"}),
                    position: NodePos { x: 60.0, y: 150.0 },
                    continue_on_error: false,
                },
                GraphNode {
                    id: "fmt".into(),
                    label: "Prompt Template".into(),
                    kind: NodeKind::Transform,
                    op: None,
                    node: None,
                    arguments: json!({"mode": "template", "template": "Explain {{topic}} in one crisp sentence:"}),
                    position: NodePos { x: 310.0, y: 150.0 },
                    continue_on_error: false,
                },
                GraphNode {
                    id: "gen_a".into(),
                    label: "Generate (FP32)".into(),
                    kind: NodeKind::Op,
                    op: Some("generate".into()),
                    node: Some("local".into()),
                    arguments: json!({"max_new": 24, "seed": 7, "quant": "fp32"}),
                    position: NodePos { x: 580.0, y: 70.0 },
                    continue_on_error: false,
                },
                GraphNode {
                    id: "gen_b".into(),
                    label: "Generate (N64-QAT)".into(),
                    kind: NodeKind::Op,
                    op: Some("generate".into()),
                    node: Some("local".into()),
                    arguments: json!({"max_new": 24, "seed": 7, "quant": "n64"}),
                    position: NodePos { x: 580.0, y: 240.0 },
                    continue_on_error: false,
                },
                GraphNode {
                    id: "diff".into(),
                    label: "JSON Diff".into(),
                    kind: NodeKind::Transform,
                    op: None,
                    node: None,
                    arguments: json!({"mode": "diff_json"}),
                    position: NodePos { x: 860.0, y: 150.0 },
                    continue_on_error: false,
                },
                GraphNode {
                    id: "out".into(),
                    label: "A/B Result".into(),
                    kind: NodeKind::Output,
                    op: None,
                    node: None,
                    arguments: json!({"name": "ab_diff"}),
                    position: NodePos { x: 1120.0, y: 150.0 },
                    continue_on_error: false,
                },
            ],
            edges: vec![
                GraphEdge { id: "e1".into(), from_node: "in_seed".into(), from_path: "topic".into(), to_node: "fmt".into(), to_arg: "topic".into() },
                GraphEdge { id: "e2".into(), from_node: "in_seed".into(), from_path: "model".into(), to_node: "gen_a".into(), to_arg: "model".into() },
                GraphEdge { id: "e3".into(), from_node: "fmt".into(), from_path: "text".into(), to_node: "gen_a".into(), to_arg: "prompt".into() },
                GraphEdge { id: "e4".into(), from_node: "in_seed".into(), from_path: "model".into(), to_node: "gen_b".into(), to_arg: "model".into() },
                GraphEdge { id: "e5".into(), from_node: "fmt".into(), from_path: "text".into(), to_node: "gen_b".into(), to_arg: "prompt".into() },
                GraphEdge { id: "e6".into(), from_node: "gen_a".into(), from_path: "".into(), to_node: "diff".into(), to_arg: "a".into() },
                GraphEdge { id: "e7".into(), from_node: "gen_b".into(), from_path: "".into(), to_node: "diff".into(), to_arg: "b".into() },
                GraphEdge { id: "e8".into(), from_node: "diff".into(), from_path: "".into(), to_node: "out".into(), to_arg: "value".into() },
            ],
            updated_utc: None,
        },
        WorkflowGraph {
            schema: WORKFLOW_SCHEMA.into(),
            id: "tpl-cluster-fanout".into(),
            name: "Cluster-Wide Health & Cognition Sweep".into(),
            description: "Inspects online cluster nodes, broadcasts a synchronized generation across the mesh, and ranks outputs.".into(),
            tags: vec!["cluster".into(), "broadcast".into()],
            nodes: vec![
                GraphNode {
                    id: "in_cfg".into(),
                    label: "Sweep Config".into(),
                    kind: NodeKind::Input,
                    op: None,
                    node: None,
                    arguments: json!({"model": "tiny-dense", "prompt": "Present day, present time."}),
                    position: NodePos { x: 60.0, y: 140.0 },
                    continue_on_error: false,
                },
                GraphNode {
                    id: "mesh".into(),
                    label: "Cluster Nodes".into(),
                    kind: NodeKind::Op,
                    op: Some("cluster_nodes".into()),
                    node: Some("local".into()),
                    arguments: json!({"refresh": true}),
                    position: NodePos { x: 340.0, y: 60.0 },
                    continue_on_error: false,
                },
                GraphNode {
                    id: "bcast".into(),
                    label: "Cluster Broadcast".into(),
                    kind: NodeKind::Op,
                    op: Some("cluster_broadcast".into()),
                    node: Some("local".into()),
                    arguments: json!({"op": "generate", "arguments": {"max_new": 16, "seed": 42}}),
                    position: NodePos { x: 340.0, y: 220.0 },
                    continue_on_error: false,
                },
                GraphNode {
                    id: "rank".into(),
                    label: "Fastest Nodes".into(),
                    kind: NodeKind::Transform,
                    op: None,
                    node: None,
                    arguments: json!({"mode": "sort_top", "field": "latency_ms", "descending": false, "limit": 8}),
                    position: NodePos { x: 640.0, y: 220.0 },
                    continue_on_error: false,
                },
                GraphNode {
                    id: "out_mesh".into(),
                    label: "Cluster Report".into(),
                    kind: NodeKind::Output,
                    op: None,
                    node: None,
                    arguments: json!({"name": "cluster_sweep"}),
                    position: NodePos { x: 920.0, y: 140.0 },
                    continue_on_error: false,
                },
            ],
            edges: vec![
                GraphEdge { id: "e1".into(), from_node: "in_cfg".into(), from_path: "model".into(), to_node: "bcast".into(), to_arg: "arguments.model".into() },
                GraphEdge { id: "e2".into(), from_node: "in_cfg".into(), from_path: "prompt".into(), to_node: "bcast".into(), to_arg: "arguments.prompt".into() },
                GraphEdge { id: "e3".into(), from_node: "bcast".into(), from_path: "results".into(), to_node: "rank".into(), to_arg: "items".into() },
                GraphEdge { id: "e4".into(), from_node: "rank".into(), from_path: "".into(), to_node: "out_mesh".into(), to_arg: "ranked".into() },
                GraphEdge { id: "e5".into(), from_node: "mesh".into(), from_path: "aggregate".into(), to_node: "out_mesh".into(), to_arg: "aggregate".into() },
            ],
            updated_utc: None,
        },
    ]
}

// ---- WorkflowManager -----------------------------------------------------------------------

struct ManagerState {
    dir: Option<PathBuf>,
    saved: HashMap<String, WorkflowGraph>,
    runs: Vec<(String, Arc<Mutex<WorkflowRunView>>)>,
}

pub struct WorkflowManager {
    state: Mutex<ManagerState>,
}

impl Default for WorkflowManager {
    fn default() -> Self {
        Self {
            state: Mutex::new(ManagerState {
                dir: default_workflows_dir(),
                saved: HashMap::new(),
                runs: Vec::new(),
            }),
        }
    }
}

pub fn default_workflows_dir() -> Option<PathBuf> {
    crate::settings::user_path().and_then(|p| p.parent().map(|d| d.join("workflows")))
}

impl WorkflowManager {
    pub fn set_dir(&self, dir: Option<PathBuf>) {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        st.dir = dir;
    }

    pub fn save(&self, mut graph: WorkflowGraph) -> Result<WorkflowGraph> {
        let rep = validate_graph(&graph);
        if !rep.valid {
            return Err(ops::bad(format!("invalid workflow: {}", rep.errors.join("; "))));
        }
        let id = graph.id.trim().to_string();
        if id.is_empty() || !id.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_')) {
            return Err(ops::bad("workflow id must be non-empty ASCII letters, digits, '-' or '_'"));
        }
        graph.schema = WORKFLOW_SCHEMA.into();
        graph.updated_utc = Some(now_utc());
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(dir) = &st.dir {
            std::fs::create_dir_all(dir)?;
            let path = dir.join(format!("{id}.json"));
            ops::write_atomic(&path, &serde_json::to_vec_pretty(&graph)?)?;
        }
        st.saved.insert(id, graph.clone());
        Ok(graph)
    }

    pub fn load(&self, id: &str) -> Result<WorkflowGraph> {
        {
            let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(g) = st.saved.get(id) {
                return Ok(g.clone());
            }
            if let Some(dir) = &st.dir {
                let path = dir.join(format!("{id}.json"));
                if path.exists() {
                    let raw = std::fs::read_to_string(&path)
                        .with_context(|| format!("reading workflow {}", path.display()))?;
                    let g: WorkflowGraph = serde_json::from_str(&raw)?;
                    return Ok(g);
                }
            }
        }
        builtin_workflows()
            .into_iter()
            .find(|g| g.id == id)
            .ok_or_else(|| ops::bad(format!("unknown workflow {id:?}")))
    }

    pub fn delete(&self, id: &str) -> Result<bool> {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let mut removed = st.saved.remove(id).is_some();
        if let Some(dir) = &st.dir {
            let path = dir.join(format!("{id}.json"));
            if path.exists() {
                let _ = std::fs::remove_file(path);
                removed = true;
            }
        }
        Ok(removed)
    }

    pub fn list(&self) -> Vec<Value> {
        let mut by_id: HashMap<String, (WorkflowGraph, bool)> = HashMap::new();
        for b in builtin_workflows() {
            by_id.insert(b.id.clone(), (b, true));
        }
        let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(dir) = &st.dir {
            if let Ok(rd) = std::fs::read_dir(dir) {
                for entry in rd.flatten() {
                    let p = entry.path();
                    if p.extension().and_then(|e| e.to_str()) == Some("json") {
                        if let Ok(raw) = std::fs::read_to_string(&p) {
                            if let Ok(g) = serde_json::from_str::<WorkflowGraph>(&raw) {
                                by_id.insert(g.id.clone(), (g, false));
                            }
                        }
                    }
                }
            }
        }
        for (id, g) in &st.saved {
            by_id.insert(id.clone(), (g.clone(), false));
        }
        let mut rows: Vec<Value> = by_id
            .into_values()
            .map(|(g, builtin)| {
                json!({
                    "id": g.id,
                    "name": g.name,
                    "description": g.description,
                    "tags": g.tags,
                    "nodes": g.nodes.len(),
                    "edges": g.edges.len(),
                    "builtin": builtin,
                    "updated_utc": g.updated_utc,
                })
            })
            .collect();
        rows.sort_by(|a, b| a["id"].as_str().cmp(&b["id"].as_str()));
        rows
    }

    pub fn get_run(&self, run_id: &str) -> Option<WorkflowRunView> {
        let arc = {
            let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            st.runs.iter().find(|(id, _)| id == run_id).map(|(_, v)| v.clone())
        }?;
        let v = arc.lock().unwrap_or_else(|p| p.into_inner()).clone();
        Some(v)
    }

    pub fn run_graph(
        &self,
        ctx: &Arc<Ctx>,
        caller: Caller,
        graph: WorkflowGraph,
        runtime_inputs: Value,
        sync_wait: bool,
    ) -> Result<WorkflowRunView> {
        let validation = validate_graph(&graph);
        if !validation.valid {
            return Err(ops::bad(format!("workflow validation failed: {}", validation.errors.join("; "))));
        }
        let run_id = format!("wf-{}", &uuid::Uuid::new_v4().simple().to_string()[..10]);
        let initial = WorkflowRunView {
            run_id: run_id.clone(),
            workflow_id: graph.id.clone(),
            workflow_name: graph.name.clone(),
            state: "running".into(),
            created_utc: now_utc(),
            finished_utc: None,
            elapsed_ms: 0,
            waves_total: validation.waves.len(),
            nodes_total: graph.nodes.len(),
            nodes_done: 0,
            node_results: HashMap::new(),
            outputs: HashMap::new(),
            artifacts: Vec::new(),
            error: None,
        };
        let state_arc = Arc::new(Mutex::new(initial));
        {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if st.runs.len() >= MAX_WF_RUNS {
                st.runs.remove(0);
            }
            st.runs.push((run_id.clone(), state_arc.clone()));
        }

        let ctx_bg = ctx.clone();
        let arc_bg = state_arc.clone();
        let waves = validation.waves;
        let run_id_bg = run_id.clone();

        let handle = std::thread::Builder::new()
            .name(format!("workflow-{run_id_bg}"))
            .spawn(move || {
                execute_waves(ctx_bg, caller, graph, waves, runtime_inputs, arc_bg);
            })?;

        if sync_wait {
            let _ = handle.join();
        }
        let view = state_arc.lock().unwrap_or_else(|p| p.into_inner()).clone();
        Ok(view)
    }
}

fn execute_waves(
    ctx: Arc<Ctx>,
    caller: Caller,
    graph: WorkflowGraph,
    waves: Vec<Vec<String>>,
    runtime_inputs: Value,
    state_arc: Arc<Mutex<WorkflowRunView>>,
) {
    let run_id = state_arc.lock().unwrap_or_else(|p| p.into_inner()).run_id.clone();
    let topic = workflow_topic(&run_id);
    let started = Instant::now();
    ctx.bus.publish(&topic, "started", json!({"run_id": run_id, "workflow_id": graph.id, "nodes": graph.nodes.len()}));

    let node_map: HashMap<String, GraphNode> = graph.nodes.iter().cloned().map(|n| (n.id.clone(), n)).collect();
    let mut outputs_by_node: HashMap<String, Value> = HashMap::new();
    let mut fatal_err: Option<String> = None;

    for wave in waves {
        if fatal_err.is_some() {
            break;
        }
        // Execute every node in this topological wave concurrently
        let mut handles = Vec::with_capacity(wave.len());
        for node_id in wave {
            let Some(node) = node_map.get(&node_id).cloned() else { continue };
            let incoming: Vec<(GraphEdge, Value)> = graph
                .edges
                .iter()
                .filter(|e| e.to_node == node_id)
                .filter_map(|e| outputs_by_node.get(&e.from_node).cloned().map(|v| (e.clone(), v)))
                .collect();

            let ctx_n = ctx.clone();
            let caller_n = caller.clone();
            let runtime_in = runtime_inputs.clone();
            let run_id_n = run_id.clone();
            let topic_n = topic.clone();

            handles.push(std::thread::spawn(move || {
                run_single_node(&ctx_n, &caller_n, &run_id_n, &topic_n, &node, &incoming, &runtime_in)
            }));
        }

        for h in handles {
            let Ok((res, continue_on_err)) = h.join() else {
                fatal_err = Some("workflow worker thread panicked".into());
                continue;
            };
            let mut view = state_arc.lock().unwrap_or_else(|p| p.into_inner());
            view.elapsed_ms = started.elapsed().as_millis() as u64;
            if let Some(uri) = &res.artifact_uri {
                view.artifacts.push(uri.clone());
            }
            if res.status == "done" {
                if let Some(out) = &res.output {
                    outputs_by_node.insert(res.node_id.clone(), out.clone());
                    if res.kind == NodeKind::Output {
                        let out_name = node_map
                            .get(&res.node_id)
                            .and_then(|n| n.arguments.get("name").and_then(|v| v.as_str()))
                            .unwrap_or(&res.node_id);
                        view.outputs.insert(out_name.to_string(), out.clone());
                    }
                }
                view.nodes_done += 1;
            } else if !continue_on_err && fatal_err.is_none() {
                fatal_err = Some(format!(
                    "node {} failed: {}",
                    res.node_id,
                    res.error.as_deref().unwrap_or("unknown error")
                ));
            }
            view.node_results.insert(res.node_id.clone(), res);
        }
    }

    let mut view = state_arc.lock().unwrap_or_else(|p| p.into_inner());
    view.elapsed_ms = started.elapsed().as_millis() as u64;
    view.finished_utc = Some(now_utc());
    if let Some(err) = fatal_err {
        view.state = "failed".into();
        view.error = Some(err);
    } else {
        view.state = "done".into();
    }
    let state_str = view.state.clone();
    drop(view);
    ctx.bus.publish(&topic, "finished", json!({"run_id": run_id, "state": state_str}));
}

fn run_single_node(
    ctx: &Arc<Ctx>,
    caller: &Caller,
    run_id: &str,
    topic: &str,
    node: &GraphNode,
    incoming: &[(GraphEdge, Value)],
    runtime_inputs: &Value,
) -> (NodeExecResult, bool) {
    let t0 = Instant::now();
    let target = node.node.clone().unwrap_or_else(|| "local".into());
    ctx.bus.publish(topic, "node_started", json!({"run_id": run_id, "node_id": node.id, "kind": node.kind, "op": node.op}));

    let mut args_val = if node.arguments.is_object() { node.arguments.clone() } else { json!({}) };
    // Apply incoming wired edges
    for (edge, upstream) in incoming {
        if let Some(extracted) = extract_path(upstream, &edge.from_path) {
            set_path(&mut args_val, &edge.to_arg, extracted);
        }
    }

    let outcome: Result<(String, Value, Option<String>)> = match node.kind {
        NodeKind::Input => {
            // Merge any runtime input overrides matching either `node.id` or top-level keys
            if let Some(rt_map) = runtime_inputs.as_object() {
                if let Some(node_override) = rt_map.get(&node.id).and_then(|v| v.as_object()) {
                    for (k, v) in node_override {
                        set_path(&mut args_val, k, v.clone());
                    }
                } else if let Some(dst) = args_val.as_object_mut() {
                    for (k, v) in rt_map {
                        if dst.contains_key(k) {
                            dst.insert(k.clone(), v.clone());
                        }
                    }
                }
            }
            Ok(("local".into(), args_val, None))
        }
        NodeKind::Transform => {
            let mode = args_val.get("mode").and_then(|v| v.as_str()).unwrap_or("merge").to_string();
            eval_transform(&mode, &args_val).map(|v| ("local".into(), v, None))
        }
        NodeKind::Output => {
            let out_name = args_val
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or(&node.id)
                .to_string();
            let payload = if let Some(v) = args_val.get("value") {
                v.clone()
            } else {
                let mut m = args_val.as_object().cloned().unwrap_or_default();
                m.remove("name");
                Value::Object(m)
            };
            let art = ctx.harness.record_artifact(
                "workflow_output",
                format!("{run_id} / {out_name}"),
                "workflow_run",
                Some(run_id.to_string()),
                Some(format!("workflow output `{out_name}`")),
                payload.clone(),
            );
            Ok(("local".into(), payload, Some(art.uri)))
        }
        NodeKind::Op => {
            let op_name = node.op.as_deref().unwrap_or("");
            ctx.cluster
                .dispatch(ctx, caller, &target, op_name, args_val, 120)
                .and_then(|(resolved_node, val)| {
                    // Auto-unwrap finished job results when a job op is wired into a DAG
                    let final_val = if val.get("schema").and_then(|s| s.as_str()) == Some("lain-eval/job-status/v1") {
                        if let Some(res) = val.get("result").filter(|r| !r.is_null()) {
                            res.clone()
                        } else {
                            val
                        }
                    } else {
                        val
                    };
                    let art = ctx.harness.record_artifact(
                        "workflow_node",
                        format!("{run_id} / {} ({op_name})", node.id),
                        op_name,
                        Some(run_id.to_string()),
                        Some(format!("node {} on {resolved_node}", node.id)),
                        final_val.clone(),
                    );
                    Ok((resolved_node, final_val, Some(art.uri)))
                })
        }
        NodeKind::Fanout => {
            let op_name = node.op.as_deref().unwrap_or("").to_string();
            let items = args_val
                .get("items")
                .and_then(|v| v.as_array())
                .cloned()
                .unwrap_or_default();
            let field = args_val
                .get("item_arg")
                .and_then(|v| v.as_str())
                .unwrap_or("prompt")
                .to_string();
            let base = args_val.get("base_arguments").cloned().unwrap_or_else(|| json!({}));
            let mut handles = Vec::with_capacity(items.len());
            for item in items {
                let mut call_args = base.clone();
                set_path(&mut call_args, &field, item.clone());
                let ctx_c = ctx.clone();
                let caller_c = caller.clone();
                let target_c = target.clone();
                let op_c = op_name.clone();
                handles.push(std::thread::spawn(move || {
                    match ctx_c.cluster.dispatch(&ctx_c, &caller_c, &target_c, &op_c, call_args, 120) {
                        Ok((n, v)) => json!({"item": item, "node": n, "ok": true, "result": v}),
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
            let out = json!({"op": op_name, "count": results.len(), "results": results});
            Ok((target.clone(), out, None))
        }
    };

    let dur = t0.elapsed().as_millis() as u64;
    let res = match outcome {
        Ok((resolved_node, output, artifact_uri)) => {
            ctx.bus.publish(topic, "node_done", json!({"run_id": run_id, "node_id": node.id, "duration_ms": dur, "artifact_uri": artifact_uri}));
            NodeExecResult {
                node_id: node.id.clone(),
                label: if node.label.is_empty() { node.id.clone() } else { node.label.clone() },
                kind: node.kind.clone(),
                op: node.op.clone(),
                target_node: resolved_node,
                status: "done".into(),
                duration_ms: dur,
                artifact_uri,
                error: None,
                output: Some(output),
            }
        }
        Err(e) => {
            let msg = format!("{e:#}");
            ctx.bus.publish(topic, "node_failed", json!({"run_id": run_id, "node_id": node.id, "error": msg}));
            NodeExecResult {
                node_id: node.id.clone(),
                label: if node.label.is_empty() { node.id.clone() } else { node.label.clone() },
                kind: node.kind.clone(),
                op: node.op.clone(),
                target_node: target,
                status: "failed".into(),
                duration_ms: dur,
                artifact_uri: None,
                error: Some(msg),
                output: None,
            }
        }
    };
    (res, node.continue_on_error)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_builtins_and_rejects_cycles() {
        for g in builtin_workflows() {
            let rep = validate_graph(&g);
            assert!(rep.valid, "{}: {:?}", g.id, rep.errors);
            assert!(!rep.waves.is_empty());
        }
        let cyclic = WorkflowGraph {
            schema: WORKFLOW_SCHEMA.into(),
            id: "bad".into(),
            name: "Cyclic".into(),
            description: String::new(),
            tags: vec![],
            nodes: vec![
                GraphNode { id: "a".into(), label: "A".into(), kind: NodeKind::Transform, op: None, node: None, arguments: json!({}), position: NodePos::default(), continue_on_error: false },
                GraphNode { id: "b".into(), label: "B".into(), kind: NodeKind::Transform, op: None, node: None, arguments: json!({}), position: NodePos::default(), continue_on_error: false },
            ],
            edges: vec![
                GraphEdge { id: "e1".into(), from_node: "a".into(), from_path: "".into(), to_node: "b".into(), to_arg: "x".into() },
                GraphEdge { id: "e2".into(), from_node: "b".into(), from_path: "".into(), to_node: "a".into(), to_arg: "y".into() },
            ],
            updated_utc: None,
        };
        let rep = validate_graph(&cyclic);
        assert!(!rep.valid);
    }

    #[test]
    fn transforms_shuttle_and_diff_data() {
        let out = eval_transform("template", &json!({"template": "Hi {{who}}!", "who": "Lain"})).unwrap();
        assert_eq!(out["text"], "Hi Lain!");
        let diff = eval_transform("diff_json", &json!({"a": {"x": 1.0, "y": "a"}, "b": {"x": 2.5, "y": "a"}})).unwrap();
        assert_eq!(diff["equal"], false);
        assert_eq!(diff["diff_count"], 1);
    }
}
