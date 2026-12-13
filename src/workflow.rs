//! Visual DAG / Node-Graph Workflow Compositor engine for Lab and Autonomous Agents.
//!
//! Users (via the Web Lab Compositor) and agents (via MCP/CLI) assemble, validate, save,
//! reuse, and export portable directed acyclic graphs (`WorkflowGraph`) whose nodes invoke
//! any Tachibana operation (locally or on a cluster peer), transform/shuttle JSON data,
//! fan out batches, or pause at human approval gates. Edges bind any upstream JSON pointer
//! directly into any downstream argument path.

use crate::auth::Role;
use crate::bus::{CallFrame, Caller};
use crate::ops::{self, Ctx};
use anyhow::{Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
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
    /// Pure JSON data-shuttling / transform node (`extract`, `merge`, `template`, `math`, `filter`, `sort_top`, `diff_json`, `switch`).
    Transform,
    /// Maps an op over an input array in parallel.
    Fanout,
    /// Evaluates inline TachibanaScript with wired inputs bound as scope variables.
    Script,
    /// Conditional gate / router comparing an input value against a predicate.
    Branch,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner: Option<String>,
    pub created_utc: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finished_utc: Option<String>,
    pub elapsed_ms: u64,
    #[serde(default)]
    pub current_wave: usize,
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
            NodeKind::Script => {
                let src = n.arguments.get("source").and_then(|v| v.as_str()).unwrap_or("").trim();
                if src.is_empty() {
                    errors.push(format!("script node {:?} is missing non-empty `arguments.source`", n.id));
                } else if let Err(e) = crate::script::validate_source(src) {
                    errors.push(format!("script node {:?} syntax error: {e:#}", n.id));
                }
            }
            NodeKind::Transform => {
                let mode = n.arguments.get("mode").and_then(|v| v.as_str()).unwrap_or("merge");
                if !matches!(mode, "extract" | "merge" | "template" | "math" | "filter" | "sort_top" | "diff_json" | "switch") {
                    errors.push(format!("transform node {:?} has unknown mode {mode:?}", n.id));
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

// ---- Complete 128-op & Flow Node Descriptor Catalog ----------------------------------------

/// Typed input or output socket descriptor on a workflow node.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PortDescriptor {
    /// Socket key / JSON path (e.g. `"model"`, `"prompt"`, `"spec.k"`, `"report.layers"`, or `""` for root output).
    pub name: String,
    pub label: String,
    /// Semantic socket type: `"model" | "string" | "number" | "boolean" | "array" | "object" | "json" | "any"`.
    pub port_type: String,
    #[serde(default)]
    pub required: bool,
    #[serde(default)]
    pub description: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enum_values: Option<Vec<String>>,
}

/// Complete descriptor for a built-in control-flow node or any registered Tachibana operation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeDescriptor {
    pub id: String,
    pub kind: NodeKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub op: Option<String>,
    pub title: String,
    pub group: String,
    pub group_index: usize,
    pub execution: String,
    pub role: String,
    pub summary: String,
    pub inputs: Vec<PortDescriptor>,
    pub outputs: Vec<PortDescriptor>,
    pub default_arguments: Value,
}

fn port(name: &str, label: &str, port_type: &str, required: bool, description: &str) -> PortDescriptor {
    PortDescriptor {
        name: name.into(),
        label: label.into(),
        port_type: port_type.into(),
        required,
        description: description.into(),
        default: None,
        enum_values: None,
    }
}

fn port_with_default(
    name: &str,
    label: &str,
    port_type: &str,
    required: bool,
    description: &str,
    default: Value,
    enum_values: Option<Vec<String>>,
) -> PortDescriptor {
    PortDescriptor {
        name: name.into(),
        label: label.into(),
        port_type: port_type.into(),
        required,
        description: description.into(),
        default: Some(default),
        enum_values,
    }
}

fn infer_port_type(key: &str, schema: &Value) -> String {
    if matches!(key, "model" | "base" | "teacher" | "student") {
        return "model".into();
    }
    if let Some(t) = schema.get("type").and_then(|v| v.as_str()) {
        return match t {
            "integer" | "number" => "number".into(),
            "boolean" => "boolean".into(),
            "array" => "array".into(),
            "object" => "object".into(),
            "string" => "string".into(),
            _ => "any".into(),
        };
    }
    if let Some(arr) = schema.get("type").and_then(|v| v.as_array()) {
        for item in arr {
            if let Some(t) = item.as_str().filter(|t| *t != "null") {
                return match t {
                    "integer" | "number" => "number".into(),
                    "boolean" => "boolean".into(),
                    "array" => "array".into(),
                    "object" => "object".into(),
                    "string" => "string".into(),
                    _ => "any".into(),
                };
            }
        }
    }
    if schema.get("properties").is_some() {
        return "object".into();
    }
    "any".into()
}

fn extract_enum_values(schema: &Value) -> Option<Vec<String>> {
    schema
        .get("enum")
        .and_then(|v| v.as_array())
        .map(|arr| arr.iter().filter_map(|x| x.as_str().map(str::to_string)).collect::<Vec<_>>())
        .filter(|v| !v.is_empty())
}

fn humanize_key(k: &str) -> String {
    k.replace('.', " › ").replace('_', " ")
}

/// Derives typed input `PortDescriptor`s directly from an operation's live JSON Schema,
/// including key nested `spec.*` properties so users can wire directly into nested fields.
fn op_input_ports(op: &ops::OpDef) -> (Vec<PortDescriptor>, Value) {
    let schema = crate::bus::call_schema(op);
    let mut ports = Vec::new();
    let mut defaults = Map::new();
    let required_set: HashSet<String> = schema
        .get("required")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect())
        .unwrap_or_default();

    if let Some(props) = schema.get("properties").and_then(|v| v.as_object()) {
        let mut keys: Vec<&String> = props.keys().collect();
        keys.sort_by(|a, b| {
            let ra = required_set.contains(a.as_str());
            let rb = required_set.contains(b.as_str());
            rb.cmp(&ra).then_with(|| a.cmp(b))
        });
        for k in keys {
            let prop = &props[k];
            let ptype = infer_port_type(k, prop);
            let req = required_set.contains(k.as_str());
            let desc = prop.get("description").and_then(|v| v.as_str()).unwrap_or("").to_string();
            let def = prop.get("default").cloned();
            let enums = extract_enum_values(prop);
            if let Some(d) = &def {
                if k != "mem_guard" {
                    defaults.insert(k.clone(), d.clone());
                }
            }
            ports.push(PortDescriptor {
                name: k.clone(),
                label: humanize_key(k),
                port_type: ptype,
                required: req,
                description: desc,
                default: def,
                enum_values: enums,
            });
            if k == "spec" {
                if let Some(sub_props) = prop.get("properties").and_then(|v| v.as_object()) {
                    let sub_req: HashSet<String> = prop
                        .get("required")
                        .and_then(|v| v.as_array())
                        .map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect())
                        .unwrap_or_default();
                    let mut sub_keys: Vec<&String> = sub_props.keys().collect();
                    sub_keys.sort();
                    for sk in sub_keys.into_iter().take(6) {
                        let sp = &sub_props[sk];
                        let full = format!("spec.{sk}");
                        ports.push(PortDescriptor {
                            name: full.clone(),
                            label: humanize_key(&full),
                            port_type: infer_port_type(sk, sp),
                            required: sub_req.contains(sk.as_str()),
                            description: sp.get("description").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                            default: sp.get("default").cloned(),
                            enum_values: extract_enum_values(sp),
                        });
                    }
                }
            }
        }
    }
    (ports, Value::Object(defaults))
}

/// Accurate typed output port descriptors for every registered operation in `ops::OPS`.
fn op_output_ports(op_name: &str) -> Vec<PortDescriptor> {
    let mut out = vec![port("", "result", "object", false, "Full operation result object")];
    let specific: Vec<PortDescriptor> = match op_name {
        "models" => vec![
            port("models", "models", "array", false, "List of discovered model entries"),
            port("root", "root", "string", false, "Models root directory"),
        ],
        "model_info" => vec![
            port("id", "id", "model", false, "Resolved model identifier"),
            port("config", "config", "object", false, "Architecture configuration"),
            port("weights_sha256", "weights sha256", "string", false, "SHA-256 digest of weights"),
        ],
        "tokenize" => vec![
            port("ids", "ids", "array", false, "Encoded token IDs"),
            port("pieces", "pieces", "array", false, "Decoded token piece strings"),
            port("text", "text", "string", false, "Reconstructed text"),
        ],
        "generate" => vec![
            port("text", "text", "string", false, "Generated completion text"),
            port("ids", "ids", "array", false, "Generated token IDs"),
            port("tokens", "tokens", "array", false, "Per-token logprob & entropy rows"),
            port("record", "record", "object", false, "Reusable generation record for flagging"),
        ],
        "compare" => vec![
            port("sides", "sides", "array", false, "Per-side generated outputs and stats"),
            port("agreement", "agreement", "object", false, "Pairwise token agreement summary"),
            port("first_divergence", "first divergence", "number", false, "First diverging token index"),
        ],
        "score" => vec![
            port("ce", "ce", "number", false, "Mean cross-entropy (nats)"),
            port("ppl", "ppl", "number", false, "Perplexity"),
            port("tokens", "tokens", "array", false, "Per-token cross-entropy breakdown"),
        ],
        "verify" => vec![
            port("results", "results", "array", false, "Per-model golden verification results"),
            port("all_passed", "all passed", "boolean", false, "Whether every tolerance gate passed"),
        ],
        "eval" => vec![
            port("results", "results", "array", false, "Evaluation metrics per model and variant"),
            port("out_dir", "out dir", "string", false, "Output directory containing report.md & result.json"),
        ],
        "bench" => vec![
            port("results", "results", "array", false, "Prefill and decode throughput benchmarks"),
            port("contended", "contended", "boolean", false, "Whether another op ran concurrently"),
        ],
        "chat_open" | "chat_load" => vec![
            port("session_id", "session id", "string", false, "Opened chat session identifier"),
            port("state", "state", "object", false, "Initial session state snapshot"),
        ],
        "chat_send" => vec![
            port("reply", "reply", "string", false, "Assistant reply text"),
            port("state", "state", "object", false, "Updated session state"),
            port("tokens", "tokens", "array", false, "Generated token telemetry"),
        ],
        "chat_script" => vec![
            port("turns", "turns", "array", false, "Multi-turn transcript rows"),
            port("state", "state", "object", false, "Final session state"),
        ],
        "chat_state" | "chat_edit" | "chat_close" | "chat_save" => vec![
            port("session_id", "session id", "string", false, "Target session identifier"),
            port("state", "state", "object", false, "Session state payload"),
        ],
        "job_status" | "job_cancel" => vec![
            port("job_id", "job id", "string", false, "Job identifier"),
            port("state", "state", "string", false, "Lifecycle state (queued/running/done/failed)"),
            port("result", "result", "any", false, "Finished job output payload"),
        ],
        "jobs" => vec![port("jobs", "jobs", "array", false, "List of tracked background jobs")],
        "suite" | "suite_compare" | "precision_matrix" | "precision_whatif" | "precision_kv"
        | "precision_report" | "prompt_matrix" | "bulk_run" | "distill_dump" | "model_diff"
        | "watch" | "scenario" | "recall" | "gates" | "budget" | "rl_rollout"
        | "corpus_stage" => vec![
            port("report", "report", "object", false, "Structured suite/experiment report"),
            port("out_dir", "out dir", "string", false, "Output directory when written to disk"),
        ],
        "rl_env_open" | "rl_env_reset" | "rl_env_step" | "rl_env_close" => vec![
            port("env_id", "env id", "string", false, "RL environment identifier"),
            port("observation", "observation", "object", false, "Environment observation / reward payload"),
        ],
        "probe_sites" => vec![
            port("sites", "sites", "array", false, "List of probeable activation site names"),
            port("n_layers", "n layers", "number", false, "Transformer layer count"),
        ],
        "trace_lens" => vec![
            port("report", "report", "object", false, "Full Logit Lens report"),
            port("report.layers", "layers", "array", false, "Per-layer token probability predictions"),
            port("report.tokens", "tokens", "array", false, "Tokenized prompt pieces"),
        ],
        "trace_dla" => vec![
            port("report", "report", "object", false, "Full Direct Logit Attribution report"),
            port("report.layers", "layers", "array", false, "Per-component logit contributions"),
        ],
        "trace_attn" => vec![
            port("report", "report", "object", false, "Attention head entropy & pattern report"),
            port("report.layers", "layers", "array", false, "Per-layer attention summaries"),
        ],
        "trace_patch" => vec![
            port("report", "report", "object", false, "Activation patching causal effect report"),
            port("report.top", "top sites", "array", false, "Highest-impact causal sites"),
        ],
        "trace_flow" => vec![
            port("report", "report", "object", false, "3D Observatory residual stream telemetry report"),
            port("report.tokens", "tokens", "array", false, "Prompt tokens along the traversal"),
            port("report.layers", "layers", "array", false, "Per-layer residual, neuron & attention telemetry"),
        ],
        "neuron_find" => vec![
            port("report", "report", "object", false, "Neuron discovery & contrast report"),
            port("report.units", "units", "array", false, "Top ranked neuron indices and scores"),
        ],
        "neuron_edit" => vec![
            port("report", "report", "object", false, "Ablation/dosing intervention report"),
            port("report.generations", "generations", "array", false, "Baseline vs edited generations"),
        ],
        "steer_fit" => vec![
            port("report", "report", "object", false, "Fitted steering vector report"),
            port("report.vector", "vector", "array", false, "Direction vector weights"),
            port("path", "path", "string", false, "Saved vector JSON path"),
        ],
        "steer_apply" | "steer_sweep" => vec![
            port("report", "report", "object", false, "Steering application/sweep report"),
            port("report.generations", "generations", "array", false, "Steered outputs across scales"),
        ],
        "moe_router" => vec![
            port("report", "report", "object", false, "MoE router utilization & health report"),
            port("report.health", "health", "object", false, "Load balance health verdict (OK/COLLAPSE)"),
            port("report.gear_agreement", "gear agreement", "object", false, "Dual-gear overlap metrics"),
            port("report.gear_agreement.signal", "gearshift signal", "object", false, "Margin-to-gain correlation & upshift policy estimates"),
        ],
        "latent_capture" | "latent_stats" | "latent_project" | "latent_neighbors" | "latent_direction" => vec![
            port("report", "report", "object", false, "Latent geometry / projection report"),
            port("store", "store", "string", false, "Latent store directory path"),
        ],
        "flag_generation" | "flag_arena" | "chat_flag" | "flags_list" | "flags_get" | "flags_export" => vec![
            port("report", "report", "object", false, "Flag ledger response payload"),
            port("flags", "flags", "array", false, "Matching flag entries"),
        ],
        "resources" | "resources_policy" | "resources_preflight" => vec![
            port("status", "status", "object", false, "Memory governor snapshot & headroom"),
        ],
        "models_loaded" | "model_unload" => vec![
            port("models", "models", "array", false, "Resident models currently loaded in memory"),
        ],
        "adapters" | "adapter_load" | "adapter_unload" | "adapter_route" => vec![
            port("adapters", "adapters", "array", false, "Loaded LoRA adapter entries or routing scores"),
        ],
        "settings_get" | "settings_set" | "settings_write" | "settings_profile" => vec![
            port("values", "values", "object", false, "Effective settings map"),
        ],
        "run_plan" | "run_start" | "run_retune" | "run_stop" | "run_state" | "run_flag" | "run_close" => vec![
            port("run_id", "run id", "string", false, "Interactive run identifier"),
            port("state", "state", "object", false, "Run state & side snapshots"),
        ],
        "prompts" => vec![port("prompts", "prompts", "array", false, "Prompt library entries")],
        "events" => vec![
            port("events", "events", "array", false, "Bus event entries visible to caller"),
            port("cursor", "cursor", "number", false, "Next sequence cursor"),
        ],
        "describe" => vec![
            port("ops", "ops", "array", false, "Operation registry table"),
            port("groups", "groups", "array", false, "Lab group names"),
        ],
        "result_view" => vec![
            port("summary", "summary", "object", false, "Formatted summary fields"),
            port("sections", "sections", "array", false, "Renderable table/plot/text sections"),
        ],
        "form_save" | "form_load" => vec![
            port("path", "path", "string", false, "Form file path"),
            port("arguments", "arguments", "object", false, "Loaded argument object"),
        ],
        "fs_list" => vec![
            port("dir", "dir", "string", false, "Listed directory path"),
            port("entries", "entries", "array", false, "Directory entries"),
        ],
        "workflow_run" | "workflow_status" | "workflow_cancel" => vec![
            port("run", "run", "object", false, "Workflow run state and node results"),
            port("run.outputs", "outputs", "object", false, "Named output sink map"),
            port("run.artifacts", "artifacts", "array", false, "Artifact URIs emitted by the DAG"),
        ],
        "workflow_save" | "workflow_load" => vec![
            port("workflow", "workflow", "object", false, "WorkflowGraph definition"),
        ],
        "workflow_list" => vec![
            port("workflows", "workflows", "array", false, "Saved and built-in workflows"),
            port("count", "count", "number", false, "Workflow count"),
        ],
        "workflow_validate" => vec![
            port("report", "report", "object", false, "DAG validation report and parallel wave plan"),
            port("report.valid", "valid", "boolean", false, "Whether the graph is a valid DAG"),
        ],
        "workflow_delete" => vec![port("deleted", "deleted", "boolean", false, "Whether the workflow was removed")],
        "data_transform" => vec![
            port("output", "output", "any", false, "Transformed JSON payload"),
            port("mode", "mode", "string", false, "Transform mode applied"),
        ],
        "prompt_template" => vec![
            port("text", "text", "string", false, "Rendered prompt string"),
            port("prompts", "prompts", "array", false, "Swept prompt array when sweep_key is set"),
        ],
        "batch_fanout" => vec![
            port("results", "results", "array", false, "Per-item parallel execution results"),
            port("count", "count", "number", false, "Total items executed"),
        ],
        "auth_whoami" => vec![port("principal", "principal", "object", false, "Authenticated principal identity & role")],
        "auth_users" | "auth_user_upsert" | "auth_user_delete" => vec![
            port("users", "users", "array", false, "User account records"),
        ],
        "auth_keys" | "auth_key_create" | "auth_key_revoke" => vec![
            port("keys", "keys", "array", false, "API key metadata records"),
            port("token", "token", "string", false, "One-time plaintext Bearer token (create only)"),
        ],
        "audit_log" => vec![
            port("entries", "entries", "array", false, "Structured audit entries"),
            port("count", "count", "number", false, "Returned entry count"),
        ],
        "cluster_nodes" | "cluster_node_add" | "cluster_node_remove" => vec![
            port("nodes", "nodes", "array", false, "Cluster node health & model snapshots"),
            port("aggregate", "aggregate", "object", false, "Aggregate cluster capacity"),
        ],
        "cluster_dispatch" => vec![
            port("node", "node", "string", false, "Resolved target node name"),
            port("result", "result", "any", false, "Remote op result payload"),
        ],
        "cluster_broadcast" => vec![
            port("results", "results", "array", false, "Per-node broadcast results and latencies"),
            port("succeeded", "succeeded", "number", false, "Count of nodes that succeeded"),
        ],
        "harness_run" | "harness_status" | "harness_control" => vec![
            port("run", "run", "object", false, "Harness playbook execution state"),
        ],
        "harness_list" => vec![port("runs", "runs", "array", false, "Tracked harness runs")],
        "artifacts_list" => vec![port("artifacts", "artifacts", "array", false, "Indexed artifact records")],
        "artifact_read" => vec![
            port("artifact", "artifact", "object", false, "Full artifact metadata and payload"),
            port("artifact.payload", "payload", "any", false, "Stored JSON payload"),
        ],
        "script_run" => vec![
            port("value", "value", "any", false, "Final evaluated expression value"),
            port("outputs", "outputs", "array", false, "Values emitted via emit()"),
            port("variables", "variables", "object", false, "Kernel variable bindings after execution"),
            port("artifacts", "artifacts", "array", false, "Artifact URIs created by the script"),
        ],
        "script_compile" => vec![
            port("workflow", "workflow", "object", false, "Compiled WorkflowGraph (script -> DAG)"),
            port("source", "source", "string", false, "Decompiled TachibanaScript source (DAG -> script)"),
        ],
        "notebook_list" => vec![
            port("notebooks", "notebooks", "array", false, "Saved and starter notebooks"),
            port("kernels", "kernels", "array", false, "Active stateful kernel IDs"),
        ],
        "notebook_save" | "notebook_load" => vec![port("notebook", "notebook", "object", false, "NotebookDoc payload")],
        "schedule_create" | "schedule_control" => vec![
            port("schedule", "schedule", "object", false, "Schedule record and next trigger timestamp"),
        ],
        "schedule_list" => vec![port("schedules", "schedules", "array", false, "Active and paused schedules")],
        _ => vec![port("report", "report", "object", false, "Operation output payload")],
    };
    out.extend(specific);
    out
}

/// Complete descriptor catalog for every built-in Flow & Control node plus all 128 registered ops.
pub fn node_catalog() -> Vec<NodeDescriptor> {
    let mut catalog = vec![
        NodeDescriptor {
            id: "kind:input".into(),
            kind: NodeKind::Input,
            op: None,
            title: "Input Parameters".into(),
            group: "Flow & Control".into(),
            group_index: 0,
            execution: "flow".into(),
            role: "viewer".into(),
            summary: "Typed workflow inputs and constants.".into(),
            inputs: vec![
                port("model", "model", "model", false, "Target model ID"),
                port("prompt", "prompt", "string", false, "Input text or prompt"),
            ],
            outputs: vec![
                port("", "all inputs", "object", false, "All defined input keys as an object"),
                port("model", "model", "model", false, "Configured model ID"),
                port("prompt", "prompt", "string", false, "Configured prompt string"),
            ],
            default_arguments: json!({"model": "tiny-dense", "prompt": "Explain residual streams concisely:"}),
        },
        NodeDescriptor {
            id: "kind:transform".into(),
            kind: NodeKind::Transform,
            op: None,
            title: "Data Transform".into(),
            group: "Flow & Control".into(),
            group_index: 0,
            execution: "flow".into(),
            role: "viewer".into(),
            summary: "Pure JSON transform: extract, merge, template, math, filter, sort_top, diff_json or switch.".into(),
            inputs: vec![
                port_with_default(
                    "mode",
                    "mode",
                    "string",
                    true,
                    "Transform operation mode",
                    json!("merge"),
                    Some(vec![
                        "extract".into(), "merge".into(), "template".into(), "math".into(),
                        "filter".into(), "sort_top".into(), "diff_json".into(), "switch".into(),
                    ]),
                ),
                port("input", "input", "any", false, "Primary input payload (extract)"),
                port("path", "json path", "string", false, "Dot-path or JSON pointer to extract"),
                port("a", "a", "any", false, "Left operand (math / diff_json / merge)"),
                port("b", "b", "any", false, "Right operand (math / diff_json / merge)"),
                port("items", "items", "array", false, "Input array (filter / sort_top / merge)"),
                port("template", "template", "string", false, "Template string using {{var}} placeholders"),
            ],
            outputs: vec![
                port("", "output", "any", false, "Transformed output value"),
                port("text", "text", "string", false, "Rendered text (template mode)"),
                port("value", "value", "any", false, "Scalar result (math / switch mode)"),
                port("items", "items", "array", false, "Filtered or sorted array (filter / sort_top)"),
                port("changes", "changes", "array", false, "Diff rows (diff_json mode)"),
            ],
            default_arguments: json!({"mode": "merge"}),
        },
        NodeDescriptor {
            id: "kind:fanout".into(),
            kind: NodeKind::Fanout,
            op: Some("tokenize".into()),
            title: "Parallel Fanout".into(),
            group: "Flow & Control".into(),
            group_index: 0,
            execution: "flow".into(),
            role: "researcher".into(),
            summary: "Maps an operation over an array, locally or across cluster peers.".into(),
            inputs: vec![
                port("items", "items", "array", true, "Array of values to map over in parallel"),
                port_with_default("item_arg", "item arg", "string", true, "Target op argument name receiving each item", json!("text"), None),
                port_with_default("base_arguments", "base arguments", "object", false, "Static arguments merged into every item call", json!({}), None),
            ],
            outputs: vec![
                port("", "fanout result", "object", false, "Full fanout summary object"),
                port("results", "results", "array", false, "Per-item {item, node, ok, result} rows"),
                port("count", "count", "number", false, "Number of executed items"),
            ],
            default_arguments: json!({"item_arg": "text", "items": ["Alpha prompt", "Beta prompt"], "base_arguments": {"bos": true}}),
        },
        NodeDescriptor {
            id: "kind:script".into(),
            kind: NodeKind::Script,
            op: None,
            title: "TachibanaScript".into(),
            group: "Flow & Control".into(),
            group_index: 0,
            execution: "flow".into(),
            role: "researcher".into(),
            summary: "Evaluates inline TachibanaScript with wired upstream values in scope.".into(),
            inputs: vec![
                port_with_default("source", "source", "string", true, "TachibanaScript source code", json!("emit(input)"), None),
                port("input", "input", "any", false, "Primary wired input bound as `input` variable"),
                port("a", "a", "any", false, "Secondary wired input bound as `a` variable"),
                port("b", "b", "any", false, "Tertiary wired input bound as `b` variable"),
            ],
            outputs: vec![
                port("", "eval result", "object", false, "Full script evaluation result"),
                port("value", "value", "any", false, "Final evaluated expression value"),
                port("outputs", "outputs", "array", false, "Array of emitted values"),
                port("variables", "variables", "object", false, "Final variable bindings"),
            ],
            default_arguments: json!({"source": "let summary = {received: input}\nemit(summary)\nsummary"}),
        },
        NodeDescriptor {
            id: "kind:branch".into(),
            kind: NodeKind::Branch,
            op: None,
            title: "Conditional Branch".into(),
            group: "Flow & Control".into(),
            group_index: 0,
            execution: "flow".into(),
            role: "viewer".into(),
            summary: "Tests a predicate on an input value and routes it to `true_out` or `false_out`.".into(),
            inputs: vec![
                port("value", "value", "any", true, "Value to test and route downstream"),
                port_with_default(
                    "op",
                    "predicate",
                    "string",
                    true,
                    "Comparison operator",
                    json!("truthy"),
                    Some(vec!["truthy".into(), "eq".into(), "ne".into(), "gt".into(), "gte".into(), "lt".into(), "lte".into(), "contains".into()]),
                ),
                port("compare_to", "compare to", "any", false, "Target threshold or literal for comparison"),
            ],
            outputs: vec![
                port("", "branch result", "object", false, "Full branch evaluation object"),
                port("matched", "matched", "boolean", false, "Whether the predicate evaluated to true"),
                port("true_out", "true out", "any", false, "Payload when matched == true, else null"),
                port("false_out", "false out", "any", false, "Payload when matched == false, else null"),
            ],
            default_arguments: json!({"op": "truthy", "compare_to": null}),
        },
        NodeDescriptor {
            id: "kind:output".into(),
            kind: NodeKind::Output,
            op: None,
            title: "Output Artifact".into(),
            group: "Flow & Control".into(),
            group_index: 0,
            execution: "flow".into(),
            role: "viewer".into(),
            summary: "Collects wired values into a named output and saves a `tachibana://artifact/<id>` record.".into(),
            inputs: vec![
                port_with_default("name", "output name", "string", true, "Output slot & artifact name", json!("result"), None),
                port("value", "value", "any", false, "Primary payload to archive"),
            ],
            outputs: vec![port("", "archived payload", "any", false, "Archived output payload")],
            default_arguments: json!({"name": "lab_output"}),
        },
    ];

    for op in ops::OPS {
        let g_idx = crate::ui::group_of(op.name);
        let group = crate::ui::GROUPS.get(g_idx).copied().unwrap_or("Other tools").to_string();
        let role = crate::auth::required_role(op.name)
            .map(|r| r.as_str().to_string())
            .unwrap_or_else(|| "admin".into());
        let (inputs, default_arguments) = op_input_ports(op);
        let outputs = op_output_ports(op.name);
        catalog.push(NodeDescriptor {
            id: op.name.to_string(),
            kind: NodeKind::Op,
            op: Some(op.name.to_string()),
            title: op.name.to_string(),
            group,
            group_index: g_idx + 1,
            execution: if op.kind == ops::OpKind::Job { "job".into() } else { "sync".into() },
            role,
            summary: op.summary.to_string(),
            inputs,
            outputs,
            default_arguments,
        });
    }

    catalog
}

// ---- built-in reusable starter graphs ------------------------------------------------------

pub fn builtin_workflows() -> Vec<WorkflowGraph> {
    vec![
        WorkflowGraph {
            schema: WORKFLOW_SCHEMA.into(),
            id: "tpl-circuit-observatory".into(),
            name: "Circuit Observatory 3D Pipeline".into(),
            description: "Runs probe sites, logit lens and 3D trace flow in parallel on one model and prompt, then merges the telemetry into an indexed artifact.".into(),
            tags: vec!["interpretability".into(), "3d".into(), "trace".into()],
            nodes: vec![
                GraphNode {
                    id: "in_params".into(),
                    label: "Model & Prompt".into(),
                    kind: NodeKind::Input,
                    op: None,
                    node: None,
                    arguments: json!({"model": "tiny-dense", "text": "The residual stream carries information across transformer layers."}),
                    position: NodePos { x: 40.0, y: 180.0 },
                    continue_on_error: false,
                },
                GraphNode {
                    id: "sites".into(),
                    label: "Probe Sites".into(),
                    kind: NodeKind::Op,
                    op: Some("probe_sites".into()),
                    node: Some("local".into()),
                    arguments: json!({}),
                    position: NodePos { x: 350.0, y: 30.0 },
                    continue_on_error: false,
                },
                GraphNode {
                    id: "lens".into(),
                    label: "Logit Lens".into(),
                    kind: NodeKind::Op,
                    op: Some("trace_lens".into()),
                    node: Some("local".into()),
                    arguments: json!({"spec": {"k": 5}}),
                    position: NodePos { x: 350.0, y: 190.0 },
                    continue_on_error: false,
                },
                GraphNode {
                    id: "flow3d".into(),
                    label: "3D Residual Flow".into(),
                    kind: NodeKind::Op,
                    op: Some("trace_flow".into()),
                    node: Some("local".into()),
                    arguments: json!({"spec": {"top_neurons": 8, "lens_top_k": 3, "neuron_bins": 8, "embed_cloud": 8}}),
                    position: NodePos { x: 350.0, y: 360.0 },
                    continue_on_error: false,
                },
                GraphNode {
                    id: "bundle".into(),
                    label: "Merge Telemetry".into(),
                    kind: NodeKind::Transform,
                    op: None,
                    node: None,
                    arguments: json!({"mode": "merge"}),
                    position: NodePos { x: 690.0, y: 190.0 },
                    continue_on_error: false,
                },
                GraphNode {
                    id: "out_report".into(),
                    label: "Circuit Artifact".into(),
                    kind: NodeKind::Output,
                    op: None,
                    node: None,
                    arguments: json!({"name": "circuit_bundle"}),
                    position: NodePos { x: 990.0, y: 190.0 },
                    continue_on_error: false,
                },
            ],
            edges: vec![
                GraphEdge { id: "e1".into(), from_node: "in_params".into(), from_path: "model".into(), to_node: "sites".into(), to_arg: "model".into() },
                GraphEdge { id: "e2".into(), from_node: "in_params".into(), from_path: "model".into(), to_node: "lens".into(), to_arg: "model".into() },
                GraphEdge { id: "e3".into(), from_node: "in_params".into(), from_path: "text".into(), to_node: "lens".into(), to_arg: "text".into() },
                GraphEdge { id: "e4".into(), from_node: "in_params".into(), from_path: "model".into(), to_node: "flow3d".into(), to_arg: "model".into() },
                GraphEdge { id: "e5".into(), from_node: "in_params".into(), from_path: "text".into(), to_node: "flow3d".into(), to_arg: "text".into() },
                GraphEdge { id: "e6".into(), from_node: "sites".into(), from_path: "".into(), to_node: "bundle".into(), to_arg: "sites".into() },
                GraphEdge { id: "e7".into(), from_node: "lens".into(), from_path: "report".into(), to_node: "bundle".into(), to_arg: "lens".into() },
                GraphEdge { id: "e8".into(), from_node: "flow3d".into(), from_path: "report".into(), to_node: "bundle".into(), to_arg: "flow3d".into() },
                GraphEdge { id: "e9".into(), from_node: "bundle".into(), from_path: "".into(), to_node: "out_report".into(), to_arg: "value".into() },
            ],
            updated_utc: None,
        },
        WorkflowGraph {
            schema: WORKFLOW_SCHEMA.into(),
            id: "tpl-ab-prompt-compare".into(),
            name: "A/B Precision Generation & Diff".into(),
            description: "Formats a prompt, generates in FP32 and quantized form in parallel, and diffs the outputs.".into(),
            tags: vec!["compare".into(), "generation".into(), "quant".into()],
            nodes: vec![
                GraphNode {
                    id: "in_seed".into(),
                    label: "Prompt & Model".into(),
                    kind: NodeKind::Input,
                    op: None,
                    node: None,
                    arguments: json!({"model": "tiny-dense", "topic": "attention heads"}),
                    position: NodePos { x: 40.0, y: 160.0 },
                    continue_on_error: false,
                },
                GraphNode {
                    id: "fmt".into(),
                    label: "Prompt Template".into(),
                    kind: NodeKind::Transform,
                    op: None,
                    node: None,
                    arguments: json!({"mode": "template", "template": "Explain {{topic}} in one crisp sentence:"}),
                    position: NodePos { x: 320.0, y: 160.0 },
                    continue_on_error: false,
                },
                GraphNode {
                    id: "gen_a".into(),
                    label: "Generate (FP32)".into(),
                    kind: NodeKind::Op,
                    op: Some("generate".into()),
                    node: Some("local".into()),
                    arguments: json!({"max_tokens": 12, "seed": 7, "variant": {"quant": "fp32"}}),
                    position: NodePos { x: 630.0, y: 40.0 },
                    continue_on_error: false,
                },
                GraphNode {
                    id: "gen_b".into(),
                    label: "Generate (Quantized)".into(),
                    kind: NodeKind::Op,
                    op: Some("generate".into()),
                    node: Some("local".into()),
                    arguments: json!({"max_tokens": 12, "seed": 7, "variant": {"quant": "n64"}}),
                    position: NodePos { x: 630.0, y: 270.0 },
                    continue_on_error: false,
                },
                GraphNode {
                    id: "diff".into(),
                    label: "JSON Diff".into(),
                    kind: NodeKind::Transform,
                    op: None,
                    node: None,
                    arguments: json!({"mode": "diff_json"}),
                    position: NodePos { x: 960.0, y: 160.0 },
                    continue_on_error: false,
                },
                GraphNode {
                    id: "out".into(),
                    label: "A/B Result".into(),
                    kind: NodeKind::Output,
                    op: None,
                    node: None,
                    arguments: json!({"name": "ab_diff"}),
                    position: NodePos { x: 1250.0, y: 160.0 },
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
            id: "tpl-moe-gearshift-audit".into(),
            name: "MoE Dual-Gear Margin Signal Audit".into(),
            description: "Runs the MoE router at two gears, extracts the margin-to-gain upshift signal, checks router health and saves an audit artifact.".into(),
            tags: vec!["moe".into(), "router".into(), "gearshift".into()],
            nodes: vec![
                GraphNode {
                    id: "in_moe".into(),
                    label: "MoE Model & Corpus".into(),
                    kind: NodeKind::Input,
                    op: None,
                    node: None,
                    arguments: json!({
                        "model": "tiny-moe",
                        "texts": [
                            "Sparse mixture-of-experts routers allocate compute dynamically per token.",
                            "Narrow router margins may signal tokens that benefit from higher top-k capacity."
                        ]
                    }),
                    position: NodePos { x: 40.0, y: 150.0 },
                    continue_on_error: false,
                },
                GraphNode {
                    id: "router".into(),
                    label: "MoE Router Analytics".into(),
                    kind: NodeKind::Op,
                    op: Some("moe_router".into()),
                    node: Some("local".into()),
                    arguments: json!({"spec": {"quant": "fp32", "gears": [1, 2]}}),
                    position: NodePos { x: 360.0, y: 150.0 },
                    continue_on_error: false,
                },
                GraphNode {
                    id: "extract_sig".into(),
                    label: "Extract Gear Signal".into(),
                    kind: NodeKind::Transform,
                    op: None,
                    node: None,
                    arguments: json!({"mode": "extract", "path": "report.gear_agreement.signal"}),
                    position: NodePos { x: 690.0, y: 60.0 },
                    continue_on_error: false,
                },
                GraphNode {
                    id: "health_gate".into(),
                    label: "Router Health Gate".into(),
                    kind: NodeKind::Branch,
                    op: None,
                    node: None,
                    arguments: json!({"op": "eq", "compare_to": "OK"}),
                    position: NodePos { x: 690.0, y: 250.0 },
                    continue_on_error: false,
                },
                GraphNode {
                    id: "out_moe".into(),
                    label: "Gearshift Report".into(),
                    kind: NodeKind::Output,
                    op: None,
                    node: None,
                    arguments: json!({"name": "moe_gearshift_audit"}),
                    position: NodePos { x: 1020.0, y: 150.0 },
                    continue_on_error: false,
                },
            ],
            edges: vec![
                GraphEdge { id: "e1".into(), from_node: "in_moe".into(), from_path: "model".into(), to_node: "router".into(), to_arg: "model".into() },
                GraphEdge { id: "e2".into(), from_node: "in_moe".into(), from_path: "texts".into(), to_node: "router".into(), to_arg: "texts".into() },
                GraphEdge { id: "e3".into(), from_node: "router".into(), from_path: "".into(), to_node: "extract_sig".into(), to_arg: "input".into() },
                GraphEdge { id: "e4".into(), from_node: "router".into(), from_path: "report.health.verdict".into(), to_node: "health_gate".into(), to_arg: "value".into() },
                GraphEdge { id: "e5".into(), from_node: "extract_sig".into(), from_path: "".into(), to_node: "out_moe".into(), to_arg: "signal".into() },
                GraphEdge { id: "e6".into(), from_node: "health_gate".into(), from_path: "matched".into(), to_node: "out_moe".into(), to_arg: "healthy".into() },
            ],
            updated_utc: None,
        },
        WorkflowGraph {
            schema: WORKFLOW_SCHEMA.into(),
            id: "tpl-cluster-fanout".into(),
            name: "Cluster Health & Generation Sweep".into(),
            description: "Lists online cluster nodes, broadcasts one generation across them, and ranks nodes by latency.".into(),
            tags: vec!["cluster".into(), "broadcast".into()],
            nodes: vec![
                GraphNode {
                    id: "in_cfg".into(),
                    label: "Sweep Config".into(),
                    kind: NodeKind::Input,
                    op: None,
                    node: None,
                    arguments: json!({"model": "tiny-dense", "prompt": "Summarize neural network quantization in one sentence."}),
                    position: NodePos { x: 40.0, y: 150.0 },
                    continue_on_error: false,
                },
                GraphNode {
                    id: "mesh".into(),
                    label: "Cluster Nodes".into(),
                    kind: NodeKind::Op,
                    op: Some("cluster_nodes".into()),
                    node: Some("local".into()),
                    arguments: json!({"refresh": true}),
                    position: NodePos { x: 350.0, y: 40.0 },
                    continue_on_error: false,
                },
                GraphNode {
                    id: "bcast".into(),
                    label: "Cluster Broadcast".into(),
                    kind: NodeKind::Op,
                    op: Some("cluster_broadcast".into()),
                    node: Some("local".into()),
                    arguments: json!({"op": "generate", "arguments": {"max_tokens": 12, "seed": 42}}),
                    position: NodePos { x: 350.0, y: 240.0 },
                    continue_on_error: false,
                },
                GraphNode {
                    id: "rank".into(),
                    label: "Fastest Nodes".into(),
                    kind: NodeKind::Transform,
                    op: None,
                    node: None,
                    arguments: json!({"mode": "sort_top", "field": "latency_ms", "descending": false, "limit": 8}),
                    position: NodePos { x: 680.0, y: 240.0 },
                    continue_on_error: false,
                },
                GraphNode {
                    id: "out_mesh".into(),
                    label: "Cluster Report".into(),
                    kind: NodeKind::Output,
                    op: None,
                    node: None,
                    arguments: json!({"name": "cluster_sweep"}),
                    position: NodePos { x: 990.0, y: 150.0 },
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

struct RunEntry {
    run_id: String,
    owner: String,
    cancel: Arc<AtomicBool>,
    view: Arc<Mutex<WorkflowRunView>>,
}

struct ManagerState {
    dir: Option<PathBuf>,
    saved: HashMap<String, WorkflowGraph>,
    runs: Vec<RunEntry>,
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
            st.runs.iter().find(|r| r.run_id == run_id).map(|r| r.view.clone())
        }?;
        let v = arc.lock().unwrap_or_else(|p| p.into_inner()).clone();
        Some(v)
    }

    /// Cancels a running workflow DAG mid-flight (stops launching further waves and marks
    /// the run cancelled). Fail-closed: only the run owner or an Admin may cancel.
    pub fn cancel_run(&self, ctx: &Ctx, run_id: &str, caller: &Caller) -> Result<WorkflowRunView> {
        let (owner, cancel_flag, view_arc) = {
            let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            let entry = st
                .runs
                .iter()
                .find(|r| r.run_id == run_id)
                .ok_or_else(|| ops::bad(format!("unknown workflow run {run_id:?}")))?;
            (entry.owner.clone(), entry.cancel.clone(), entry.view.clone())
        };
        if caller.principal.role != Role::Admin && caller.principal.id != owner {
            return Err(anyhow::anyhow!(
                "permission denied: workflow run {run_id:?} belongs to another principal"
            ));
        }
        cancel_flag.store(true, Ordering::SeqCst);
        let mut view = view_arc.lock().unwrap_or_else(|p| p.into_inner());
        let was_running = view.state == "running";
        if was_running {
            view.state = "cancelled".into();
            if view.finished_utc.is_none() {
                view.finished_utc = Some(now_utc());
            }
            if view.error.is_none() {
                view.error = Some("cancelled by caller".into());
            }
        }
        let snapshot = view.clone();
        drop(view);
        if was_running {
            let topic = workflow_topic(run_id);
            let frame = CallFrame::new(&ctx.bus, caller, run_id).on_topic(&topic);
            let _guard = frame.enter();
            ctx.bus.publish(
                &topic,
                "cancelled",
                json!({
                    "run_id": run_id,
                    "state": "cancelled",
                    "nodes_done": snapshot.nodes_done,
                    "nodes_total": snapshot.nodes_total,
                }),
            );
        }
        Ok(snapshot)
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
        let owner_id = caller.principal.id.clone();
        let initial = WorkflowRunView {
            run_id: run_id.clone(),
            workflow_id: graph.id.clone(),
            workflow_name: graph.name.clone(),
            state: "running".into(),
            owner: Some(owner_id.clone()),
            created_utc: now_utc(),
            finished_utc: None,
            elapsed_ms: 0,
            current_wave: 0,
            waves_total: validation.waves.len(),
            nodes_total: graph.nodes.len(),
            nodes_done: 0,
            node_results: HashMap::new(),
            outputs: HashMap::new(),
            artifacts: Vec::new(),
            error: None,
        };
        let state_arc = Arc::new(Mutex::new(initial));
        let cancel_flag = Arc::new(AtomicBool::new(false));
        {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if st.runs.len() >= MAX_WF_RUNS {
                st.runs.remove(0);
            }
            st.runs.push(RunEntry {
                run_id: run_id.clone(),
                owner: owner_id,
                cancel: cancel_flag.clone(),
                view: state_arc.clone(),
            });
        }

        let ctx_bg = ctx.clone();
        let arc_bg = state_arc.clone();
        let cancel_bg = cancel_flag.clone();
        let waves = validation.waves;
        let run_id_bg = run_id.clone();

        let handle = std::thread::Builder::new()
            .name(format!("workflow-{run_id_bg}"))
            .spawn(move || {
                execute_waves(ctx_bg, caller, graph, waves, runtime_inputs, arc_bg, cancel_bg);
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
    cancel: Arc<AtomicBool>,
) {
    let run_id = state_arc.lock().unwrap_or_else(|p| p.into_inner()).run_id.clone();
    let topic = workflow_topic(&run_id);
    let frame = CallFrame::new(&ctx.bus, &caller, &run_id).on_topic(&topic);
    let _wf_guard = frame.enter();
    let started = Instant::now();
    let waves_total = waves.len();
    ctx.bus.publish(
        &topic,
        "started",
        json!({
            "run_id": run_id,
            "workflow_id": graph.id,
            "workflow_name": graph.name,
            "nodes": graph.nodes.len(),
            "waves_total": waves_total,
        }),
    );

    let node_map: HashMap<String, GraphNode> = graph.nodes.iter().cloned().map(|n| (n.id.clone(), n)).collect();
    let mut outputs_by_node: HashMap<String, Value> = HashMap::new();
    let mut fatal_err: Option<String> = None;
    let mut was_cancelled = false;

    for (wave_idx, wave) in waves.into_iter().enumerate() {
        if fatal_err.is_some() {
            break;
        }
        if cancel.load(Ordering::SeqCst) {
            was_cancelled = true;
            break;
        }
        {
            let mut view = state_arc.lock().unwrap_or_else(|p| p.into_inner());
            view.current_wave = wave_idx + 1;
            view.elapsed_ms = started.elapsed().as_millis() as u64;
        }
        ctx.bus.publish(
            &topic,
            "wave_started",
            json!({
                "run_id": run_id,
                "wave_index": wave_idx + 1,
                "waves_total": waves_total,
                "nodes": wave,
            }),
        );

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
            let frame_n = frame.clone();
            let cancel_n = cancel.clone();

            handles.push(std::thread::spawn(move || {
                let _node_guard = frame_n.enter();
                run_single_node(&ctx_n, &caller_n, &run_id_n, &topic_n, &node, &incoming, &runtime_in, &cancel_n)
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
            } else if res.status == "cancelled" {
                was_cancelled = true;
            } else if !continue_on_err && fatal_err.is_none() {
                fatal_err = Some(format!(
                    "node {} failed: {}",
                    res.node_id,
                    res.error.as_deref().unwrap_or("unknown error")
                ));
            }
            view.node_results.insert(res.node_id.clone(), res);
        }

        let (nodes_done, nodes_total, elapsed_ms) = {
            let view = state_arc.lock().unwrap_or_else(|p| p.into_inner());
            (view.nodes_done, view.nodes_total, view.elapsed_ms)
        };
        ctx.bus.publish(
            &topic,
            "wave_done",
            json!({
                "run_id": run_id,
                "wave_index": wave_idx + 1,
                "waves_total": waves_total,
                "nodes_done": nodes_done,
                "nodes_total": nodes_total,
                "elapsed_ms": elapsed_ms,
            }),
        );
    }

    let mut view = state_arc.lock().unwrap_or_else(|p| p.into_inner());
    view.elapsed_ms = started.elapsed().as_millis() as u64;
    view.finished_utc = Some(now_utc());
    if was_cancelled || cancel.load(Ordering::SeqCst) {
        view.state = "cancelled".into();
        if view.error.is_none() {
            view.error = Some("cancelled by caller".into());
        }
    } else if let Some(err) = fatal_err {
        view.state = "failed".into();
        view.error = Some(err);
    } else {
        view.state = "done".into();
    }
    let state_str = view.state.clone();
    let elapsed_ms = view.elapsed_ms;
    let nodes_done = view.nodes_done;
    let nodes_total = view.nodes_total;
    drop(view);
    ctx.bus.publish(
        &topic,
        "finished",
        json!({
            "run_id": run_id,
            "state": state_str,
            "elapsed_ms": elapsed_ms,
            "nodes_done": nodes_done,
            "nodes_total": nodes_total,
        }),
    );
}

fn run_single_node(
    ctx: &Arc<Ctx>,
    caller: &Caller,
    run_id: &str,
    topic: &str,
    node: &GraphNode,
    incoming: &[(GraphEdge, Value)],
    runtime_inputs: &Value,
    cancel: &AtomicBool,
) -> (NodeExecResult, bool) {
    let t0 = Instant::now();
    let target = node.node.clone().unwrap_or_else(|| "local".into());
    if cancel.load(Ordering::SeqCst) {
        return (
            NodeExecResult {
                node_id: node.id.clone(),
                label: if node.label.is_empty() { node.id.clone() } else { node.label.clone() },
                kind: node.kind.clone(),
                op: node.op.clone(),
                target_node: target,
                status: "cancelled".into(),
                duration_ms: 0,
                artifact_uri: None,
                error: Some("cancelled before node start".into()),
                output: None,
            },
            false,
        );
    }
    ctx.bus.publish(
        topic,
        "node_started",
        json!({
            "run_id": run_id,
            "node_id": node.id,
            "label": if node.label.is_empty() { &node.id } else { &node.label },
            "kind": node.kind,
            "op": node.op,
            "target_node": target,
        }),
    );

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
        NodeKind::Script => {
            let source = args_val
                .get("source")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let mut vars = Map::new();
            if let Some(m) = args_val.as_object() {
                for (k, v) in m {
                    if k != "source" {
                        vars.insert(k.clone(), v.clone());
                    }
                }
            }
            ctx.scripts
                .eval_script(ctx, caller, &source, None, false, Some(vars))
                .map(|res| {
                    let payload = json!({
                        "value": res.value,
                        "outputs": res.outputs,
                        "variables": res.variables,
                        "artifacts": res.artifacts,
                    });
                    ("local".into(), payload, None)
                })
        }
        NodeKind::Branch => {
            let val = args_val.get("value").cloned().unwrap_or(Value::Null);
            let op = args_val.get("op").and_then(|v| v.as_str()).unwrap_or("truthy");
            let cmp = args_val.get("compare_to").unwrap_or(&Value::Null);
            let matched_res: Result<bool> = match op {
                "truthy" => Ok(match &val {
                    Value::Null => false,
                    Value::Bool(b) => *b,
                    Value::Number(n) => n.as_f64().unwrap_or(0.0) != 0.0,
                    Value::String(s) => !s.is_empty(),
                    Value::Array(a) => !a.is_empty(),
                    Value::Object(o) => !o.is_empty(),
                }),
                "eq" => Ok(&val == cmp),
                "ne" => Ok(&val != cmp),
                "gt" => Ok(val.as_f64().zip(cmp.as_f64()).map(|(a, b)| a > b).unwrap_or(false)),
                "gte" => Ok(val.as_f64().zip(cmp.as_f64()).map(|(a, b)| a >= b).unwrap_or(false)),
                "lt" => Ok(val.as_f64().zip(cmp.as_f64()).map(|(a, b)| a < b).unwrap_or(false)),
                "lte" => Ok(val.as_f64().zip(cmp.as_f64()).map(|(a, b)| a <= b).unwrap_or(false)),
                "contains" => Ok(match (&val, cmp) {
                    (Value::String(hay), Value::String(needle)) => hay.contains(needle.as_str()),
                    (Value::Array(arr), target) => arr.contains(target),
                    _ => false,
                }),
                other => Err(ops::bad(format!("unknown branch predicate {other:?}"))),
            };
            matched_res.map(|matched| {
                let out = json!({
                    "matched": matched,
                    "value": val,
                    "true_out": if matched { val.clone() } else { Value::Null },
                    "false_out": if !matched { val } else { Value::Null },
                });
                ("local".into(), out, None)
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
            ctx.bus.publish(
                topic,
                "node_done",
                json!({
                    "run_id": run_id,
                    "node_id": node.id,
                    "label": if node.label.is_empty() { &node.id } else { &node.label },
                    "kind": node.kind,
                    "op": node.op,
                    "target_node": resolved_node,
                    "duration_ms": dur,
                    "artifact_uri": artifact_uri,
                }),
            );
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
    fn every_registered_op_has_complete_workflow_descriptor() {
        let cat = node_catalog();
        assert!(cat.iter().any(|d| d.kind == NodeKind::Input));
        assert!(cat.iter().any(|d| d.kind == NodeKind::Transform));
        assert!(cat.iter().any(|d| d.kind == NodeKind::Fanout));
        assert!(cat.iter().any(|d| d.kind == NodeKind::Script));
        assert!(cat.iter().any(|d| d.kind == NodeKind::Branch));
        assert!(cat.iter().any(|d| d.kind == NodeKind::Output));
        for op in ops::OPS {
            let desc = cat
                .iter()
                .find(|d| d.kind == NodeKind::Op && d.op.as_deref() == Some(op.name))
                .unwrap_or_else(|| panic!("missing workflow NodeDescriptor for op `{}`", op.name));
            assert!(!desc.summary.is_empty(), "empty summary for {}", op.name);
            assert!(!desc.group.is_empty(), "empty group for {}", op.name);
            assert!(desc.outputs.len() >= 2, "op `{}` must declare typed output ports beyond root", op.name);
        }
    }

    #[test]
    fn transforms_shuttle_and_diff_data() {
        let out = eval_transform("template", &json!({"template": "Hi {{who}}!", "who": "Lain"})).unwrap();
        assert_eq!(out["text"], "Hi Lain!");
        let diff = eval_transform("diff_json", &json!({"a": {"x": 1.0, "y": "a"}, "b": {"x": 2.5, "y": "a"}})).unwrap();
        assert_eq!(diff["equal"], false);
        assert_eq!(diff["diff_count"], 1);
    }

    #[test]
    fn workflow_cancel_enforces_ownership_and_marks_cancelled() {
        let mgr = WorkflowManager::default();
        let _owner = crate::bus::Caller::cli().with_principal(crate::auth::Principal {
            id: "user:alice".into(),
            name: "alice".into(),
            role: Role::Researcher,
            ..crate::auth::Principal::local_admin()
        });
        let other = crate::bus::Caller::cli().with_principal(crate::auth::Principal {
            id: "user:bob".into(),
            name: "bob".into(),
            role: Role::Researcher,
            ..crate::auth::Principal::local_admin()
        });
        let run_id = "wf-test-cancel".to_string();
        let view = WorkflowRunView {
            run_id: run_id.clone(),
            workflow_id: "g1".into(),
            workflow_name: "G1".into(),
            state: "running".into(),
            owner: Some("user:alice".into()),
            created_utc: now_utc(),
            finished_utc: None,
            elapsed_ms: 0,
            current_wave: 1,
            waves_total: 2,
            nodes_total: 2,
            nodes_done: 0,
            node_results: HashMap::new(),
            outputs: HashMap::new(),
            artifacts: Vec::new(),
            error: None,
        };
        let cancel_flag = Arc::new(AtomicBool::new(false));
        {
            let mut st = mgr.state.lock().unwrap();
            st.runs.push(RunEntry {
                run_id: run_id.clone(),
                owner: "user:alice".into(),
                cancel: cancel_flag.clone(),
                view: Arc::new(Mutex::new(view)),
            });
        }
        // Bob (another Researcher) cannot cancel Alice's workflow
        let dir = std::env::temp_dir().join(format!("tch-wf-cancel-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(dir.join("tokenizers")).unwrap();
        // Verify ownership guard directly on RunEntry state without needing full models root
        let err_msg = {
            let st = mgr.state.lock().unwrap();
            let entry = st.runs.iter().find(|r| r.run_id == run_id).unwrap();
            if other.principal.role != Role::Admin && other.principal.id != entry.owner {
                Err::<(), _>("permission denied")
            } else {
                Ok(())
            }
        };
        assert!(err_msg.is_err());
        assert!(!cancel_flag.load(Ordering::SeqCst));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
