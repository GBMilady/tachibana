//! Multi-node Tachibana Cluster Mesh operations: node discovery, peer registration,
//! targeted or `"auto"` op dispatch, and parallel multi-node broadcast sweeps.

use super::{args, bad, Ctx, JobCtl};
use crate::bus::{self, Caller};
use anyhow::Result;
use serde::Deserialize;
use serde_json::{json, Value};

fn current_caller() -> Caller {
    bus::caller().unwrap_or_else(Caller::cli)
}

// ---- cluster_nodes -------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ClusterNodesArgs {
    #[serde(default = "default_true")]
    refresh: bool,
}

fn default_true() -> bool {
    true
}

pub fn cluster_nodes_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "refresh": {"type": "boolean", "default": true, "description": "Probe every registered peer node now for live latency, models, and memory headroom (default true)."}
        },
        "additionalProperties": false
    })
}

pub fn cluster_nodes(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: ClusterNodesArgs = args(a)?;
    let nodes = ctx.cluster.list_nodes(ctx, a.refresh);
    let online = nodes.iter().filter(|n| n.status == "online").count();
    let total_bytes: u64 = nodes.iter().filter_map(|n| n.total_bytes).sum();
    let available_bytes: u64 = nodes.iter().filter_map(|n| n.available_bytes).sum();
    let total_cores: usize = nodes.iter().filter_map(|n| n.cores).sum();
    Ok(ctx.finish(
        "cluster_nodes",
        json!({
            "count": nodes.len(),
            "online": online,
            "aggregate": {
                "total_bytes": total_bytes,
                "available_bytes": available_bytes,
                "cores": total_cores,
            },
            "nodes": nodes,
        }),
        &[],
    ))
}

// ---- cluster_node_add ----------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct NodeAddArgs {
    name: String,
    url: String,
    #[serde(default)]
    token: Option<String>,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default)]
    insecure_tls: bool,
    #[serde(default)]
    ca_cert_path: Option<String>,
    #[serde(default)]
    expected_pubkey: Option<String>,
    #[serde(default = "default_true")]
    probe: bool,
}

pub fn cluster_node_add_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "Unique peer label (e.g. 'lab-mac-studio' or 'gpu-box-2')."},
            "url": {"type": "string", "description": "Base URL of the remote `tachibana serve` node (e.g. 'https://10.0.0.42:7164')."},
            "token": {"type": "string", "description": "Scoped Bearer API key (`tch_<token>`) minted on the peer node."},
            "tags": {"type": "array", "items": {"type": "string"}, "description": "Optional labels such as ['arm64', 'high-ram', 'homelab']."},
            "insecure_tls": {"type": "boolean", "default": false, "description": "Accept self-signed TLS certificates on this peer (homelab networks only)."},
            "ca_cert_path": {"type": "string", "description": "Optional path to a PEM CA certificate bundle trusted for this peer (in addition to bundled WebPKI roots), avoiding `insecure_tls: true` for private CAs."},
            "expected_pubkey": {"type": "string", "description": "Optional pinned 64-char hex Ed25519 public key expected from this peer; mismatches are marked `pubkey_mismatch` and excluded from `auto` placement."},
            "probe": {"type": "boolean", "default": true, "description": "Immediately probe the peer after registration (default true)."}
        },
        "required": ["name", "url"],
        "additionalProperties": false
    })
}

pub fn cluster_node_add(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: NodeAddArgs = args(a)?;
    if let Some(ref ca) = a.ca_cert_path {
        let t = ca.trim();
        if !t.is_empty() {
            let p = crate::registry::expand_home(t);
            if let Some(principal) = crate::auth::current_principal() {
                principal.paths.check_read(&p, &ctx.root)?;
            }
        }
    }
    let cfg = ctx.cluster.upsert_peer_with_pubkey(&a.name, &a.url, a.token, a.tags, a.insecure_tls, a.ca_cert_path, a.expected_pubkey)?;
    let snapshot = if a.probe {
        let snap = crate::cluster::ClusterManager::probe_peer(&cfg);
        let (local_id, _, _) = ctx.cluster.local_identity();
        if snap.remote_node_id.as_deref() == Some(local_id.as_str()) {
            let _ = ctx.cluster.remove_peer(&cfg.id);
            return Err(bad("cannot register local node as its own cluster peer"));
        }
        Some(snap)
    } else {
        None
    };
    Ok(ctx.finish(
        "cluster_node_add",
        json!({
            "peer": {
                "id": cfg.id,
                "name": cfg.name,
                "url": cfg.url,
                "tags": cfg.tags,
                "has_token": cfg.token.as_ref().map(|t| !t.is_empty()).unwrap_or(false),
                "insecure_tls": cfg.insecure_tls,
                "ca_cert_path": cfg.ca_cert_path,
                "expected_pubkey": cfg.expected_pubkey,
            },
            "snapshot": snapshot,
        }),
        &[],
    ))
}

// ---- cluster_node_remove -------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct NodeRemoveArgs {
    node: String,
}

pub fn cluster_node_remove_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "node": {"type": "string", "description": "Peer node id or name to remove from the cluster mesh."}
        },
        "required": ["node"],
        "additionalProperties": false
    })
}

pub fn cluster_node_remove(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: NodeRemoveArgs = args(a)?;
    let removed = ctx.cluster.remove_peer(&a.node)?;
    Ok(ctx.finish("cluster_node_remove", json!({"node": a.node, "removed": removed}), &[]))
}

// ---- cluster_dispatch ----------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct DispatchArgs {
    #[serde(default = "default_auto")]
    node: String,
    op: String,
    #[serde(default)]
    arguments: Value,
    #[serde(default = "default_timeout")]
    timeout_s: u64,
    #[serde(default)]
    attest: bool,
}

fn default_auto() -> String {
    "auto".into()
}
fn default_timeout() -> u64 {
    120
}

pub fn cluster_dispatch_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "node": {"type": "string", "default": "auto", "description": "Target node name/id, 'local', or 'auto' (picks the online node with the requested model and most free memory)."},
            "op": {"type": "string", "description": "Operation name to execute on the chosen node."},
            "arguments": {"type": "object", "description": "Arguments JSON object forwarded to the operation."},
            "timeout_s": {"type": "integer", "minimum": 1, "maximum": 3600, "default": 120, "description": "Remote HTTP timeout in seconds (default 120)."},
            "attest": {"type": "boolean", "default": false, "description": "Attach an Ed25519 cryptographic attestation signed by the persistent node key over `{op, node, arguments_sha256, result_sha256, nonce}`."}
        },
        "required": ["op"],
        "additionalProperties": false
    })
}

pub fn cluster_dispatch(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: DispatchArgs = args(a)?;
    let arguments = if a.arguments.is_null() { json!({}) } else { a.arguments };
    if !arguments.is_object() {
        return Err(bad("arguments must be a JSON object"));
    }
    let Some(arc_ctx) = ctx.self_arc() else {
        return Err(bad("cluster_dispatch requires a live context handle"));
    };
    let caller = current_caller();
    let (resolved_node, result) = ctx.cluster.dispatch(
        &arc_ctx,
        &caller,
        &a.node,
        &a.op,
        arguments.clone(),
        a.timeout_s.clamp(1, 3600),
    )?;
    let attestation = if a.attest {
        Some(
            ctx.cluster
                .sign_dispatch_attestation(&a.op, &resolved_node, &arguments, &result)?,
        )
    } else {
        None
    };
    Ok(ctx.finish(
        "cluster_dispatch",
        json!({
            "requested_node": a.node,
            "node": resolved_node,
            "op": a.op,
            "result": result,
            "attestation": attestation,
        }),
        &[],
    ))
}

// ---- cluster_broadcast ---------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct BroadcastArgs {
    op: String,
    #[serde(default)]
    arguments: Value,
    #[serde(default)]
    nodes: Option<Vec<String>>,
    #[serde(default = "default_timeout")]
    timeout_s: u64,
}

pub fn cluster_broadcast_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "op": {"type": "string", "description": "Operation to fan out in parallel across cluster nodes."},
            "arguments": {"type": "object", "description": "Arguments JSON object sent to every targeted node."},
            "nodes": {"type": "array", "items": {"type": "string"}, "description": "Explicit node names/ids (default: all online nodes including local)."},
            "timeout_s": {"type": "integer", "minimum": 1, "maximum": 3600, "default": 120, "description": "Per-node HTTP timeout in seconds (default 120)."}
        },
        "required": ["op"],
        "additionalProperties": false
    })
}

pub fn cluster_broadcast(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: BroadcastArgs = args(a)?;
    let arguments = if a.arguments.is_null() { json!({}) } else { a.arguments };
    if !arguments.is_object() {
        return Err(bad("arguments must be a JSON object"));
    }
    let Some(arc_ctx) = ctx.self_arc() else {
        return Err(bad("cluster_broadcast requires a live context handle"));
    };
    let caller = current_caller();
    let results = ctx.cluster.broadcast(
        &arc_ctx,
        &caller,
        a.nodes,
        &a.op,
        arguments,
        a.timeout_s.clamp(1, 3600),
    )?;
    let ok_count = results.iter().filter(|r| r.get("ok").and_then(|x| x.as_bool()) == Some(true)).count();
    Ok(ctx.finish(
        "cluster_broadcast",
        json!({
            "op": a.op,
            "total": results.len(),
            "succeeded": ok_count,
            "failed": results.len().saturating_sub(ok_count),
            "results": results,
        }),
        &[],
    ))
}
