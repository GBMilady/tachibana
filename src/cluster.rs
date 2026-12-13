//! Multi-node Tachibana Cluster Mesh: peer discovery, health/resource/model aggregation,
//! targeted or `"auto"` least-loaded op dispatch, and parallel multi-node broadcast sweeps.
//!
//! Each `tachibana serve` instance carries a `ClusterManager` on its `Ctx`. Peer bearer
//! tokens are stored in memory (and optionally `cluster.json`, mode `0600`) and are never
//! echoed back in API responses.

use crate::bus::Caller;
use crate::ops::{self, Ctx};
use anyhow::{anyhow, Context, Result};
use chrono::Utc;
use reqwest::blocking::Client as HttpClient;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Persisted peer specification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PeerConfig {
    pub id: String,
    pub name: String,
    pub url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub insecure_tls: bool,
}

/// Live health and resource snapshot for a node (local or remote peer).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeSnapshot {
    pub id: String,
    pub name: String,
    pub url: String,
    pub is_local: bool,
    pub tags: Vec<String>,
    pub status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latency_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_seen_utc: Option<String>,
    #[serde(default)]
    pub models: Vec<String>,
    #[serde(default)]
    pub loaded_models: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub available_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cores: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    #[serde(default)]
    pub has_token: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct PersistedCluster {
    #[serde(default = "default_schema")]
    schema: String,
    #[serde(default)]
    node_name: Option<String>,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default)]
    peers: Vec<PeerConfig>,
}

fn default_schema() -> String {
    "tachibana/cluster/v1".into()
}

struct PeerState {
    config: PeerConfig,
    last: Option<NodeSnapshot>,
}

struct State {
    node_id: String,
    node_name: String,
    public_url: String,
    tags: Vec<String>,
    store_path: Option<PathBuf>,
    peers: Vec<PeerState>,
}

pub struct ClusterManager {
    state: Mutex<State>,
}

impl Default for ClusterManager {
    fn default() -> Self {
        let host = hostname_guess();
        Self {
            state: Mutex::new(State {
                node_id: format!("node-{}", &uuid::Uuid::new_v4().simple().to_string()[..8]),
                node_name: host,
                public_url: "local".into(),
                tags: Vec::new(),
                store_path: None,
                peers: Vec::new(),
            }),
        }
    }
}

fn hostname_guess() -> String {
    std::env::var("HOSTNAME")
        .or_else(|_| std::env::var("COMPUTERNAME"))
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "local".into())
}

fn now_utc() -> String {
    Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true)
}

fn normalize_url(url: &str) -> Result<String> {
    let trimmed = url.trim().trim_end_matches('/');
    if !(trimmed.starts_with("http://") || trimmed.starts_with("https://")) {
        return Err(ops::bad("peer url must start with http:// or https://"));
    }
    Ok(trimmed.to_string())
}

/// Joins tag lists into one: trimmed, empty entries dropped, first occurrence kept, order
/// preserved. Used for repeated `--node-tag` flags and for folding the tags a peer
/// advertises into the ones configured for it locally.
pub fn merge_tags<I, S>(tags: I) -> Vec<String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    const MAX_TAGS: usize = 32;
    const MAX_TAG_LEN: usize = 64;
    let mut out: Vec<String> = Vec::new();
    for tag in tags {
        if out.len() >= MAX_TAGS {
            break;
        }
        let tag = tag.as_ref().trim();
        if !tag.is_empty() && tag.len() <= MAX_TAG_LEN && !tag.chars().any(char::is_control) && !out.iter().any(|t| t == tag) {
            out.push(tag.to_string());
        }
    }
    out
}

/// The `node.tags` a peer advertises in its public `/api/v1/info` document.
fn advertised_tags(info: &Value) -> Vec<String> {
    info.get("node")
        .and_then(|n| n.get("tags"))
        .and_then(|t| t.as_array())
        .map(|arr| arr.iter().filter_map(|t| t.as_str().map(str::to_string)).collect())
        .unwrap_or_default()
}

fn http_client(insecure_tls: bool, timeout_secs: u64) -> Result<HttpClient> {
    HttpClient::builder()
        .timeout(Duration::from_secs(timeout_secs))
        .danger_accept_invalid_certs(insecure_tls)
        .build()
        .map_err(|e| anyhow!("building HTTP client: {e}"))
}

impl ClusterManager {
    pub fn configure(
        &self,
        node_name: Option<String>,
        public_url: Option<String>,
        tags: Vec<String>,
        store_path: Option<PathBuf>,
    ) -> Result<()> {
        let tags = merge_tags(tags);
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(name) = node_name.filter(|s| !s.trim().is_empty()) {
            st.node_name = name;
        }
        if let Some(u) = public_url.filter(|s| !s.trim().is_empty()) {
            st.public_url = u;
        }
        if !tags.is_empty() {
            st.tags = tags;
        }
        st.store_path = store_path.clone();
        if let Some(path) = store_path {
            if path.exists() {
                let raw = std::fs::read_to_string(&path)
                    .with_context(|| format!("reading cluster store {}", path.display()))?;
                let parsed: PersistedCluster = serde_json::from_str(&raw)
                    .with_context(|| format!("parsing cluster store {}", path.display()))?;
                if st.node_name == "local" {
                    if let Some(n) = parsed.node_name {
                        st.node_name = n;
                    }
                }
                if st.tags.is_empty() && !parsed.tags.is_empty() {
                    st.tags = merge_tags(parsed.tags);
                }
                for peer in parsed.peers {
                    if !st.peers.iter().any(|p| p.config.id == peer.id || p.config.name == peer.name) {
                        st.peers.push(PeerState { config: peer, last: None });
                    }
                }
            }
        }
        Ok(())
    }

    pub fn local_identity(&self) -> (String, String, Vec<String>) {
        let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        (st.node_id.clone(), st.node_name.clone(), st.tags.clone())
    }

    fn save_locked(st: &State) -> Result<()> {
        let Some(path) = &st.store_path else { return Ok(()) };
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let persisted = PersistedCluster {
            schema: default_schema(),
            node_name: Some(st.node_name.clone()),
            tags: st.tags.clone(),
            peers: st.peers.iter().map(|p| p.config.clone()).collect(),
        };
        ops::write_atomic(path, &serde_json::to_vec_pretty(&persisted)?)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
        }
        Ok(())
    }

    /// Registers or updates a peer node in the cluster mesh.
    pub fn upsert_peer(
        &self,
        name: &str,
        url: &str,
        token: Option<String>,
        tags: Vec<String>,
        insecure_tls: bool,
    ) -> Result<PeerConfig> {
        let name = name.trim();
        if name.is_empty() || name.len() > 64 {
            return Err(ops::bad("peer name must be 1..=64 characters"));
        }
        let url = normalize_url(url)?;
        let tags = merge_tags(tags);
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let cfg = if let Some(existing) = st.peers.iter_mut().find(|p| p.config.name == name || p.config.id == name) {
            existing.config.url = url;
            if token.is_some() {
                existing.config.token = token;
            }
            existing.config.tags = tags;
            existing.config.insecure_tls = insecure_tls;
            existing.last = None;
            existing.config.clone()
        } else {
            let id = format!("peer-{}", &uuid::Uuid::new_v4().simple().to_string()[..8]);
            let cfg = PeerConfig {
                id,
                name: name.to_string(),
                url,
                token,
                tags,
                insecure_tls,
            };
            st.peers.push(PeerState { config: cfg.clone(), last: None });
            cfg
        };
        Self::save_locked(&st)?;
        Ok(cfg)
    }

    /// CLI startup helper (`serve --peer NAME=URL`): registers a new peer or updates its URL/token
    /// without clobbering existing stored `tags` or `insecure_tls` settings.
    pub fn upsert_peer_from_cli(&self, name: &str, url: &str, token: Option<String>) -> Result<PeerConfig> {
        let name = name.trim();
        if name.is_empty() || name.len() > 64 {
            return Err(ops::bad("peer name must be 1..=64 characters"));
        }
        let url = normalize_url(url)?;
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let cfg = if let Some(existing) = st.peers.iter_mut().find(|p| p.config.name == name || p.config.id == name) {
            existing.config.url = url;
            if token.is_some() {
                existing.config.token = token;
            }
            existing.last = None;
            existing.config.clone()
        } else {
            let id = format!("peer-{}", &uuid::Uuid::new_v4().simple().to_string()[..8]);
            let cfg = PeerConfig {
                id,
                name: name.to_string(),
                url,
                token,
                tags: Vec::new(),
                insecure_tls: false,
            };
            st.peers.push(PeerState { config: cfg.clone(), last: None });
            cfg
        };
        Self::save_locked(&st)?;
        Ok(cfg)
    }

    pub fn remove_peer(&self, id_or_name: &str) -> Result<bool> {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let before = st.peers.len();
        st.peers.retain(|p| p.config.id != id_or_name && p.config.name != id_or_name);
        let removed = st.peers.len() != before;
        if removed {
            Self::save_locked(&st)?;
        }
        Ok(removed)
    }

    pub fn find_peer(&self, id_or_name: &str) -> Option<PeerConfig> {
        let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        st.peers
            .iter()
            .find(|p| p.config.id == id_or_name || p.config.name == id_or_name)
            .map(|p| p.config.clone())
    }

    pub fn is_local_name(&self, name: &str) -> bool {
        let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        name == "local" || name == st.node_id || name == st.node_name
    }

    /// Snapshot of this local node directly from `Ctx`.
    pub fn local_snapshot(&self, ctx: &Ctx) -> NodeSnapshot {
        let (id, name, tags, url) = {
            let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            (st.node_id.clone(), st.node_name.clone(), st.tags.clone(), st.public_url.clone())
        };
        let status = ctx.governor.status();
        let models = ctx.entries().into_iter().filter(|e| e.runnable()).map(|e| e.id).collect();
        let loaded_models = ctx
            .loaded()
            .into_iter()
            .filter_map(|v| v.get("id").and_then(|x| x.as_str()).map(str::to_string))
            .collect();
        NodeSnapshot {
            id,
            name,
            url,
            is_local: true,
            tags,
            status: "online".into(),
            latency_ms: Some(0),
            last_seen_utc: Some(now_utc()),
            models,
            loaded_models,
            total_bytes: status.system.total_bytes,
            available_bytes: status.system.available_bytes,
            cores: status.system.cores,
            version: Some(ops::TOOL_VERSION.to_string()),
            has_token: false,
            error: None,
        }
    }

    /// Probes one remote peer for its info, models, and resource headroom. The snapshot's
    /// tags are the locally configured ones followed by any the peer advertises itself;
    /// the advertised ones are never written back to the peer's stored configuration.
    pub fn probe_peer(peer: &PeerConfig) -> NodeSnapshot {
        let t0 = Instant::now();
        let mut snap = NodeSnapshot {
            id: peer.id.clone(),
            name: peer.name.clone(),
            url: peer.url.clone(),
            is_local: false,
            tags: peer.tags.clone(),
            status: "offline".into(),
            latency_ms: None,
            last_seen_utc: None,
            models: Vec::new(),
            loaded_models: Vec::new(),
            total_bytes: None,
            available_bytes: None,
            cores: None,
            version: None,
            has_token: peer.token.as_ref().map(|t| !t.is_empty()).unwrap_or(false),
            error: None,
        };
        let client = match http_client(peer.insecure_tls, 6) {
            Ok(c) => c,
            Err(e) => {
                snap.error = Some(format!("{e:#}"));
                return snap;
            }
        };

        // 1. Public server info check
        let info_url = format!("{}/api/v1/info", peer.url);
        match client.get(&info_url).send() {
            Ok(resp) if resp.status().is_success() => {
                if let Ok(v) = resp.json::<Value>() {
                    snap.version = v.get("version").and_then(|x| x.as_str()).map(str::to_string);
                    snap.tags = merge_tags(peer.tags.iter().cloned().chain(advertised_tags(&v)));
                }
            }
            Ok(resp) => {
                snap.error = Some(format!("HTTP {} from /api/v1/info", resp.status()));
                return snap;
            }
            Err(e) => {
                snap.error = Some(format!("{e}"));
                return snap;
            }
        }

        // 2. Authenticated models + resources queries
        match Self::remote_call_with_client(&client, peer, "models", json!({})) {
            Ok(v) => {
                snap.models = v
                    .get("models")
                    .and_then(|m| m.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter(|m| m.get("support").and_then(|s| s.get("status")).and_then(|s| s.as_str()) != Some("unsupported"))
                            .filter_map(|m| m.get("id").and_then(|x| x.as_str()).map(str::to_string))
                            .collect()
                    })
                    .unwrap_or_default();
            }
            Err(e) => {
                snap.status = "degraded".into();
                snap.error = Some(format!("models probe failed: {e:#}"));
            }
        }

        if let Ok(v) = Self::remote_call_with_client(&client, peer, "resources", json!({})) {
            let sys = &v["status"]["system"];
            snap.total_bytes = sys.get("total_bytes").and_then(|x| x.as_u64());
            snap.available_bytes = sys.get("available_bytes").and_then(|x| x.as_u64());
            snap.cores = sys.get("cores").and_then(|x| x.as_u64()).map(|n| n as usize);
            snap.loaded_models = v
                .get("models_loaded")
                .and_then(|m| m.as_array())
                .map(|arr| arr.iter().filter_map(|m| m.get("id").and_then(|x| x.as_str()).map(str::to_string)).collect())
                .unwrap_or_default();
        }

        if snap.error.is_none() {
            snap.status = "online".into();
        }
        snap.latency_ms = Some(t0.elapsed().as_millis() as u64);
        snap.last_seen_utc = Some(now_utc());
        snap
    }

    fn remote_call_with_client(
        client: &HttpClient,
        peer: &PeerConfig,
        op: &str,
        arguments: Value,
    ) -> Result<Value> {
        let url = format!("{}/api/v1/call", peer.url);
        let mut req = client
            .post(&url)
            .header("Content-Type", "application/json")
            .header("X-Tachibana-Client", "cluster-mesh")
            .json(&json!({"op": op, "arguments": arguments}));
        if let Some(tok) = &peer.token {
            req = req.header("Authorization", format!("Bearer {tok}"));
        }
        let resp = req.send().with_context(|| format!("calling {op} on peer {}", peer.name))?;
        let status = resp.status();
        let body: Value = resp
            .json()
            .with_context(|| format!("decoding response from peer {} (HTTP {status})", peer.name))?;
        if !status.is_success() {
            let msg = body
                .get("error")
                .and_then(|e| e.get("message").or(Some(e)))
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .unwrap_or_else(|| format!("HTTP {status}"));
            return Err(anyhow!("peer {} refused {op}: {msg}", peer.name));
        }
        if body.get("ok").and_then(|v| v.as_bool()) == Some(true) {
            Ok(body["result"].clone())
        } else {
            let msg = body
                .get("error")
                .and_then(|e| e.get("message"))
                .and_then(|m| m.as_str())
                .unwrap_or("remote op failed");
            Err(anyhow!("peer {} error in {op}: {msg}", peer.name))
        }
    }

    pub fn call_peer(&self, peer: &PeerConfig, op: &str, arguments: Value, timeout_secs: u64) -> Result<Value> {
        let client = http_client(peer.insecure_tls, timeout_secs)?;
        Self::remote_call_with_client(&client, peer, op, arguments)
    }

    /// Lists all cluster nodes (local first, then peers). If `refresh` is true, probes every
    /// peer concurrently and caches the latest snapshots.
    pub fn list_nodes(&self, ctx: &Ctx, refresh: bool) -> Vec<NodeSnapshot> {
        let local = self.local_snapshot(ctx);
        let configs: Vec<PeerConfig> = {
            let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if !refresh {
                let mut out = vec![local];
                for p in &st.peers {
                    if let Some(last) = &p.last {
                        out.push(last.clone());
                    } else {
                        out.push(NodeSnapshot {
                            id: p.config.id.clone(),
                            name: p.config.name.clone(),
                            url: p.config.url.clone(),
                            is_local: false,
                            tags: p.config.tags.clone(),
                            status: "unknown".into(),
                            latency_ms: None,
                            last_seen_utc: None,
                            models: Vec::new(),
                            loaded_models: Vec::new(),
                            total_bytes: None,
                            available_bytes: None,
                            cores: None,
                            version: None,
                            has_token: p.config.token.as_ref().map(|t| !t.is_empty()).unwrap_or(false),
                            error: None,
                        });
                    }
                }
                return out;
            }
            st.peers.iter().map(|p| p.config.clone()).collect()
        };

        let handles: Vec<_> = configs
            .into_iter()
            .map(|cfg| std::thread::spawn(move || Self::probe_peer(&cfg)))
            .collect();
        let mut probed = Vec::with_capacity(handles.len());
        for h in handles {
            if let Ok(snap) = h.join() {
                probed.push(snap);
            }
        }
        {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            for snap in &probed {
                if let Some(p) = st.peers.iter_mut().find(|p| p.config.id == snap.id) {
                    p.last = Some(snap.clone());
                }
            }
        }
        let mut out = vec![local];
        out.extend(probed);
        out
    }

    /// Authorizes, executes, meters, and audits a remote peer call on behalf of `caller`.
    /// Never forwards to a peer without first enforcing local RBAC, allow/deny lists,
    /// path sandbox, and execution budget on BOTH `cluster_dispatch` and the inner `op`.
    fn dispatch_remote(
        &self,
        ctx: &Arc<Ctx>,
        caller: &Caller,
        peer: &PeerConfig,
        op: &str,
        arguments: Value,
        timeout_secs: u64,
    ) -> Result<(String, Value)> {
        if let Err(reason) = caller.principal.can_call("cluster_dispatch") {
            let err = crate::ops::forbidden(format!("remote dispatch denied: {reason}"));
            ctx.auth.record_audit(
                &caller.principal,
                caller.origin,
                op,
                false,
                Some(format!("{err:#}")),
                Some(0),
                Some(peer.name.clone()),
            );
            return Err(err);
        }
        let def = ops::find_op(op).ok_or_else(|| {
            let err = crate::ops::forbidden(format!(
                "operation '{op}' is not registered in the local RBAC policy and cannot be dispatched"
            ));
            ctx.auth.record_audit(
                &caller.principal,
                caller.origin,
                op,
                false,
                Some(format!("{err:#}")),
                Some(0),
                Some(peer.name.clone()),
            );
            err
        })?;
        if let Err(e) = ctx.auth.authorize_call(&caller.principal, def, &arguments, &ctx.root) {
            ctx.auth.record_audit(
                &caller.principal,
                caller.origin,
                op,
                false,
                Some(format!("{e:#}")),
                Some(0),
                Some(peer.name.clone()),
            );
            return Err(e);
        }
        let t0 = Instant::now();
        let res = self.call_peer(peer, op, arguments, timeout_secs);
        let dur_ms = t0.elapsed().as_millis() as u64;
        ctx.auth.record_wall_ms(&caller.principal, dur_ms);
        ctx.auth.record_audit(
            &caller.principal,
            caller.origin,
            op,
            res.is_ok(),
            res.as_ref().err().map(|e| format!("{e:#}")),
            Some(dur_ms),
            Some(peer.name.clone()),
        );
        Ok((peer.name.clone(), res?))
    }

    /// Dispatches an op to a named node (`"local"`, peer id/name) or `"auto"` (selects the
    /// online node that holds the requested model with the largest available memory).
    pub fn dispatch(
        &self,
        ctx: &Arc<Ctx>,
        caller: &Caller,
        target: &str,
        op: &str,
        arguments: Value,
        timeout_secs: u64,
    ) -> Result<(String, Value)> {
        let target = target.trim();
        if target.is_empty() || self.is_local_name(target) {
            let call_id = ctx.bus.new_call_id(&caller.client);
            let res = ctx.call(caller, &call_id, op, arguments)?;
            let (_, name, _) = self.local_identity();
            return Ok((name, res));
        }
        if target == "auto" {
            let want_model = arguments
                .get("model")
                .and_then(|v| v.as_str())
                .map(str::to_string);
            let nodes = self.list_nodes(ctx, true);
            let best = nodes
                .iter()
                .filter(|n| n.status == "online")
                .filter(|n| match &want_model {
                    Some(m) => n.models.iter().any(|x| x == m) || n.loaded_models.iter().any(|x| x == m),
                    None => true,
                })
                .max_by_key(|n| {
                    let already_loaded = want_model
                        .as_ref()
                        .map(|m| u64::from(n.loaded_models.iter().any(|x| x == m)))
                        .unwrap_or(0);
                    (already_loaded, n.available_bytes.unwrap_or(0))
                });
            let chosen = best.ok_or_else(|| {
                anyhow!(
                    "cluster auto-placement found no online node{}",
                    want_model.map(|m| format!(" with model {m:?}")).unwrap_or_default()
                )
            })?;
            if chosen.is_local {
                let call_id = ctx.bus.new_call_id(&caller.client);
                let res = ctx.call(caller, &call_id, op, arguments)?;
                return Ok((chosen.name.clone(), res));
            }
            let peer = self
                .find_peer(&chosen.id)
                .ok_or_else(|| anyhow!("selected peer {} disappeared", chosen.name))?;
            return self.dispatch_remote(ctx, caller, &peer, op, arguments, timeout_secs);
        }

        let peer = self
            .find_peer(target)
            .ok_or_else(|| ops::bad(format!("unknown cluster node {target:?}")))?;
        self.dispatch_remote(ctx, caller, &peer, op, arguments, timeout_secs)
    }

    /// Fans out an operation across the specified nodes (or all online nodes when empty) in
    /// parallel and returns per-node results with latency.
    pub fn broadcast(
        &self,
        ctx: &Arc<Ctx>,
        caller: &Caller,
        nodes: Option<Vec<String>>,
        op: &str,
        arguments: Value,
        timeout_secs: u64,
    ) -> Result<Vec<Value>> {
        let targets: Vec<String> = match nodes {
            Some(list) if !list.is_empty() => list,
            _ => self
                .list_nodes(ctx, true)
                .into_iter()
                .filter(|n| n.status == "online")
                .map(|n| if n.is_local { "local".into() } else { n.name })
                .collect(),
        };
        let handles: Vec<_> = targets
            .into_iter()
            .map(|node_name| {
                let ctx = ctx.clone();
                let caller = caller.clone();
                let op = op.to_string();
                let args = arguments.clone();
                std::thread::spawn(move || {
                    let t0 = Instant::now();
                    match ctx.cluster.dispatch(&ctx, &caller, &node_name, &op, args, timeout_secs) {
                        Ok((resolved, result)) => json!({
                            "node": resolved,
                            "ok": true,
                            "latency_ms": t0.elapsed().as_millis() as u64,
                            "result": result,
                        }),
                        Err(e) => json!({
                            "node": node_name,
                            "ok": false,
                            "latency_ms": t0.elapsed().as_millis() as u64,
                            "error": format!("{e:#}"),
                        }),
                    }
                })
            })
            .collect();
        let mut results = Vec::with_capacity(handles.len());
        for h in handles {
            if let Ok(v) = h.join() {
                results.push(v);
            }
        }
        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_tags_keeps_first_occurrence_in_order() {
        assert_eq!(merge_tags(["x86_64", "cuda", "l4"]), ["x86_64", "cuda", "l4"]);
        assert_eq!(merge_tags(["cuda", " l4 ", "cuda", "", "  ", "l4", "x86_64"]), ["cuda", "l4", "x86_64"]);
        assert!(merge_tags(Vec::<String>::new()).is_empty());
    }

    #[test]
    fn advertised_tags_reads_node_tags_and_tolerates_other_shapes() {
        let info = json!({"version": "1", "node": {"id": "n", "name": "b", "tags": ["cuda", 7, "l4"]}});
        assert_eq!(advertised_tags(&info), ["cuda", "l4"]);
        assert!(advertised_tags(&json!({"version": "1"})).is_empty());
        assert!(advertised_tags(&json!({"node": {"tags": "cuda"}})).is_empty());
    }

    #[test]
    fn configure_deduplicates_local_tags() {
        let mgr = ClusterManager::default();
        mgr.configure(None, None, vec!["arm64".into(), "metal".into(), "arm64".into()], None).unwrap();
        assert_eq!(mgr.local_identity().2, ["arm64", "metal"]);
    }
}
