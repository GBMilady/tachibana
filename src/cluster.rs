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
use std::cell::RefCell;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub const MAX_CLUSTER_HOPS: u8 = 4;

#[derive(Clone, Default)]
struct ClusterHopCtx {
    hop: u8,
    visited: Vec<String>,
}

thread_local! {
    static HOP_CTX: RefCell<ClusterHopCtx> = const {
        RefCell::new(ClusterHopCtx { hop: 0, visited: Vec::new() })
    };
}

struct HopGuard {
    prev: ClusterHopCtx,
}

impl Drop for HopGuard {
    fn drop(&mut self) {
        HOP_CTX.with(|c| {
            *c.borrow_mut() = std::mem::take(&mut self.prev);
        });
    }
}

pub fn with_hop_guard<F, R>(hop: u8, visited: Vec<String>, f: F) -> R
where
    F: FnOnce() -> R,
{
    let prev = HOP_CTX.with(|c| {
        std::mem::replace(&mut *c.borrow_mut(), ClusterHopCtx { hop, visited })
    });
    let _guard = HopGuard { prev };
    f()
}

pub fn current_hop_ctx() -> (u8, Vec<String>) {
    HOP_CTX.with(|c| {
        let r = c.borrow();
        (r.hop, r.visited.clone())
    })
}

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
    /// Optional path to a PEM CA certificate bundle trusted for this peer (in addition to
    /// bundled Mozilla WebPKI roots), avoiding `insecure_tls: true` on private CAs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ca_cert_path: Option<String>,
    /// Optional pinned 64-char lowercase hex Ed25519 public key expected from this peer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_pubkey: Option<String>,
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
    pub remote_node_id: Option<String>,
    /// Hex Ed25519 public key advertised by this node (persistent when configured with a store).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pubkey: Option<String>,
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
    node_key: Option<crate::eval::provenance::SigningKey>,
    peers: Vec<PeerState>,
}

pub struct ClusterManager {
    state: Mutex<State>,
}

impl Default for ClusterManager {
    fn default() -> Self {
        let host = hostname_guess();
        let node_key = crate::eval::provenance::SigningKey::generate().ok();
        let node_id = node_key
            .as_ref()
            .map(|k| format!("node-{}", &k.identity_id()[..12]))
            .unwrap_or_else(|| format!("node-{}", &uuid::Uuid::new_v4().simple().to_string()[..8]));
        Self {
            state: Mutex::new(State {
                node_id,
                node_name: host,
                public_url: "local".into(),
                tags: Vec::new(),
                store_path: None,
                node_key,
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

fn parse_scheme_host_port(url: &str) -> Option<(&'static str, String, u16)> {
    let trimmed = url.trim();
    let (scheme_raw, rest) = trimmed.split_once("://")?;
    let (scheme, default_port) = match scheme_raw.to_ascii_lowercase().as_str() {
        "http" => ("http", 80u16),
        "https" => ("https", 443u16),
        _ => return None,
    };
    let authority = rest.split(['/', '?', '#']).next()?;
    let host_port = authority.rsplit_once('@').map(|(_, hp)| hp).unwrap_or(authority);
    if host_port.is_empty() {
        return None;
    }
    let (host, port) = if let Some(after_open) = host_port.strip_prefix('[') {
        let close = after_open.find(']')?;
        let host = &after_open[..close];
        let tail = &after_open[close + 1..];
        let port = if tail.is_empty() {
            default_port
        } else if let Some(p) = tail.strip_prefix(':') {
            p.parse::<u16>().ok()?
        } else {
            return None;
        };
        (host, port)
    } else if let Some((h, p)) = host_port.rsplit_once(':') {
        if h.contains(':') {
            (host_port, default_port)
        } else {
            let port = p.parse::<u16>().ok()?;
            (h, port)
        }
    } else {
        (host_port, default_port)
    };
    let canon_host = host.trim_end_matches('.').to_ascii_lowercase();
    if canon_host.is_empty() {
        return None;
    }
    Some((scheme, canon_host, port))
}

fn is_loopback_host(host: &str) -> bool {
    if host == "localhost" || host.ends_with(".localhost") {
        return true;
    }
    if let Ok(ip) = host.parse::<std::net::IpAddr>() {
        return match ip {
            std::net::IpAddr::V4(v4) => v4.is_loopback(),
            std::net::IpAddr::V6(v6) => {
                v6.is_loopback() || v6.to_ipv4_mapped().map(|v4| v4.is_loopback()).unwrap_or(false)
            }
        };
    }
    false
}

fn is_wildcard_bind_host(host: &str) -> bool {
    host.parse::<std::net::IpAddr>()
        .map(|ip| ip.is_unspecified())
        .unwrap_or(false)
}

fn is_local_self_url(candidate: &str, local_url: &str) -> bool {
    let Some((c_scheme, c_host, c_port)) = parse_scheme_host_port(candidate) else {
        return false;
    };
    let Some((l_scheme, l_host, l_port)) = parse_scheme_host_port(local_url) else {
        return false;
    };
    if c_scheme != l_scheme || l_port == 0 || c_port != l_port {
        return false;
    }
    c_host == l_host
        || (is_loopback_host(&c_host) && (is_loopback_host(&l_host) || is_wildcard_bind_host(&l_host)))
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

fn http_client(insecure_tls: bool, ca_cert_path: Option<&str>, timeout_secs: u64) -> Result<HttpClient> {
    let mut builder = HttpClient::builder()
        .timeout(Duration::from_secs(timeout_secs))
        .danger_accept_invalid_certs(insecure_tls);
    if let Some(raw_path) = ca_cert_path.map(str::trim).filter(|s| !s.is_empty()) {
        let path = crate::registry::expand_home(raw_path);
        let pem = std::fs::read(&path)
            .with_context(|| format!("reading peer CA bundle {}", path.display()))?;
        let certs = reqwest::Certificate::from_pem_bundle(&pem)
            .with_context(|| format!("parsing PEM certificates in {}", path.display()))?;
        if certs.is_empty() {
            return Err(anyhow!("peer CA bundle {} contained no certificates", path.display()));
        }
        for cert in certs {
            builder = builder.add_root_certificate(cert);
        }
    }
    builder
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
            // Persist Ed25519 node identity alongside the cluster store so node_id & pubkey
            // survive process restarts without regenerating ephemeral UUIDs.
            let id_dir = path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .map(|p| p.join("node_identity"))
                .unwrap_or_else(|| PathBuf::from("node_identity"));
            let key = crate::eval::provenance::SigningKey::load_from_store(&id_dir)
                .or_else(|_| crate::eval::provenance::SigningKey::generate_in_store(&id_dir, false))
                .with_context(|| format!("initializing persistent node Ed25519 identity in {}", id_dir.display()))?;
            st.node_id = format!("node-{}", &key.identity_id()[..12]);
            st.node_key = Some(key);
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

    /// 64-char lowercase hex Ed25519 public key of this node, if initialized.
    pub fn local_pubkey(&self) -> Option<String> {
        let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        st.node_key.as_ref().map(|k| hex::encode(k.pubkey_bytes()))
    }

    /// Signs a cryptographic dispatch attestation over `{op, node, arguments_sha256, result_sha256, nonce}`
    /// using this node's Ed25519 identity key.
    pub fn sign_dispatch_attestation(
        &self,
        op: &str,
        resolved_node: &str,
        arguments: &Value,
        result: &Value,
    ) -> Result<Value> {
        let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let key = st
            .node_key
            .as_ref()
            .ok_or_else(|| anyhow!("local node Ed25519 identity key is unavailable"))?;
        let args_canon = crate::eval::provenance::canonical_json_bytes(arguments)?;
        let res_canon = crate::eval::provenance::canonical_json_bytes(result)?;
        let args_sha = crate::hash::sha256_hex(&args_canon);
        let res_sha = crate::hash::sha256_hex(&res_canon);
        let nonce = uuid::Uuid::new_v4().simple().to_string();
        let issued_utc = now_utc();
        let pubkey_hex = hex::encode(key.pubkey_bytes());
        let payload = json!({
            "schema": "tachibana/dispatch-attestation/v1",
            "signer_node_id": st.node_id,
            "signer_pubkey": pubkey_hex,
            "node": resolved_node,
            "op": op,
            "arguments_sha256": args_sha,
            "result_sha256": res_sha,
            "nonce": nonce,
            "issued_utc": issued_utc,
        });
        let payload_bytes = crate::eval::provenance::canonical_json_bytes(&payload)?;
        let mut msg = b"tachibana:dispatch:v1:".to_vec();
        msg.extend_from_slice(&payload_bytes);
        let sig = key.sign_bytes(&msg);
        Ok(json!({
            "schema": "tachibana/dispatch-attestation/v1",
            "signer_node_id": st.node_id,
            "signer_pubkey": pubkey_hex,
            "node": resolved_node,
            "op": op,
            "arguments_sha256": args_sha,
            "result_sha256": res_sha,
            "nonce": nonce,
            "issued_utc": issued_utc,
            "signature_hex": hex::encode(sig),
        }))
    }

    pub fn set_local_url(&self, url: &str) {
        let cleaned = url.trim().trim_end_matches('/').to_string();
        if cleaned.is_empty() {
            return;
        }
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        st.public_url = cleaned;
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

    /// Registers or updates a peer node in the cluster mesh (default TLS roots, no pinned pubkey).
    pub fn upsert_peer(
        &self,
        name: &str,
        url: &str,
        token: Option<String>,
        tags: Vec<String>,
        insecure_tls: bool,
    ) -> Result<PeerConfig> {
        self.upsert_peer_with_pubkey(name, url, token, tags, insecure_tls, None, None)
    }

    /// Registers or updates a peer node in the cluster mesh with an optional pinned Ed25519 pubkey.
    #[allow(clippy::too_many_arguments)]
    pub fn upsert_peer_with_pubkey(
        &self,
        name: &str,
        url: &str,
        token: Option<String>,
        tags: Vec<String>,
        insecure_tls: bool,
        ca_cert_path: Option<String>,
        expected_pubkey: Option<String>,
    ) -> Result<PeerConfig> {
        let name = name.trim();
        if name.is_empty() || name.len() > 64 {
            return Err(ops::bad("peer name must be 1..=64 characters"));
        }
        let url = normalize_url(url)?;
        let tags = merge_tags(tags);
        let ca_cert_path = ca_cert_path.and_then(|s| {
            let t = s.trim().to_string();
            if t.is_empty() { None } else { Some(t) }
        });
        let expected_pubkey = match expected_pubkey.and_then(|s| {
            let t = s.trim().strip_prefix("ed25519:").unwrap_or(s.trim()).to_ascii_lowercase();
            if t.is_empty() { None } else { Some(t) }
        }) {
            Some(hex_pk) => {
                if !crate::eval::provenance::is_valid_hex_64(&hex_pk) {
                    return Err(ops::bad(
                        "expected_pubkey must be a 64-character hex Ed25519 public key",
                    ));
                }
                Some(hex_pk)
            }
            None => None,
        };
        if let Some(ref ca) = ca_cert_path {
            // Validate PEM eagerly so invalid CA paths fail fast on registration.
            let _ = http_client(false, Some(ca), 1)?;
        }
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if is_local_self_url(&url, &st.public_url) {
            return Err(ops::bad("cannot register local node's own URL as a cluster peer"));
        }
        let cfg = if let Some(existing) = st.peers.iter_mut().find(|p| p.config.name == name || p.config.id == name) {
            existing.config.url = url;
            if token.is_some() {
                existing.config.token = token;
            }
            existing.config.tags = tags;
            existing.config.insecure_tls = insecure_tls;
            if ca_cert_path.is_some() {
                existing.config.ca_cert_path = ca_cert_path;
            }
            if expected_pubkey.is_some() {
                existing.config.expected_pubkey = expected_pubkey;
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
                tags,
                insecure_tls,
                ca_cert_path,
                expected_pubkey,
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
        if is_local_self_url(&url, &st.public_url) {
            return Err(ops::bad("cannot register local node's own URL as a cluster peer"));
        }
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
                ca_cert_path: None,
                expected_pubkey: None,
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
        let (id, name, tags, url, pubkey) = {
            let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            (
                st.node_id.clone(),
                st.node_name.clone(),
                st.tags.clone(),
                st.public_url.clone(),
                st.node_key.as_ref().map(|k| hex::encode(k.pubkey_bytes())),
            )
        };
        let status = ctx.governor.status();
        let models = ctx.entries().into_iter().filter(|e| e.runnable()).map(|e| e.id).collect();
        let loaded_models = ctx
            .loaded()
            .into_iter()
            .filter_map(|v| v.get("id").and_then(|x| x.as_str()).map(str::to_string))
            .collect();
        NodeSnapshot {
            id: id.clone(),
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
            remote_node_id: Some(id.clone()),
            pubkey,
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
            remote_node_id: None,
            pubkey: None,
            error: None,
        };
        let client = match http_client(peer.insecure_tls, peer.ca_cert_path.as_deref(), 6) {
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
                    snap.remote_node_id = v
                        .get("node")
                        .and_then(|n| n.get("id"))
                        .and_then(|x| x.as_str())
                        .map(str::to_string);
                    snap.pubkey = v
                        .get("node")
                        .and_then(|n| n.get("pubkey"))
                        .and_then(|x| x.as_str())
                        .map(|s| s.strip_prefix("ed25519:").unwrap_or(s).to_ascii_lowercase());
                    snap.tags = merge_tags(peer.tags.iter().cloned().chain(advertised_tags(&v)));
                    if let Some(ref expected) = peer.expected_pubkey {
                        let expected_norm = expected
                            .strip_prefix("ed25519:")
                            .unwrap_or(expected)
                            .to_ascii_lowercase();
                        match snap.pubkey.as_deref() {
                            Some(got) if got == expected_norm => {}
                            other => {
                                snap.status = "pubkey_mismatch".into();
                                snap.error = Some(format!(
                                    "pinned Ed25519 pubkey mismatch: expected {expected_norm}, got {:?}",
                                    other
                                ));
                                snap.latency_ms = Some(t0.elapsed().as_millis() as u64);
                                return snap;
                            }
                        }
                    }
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
        match Self::remote_call_with_client(&client, peer, "models", json!({}), None) {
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

        if let Ok(v) = Self::remote_call_with_client(&client, peer, "resources", json!({}), None) {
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
        hop_ctx: Option<(u8, &[String])>,
    ) -> Result<Value> {
        let url = format!("{}/api/v1/call", peer.url);
        let mut req = client
            .post(&url)
            .header("Content-Type", "application/json")
            .header("X-Tachibana-Client", "cluster-mesh")
            .json(&json!({"op": op, "arguments": arguments}));
        if let Some((next_hop, visited)) = hop_ctx {
            req = req
                .header("X-Tachibana-Hop", next_hop.to_string())
                .header("X-Tachibana-Visited", visited.join(","));
        }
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
        let (hop, mut visited) = current_hop_ctx();
        if hop >= MAX_CLUSTER_HOPS {
            return Err(ops::bad(format!(
                "cluster forwarding exceeded max hop limit ({MAX_CLUSTER_HOPS})"
            )));
        }
        if visited.iter().any(|v| v == &peer.name || v == &peer.id) {
            return Err(ops::bad(format!(
                "cluster forwarding loop detected: peer {:?} already in visited path {:?}",
                peer.name, visited
            )));
        }
        let (_, local_name, _) = self.local_identity();
        if !visited.iter().any(|v| v == &local_name) {
            visited.push(local_name);
        }
        let client = http_client(peer.insecure_tls, peer.ca_cert_path.as_deref(), timeout_secs)?;
        Self::remote_call_with_client(&client, peer, op, arguments, Some((hop.saturating_add(1), &visited)))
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
                            remote_node_id: None,
                            pubkey: None,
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
            if let Ok(mut snap) = h.join() {
                if snap.remote_node_id.as_deref() == Some(local.id.as_str()) {
                    snap.status = "offline".into();
                    snap.error = Some("peer resolves to local node".into());
                }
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
        let (hop, mut visited) = current_hop_ctx();
        if hop >= MAX_CLUSTER_HOPS {
            let err = crate::ops::bad(format!(
                "cluster forwarding exceeded max hop limit ({MAX_CLUSTER_HOPS})"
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
            return Err(err);
        }
        if visited.iter().any(|v| v == &peer.name || v == &peer.id) {
            let err = crate::ops::bad(format!(
                "cluster forwarding loop detected: peer {:?} already in visited path {:?}",
                peer.name, visited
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
            return Err(err);
        }
        let (local_id, local_name, _) = self.local_identity();
        {
            let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if st
                .peers
                .iter()
                .find(|p| p.config.id == peer.id)
                .and_then(|p| p.last.as_ref())
                .and_then(|l| l.remote_node_id.as_deref())
                == Some(local_id.as_str())
            {
                return Err(crate::ops::bad("cannot dispatch to local node via peer alias"));
            }
        }
        if !visited.iter().any(|v| v == &local_name) {
            visited.push(local_name);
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
        let res = http_client(peer.insecure_tls, peer.ca_cert_path.as_deref(), timeout_secs).and_then(|client| {
            Self::remote_call_with_client(&client, peer, op, arguments, Some((hop.saturating_add(1), &visited)))
        });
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
        let (hop, visited) = current_hop_ctx();
        let handles: Vec<_> = targets
            .into_iter()
            .map(|node_name| {
                let ctx = ctx.clone();
                let caller = caller.clone();
                let op = op.to_string();
                let args = arguments.clone();
                let visited = visited.clone();
                std::thread::spawn(move || {
                    with_hop_guard(hop, visited, || {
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

    #[test]
    fn hop_guard_restores_previous_context_and_rejects_self_urls() {
        assert_eq!(current_hop_ctx(), (0, Vec::<String>::new()));
        let outer = with_hop_guard(1, vec!["node-a".into()], || {
            assert_eq!(current_hop_ctx(), (1, vec!["node-a".to_string()]));
            with_hop_guard(2, vec!["node-a".into(), "node-b".into()], || {
                assert_eq!(current_hop_ctx(), (2, vec!["node-a".to_string(), "node-b".to_string()]));
                42
            });
            assert_eq!(current_hop_ctx(), (1, vec!["node-a".to_string()]));
            7
        });
        assert_eq!(outer, 7);
        assert_eq!(current_hop_ctx(), (0, Vec::<String>::new()));

        let mgr = ClusterManager::default();
        mgr.set_local_url("http://127.0.0.1:7164/");
        assert!(mgr.upsert_peer("self-ip", "http://127.0.0.1:7164", None, vec![], false).is_err());
        assert!(mgr.upsert_peer("self-localhost", "http://localhost:7164", None, vec![], false).is_err());
        assert!(mgr.upsert_peer("self-v6", "http://[::1]:7164", None, vec![], false).is_err());
        assert!(mgr.upsert_peer("other-port", "http://127.0.0.1:7165", None, vec![], false).is_ok());
    }

    #[test]
    fn persistent_ed25519_identity_survives_restart_and_signs_attestations() {
        let dir = std::env::temp_dir().join(format!(
            "tachibana-cluster-id-{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let store = dir.join("cluster.json");

        let mgr1 = ClusterManager::default();
        mgr1.configure(Some("node-alpha".into()), None, vec!["metal".into()], Some(store.clone())).unwrap();
        assert!(mgr1.upsert_peer_with_pubkey("bad-pk", "http://127.0.0.1:7166", None, vec![], false, None, Some("not-hex".into())).is_err());
        let id1 = mgr1.local_identity().0;
        let pk1 = mgr1.local_pubkey().expect("pubkey 1");
        assert_eq!(pk1.len(), 64);

        let mgr2 = ClusterManager::default();
        mgr2.configure(Some("node-alpha".into()), None, vec![], Some(store)).unwrap();
        let id2 = mgr2.local_identity().0;
        let pk2 = mgr2.local_pubkey().expect("pubkey 2");
        assert_eq!(id1, id2, "node_id must persist across restart");
        assert_eq!(pk1, pk2, "Ed25519 pubkey must persist across restart");

        let att = mgr2
            .sign_dispatch_attestation("models", "node-alpha", &json!({}), &json!({"ok": true}))
            .expect("sign attestation");
        assert_eq!(att["signer_node_id"], id2);
        assert_eq!(att["signer_pubkey"], pk2);
        assert_eq!(att["signature_hex"].as_str().unwrap().len(), 128);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
