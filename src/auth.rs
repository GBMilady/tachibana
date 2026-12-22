//! Production authentication, fail-closed RBAC/ACL authorization, recursive filesystem path
//! sandboxing, persistent per-principal execution budgets, lock-free Argon2id verification,
//! login brute-force limiting, and structured audit logging.
//!
//! Every front end (`tachibana serve`, Streamable HTTP `/mcp`, stdio `mcp`, `tachibana web`,
//! remote TUI/CLI, and cluster peers) funnels through `Ctx::open_call` / `Ctx::call` and
//! `ClusterManager::dispatch`, which enforce `AuthManager::authorize_call` centrally.

use crate::ops::{self, guard, OpDef};
use anyhow::{anyhow, Context, Result};
use argon2::password_hash::{PasswordHash, PasswordHasher, PasswordVerifier, SaltString};
use argon2::Argon2;
use chrono::Utc;
use rand::rngs::OsRng;
use rand::RngCore;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use subtle::ConstantTimeEq;

/// Prefix of every Tachibana API key (`tch_<48 hex chars>` = 192 bits of entropy).
pub const API_KEY_PREFIX: &str = "tch_";

/// Maximum entries retained in the in-memory audit ring.
pub const AUDIT_RING_CAPACITY: usize = 2048;

/// Maximum concurrent browser/token sessions kept in memory.
pub const MAX_SESSIONS: usize = 256;

/// Default session lifetime (24 hours).
pub const SESSION_TTL_MS: u64 = 24 * 60 * 60 * 1000;

/// Default idle session timeout (4 hours).
pub const SESSION_IDLE_MS: u64 = 4 * 60 * 60 * 1000;

// ---- roles & fail-closed RBAC policy -------------------------------------------------------

/// Built-in RBAC privilege tiers, ordered from least to most privileged.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    Viewer = 0,
    Researcher = 1,
    Operator = 2,
    Admin = 3,
}

impl Role {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "viewer" | "read" | "readonly" => Some(Self::Viewer),
            "researcher" | "user" | "agent" => Some(Self::Researcher),
            "operator" | "ops" | "maintainer" => Some(Self::Operator),
            "admin" | "root" | "owner" => Some(Self::Admin),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Viewer => "viewer",
            Self::Researcher => "researcher",
            Self::Operator => "operator",
            Self::Admin => "admin",
        }
    }

    pub fn can_satisfy(self, required: Role) -> bool {
        self >= required
    }
}

impl std::fmt::Display for Role {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Exhaustive, fail-closed minimum role required for every registered operation.
/// Returns `None` for any unknown or unlisted operation so new ops can never silently
/// default to callable without an explicit security classification.
pub fn required_role(op_name: &str) -> Option<Role> {
    Some(match op_name {
        // ---- Admin: user database and direct arbitrary settings file writes ----
        "auth_users" | "auth_user_upsert" | "auth_user_delete" | "settings_write" => Role::Admin,

        // ---- Operator: policy, cache, cluster membership, API keys, audit, destructive deletes ----
        "resources_policy"
        | "model_unload"
        | "adapter_load"
        | "adapter_unload"
        | "settings_set"
        | "settings_profile"
        | "auth_keys"
        | "auth_key_create"
        | "auth_key_revoke"
        | "audit_log"
        | "cluster_node_add"
        | "cluster_node_remove"
        | "provider_add"
        | "provider_remove"
        | "workflow_delete"
        | "schedule_control"
        | "weight_merge" => Role::Operator,

        // ---- Viewer: strictly read-only inspection, discovery, pure transforms ----
        "models"
        | "model_info"
        | "tokenize"
        | "describe"
        | "events"
        | "jobs"
        | "job_status"
        | "resources"
        | "resources_preflight"
        | "models_loaded"
        | "adapters"
        | "adapter_route"
        | "settings_get"
        | "prompts"
        | "run_plan"
        | "run_state"
        | "flags_list"
        | "flags_get"
        | "result_view"
        | "probe_sites"
        | "latent_stats"
        | "latent_project"
        | "latent_neighbors"
        | "auth_whoami"
        | "cluster_nodes"
        | "providers"
        | "harness_status"
        | "harness_list"
        | "artifacts_list"
        | "artifact_read"
        | "workflow_list"
        | "workflow_load"
        | "workflow_status"
        | "workflow_validate"
        | "data_transform"
        | "prompt_template"
        | "script_compile"
        | "notebook_list"
        | "notebook_load"
        | "schedule_list"
        | "interocept"
        | "hybrid_anatomy"
        | "gpu_guard_status"
        | "bookmark_search"
        | "quant_policy" => Role::Viewer,

        // ---- Researcher: inference, eval, tracing, steering, chats, runs, workflows, scripts ----
        "generate"
        | "compare"
        | "score"
        | "verify"
        | "eval"
        | "bench"
        | "suite"
        | "suite_compare"
        | "precision_matrix"
        | "precision_whatif"
        | "precision_kv"
        | "precision_report"
        | "prompt_matrix"
        | "bulk_run"
        | "distill_dump"
        | "model_diff"
        | "watch"
        | "chat_script"
        | "chat_open"
        | "chat_send"
        | "chat_state"
        | "chat_edit"
        | "chat_close"
        | "chat_save"
        | "chat_load"
        | "chat_flag"
        | "scenario"
        | "recall"
        | "gates"
        | "budget"
        | "rl_rollout"
        | "rl_env_open"
        | "rl_env_reset"
        | "rl_env_step"
        | "rl_env_close"
        | "corpus_stage"
        | "trace_lens"
        | "trace_dla"
        | "trace_attn"
        | "trace_patch"
        | "trace_flow"
        | "neuron_find"
        | "neuron_edit"
        | "steer_fit"
        | "steer_apply"
        | "steer_sweep"
        | "moe_router"
        | "latent_capture"
        | "latent_direction"
        | "flag_generation"
        | "flag_arena"
        | "flags_export"
        | "run_start"
        | "run_retune"
        | "run_stop"
        | "run_flag"
        | "run_close"
        | "job_cancel"
        | "form_save"
        | "form_load"
        | "fs_list"
        | "cluster_dispatch"
        | "cluster_broadcast"
        | "harness_run"
        | "harness_control"
        | "workflow_run"
        | "workflow_cancel"
        | "workflow_save"
        | "batch_fanout"
        | "script_run"
        | "notebook_save"
        | "schedule_create"
        | "static_xray"
        | "xray_lora"
        | "xray_probe"
        | "xray_diff"
        | "compute_canary"
        | "tuned_lens"
        | "trace_diverge"
        | "steer_controls"
        | "causal_sweep"
        | "steer_guard"
        | "flight_recorder"
        | "prefix_splice_eval"
        | "bookmark_manage"
        | "eval_receipt"
        | "evidence_bundle"
        | "neuron_carve" => Role::Researcher,

        // Fail closed for anything unlisted
        _ => return None,
    })
}

/// MCP tool safety annotations derived from the op registry and RBAC policy.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct ToolAnnotations {
    #[serde(rename = "readOnlyHint")]
    pub read_only: bool,
    #[serde(rename = "destructiveHint")]
    pub destructive: bool,
    #[serde(rename = "idempotentHint")]
    pub idempotent: bool,
    #[serde(rename = "openWorldHint")]
    pub open_world: bool,
}

pub fn tool_annotations(op_name: &str) -> ToolAnnotations {
    let read_only = required_role(op_name) == Some(Role::Viewer);
    let destructive = matches!(
        op_name,
        "auth_user_delete"
            | "auth_key_revoke"
            | "settings_write"
            | "settings_set"
            | "settings_profile"
            | "model_unload"
            | "adapter_unload"
            | "cluster_node_remove"
            | "provider_remove"
            | "job_cancel"
            | "run_stop"
            | "run_close"
            | "chat_close"
            | "rl_env_close"
            | "form_save"
            | "chat_save"
            | "flags_export"
            | "workflow_delete"
            | "schedule_control"
            | "weight_merge"
            | "bookmark_manage"
            | "eval_receipt"
            | "causal_sweep"
            | "evidence_bundle"
    );
    let open_world = matches!(
        op_name,
        "cluster_nodes"
            | "cluster_node_add"
            | "cluster_dispatch"
            | "cluster_broadcast"
            | "providers"
            | "provider_add"
            | "harness_run"
            | "workflow_run"
            | "batch_fanout"
            | "script_run"
            | "schedule_create"
            | "xray_probe"
            | "xray_diff"
    );
    let idempotent = read_only
        || matches!(
            op_name,
            "model_unload" | "adapter_unload" | "resources_policy" | "cluster_node_remove" | "provider_remove"
        );
    ToolAnnotations { read_only, destructive, idempotent, open_world }
}

// ---- budgets & recursive path sandbox ------------------------------------------------------

/// Optional execution quotas enforced per principal (persisted across daemon restarts).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Budget {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_calls: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_wall_ms: Option<u64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BudgetUsage {
    pub calls: u64,
    pub wall_ms: u64,
}

/// Filesystem sandbox policy attached to a principal.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PathPolicy {
    /// True for local in-process callers and unrestricted admins.
    pub unrestricted: bool,
    /// Directories the principal may read from (in addition to the models root).
    #[serde(default)]
    pub read_roots: Vec<PathBuf>,
    /// Directories the principal may write into (must never overlap the models root itself).
    #[serde(default)]
    pub write_roots: Vec<PathBuf>,
}

impl PathPolicy {
    pub fn unrestricted() -> Self {
        Self { unrestricted: true, read_roots: Vec::new(), write_roots: Vec::new() }
    }

    pub fn sandboxed(read_roots: Vec<PathBuf>, write_roots: Vec<PathBuf>) -> Self {
        Self { unrestricted: false, read_roots, write_roots }
    }

    pub fn check_read(&self, path: &Path, models_root: &Path) -> Result<()> {
        if self.unrestricted {
            return Ok(());
        }
        let mut allowed: Vec<PathBuf> = self.read_roots.iter().map(|r| canonical_or_ancestor(r)).collect();
        allowed.push(canonical_or_ancestor(models_root));
        let in_allowed = |p: &Path| {
            let target = canonical_or_ancestor(p);
            allowed.iter().any(|r| target.starts_with(r))
        };
        if !in_allowed(path) {
            return Err(ops::forbidden(format!(
                "path sandbox: reading {} is outside allowed read roots",
                path.display()
            )));
        }
        // Relative paths may be resolved by operations against either CWD or `models_root`
        // (`ctx.root`); require both interpretations to stay inside the allowed read roots.
        if path.is_relative() && !in_allowed(&models_root.join(path)) {
            return Err(ops::forbidden(format!(
                "path sandbox: reading {} is outside allowed read roots",
                path.display()
            )));
        }
        Ok(())
    }

    pub fn check_write(&self, path: &Path) -> Result<()> {
        if self.unrestricted {
            return Ok(());
        }
        let target = canonical_or_ancestor(path);
        if self.write_roots.iter().any(|r| target.starts_with(canonical_or_ancestor(r))) {
            return Ok(());
        }
        Err(ops::forbidden(format!(
            "path sandbox: writing {} is outside allowed write roots",
            path.display()
        )))
    }
}

/// Canonicalizes a path if it exists, or canonicalizes the nearest existing ancestor and
/// joins the remaining normalized non-`..` components so symlink/traversal tricks cannot escape.
pub fn canonical_or_ancestor(path: &Path) -> PathBuf {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().unwrap_or_else(|_| PathBuf::from("/")).join(path)
    };
    if let Ok(c) = std::fs::canonicalize(&abs) {
        return c;
    }
    let mut cur = abs.as_path();
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    while !cur.exists() {
        if let Some(name) = cur.file_name() {
            tail.push(name.to_os_string());
        } else if matches!(cur.components().next_back(), Some(std::path::Component::ParentDir)) {
            tail.push(std::ffi::OsString::from(".."));
        }
        match cur.parent() {
            Some(p) if p != cur => cur = p,
            _ => break,
        }
    }
    let mut base = std::fs::canonicalize(cur).unwrap_or_else(|_| cur.to_path_buf());
    for part in tail.into_iter().rev() {
        if part == ".." {
            base.pop();
        } else if part != "." {
            base.push(part);
        }
    }
    base
}

const READ_PATH_KEYS: &[&str] = &[
    "path",
    "file",
    "files",
    "dir",
    "dirs",
    "browse_dir",
    "script_path",
    "scenario_path",
    "contexts_path",
    "vector_path",
    "store",
    "ledger",
    "registry",
    "adapter",
    "vector",
    "session_file",
    "summarize",
    "baseline",
    "tokenizer",
    "data_base",
];

const MODEL_REF_KEYS: &[&str] = &[
    "model",
    "models",
    "a",
    "b",
    "sides",
    "base",
    "others",
    "teacher",
    "student",
    "teachers",
    "policies",
    "judges",
];

fn looks_like_fs_path(s: &str) -> bool {
    let t = s.trim();
    t.contains('/') || t.contains('\\') || t.starts_with('~') || t.starts_with('.')
}

/// Recursively inspects an op's argument object for any filesystem read paths (including
/// `score.file`, `chat_load.path`, `prompts.files`, `latent_*.store`, nested `spec.*` paths,
/// and model directory paths) and checks each against `policy.check_read`.
fn check_read_paths_recursive(
    op_name: &str,
    policy: &PathPolicy,
    models_root: &Path,
    v: &Value,
    depth: usize,
    in_transform: bool,
) -> Result<()> {
    if depth > 16 {
        return Ok(());
    }
    let Some(obj) = v.as_object() else {
        if let Some(arr) = v.as_array() {
            for item in arr {
                check_read_paths_recursive(op_name, policy, models_root, item, depth + 1, in_transform)?;
            }
        }
        return Ok(());
    };
    let is_transform_obj = in_transform
        || (depth == 0 && op_name == "data_transform")
        || obj.get("kind").and_then(Value::as_str) == Some("transform")
        || obj.get("op").and_then(Value::as_str) == Some("data_transform");
    for (k, val) in obj {
        let key = k.as_str();
        // `data_transform.path` and workflow transform node `path` are pure JSON dot-path
        // selectors rather than filesystem paths.
        if is_transform_obj && key == "path" {
            continue;
        }
        let is_read_key = READ_PATH_KEYS.contains(&key)
            || (op_name == "suite_compare" && depth == 0 && (key == "a" || key == "b"));
        if is_read_key {
            match val {
                Value::String(s) if !s.trim().is_empty() => {
                    let trimmed = s.trim();
                    // `vector` can be a dimension-shape string such as `"[dim]"`, an inline
                    // object, or a file path.
                    if key == "vector" && trimmed.starts_with('[') && trimmed.ends_with(']') {
                        continue;
                    }
                    let expanded = crate::registry::expand_home(trimmed);
                    policy.check_read(&expanded, models_root)?;
                }
                Value::Array(arr) => {
                    for item in arr {
                        if let Some(s) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                            let expanded = crate::registry::expand_home(s);
                            policy.check_read(&expanded, models_root)?;
                        } else {
                            check_read_paths_recursive(
                                op_name,
                                policy,
                                models_root,
                                item,
                                depth + 1,
                                is_transform_obj,
                            )?;
                        }
                    }
                }
                other => check_read_paths_recursive(
                    op_name,
                    policy,
                    models_root,
                    other,
                    depth + 1,
                    is_transform_obj,
                )?,
            }
        } else if MODEL_REF_KEYS.contains(&key) {
            match val {
                Value::String(s) if looks_like_fs_path(s) => {
                    let expanded = crate::registry::expand_home(s.trim());
                    policy.check_read(&expanded, models_root)?;
                }
                Value::Array(arr) => {
                    for item in arr {
                        match item {
                            Value::String(s) if looks_like_fs_path(s) => {
                                let expanded = crate::registry::expand_home(s.trim());
                                policy.check_read(&expanded, models_root)?;
                            }
                            other => check_read_paths_recursive(
                                op_name,
                                policy,
                                models_root,
                                other,
                                depth + 1,
                                is_transform_obj,
                            )?,
                        }
                    }
                }
                other => check_read_paths_recursive(
                    op_name,
                    policy,
                    models_root,
                    other,
                    depth + 1,
                    is_transform_obj,
                )?,
            }
        } else if val.is_object() || val.is_array() {
            check_read_paths_recursive(op_name, policy, models_root, val, depth + 1, is_transform_obj)?;
        }
    }
    Ok(())
}

// ---- principal -----------------------------------------------------------------------------

/// Authenticated identity executing an operation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Principal {
    pub id: String,
    pub name: String,
    pub role: Role,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allow_ops: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub deny_ops: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget: Option<Budget>,
    pub paths: PathPolicy,
    pub auth_method: String,
}

impl Principal {
    /// Local in-process operator (TUI, CLI, stdio MCP, loopback `tachibana web`).
    pub fn local_admin() -> Self {
        Self {
            id: "local".into(),
            name: "local".into(),
            role: Role::Admin,
            allow_ops: None,
            deny_ops: Vec::new(),
            budget: None,
            paths: PathPolicy::unrestricted(),
            auth_method: "local".into(),
        }
    }

    pub fn can_call(&self, op_name: &str) -> Result<()> {
        if self.deny_ops.iter().any(|d| d == op_name || d == "*") {
            return Err(ops::forbidden(format!(
                "principal {} is explicitly denied operation {op_name:?}",
                self.name
            )));
        }
        if let Some(allowed) = &self.allow_ops {
            if !allowed.iter().any(|a| a == op_name || a == "*") {
                return Err(ops::forbidden(format!(
                    "operation {op_name:?} is outside the scoped ops of {}",
                    self.name
                )));
            }
        }
        let Some(req) = required_role(op_name) else {
            return Err(ops::forbidden(format!(
                "operation {op_name:?} has no explicit RBAC classification (fail-closed)"
            )));
        };
        if !self.role.can_satisfy(req) {
            return Err(ops::forbidden(format!(
                "operation {op_name:?} requires role {req}, but {} has role {}",
                self.name, self.role
            )));
        }
        Ok(())
    }
}

/// Returns the authenticated principal for the active bus call on this thread, or `None`
/// when invoked directly in-process outside `Ctx::call`.
pub fn current_principal() -> Option<Principal> {
    crate::bus::caller().map(|c| c.principal)
}

// ---- persistent records --------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UserRecord {
    pub username: String,
    pub password_hash: String,
    pub role: Role,
    pub active: bool,
    pub created_utc: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_login_utc: Option<String>,
}

impl UserRecord {
    pub fn public_json(&self) -> Value {
        json!({
            "username": self.username,
            "role": self.role,
            "active": self.active,
            "created_utc": self.created_utc,
            "last_login_utc": self.last_login_utc,
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApiKeyRecord {
    pub id: String,
    pub prefix: String,
    pub label: String,
    pub hash_sha256: String,
    pub role: Role,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allow_ops: Option<Vec<String>>,
    #[serde(default)]
    pub deny_ops: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget: Option<Budget>,
    pub created_utc: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_utc: Option<String>,
    #[serde(default)]
    pub revoked: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created_by: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_id: Option<String>,
}

impl ApiKeyRecord {
    pub fn public_json(&self) -> Value {
        json!({
            "id": self.id,
            "prefix": self.prefix,
            "label": self.label,
            "role": self.role,
            "allow_ops": self.allow_ops,
            "deny_ops": self.deny_ops,
            "budget": self.budget,
            "created_utc": self.created_utc,
            "expires_utc": self.expires_utc,
            "revoked": self.revoked,
            "created_by": self.created_by,
            "parent_id": self.parent_id,
        })
    }

    pub fn is_expired(&self) -> bool {
        let Some(exp) = &self.expires_utc else { return false };
        chrono::DateTime::parse_from_rfc3339(exp)
            .map(|dt| dt.with_timezone(&Utc) <= Utc::now())
            .unwrap_or(false)
    }
}

#[derive(Debug, Clone)]
pub struct SessionInfo {
    pub token_hash: String,
    pub csrf_token: String,
    pub principal_id: String,
    pub auth_method: String,
    pub created_ms: u64,
    pub last_seen_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditEntry {
    pub seq: u64,
    pub ts_utc: String,
    pub principal: String,
    pub role: String,
    pub origin: String,
    pub op: String,
    pub allowed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub node: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct PersistedAuth {
    #[serde(default = "default_schema")]
    schema: String,
    #[serde(default)]
    users: Vec<UserRecord>,
    #[serde(default)]
    api_keys: Vec<ApiKeyRecord>,
    #[serde(default)]
    budgets: HashMap<String, BudgetUsage>,
}

fn default_schema() -> String {
    "tachibana/auth/v1".into()
}

// ---- crypto helpers ------------------------------------------------------------------------

pub fn random_hex(n_bytes: usize) -> String {
    let mut buf = vec![0u8; n_bytes];
    OsRng.fill_bytes(&mut buf);
    hex::encode(buf)
}

pub fn sha256_hex(s: &str) -> String {
    let mut h = Sha256::new();
    h.update(s.as_bytes());
    hex::encode(h.finalize())
}

pub fn ct_eq(a: &str, b: &str) -> bool {
    a.len() == b.len() && bool::from(a.as_bytes().ct_eq(b.as_bytes()))
}

pub fn hash_password(password: &str) -> Result<String> {
    if password.len() < 8 {
        return Err(ops::bad("password must be at least 8 characters"));
    }
    let salt = SaltString::generate(&mut OsRng);
    Argon2::default()
        .hash_password(password.as_bytes(), &salt)
        .map(|h| h.to_string())
        .map_err(|e| anyhow!("password hashing failed: {e}"))
}

pub fn verify_password(password: &str, hash: &str) -> bool {
    let Ok(parsed) = PasswordHash::new(hash) else {
        return false;
    };
    Argon2::default().verify_password(password.as_bytes(), &parsed).is_ok()
}

fn now_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

fn now_utc() -> String {
    Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true)
}

// ---- login rate limiter --------------------------------------------------------------------

#[derive(Default)]
struct LoginLimiter {
    failures: HashMap<String, VecDeque<Instant>>,
}

impl LoginLimiter {
    const WINDOW: Duration = Duration::from_secs(300);
    const MAX_FAILURES: usize = 10;

    fn check(&mut self, ip: &str) -> bool {
        let now = Instant::now();
        let entry = self.failures.entry(ip.to_string()).or_default();
        while entry.front().map(|t| now.duration_since(*t) > Self::WINDOW).unwrap_or(false) {
            entry.pop_front();
        }
        entry.len() < Self::MAX_FAILURES
    }

    fn record_failure(&mut self, ip: &str) {
        let now = Instant::now();
        let entry = self.failures.entry(ip.to_string()).or_default();
        entry.push_back(now);
        while entry.len() > Self::MAX_FAILURES * 2 {
            entry.pop_front();
        }
    }

    fn clear(&mut self, ip: &str) {
        self.failures.remove(ip);
    }
}

// ---- AuthManager ---------------------------------------------------------------------------

struct State {
    store_path: Option<PathBuf>,
    audit_path: Option<PathBuf>,
    data_roots: Vec<PathBuf>,
    sandbox_non_admin: bool,
    users: Vec<UserRecord>,
    api_keys: Vec<ApiKeyRecord>,
    sessions: Vec<SessionInfo>,
    budgets: HashMap<String, BudgetUsage>,
    audit: VecDeque<AuditEntry>,
    limiter: LoginLimiter,
}

/// Manages authentication, RBAC/ACL, path sandboxing, execution budgets, and audit logs.
pub struct AuthManager {
    state: Mutex<State>,
    audit_seq: AtomicU64,
}

impl Default for AuthManager {
    fn default() -> Self {
        Self::new_in_memory()
    }
}

fn dummy_argon2_hash() -> &'static str {
    static DUMMY: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    DUMMY.get_or_init(|| {
        hash_password("tachibana-dummy-timing-equalizer").expect("hashing static dummy password")
    })
}

impl AuthManager {
    pub fn new_in_memory() -> Self {
        Self {
            state: Mutex::new(State {
                store_path: None,
                audit_path: None,
                data_roots: Vec::new(),
                sandbox_non_admin: false,
                users: Vec::new(),
                api_keys: Vec::new(),
                sessions: Vec::new(),
                budgets: HashMap::new(),
                audit: VecDeque::with_capacity(256),
                limiter: LoginLimiter::default(),
            }),
            audit_seq: AtomicU64::new(1),
        }
    }

    /// Configures persistent auth storage (`auth.json`), optional JSONL audit log, and
    /// sandboxed read/write roots for non-admin network callers.
    pub fn configure(
        &self,
        store_path: Option<PathBuf>,
        audit_path: Option<PathBuf>,
        data_roots: Vec<PathBuf>,
        sandbox_non_admin: bool,
    ) -> Result<()> {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        st.store_path = store_path.clone();
        st.audit_path = audit_path;
        st.data_roots = data_roots;
        st.sandbox_non_admin = sandbox_non_admin;
        if let Some(path) = store_path {
            if path.exists() {
                let raw = std::fs::read_to_string(&path)
                    .with_context(|| format!("reading auth store {}", path.display()))?;
                let parsed: PersistedAuth = serde_json::from_str(&raw)
                    .with_context(|| format!("parsing auth store {}", path.display()))?;
                st.users = parsed.users;
                st.api_keys = parsed.api_keys;
                st.budgets = parsed.budgets;
            }
        }
        Ok(())
    }

    fn save_locked(st: &State) -> Result<()> {
        let Some(path) = &st.store_path else { return Ok(()) };
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let payload = PersistedAuth {
            schema: default_schema(),
            users: st.users.clone(),
            api_keys: st.api_keys.clone(),
            budgets: st.budgets.clone(),
        };
        let bytes = serde_json::to_vec_pretty(&payload)?;
        ops::write_atomic(path, &bytes)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
        }
        Ok(())
    }

    fn path_policy_locked(st: &State, role: Role) -> PathPolicy {
        if role == Role::Admin || !st.sandbox_non_admin {
            PathPolicy::unrestricted()
        } else {
            PathPolicy::sandboxed(st.data_roots.clone(), st.data_roots.clone())
        }
    }

    /// Reconstructs a live `Principal` from the current auth store so role demotions,
    /// deactivations, and API key revocations take effect immediately on the next request.
    fn resolve_live_principal_locked(st: &State, principal_id: &str, auth_method: &str) -> Option<Principal> {
        if let Some(username) = principal_id.strip_prefix("user:") {
            let u = st.users.iter().find(|u| u.username == username && u.active)?;
            return Some(Principal {
                id: principal_id.to_string(),
                name: u.username.clone(),
                role: u.role,
                allow_ops: None,
                deny_ops: Vec::new(),
                budget: None,
                paths: Self::path_policy_locked(st, u.role),
                auth_method: auth_method.to_string(),
            });
        }
        if let Some(key_id) = principal_id.strip_prefix("key:") {
            let k = st.api_keys.iter().find(|k| k.id == key_id && !k.revoked && !k.is_expired())?;
            return Some(Principal {
                id: principal_id.to_string(),
                name: k.label.clone(),
                role: k.role,
                allow_ops: k.allow_ops.clone(),
                deny_ops: k.deny_ops.clone(),
                budget: k.budget.clone(),
                paths: Self::path_policy_locked(st, k.role),
                auth_method: auth_method.to_string(),
            });
        }
        None
    }

    pub fn has_users(&self) -> bool {
        let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        st.users.iter().any(|u| u.active)
    }

    /// Re-validates a previously authenticated `principal_id` against live store state so
    /// long-lived SSE streams, scheduled runs, and resumed sessions drop immediately when a
    /// user is deleted/deactivated or an API key is revoked/expired, and pick up role changes.
    pub fn recheck_principal(&self, principal_id: &str) -> Option<Principal> {
        let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if principal_id == "local" || principal_id == "local-admin" {
            if !st.users.iter().any(|u| u.active) && st.api_keys.is_empty() {
                return Some(Principal::local_admin());
            }
            if principal_id == "local" {
                return Some(Principal::local_admin());
            }
            return None;
        }
        let method = if principal_id.starts_with("key:") { "bearer" } else { "session" };
        Self::resolve_live_principal_locked(&st, principal_id, method)
    }

    /// Ensures at least one active admin user exists.
    pub fn ensure_bootstrap_admin(
        &self,
        username: &str,
        password: Option<&str>,
    ) -> Result<Option<(String, String)>> {
        if self.has_users() {
            return Ok(None);
        }
        let pw = match password {
            Some(p) if !p.trim().is_empty() => p.to_string(),
            _ => format!("tch-admin-{}", random_hex(12)),
        };
        self.upsert_user(username, Some(&pw), Role::Admin, true)?;
        Ok(Some((username.to_string(), pw)))
    }

    // ---- user CRUD (Argon2 hashing runs outside the global mutex) --------------------------

    pub fn list_users(&self) -> Vec<UserRecord> {
        self.state.lock().unwrap_or_else(|p| p.into_inner()).users.clone()
    }

    pub fn upsert_user(
        &self,
        username: &str,
        password: Option<&str>,
        role: Role,
        active: bool,
    ) -> Result<UserRecord> {
        let username = username.trim();
        if username.is_empty()
            || username.len() > 64
            || !username.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
        {
            return Err(ops::bad("username must be 1..=64 ASCII letters, digits, '_', '-' or '.'"));
        }
        // Compute expensive Argon2id hash BEFORE acquiring the global auth mutex
        let precomputed_hash = match password {
            Some(pw) => Some(hash_password(pw)?),
            None => None,
        };
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let record = if let Some(u) = st.users.iter_mut().find(|u| u.username == username) {
            if let Some(h) = precomputed_hash {
                u.password_hash = h;
            }
            u.role = role;
            u.active = active;
            u.clone()
        } else {
            let h = precomputed_hash.ok_or_else(|| ops::bad("password is required when creating a new user"))?;
            let rec = UserRecord {
                username: username.to_string(),
                password_hash: h,
                role,
                active,
                created_utc: now_utc(),
                last_login_utc: None,
            };
            st.users.push(rec.clone());
            rec
        };
        if !active {
            let pid = format!("user:{username}");
            st.sessions.retain(|s| s.principal_id != pid);
        }
        Self::save_locked(&st)?;
        Ok(record)
    }

    pub fn delete_user(&self, username: &str) -> Result<bool> {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let before = st.users.len();
        st.users.retain(|u| u.username != username);
        let removed = st.users.len() != before;
        if removed {
            let pid = format!("user:{username}");
            st.sessions.retain(|s| s.principal_id != pid);
            Self::save_locked(&st)?;
        }
        Ok(removed)
    }

    // ---- API key CRUD with monotonic scope & budget attenuation ----------------------------

    pub fn list_keys(&self) -> Vec<ApiKeyRecord> {
        self.state.lock().unwrap_or_else(|p| p.into_inner()).api_keys.clone()
    }

    /// Creates a new API key directly (used by offline CLI / tests / local admin).
    pub fn create_key(
        &self,
        label: &str,
        role: Role,
        allow_ops: Option<Vec<String>>,
        deny_ops: Vec<String>,
        budget: Option<Budget>,
        expires_utc: Option<String>,
        created_by: Option<String>,
    ) -> Result<(ApiKeyRecord, String)> {
        let mut caller = Principal::local_admin();
        if let Some(by) = created_by {
            caller.name = by;
        }
        self.create_key_as(&caller, label, role, allow_ops, deny_ops, budget, expires_utc)
    }

    /// Creates a child API key enforcing monotonic attenuation: a scoped or budgeted caller
    /// can NEVER mint a child key with higher role, broader `allow_ops`, missing `deny_ops`,
    /// or higher/unbounded call or wall-time budget.
    pub fn create_key_as(
        &self,
        caller: &Principal,
        label: &str,
        role: Role,
        allow_ops: Option<Vec<String>>,
        mut deny_ops: Vec<String>,
        budget: Option<Budget>,
        expires_utc: Option<String>,
    ) -> Result<(ApiKeyRecord, String)> {
        if let Some(b) = &budget {
            if b.max_calls == Some(0) {
                return Err(ops::bad("max_calls must be >= 1 when set"));
            }
            if b.max_wall_ms == Some(0) {
                return Err(ops::bad("max_wall_ms must be >= 1 when set"));
            }
        }
        let label = label.trim();
        if label.is_empty() || label.len() > 128 {
            return Err(ops::bad("key label must be 1..=128 characters"));
        }
        if role > caller.role {
            return Err(ops::forbidden(format!(
                "cannot mint an API key with role {role} higher than caller role {}",
                caller.role
            )));
        }
        // Attenuate allow_ops
        let final_allow = match (&caller.allow_ops, allow_ops) {
            (Some(parent_allow), Some(child_allow)) => {
                for op in &child_allow {
                    if !parent_allow.iter().any(|p| p == op || p == "*") {
                        return Err(ops::forbidden(format!(
                            "scoped key cannot grant operation {op:?} outside its own scope"
                        )));
                    }
                }
                Some(child_allow)
            }
            (Some(parent_allow), None) => Some(parent_allow.clone()),
            (None, child_allow) => child_allow,
        };
        // Propagate parent deny_ops monotonically
        for d in &caller.deny_ops {
            if !deny_ops.contains(d) {
                deny_ops.push(d.clone());
            }
        }
        if let Some(exp) = &expires_utc {
            chrono::DateTime::parse_from_rfc3339(exp)
                .map_err(|_| ops::bad("expires_utc must be an RFC-3339 timestamp"))?;
        }
        let parent_id = caller.id.strip_prefix("key:").map(str::to_string);
        let raw_secret = format!("{API_KEY_PREFIX}{}", random_hex(24));
        let prefix = raw_secret.chars().take(12).collect::<String>();

        // Hold `self.state` lock while attenuating against caller + all ancestor budgets and
        // inserting the child key so concurrent child mints serialize atomically.
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let chain = Self::budget_chain_locked(&st, caller);
        let mut min_rem_calls: Option<u64> = None;
        let mut min_rem_wall: Option<u64> = None;
        for (id, _, b_opt) in &chain {
            let Some(pb) = b_opt else { continue };
            let usage = st.budgets.get(id).cloned().unwrap_or_default();
            if let Some(p_calls) = pb.max_calls {
                let rem = p_calls.saturating_sub(usage.calls);
                min_rem_calls = Some(min_rem_calls.map_or(rem, |m| m.min(rem)));
            }
            if let Some(p_wall) = pb.max_wall_ms {
                let rem = p_wall.saturating_sub(usage.wall_ms);
                min_rem_wall = Some(min_rem_wall.map_or(rem, |m| m.min(rem)));
            }
        }

        let final_budget = if min_rem_calls.is_some() || min_rem_wall.is_some() {
            let mut cb = budget.unwrap_or_default();
            if let Some(rem) = min_rem_calls {
                match cb.max_calls {
                    Some(req) if req > rem => {
                        return Err(ops::forbidden(format!(
                            "child key max_calls ({req}) exceeds caller remaining call budget ({rem})"
                        )));
                    }
                    None if rem == 0 => {
                        return Err(ops::forbidden(
                            "caller remaining call budget is exhausted (0 remaining)",
                        ));
                    }
                    None => cb.max_calls = Some(rem),
                    Some(_) => {}
                }
            }
            if let Some(rem) = min_rem_wall {
                match cb.max_wall_ms {
                    Some(req) if req > rem => {
                        return Err(ops::forbidden(format!(
                            "child key max_wall_ms ({req}) exceeds caller remaining wall budget ({rem})"
                        )));
                    }
                    None if rem == 0 => {
                        return Err(ops::forbidden(
                            "caller remaining wall budget is exhausted (0 remaining)",
                        ));
                    }
                    None => cb.max_wall_ms = Some(rem),
                    Some(_) => {}
                }
            }
            Some(cb)
        } else {
            budget
        };

        let rec = ApiKeyRecord {
            id: format!("key_{}", random_hex(8)),
            prefix,
            label: label.to_string(),
            hash_sha256: sha256_hex(&raw_secret),
            role,
            allow_ops: final_allow,
            deny_ops,
            budget: final_budget,
            created_utc: now_utc(),
            expires_utc,
            revoked: false,
            created_by: Some(caller.name.clone()),
            parent_id,
        };
        st.api_keys.push(rec.clone());
        Self::save_locked(&st)?;
        Ok((rec, raw_secret))
    }

    /// Revokes an API key if the calling principal's role dominates the target key's role.
    pub fn revoke_key_as(&self, caller: &Principal, id_or_prefix: &str) -> Result<bool> {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        for k in &st.api_keys {
            if (k.id == id_or_prefix || k.prefix == id_or_prefix) && k.role > caller.role {
                return Err(ops::forbidden(format!(
                    "cannot revoke API key {} with role {} higher than caller role {}",
                    k.id, k.role, caller.role
                )));
            }
        }
        let mut changed = false;
        let mut revoked_ids = Vec::new();
        for k in st.api_keys.iter_mut() {
            if k.id == id_or_prefix || k.prefix == id_or_prefix {
                if !k.revoked {
                    k.revoked = true;
                    changed = true;
                    revoked_ids.push(format!("key:{}", k.id));
                }
            }
        }
        if changed {
            st.sessions.retain(|s| !revoked_ids.contains(&s.principal_id));
            Self::save_locked(&st)?;
        }
        Ok(changed)
    }

    pub fn revoke_key(&self, id_or_prefix: &str) -> Result<bool> {
        self.revoke_key_as(&Principal::local_admin(), id_or_prefix)
    }

    /// Collects `(principal_id, label, budget)` for `principal` followed by any ancestor
    /// `ApiKeyRecord.parent_id` entries, guarded against cycles.
    fn budget_chain_locked(st: &State, principal: &Principal) -> Vec<(String, String, Option<Budget>)> {
        let mut chain = vec![(principal.id.clone(), principal.name.clone(), principal.budget.clone())];
        let mut seen = HashSet::new();
        seen.insert(principal.id.clone());
        let mut cur_kid = principal.id.strip_prefix("key:").map(str::to_string);
        while let Some(kid) = cur_kid {
            let Some(rec) = st.api_keys.iter().find(|k| k.id == kid) else {
                break;
            };
            let Some(pid) = &rec.parent_id else {
                break;
            };
            let p_principal_id = format!("key:{pid}");
            if !seen.insert(p_principal_id.clone()) {
                break;
            }
            if let Some(parent_rec) = st.api_keys.iter().find(|k| k.id == *pid) {
                chain.push((p_principal_id, parent_rec.label.clone(), parent_rec.budget.clone()));
                cur_kid = Some(pid.clone());
            } else {
                break;
            }
        }
        chain
    }

    // ---- authentication (lock-free Argon2 verify + live session refresh) -------------------

    pub fn authenticate_password(
        &self,
        ip: &str,
        username: &str,
        password: &str,
    ) -> Result<(String, String, Principal)> {
        // Phase 1: check rate limit & snapshot hash under short lock
        let candidate_hash: Option<String> = {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if !st.limiter.check(ip) {
                return Err(ops::forbidden("too many failed login attempts; try again later"));
            }
            st.users
                .iter()
                .find(|u| u.username == username && u.active)
                .map(|u| u.password_hash.clone())
        };

        // Phase 2: CPU-intensive Argon2id verification COMPLETELY OUTSIDE the global mutex.
        // Always run Argon2id (using a cached dummy hash for unknown usernames) so response
        // timing does not reveal whether a username exists.
        let ok = match candidate_hash.as_deref() {
            Some(h) => verify_password(password, h),
            None => {
                let _ = verify_password(password, dummy_argon2_hash());
                false
            }
        };

        // Phase 3: short lock to record failure or mint session
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if !ok {
            st.limiter.record_failure(ip);
            return Err(ops::forbidden("invalid username or password"));
        }
        let Some(u) = st.users.iter_mut().find(|u| u.username == username && u.active) else {
            st.limiter.record_failure(ip);
            return Err(ops::forbidden("invalid username or password"));
        };
        u.last_login_utc = Some(now_utc());
        st.limiter.clear(ip);
        let pid = format!("user:{username}");
        let principal = Self::resolve_live_principal_locked(&st, &pid, "session")
            .ok_or_else(|| ops::forbidden("account inactive"))?;
        let _ = Self::save_locked(&st);
        let (cookie_secret, csrf) = Self::mint_session_locked(&mut st, pid, "session".into());
        Ok((cookie_secret, csrf, principal))
    }

    pub fn authenticate_bearer(&self, raw_token: &str) -> Result<Principal> {
        let raw_token = raw_token.trim();
        if raw_token.is_empty() {
            return Err(ops::forbidden("missing bearer token"));
        }
        let digest = sha256_hex(raw_token);
        let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        for k in &st.api_keys {
            if ct_eq(&k.hash_sha256, &digest) {
                if k.revoked {
                    return Err(ops::forbidden("API key has been revoked"));
                }
                if k.is_expired() {
                    return Err(ops::forbidden("API key has expired"));
                }
                return Ok(Principal {
                    id: format!("key:{}", k.id),
                    name: k.label.clone(),
                    role: k.role,
                    allow_ops: k.allow_ops.clone(),
                    deny_ops: k.deny_ops.clone(),
                    budget: k.budget.clone(),
                    paths: Self::path_policy_locked(&st, k.role),
                    auth_method: "api_key".into(),
                });
            }
        }
        Err(ops::forbidden("invalid API key"))
    }

    /// Exchanges a valid API key for a browser session bound to that exact key's live identity.
    pub fn login_with_bearer(&self, ip: &str, raw_token: &str) -> Result<(String, String, Principal)> {
        {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if !st.limiter.check(ip) {
                return Err(ops::forbidden("too many failed login attempts; try again later"));
            }
        }
        match self.authenticate_bearer(raw_token) {
            Ok(mut p) => {
                let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
                st.limiter.clear(ip);
                p.auth_method = "api_key_session".into();
                let (cookie_secret, csrf) = Self::mint_session_locked(&mut st, p.id.clone(), "api_key_session".into());
                Ok((cookie_secret, csrf, p))
            }
            Err(e) => {
                let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
                st.limiter.record_failure(ip);
                Err(e)
            }
        }
    }

    fn mint_session_locked(st: &mut State, principal_id: String, auth_method: String) -> (String, String) {
        let now = now_ms();
        st.sessions.retain(|s| {
            now.saturating_sub(s.created_ms) < SESSION_TTL_MS
                && now.saturating_sub(s.last_seen_ms) < SESSION_IDLE_MS
        });
        while st.sessions.len() >= MAX_SESSIONS {
            st.sessions.remove(0);
        }
        let secret = random_hex(32);
        let csrf = random_hex(32);
        st.sessions.push(SessionInfo {
            token_hash: sha256_hex(&secret),
            csrf_token: csrf.clone(),
            principal_id,
            auth_method,
            created_ms: now,
            last_seen_ms: now,
        });
        (secret, csrf)
    }

    /// Looks up a session cookie and dynamically re-resolves the live user/key record so
    /// demotions, deactivations, and revocations apply immediately.
    pub fn lookup_session(&self, raw_cookie: &str) -> Option<(Principal, String)> {
        let digest = sha256_hex(raw_cookie.trim());
        let now = now_ms();
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let mut found_idx: Option<usize> = None;
        for (i, s) in st.sessions.iter().enumerate() {
            if ct_eq(&s.token_hash, &digest) {
                found_idx = Some(i);
                break;
            }
        }
        let idx = found_idx?;
        let expired = now.saturating_sub(st.sessions[idx].created_ms) >= SESSION_TTL_MS
            || now.saturating_sub(st.sessions[idx].last_seen_ms) >= SESSION_IDLE_MS;
        if expired {
            st.sessions.remove(idx);
            return None;
        }
        let pid = st.sessions[idx].principal_id.clone();
        let method = st.sessions[idx].auth_method.clone();
        let csrf = st.sessions[idx].csrf_token.clone();
        match Self::resolve_live_principal_locked(&st, &pid, &method) {
            Some(live_principal) => {
                st.sessions[idx].last_seen_ms = now;
                Some((live_principal, csrf))
            }
            None => {
                // User deleted/deactivated or API key revoked/expired: evict session now
                st.sessions.remove(idx);
                None
            }
        }
    }

    pub fn revoke_session(&self, raw_cookie: &str) {
        let digest = sha256_hex(raw_cookie.trim());
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        st.sessions.retain(|s| !ct_eq(&s.token_hash, &digest));
    }

    // ---- centralized authorization, persistent budgets, recursive path sandbox & audit -----

    /// Central enforcement gate called from `Call::run` AND `ClusterManager::dispatch`.
    pub fn authorize_call(
        &self,
        principal: &Principal,
        op: &OpDef,
        arguments: &Value,
        models_root: &Path,
    ) -> Result<()> {
        principal.can_call(op.name)?;

        // Budget check across self and ancestor `parent_id` keys (persisted to auth.json).
        {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            let chain = Self::budget_chain_locked(&st, principal);
            if chain.iter().any(|(_, _, b)| b.is_some()) {
                for (id, name, budget_opt) in &chain {
                    let Some(budget) = budget_opt else { continue };
                    let usage = st.budgets.get(id).cloned().unwrap_or_default();
                    if let Some(max_calls) = budget.max_calls {
                        if usage.calls >= max_calls {
                            return Err(ops::forbidden(format!(
                                "budget exceeded for {name}: max_calls ({max_calls}) reached"
                            )));
                        }
                    }
                    if let Some(max_wall_ms) = budget.max_wall_ms {
                        if usage.wall_ms >= max_wall_ms {
                            return Err(ops::forbidden(format!(
                                "budget exceeded for {name}: max_wall_ms ({max_wall_ms} ms) reached"
                            )));
                        }
                    }
                }
                for (id, _, _) in &chain {
                    let usage = st.budgets.entry(id.clone()).or_default();
                    usage.calls += 1;
                }
                let _ = Self::save_locked(&st);
            }
        }

        // Recursive filesystem path sandbox enforcement for non-admin principals
        if !principal.paths.unrestricted {
            for out in guard::OUTPUTS.iter().filter(|o| o.op == op.name) {
                let mut at = Some(arguments);
                for part in out.argument.split('.') {
                    at = at.and_then(|v| v.get(part));
                }
                if let Some(text) = at.and_then(|v| v.as_str()).map(str::trim).filter(|t| !t.is_empty()) {
                    let expanded = crate::registry::expand_home(text);
                    principal.paths.check_write(&expanded)?;
                }
            }
            check_read_paths_recursive(op.name, &principal.paths, models_root, arguments, 0, false)?;
        }

        Ok(())
    }

    pub fn record_wall_ms(&self, principal: &Principal, elapsed_ms: u64) {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let chain = Self::budget_chain_locked(&st, principal);
        let has_any_budget = chain.iter().any(|(_, _, b)| b.is_some());
        for (id, _, _) in &chain {
            let usage = st.budgets.entry(id.clone()).or_default();
            usage.wall_ms = usage.wall_ms.saturating_add(elapsed_ms);
        }
        if has_any_budget {
            let _ = Self::save_locked(&st);
        }
    }

    pub fn budget_usage(&self, principal_id: &str) -> BudgetUsage {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .budgets
            .get(principal_id)
            .cloned()
            .unwrap_or_default()
    }

    pub fn record_audit(
        &self,
        principal: &Principal,
        origin: &str,
        op: &str,
        allowed: bool,
        reason: Option<String>,
        duration_ms: Option<u64>,
        node: Option<String>,
    ) {
        let entry = AuditEntry {
            seq: self.audit_seq.fetch_add(1, Ordering::Relaxed),
            ts_utc: now_utc(),
            principal: principal.name.clone(),
            role: principal.role.as_str().to_string(),
            origin: origin.to_string(),
            op: op.to_string(),
            allowed,
            reason,
            duration_ms,
            node,
        };
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if st.audit.len() >= AUDIT_RING_CAPACITY {
            st.audit.pop_front();
        }
        st.audit.push_back(entry.clone());
        if let Some(path) = &st.audit_path {
            if let Some(parent) = path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(path) {
                if let Ok(line) = serde_json::to_string(&entry) {
                    let _ = writeln!(f, "{line}");
                }
            }
        }
    }

    pub fn audit_entries(
        &self,
        limit: usize,
        principal_filter: Option<&str>,
        op_filter: Option<&str>,
        denied_only: bool,
    ) -> Vec<AuditEntry> {
        let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        st.audit
            .iter()
            .rev()
            .filter(|e| !denied_only || !e.allowed)
            .filter(|e| principal_filter.map(|p| e.principal == p).unwrap_or(true))
            .filter(|e| op_filter.map(|o| e.op == o).unwrap_or(true))
            .take(limit)
            .cloned()
            .collect()
    }
}

/// Default location for the persistent auth store (`<config>/tachibana/auth.json`).
pub fn default_auth_path() -> Option<PathBuf> {
    crate::settings::user_path().and_then(|p| p.parent().map(|d| d.join("auth.json")))
}

/// Default location for the persistent cluster peer registry (`<config>/tachibana/cluster.json`).
pub fn default_cluster_path() -> Option<PathBuf> {
    crate::settings::user_path().and_then(|p| p.parent().map(|d| d.join("cluster.json")))
}

/// Default location for the structured audit log (`<config>/tachibana/audit.jsonl`).
pub fn default_audit_path() -> Option<PathBuf> {
    crate::settings::user_path().and_then(|p| p.parent().map(|d| d.join("audit.jsonl")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_registered_op_has_explicit_rbac_role() {
        for op in crate::ops::OPS {
            assert!(
                required_role(op.name).is_some(),
                "operation `{}` is missing an explicit RBAC classification in src/auth.rs",
                op.name
            );
        }
        assert!(required_role("definitely_unknown_future_op").is_none());
    }

    #[test]
    fn password_hashing_demotion_and_scope_attenuation() {
        let auth = AuthManager::new_in_memory();
        auth.upsert_user("alice", Some("correct-horse-99"), Role::Operator, true).unwrap();

        let (cookie, _csrf, principal) = auth.authenticate_password("127.0.0.1", "alice", "correct-horse-99").unwrap();
        assert_eq!(principal.role, Role::Operator);

        // Live demotion takes effect IMMEDIATELY on existing session cookie
        auth.upsert_user("alice", None, Role::Viewer, true).unwrap();
        let (demoted, _) = auth.lookup_session(&cookie).unwrap();
        assert_eq!(demoted.role, Role::Viewer);
        assert!(demoted.can_call("auth_key_create").is_err());

        // Scoped operator key cannot mint a child key outside its own scope or budget
        let (_rec, secret) = auth
            .create_key(
                "scoped-op",
                Role::Operator,
                Some(vec!["auth_key_create".into(), "models".into()]),
                vec!["audit_log".into()],
                Some(Budget { max_calls: Some(5), max_wall_ms: Some(10_000) }),
                None,
                Some("admin".into()),
            )
            .unwrap();
        let parent = auth.authenticate_bearer(&secret).unwrap();
        // Attempting to mint a broader allow_ops fails
        assert!(auth.create_key_as(&parent, "escape", Role::Operator, Some(vec!["generate".into()]), vec![], None, None).is_err());
        // Attempting to exceed call budget fails
        assert!(auth.create_key_as(&parent, "overbudget", Role::Operator, None, vec![], Some(Budget { max_calls: Some(10), max_wall_ms: None }), None).is_err());
        // Valid attenuated child inherits scope, deny_ops, and budget ceiling
        let (child_rec, _) = auth.create_key_as(&parent, "good-child", Role::Viewer, None, vec![], None, None).unwrap();
        assert_eq!(child_rec.allow_ops, Some(vec!["auth_key_create".into(), "models".into()]));
        assert!(child_rec.deny_ops.contains(&"audit_log".to_string()));
        assert_eq!(child_rec.budget.as_ref().and_then(|b| b.max_calls), Some(5));
    }

    #[test]
    fn path_sandbox_blocks_readers_and_traversal() {
        let root = std::env::temp_dir().join("tachibana-sandbox-test-v2");
        let allowed = root.join("workspace");
        let models = root.join("models");
        let _ = std::fs::create_dir_all(&allowed);
        let _ = std::fs::create_dir_all(&models);
        let policy = PathPolicy::sandboxed(vec![allowed.clone()], vec![allowed.clone()]);

        // Recursive reader checks catch score.file, chat_load.path, browse_dir, and model dir paths
        assert!(check_read_paths_recursive("score", &policy, &models, &json!({"file": "/etc/hosts"}), 0, false).is_err());
        assert!(check_read_paths_recursive("chat_load", &policy, &models, &json!({"path": "/etc/passwd"}), 0, false).is_err());
        assert!(check_read_paths_recursive("settings_set", &policy, &models, &json!({"browse_dir": "/etc"}), 0, false).is_err());
        assert!(check_read_paths_recursive("model_info", &policy, &models, &json!({"model": "/etc"}), 0, false).is_err());
        assert!(check_read_paths_recursive("model_info", &policy, &models, &json!({"model": "tiny-dense"}), 0, false).is_ok());
        assert!(check_read_paths_recursive("score", &policy, &models, &json!({"file": allowed.join("ok.txt").to_str().unwrap()}), 0, false).is_ok());
        assert!(check_read_paths_recursive("data_transform", &policy, &models, &json!({"mode": "pick", "path": "items.0.text"}), 0, false).is_ok());
        assert!(check_read_paths_recursive("suite_compare", &policy, &models, &json!({"a": "/etc/passwd", "b": "bare_rel.json"}), 0, false).is_err());
        assert!(check_read_paths_recursive("workflow_run", &policy, &models, &json!({"spec": {"nodes": [{"id": "t1", "kind": "transform", "args": {"path": "items.0.text"}}]}}), 0, false).is_ok());
        assert!(check_read_paths_recursive("probe", &policy, &models, &json!({"vector": "[dim]"}), 0, false).is_ok());
        assert!(policy.check_read(Path::new("../outside_prompts_root_rel.txt"), &models).is_err());
    }

    #[test]
    fn revoke_key_as_enforces_role_and_sibling_budgets_share_parent_quota() {
        let auth = AuthManager::new_in_memory();
        let (_admin_rec, admin_secret) = auth
            .create_key("admin-key", Role::Admin, None, vec![], None, None, Some("root".into()))
            .unwrap();
        let (op_rec, op_secret) = auth
            .create_key(
                "op-parent",
                Role::Operator,
                Some(vec!["auth_key_create".into(), "models".into()]),
                vec![],
                Some(Budget { max_calls: Some(2), max_wall_ms: None }),
                None,
                Some("root".into()),
            )
            .unwrap();
        let op_p = auth.authenticate_bearer(&op_secret).unwrap();
        let admin_p = auth.authenticate_bearer(&admin_secret).unwrap();

        // Operator cannot revoke Admin key, but Admin can revoke Operator key.
        assert!(auth.revoke_key_as(&op_p, &_admin_rec.id).is_err());
        assert!(auth.recheck_principal(&format!("key:{}", _admin_rec.id)).is_some());

        // Zero budget limits are rejected.
        assert!(auth.create_key_as(&op_p, "zero", Role::Viewer, None, vec![], Some(Budget { max_calls: Some(0), max_wall_ms: None }), None).is_err());

        // Two sibling keys share parent's 2-call budget.
        let (_c1, c1_secret) = auth
            .create_key_as(&op_p, "child-1", Role::Viewer, None, vec![], Some(Budget { max_calls: Some(2), max_wall_ms: None }), None)
            .unwrap();
        let (_c2, c2_secret) = auth
            .create_key_as(&op_p, "child-2", Role::Viewer, None, vec![], Some(Budget { max_calls: Some(2), max_wall_ms: None }), None)
            .unwrap();
        let c1 = auth.authenticate_bearer(&c1_secret).unwrap();
        let c2 = auth.authenticate_bearer(&c2_secret).unwrap();
        let models_op = crate::ops::find_op("models").unwrap();
        let root = std::env::temp_dir();

        auth.authorize_call(&c1, models_op, &json!({}), &root).unwrap();
        auth.authorize_call(&c2, models_op, &json!({}), &root).unwrap();
        assert!(auth.authorize_call(&c1, models_op, &json!({}), &root).is_err());
        assert!(auth.authorize_call(&op_p, models_op, &json!({}), &root).is_err());

        assert!(auth.revoke_key_as(&admin_p, &op_rec.id).unwrap());
        assert!(auth.recheck_principal(&op_p.id).is_none());
    }

    #[test]
    fn nonexistent_user_still_executes_argon2_equalizer() {
        let auth = AuthManager::new_in_memory();
        auth.upsert_user("alice", Some("correct-horse-99"), Role::Viewer, true).unwrap();
        // Warm up the static dummy hash
        let _ = dummy_argon2_hash();
        let t_real = std::time::Instant::now();
        assert!(auth.authenticate_password("127.0.0.1", "alice", "wrong-pass").is_err());
        let d_real = t_real.elapsed();
        let t_missing = std::time::Instant::now();
        assert!(auth.authenticate_password("127.0.0.2", "no_such_user_xyz", "wrong-pass").is_err());
        let d_missing = t_missing.elapsed();
        // Both paths executed Argon2id; missing user must not return in microseconds
        assert!(
            d_missing.as_millis() >= 2 && d_real.as_millis() >= 2,
            "expected Argon2id work on both paths (real={d_real:?}, missing={d_missing:?})"
        );
    }

    #[test]
    fn every_schema_path_argument_is_covered_by_sandbox() {
        // Explicit, audited non-filesystem properties whose names happen to contain
        // path/input/dir-like substrings (e.g. JSON field paths, workflow input maps).
        const NON_FS_PROPERTIES: &[(&str, &str)] = &[
            ("workflow_run", "inputs"),
            ("data_transform", "input"),
            ("data_transform", "path"),
            ("latent_direction", "direction"),
            ("workflow_save", "from_path"),
            ("workflow_validate", "from_path"),
            ("workflow_run", "from_path"),
            ("script_compile", "from_path"),
            ("schedule_create", "from_path"),
            ("schedule_create", "inputs"),
            ("batch_fanout", "items"),
            ("corpus_stage", "inputs"),
        ];
        fn is_path_like_prop(name: &str, schema: &Value) -> bool {
            let n = name.to_ascii_lowercase();
            if matches!(
                n.as_str(),
                "path" | "file" | "files" | "dir" | "dirs" | "src" | "source_path"
                    | "input" | "inputs" | "input_path" | "out_dir" | "out_path"
                    | "store" | "ledger" | "registry" | "adapter" | "session_file"
            ) || n.ends_with("_path")
                || n.ends_with("_file")
                || n.ends_with("_dir")
                || n.ends_with("_dirs")
                || n.ends_with("_files")
            {
                return true;
            }
            if let Some(desc) = schema.get("description").and_then(|d| d.as_str()) {
                let dl = desc.to_ascii_lowercase();
                if dl.contains("file path")
                    || dl.contains("directory path")
                    || dl.contains("path on disk")
                    || dl.contains("path to a ")
                    || dl.contains("path to the ")
                {
                    return true;
                }
            }
            false
        }
        fn walk_schema(op: &str, schema: &Value, uncovered: &mut Vec<String>) {
            let Some(obj) = schema.as_object() else { return };
            if let Some(props) = obj.get("properties").and_then(|p| p.as_object()) {
                for (k, prop_schema) in props {
                    if is_path_like_prop(k, prop_schema) {
                        let covered_read = READ_PATH_KEYS.contains(&k.as_str())
                            || MODEL_REF_KEYS.contains(&k.as_str());
                        let covered_write = crate::ops::guard::OUTPUTS
                            .iter()
                            .any(|o| o.op == op && (o.argument == k || o.argument.ends_with(&format!(".{k}"))));
                        let audited_non_fs = NON_FS_PROPERTIES.contains(&(op, k.as_str()));
                        if !covered_read && !covered_write && !audited_non_fs {
                            uncovered.push(format!("{op}.{k}"));
                        }
                    }
                    walk_schema(op, prop_schema, uncovered);
                }
            }
            if let Some(items) = obj.get("items") {
                walk_schema(op, items, uncovered);
            }
            for comb in ["anyOf", "oneOf", "allOf"] {
                if let Some(arr) = obj.get(comb).and_then(|v| v.as_array()) {
                    for sub in arr {
                        walk_schema(op, sub, uncovered);
                    }
                }
            }
        }
        let mut uncovered = Vec::new();
        for op in crate::ops::OPS {
            let schema = (op.schema)();
            walk_schema(op.name, &schema, &mut uncovered);
        }
        assert!(
            uncovered.is_empty(),
            "schema properties look like filesystem paths but are NOT covered by READ_PATH_KEYS, guard::OUTPUTS, or NON_FS_PROPERTIES: {uncovered:?}"
        );
    }
}
