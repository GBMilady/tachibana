//! Security, user management, scoped API key lifecycle, and audit log operations.

use super::{args, bad, Ctx, JobCtl};
use crate::auth::{Budget, Principal, Role};
use crate::bus;
use anyhow::Result;
use serde::Deserialize;
use serde_json::{json, Value};

fn active_principal() -> Principal {
    bus::caller().map(|c| c.principal).unwrap_or_else(Principal::local_admin)
}

// ---- auth_whoami ---------------------------------------------------------------------------

pub fn auth_whoami_schema() -> Value {
    json!({"type": "object", "properties": {}, "additionalProperties": false})
}

pub fn auth_whoami(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    if a.as_object().map(|o| !o.is_empty()).unwrap_or(!a.is_null()) {
        return Err(bad("auth_whoami takes no arguments (besides mem_guard)"));
    }
    let p = active_principal();
    let usage = ctx.auth.budget_usage(&p.id);
    let (node_id, node_name, tags) = ctx.cluster.local_identity();
    Ok(ctx.finish(
        "auth_whoami",
        json!({
            "principal": {
                "id": p.id,
                "name": p.name,
                "role": p.role,
                "auth_method": p.auth_method,
                "allow_ops": p.allow_ops,
                "deny_ops": p.deny_ops,
                "budget": p.budget,
                "budget_usage": usage,
                "sandboxed": !p.paths.unrestricted,
            },
            "node": {
                "id": node_id,
                "name": node_name,
                "tags": tags,
            }
        }),
        &[],
    ))
}

// ---- auth_users ----------------------------------------------------------------------------

pub fn auth_users_schema() -> Value {
    json!({"type": "object", "properties": {}, "additionalProperties": false})
}

pub fn auth_users(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    if a.as_object().map(|o| !o.is_empty()).unwrap_or(!a.is_null()) {
        return Err(bad("auth_users takes no arguments (besides mem_guard)"));
    }
    let users: Vec<Value> = ctx.auth.list_users().iter().map(|u| u.public_json()).collect();
    Ok(ctx.finish("auth_users", json!({"count": users.len(), "users": users}), &[]))
}

// ---- auth_user_upsert ----------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct UserUpsertArgs {
    username: String,
    #[serde(default)]
    password: Option<String>,
    #[serde(default = "default_researcher")]
    role: String,
    #[serde(default = "default_true")]
    active: bool,
}

fn default_researcher() -> String {
    "researcher".into()
}
fn default_true() -> bool {
    true
}

pub fn auth_user_upsert_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "username": {"type": "string", "description": "Username (1 to 64 ASCII letters, digits, '_', '-' or '.')."},
            "password": {"type": "string", "description": "Password (min 8 chars, hashed with Argon2id). Required when creating a new user; optional on update."},
            "role": {"type": "string", "enum": ["viewer", "researcher", "operator", "admin"], "default": "researcher", "description": "RBAC privilege tier."},
            "active": {"type": "boolean", "default": true, "description": "Whether the account can sign in (default true)."}
        },
        "required": ["username"],
        "additionalProperties": false
    })
}

pub fn auth_user_upsert(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: UserUpsertArgs = args(a)?;
    let role = Role::parse(&a.role).ok_or_else(|| bad(format!("invalid role {:?} (viewer, researcher, operator, admin)", a.role)))?;
    let rec = ctx.auth.upsert_user(&a.username, a.password.as_deref(), role, a.active)?;
    Ok(ctx.finish("auth_user_upsert", json!({"user": rec.public_json()}), &[]))
}

// ---- auth_user_delete ----------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct UserDeleteArgs {
    username: String,
}

pub fn auth_user_delete_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "username": {"type": "string", "description": "Username to delete (also revokes all active sessions for that user)."}
        },
        "required": ["username"],
        "additionalProperties": false
    })
}

pub fn auth_user_delete(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: UserDeleteArgs = args(a)?;
    let deleted = ctx.auth.delete_user(&a.username)?;
    Ok(ctx.finish("auth_user_delete", json!({"username": a.username, "deleted": deleted}), &[]))
}

// ---- auth_keys -----------------------------------------------------------------------------

pub fn auth_keys_schema() -> Value {
    json!({"type": "object", "properties": {}, "additionalProperties": false})
}

pub fn auth_keys(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    if a.as_object().map(|o| !o.is_empty()).unwrap_or(!a.is_null()) {
        return Err(bad("auth_keys takes no arguments (besides mem_guard)"));
    }
    let keys: Vec<Value> = ctx.auth.list_keys().iter().map(|k| k.public_json()).collect();
    Ok(ctx.finish("auth_keys", json!({"count": keys.len(), "keys": keys}), &[]))
}

// ---- auth_key_create -----------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct KeyCreateArgs {
    label: String,
    #[serde(default = "default_researcher")]
    role: String,
    #[serde(default)]
    allow_ops: Option<Vec<String>>,
    #[serde(default)]
    deny_ops: Vec<String>,
    #[serde(default)]
    max_calls: Option<u64>,
    #[serde(default)]
    max_wall_ms: Option<u64>,
    #[serde(default)]
    expires_utc: Option<String>,
}

pub fn auth_key_create_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "label": {"type": "string", "description": "Human-readable name for the API key (e.g. 'agent-interp-1' or 'homelab-peer-gpu2')."},
            "role": {"type": "string", "enum": ["viewer", "researcher", "operator", "admin"], "default": "researcher", "description": "RBAC privilege tier granted to this key."},
            "allow_ops": {"type": "array", "items": {"type": "string"}, "description": "Optional explicit list of operations this key is restricted to."},
            "deny_ops": {"type": "array", "items": {"type": "string"}, "description": "Operations explicitly denied to this key."},
            "max_calls": {"type": "integer", "minimum": 1, "description": "Optional maximum cumulative op calls permitted for this key."},
            "max_wall_ms": {"type": "integer", "minimum": 1, "description": "Optional maximum cumulative execution wall time in milliseconds."},
            "expires_utc": {"type": "string", "description": "Optional RFC-3339 expiration timestamp (UTC)."}
        },
        "required": ["label"],
        "additionalProperties": false
    })
}

pub fn auth_key_create(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: KeyCreateArgs = args(a)?;
    let role = Role::parse(&a.role).ok_or_else(|| bad(format!("invalid role {:?} (viewer, researcher, operator, admin)", a.role)))?;
    let caller_p = active_principal();
    if role > caller_p.role {
        return Err(super::forbidden(format!(
            "cannot mint an API key with role {role} higher than caller role {}",
            caller_p.role
        )));
    }
    let budget = if a.max_calls.is_some() || a.max_wall_ms.is_some() {
        Some(Budget { max_calls: a.max_calls, max_wall_ms: a.max_wall_ms })
    } else {
        None
    };
    let (rec, secret) = ctx.auth.create_key_as(
        &caller_p,
        &a.label,
        role,
        a.allow_ops,
        a.deny_ops,
        budget,
        a.expires_utc,
    )?;
    Ok(ctx.finish(
        "auth_key_create",
        json!({
            "key": rec.public_json(),
            "token": secret,
            "notice": "Save this token now; it is hashed on disk and will never be shown again."
        }),
        &[],
    ))
}

// ---- auth_key_revoke -----------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct KeyRevokeArgs {
    id: String,
}

pub fn auth_key_revoke_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "id": {"type": "string", "description": "Key id (`key_<id>`) or key prefix (`tch_<prefix>`) to revoke immediately."}
        },
        "required": ["id"],
        "additionalProperties": false
    })
}

pub fn auth_key_revoke(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: KeyRevokeArgs = args(a)?;
    let caller_p = active_principal();
    let revoked = ctx.auth.revoke_key_as(&caller_p, &a.id)?;
    Ok(ctx.finish("auth_key_revoke", json!({"id": a.id, "revoked": revoked}), &[]))
}

// ---- audit_log -----------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct AuditLogArgs {
    #[serde(default = "default_limit")]
    limit: usize,
    #[serde(default)]
    principal: Option<String>,
    #[serde(default)]
    op: Option<String>,
    #[serde(default)]
    denied_only: bool,
}

fn default_limit() -> usize {
    100
}

pub fn audit_log_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "limit": {"type": "integer", "minimum": 1, "maximum": 2048, "default": 100, "description": "Maximum audit records to return (newest first, default 100)."},
            "principal": {"type": "string", "description": "Filter by principal name."},
            "op": {"type": "string", "description": "Filter by operation name."},
            "denied_only": {"type": "boolean", "default": false, "description": "Return only denied/forbidden calls (default false)."}
        },
        "additionalProperties": false
    })
}

pub fn audit_log(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: AuditLogArgs = args(a)?;
    let entries = ctx.auth.audit_entries(
        a.limit.clamp(1, 2048),
        a.principal.as_deref(),
        a.op.as_deref(),
        a.denied_only,
    );
    Ok(ctx.finish("audit_log", json!({"count": entries.len(), "entries": entries}), &[]))
}
