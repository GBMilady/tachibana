// 0 Security: Authenticated principal card, Argon2id User management, Scoped Bearer API
// Key minting/revocation (with op allow-lists & execution budgets), and live Audit Log viewer.

import { useEffect, useState } from "react";
import { call } from "../bus/client";
import { errorText } from "../bus/errors";
import { OP } from "../gen/ids";
import { status } from "../store/store";

interface UserRow {
  username: string;
  role: string;
  active: boolean;
  created_utc: string;
  last_login_utc?: string | null;
}

interface KeyRow {
  id: string;
  prefix: string;
  label: string;
  role: string;
  revoked: boolean;
  created_utc: string;
  budget?: { max_calls?: number; max_wall_ms?: number } | null;
}

interface AuditRow {
  seq: number;
  ts_utc: string;
  principal: string;
  role: string;
  origin: string;
  op: string;
  allowed: boolean;
  reason?: string | null;
  duration_ms?: number | null;
  node?: string | null;
}

export function SecurityView() {
  const [whoami, setWhoami] = useState<Record<string, unknown> | null>(null);
  const [users, setUsers] = useState<UserRow[]>([]);
  const [keys, setKeys] = useState<KeyRow[]>([]);
  const [audit, setAudit] = useState<AuditRow[]>([]);
  const [deniedOnly, setDeniedOnly] = useState(false);

  // User create form
  const [newUser, setNewUser] = useState("");
  const [newPass, setNewPass] = useState("");
  const [newUserRole, setNewUserRole] = useState<"viewer" | "researcher" | "operator" | "admin">("researcher");

  // API key form
  const [keyLabel, setKeyLabel] = useState("");
  const [keyRole, setKeyRole] = useState<"viewer" | "researcher" | "operator" | "admin">("researcher");
  const [keyMaxCalls, setKeyMaxCalls] = useState("");
  const [keyAllowOps, setKeyAllowOps] = useState("");
  const [mintedSecret, setMintedSecret] = useState<string | null>(null);

  useEffect(() => {
    void refresh(false);
  }, []);

  async function refresh(onlyDenied: boolean): Promise<void> {
    try {
      const w = (await call(OP.auth_whoami, {})) as Record<string, unknown>;
      setWhoami(w);
    } catch {
      // ignore
    }
    try {
      const u = (await call(OP.auth_users, {})) as { users?: UserRow[] };
      setUsers(u.users ?? []);
    } catch {
      setUsers([]);
    }
    try {
      const k = (await call(OP.auth_keys, {})) as { keys?: KeyRow[] };
      setKeys(k.keys ?? []);
    } catch {
      setKeys([]);
    }
    try {
      const a = (await call(OP.audit_log, { limit: 80, denied_only: onlyDenied })) as { entries?: AuditRow[] };
      setAudit(a.entries ?? []);
    } catch {
      setAudit([]);
    }
  }

  async function upsertUser(): Promise<void> {
    try {
      await call(OP.auth_user_upsert, {
        username: newUser.trim(),
        password: newPass || undefined,
        role: newUserRole,
        active: true,
      });
      setNewUser("");
      setNewPass("");
      await refresh(deniedOnly);
      status("Saved user account.");
    } catch (e) {
      status(`User save failed: ${errorText(e)}`, "error");
    }
  }

  async function deleteUser(username: string): Promise<void> {
    try {
      await call(OP.auth_user_delete, { username });
      await refresh(deniedOnly);
      status(`Deleted user ${username}`);
    } catch (e) {
      status(`Delete failed: ${errorText(e)}`, "error");
    }
  }

  async function createKey(): Promise<void> {
    try {
      const allowOps = keyAllowOps.split(",").map((s) => s.trim()).filter(Boolean);
      const res = (await call(OP.auth_key_create, {
        label: keyLabel.trim(),
        role: keyRole,
        allow_ops: allowOps.length > 0 ? allowOps : undefined,
        max_calls: keyMaxCalls ? Number(keyMaxCalls) : undefined,
      })) as { token?: string };
      setMintedSecret(res.token ?? null);
      setKeyLabel("");
      setKeyAllowOps("");
      setKeyMaxCalls("");
      await refresh(deniedOnly);
      status("Minted scoped Bearer API key (copy it now — shown once).");
    } catch (e) {
      status(`Create key failed: ${errorText(e)}`, "error");
    }
  }

  async function revokeKey(id: string): Promise<void> {
    try {
      await call(OP.auth_key_revoke, { id });
      await refresh(deniedOnly);
      status(`Revoked API key ${id}`);
    } catch (e) {
      status(`Revoke failed: ${errorText(e)}`, "error");
    }
  }

  return (
    <div className="plat-view">
      <div className="plat-head">
        <div>
          <div className="plat-title">Security, RBAC/ACL &amp; Audit Control Plane</div>
          <div className="plat-sub">
            Manage Argon2id accounts, mint scoped Bearer API keys (`tch_...`) for remote TUI/CLI/Agents/Cluster peers, and inspect the live security audit trail.
          </div>
        </div>
        <button type="button" className="plat-btn" onClick={() => void refresh(deniedOnly)}>Refresh</button>
      </div>

      {whoami && (
        <div className="plat-card">
          <div className="plat-title">Active Principal</div>
          <pre className="plat-pre">{JSON.stringify(whoami, null, 2)}</pre>
        </div>
      )}

      {mintedSecret && (
        <div className="plat-secret-banner">
          <div><strong>NEW API KEY (shown once — copy now):</strong></div>
          <div><code>{mintedSecret}</code></div>
          <div className="plat-actions">
            <button type="button" className="plat-btn good" onClick={() => { void navigator.clipboard?.writeText(mintedSecret); status("Copied API key."); }}>
              Copy Token
            </button>
            <button type="button" className="plat-btn" onClick={() => setMintedSecret(null)}>Dismiss</button>
          </div>
        </div>
      )}

      <div className="plat-two">
        {/* Users */}
        <div className="plat-card">
          <div className="plat-title">Users ({users.length})</div>
          <div className="plat-form-row">
            <label className="login-field">
              <span>Username</span>
              <input className="plat-input" value={newUser} onChange={(e) => setNewUser(e.target.value)} />
            </label>
            <label className="login-field">
              <span>Password (min 8)</span>
              <input className="plat-input" type="password" value={newPass} onChange={(e) => setNewPass(e.target.value)} />
            </label>
            <label className="login-field">
              <span>Role</span>
              <select className="plat-select" value={newUserRole} onChange={(e) => setNewUserRole(e.target.value as typeof newUserRole)}>
                <option value="viewer">viewer</option>
                <option value="researcher">researcher</option>
                <option value="operator">operator</option>
                <option value="admin">admin</option>
              </select>
            </label>
            <button type="button" className="plat-btn primary" onClick={() => void upsertUser()}>Add / Update</button>
          </div>
          <table className="plat-table">
            <thead>
              <tr><th>User</th><th>Role</th><th>Active</th><th>Last Login</th><th>Action</th></tr>
            </thead>
            <tbody>
              {users.map((u) => (
                <tr key={u.username}>
                  <td>{u.username}</td>
                  <td>{u.role}</td>
                  <td>{String(u.active)}</td>
                  <td>{u.last_login_utc ?? "never"}</td>
                  <td><button type="button" className="plat-btn danger" onClick={() => void deleteUser(u.username)}>Delete</button></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {/* Scoped API Keys */}
        <div className="plat-card">
          <div className="plat-title">Scoped Bearer API Keys ({keys.length})</div>
          <div className="plat-form-row">
            <label className="login-field">
              <span>Label</span>
              <input className="plat-input" placeholder="agent-interp-1" value={keyLabel} onChange={(e) => setKeyLabel(e.target.value)} />
            </label>
            <label className="login-field">
              <span>Role</span>
              <select className="plat-select" value={keyRole} onChange={(e) => setKeyRole(e.target.value as typeof keyRole)}>
                <option value="viewer">viewer</option>
                <option value="researcher">researcher</option>
                <option value="operator">operator</option>
                <option value="admin">admin</option>
              </select>
            </label>
            <label className="login-field">
              <span>Max Calls</span>
              <input className="plat-input" type="number" min={1} placeholder="unlimited" value={keyMaxCalls} onChange={(e) => setKeyMaxCalls(e.target.value)} />
            </label>
            <label className="login-field">
              <span>Allow Ops (csv, optional)</span>
              <input className="plat-input" placeholder="models,trace_flow" value={keyAllowOps} onChange={(e) => setKeyAllowOps(e.target.value)} />
            </label>
            <button type="button" className="plat-btn primary" onClick={() => void createKey()}>Mint Key</button>
          </div>
          <table className="plat-table">
            <thead>
              <tr><th>Prefix</th><th>Label</th><th>Role</th><th>Budget</th><th>Status</th><th>Action</th></tr>
            </thead>
            <tbody>
              {keys.map((k) => (
                <tr key={k.id}>
                  <td>{k.prefix}…</td>
                  <td>{k.label}</td>
                  <td>{k.role}</td>
                  <td>{k.budget?.max_calls ? `${k.budget.max_calls} calls` : "∞"}</td>
                  <td><span className={`plat-badge ${k.revoked ? "denied" : "ok"}`}>{k.revoked ? "revoked" : "active"}</span></td>
                  <td>
                    {!k.revoked && <button type="button" className="plat-btn danger" onClick={() => void revokeKey(k.id)}>Revoke</button>}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Audit Log */}
      <div className="plat-card">
        <div className="plat-card-head">
          <span className="plat-title">Structured Audit Log ({audit.length})</span>
          <label className="plat-actions">
            <input
              type="checkbox"
              checked={deniedOnly}
              onChange={(e) => {
                setDeniedOnly(e.target.checked);
                void refresh(e.target.checked);
              }}
            />
            <span className="plat-sub">Denied / Forbidden only</span>
          </label>
        </div>
        <table className="plat-table">
          <thead>
            <tr><th>Time (UTC)</th><th>Principal</th><th>Role</th><th>Origin</th><th>Op</th><th>Verdict</th><th>ms</th></tr>
          </thead>
          <tbody>
            {audit.map((a) => (
              <tr key={a.seq}>
                <td>{a.ts_utc}</td>
                <td>{a.principal}</td>
                <td>{a.role}</td>
                <td>{a.origin}</td>
                <td>{a.op}</td>
                <td><span className={`plat-badge ${a.allowed ? "ok" : "denied"}`}>{a.allowed ? "allow" : `deny: ${a.reason ?? ""}`}</span></td>
                <td>{a.duration_ms ?? "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
