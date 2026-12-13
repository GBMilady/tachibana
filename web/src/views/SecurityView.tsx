// 0 Security: Authenticated principal card, Argon2id User management, Scoped Bearer API
// Key minting/revocation (with op allow-lists & execution budgets), and virtualized,
// sortable, searchable Audit Log powered by TanStack Query + TanStack Table + TanStack Virtual.

import { useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { call } from "../bus/client";
import { errorText } from "../bus/errors";
import { QKEY } from "../bus/query";
import { DataTable } from "../components/ui/DataTable";
import type { DataTableColumn } from "../components/ui/DataTable";
import { OP } from "../gen/ids";
import { parseDeepLink } from "../shell/router";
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
  const qc = useQueryClient();
  const [deniedOnly, setDeniedOnly] = useState(() =>
    typeof location !== "undefined" ? parseDeepLink(location.hash).params.denied === "1" : false,
  );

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

  const whoamiQ = useQuery({
    queryKey: QKEY.authWhoami,
    queryFn: async () => (await call(OP.auth_whoami, {})) as Record<string, unknown>,
  });

  const usersQ = useQuery({
    queryKey: QKEY.authUsers,
    queryFn: async () => {
      const u = (await call(OP.auth_users, {})) as { users?: UserRow[] };
      return u.users ?? [];
    },
  });

  const keysQ = useQuery({
    queryKey: QKEY.authKeys,
    queryFn: async () => {
      const k = (await call(OP.auth_keys, {})) as { keys?: KeyRow[] };
      return k.keys ?? [];
    },
  });

  const auditQ = useQuery({
    queryKey: QKEY.auditLog(deniedOnly),
    queryFn: async () => {
      const a = (await call(OP.audit_log, { limit: 250, denied_only: deniedOnly })) as { entries?: AuditRow[] };
      return a.entries ?? [];
    },
  });

  const refreshAll = () => {
    void qc.invalidateQueries({ queryKey: ["security"] });
  };

  const upsertUserMut = useMutation({
    mutationFn: async () => {
      await call(OP.auth_user_upsert, {
        username: newUser.trim(),
        password: newPass || undefined,
        role: newUserRole,
        active: true,
      });
    },
    onSuccess: () => {
      setNewUser("");
      setNewPass("");
      refreshAll();
      status("Saved user account.");
    },
    onError: (e) => status(`User save failed: ${errorText(e)}`, "error"),
  });

  const deleteUserMut = useMutation({
    mutationFn: async (username: string) => {
      await call(OP.auth_user_delete, { username });
      return username;
    },
    onSuccess: (username) => {
      refreshAll();
      status(`Deleted user ${username}`);
    },
    onError: (e) => status(`Delete failed: ${errorText(e)}`, "error"),
  });

  const createKeyMut = useMutation({
    mutationFn: async () => {
      const allowOps = keyAllowOps.split(",").map((s) => s.trim()).filter(Boolean);
      return (await call(OP.auth_key_create, {
        label: keyLabel.trim(),
        role: keyRole,
        allow_ops: allowOps.length > 0 ? allowOps : undefined,
        max_calls: keyMaxCalls ? Number(keyMaxCalls) : undefined,
      })) as { token?: string };
    },
    onSuccess: (res) => {
      setMintedSecret(res.token ?? null);
      setKeyLabel("");
      setKeyAllowOps("");
      setKeyMaxCalls("");
      refreshAll();
      status("Minted scoped Bearer API key (copy it now — shown once).");
    },
    onError: (e) => status(`Create key failed: ${errorText(e)}`, "error"),
  });

  const revokeKeyMut = useMutation({
    mutationFn: async (id: string) => {
      await call(OP.auth_key_revoke, { id });
      return id;
    },
    onSuccess: (id) => {
      refreshAll();
      status(`Revoked API key ${id}`);
    },
    onError: (e) => status(`Revoke failed: ${errorText(e)}`, "error"),
  });

  const users = usersQ.data ?? [];
  const keys = keysQ.data ?? [];
  const audit = auditQ.data ?? [];
  const whoami = whoamiQ.data ?? null;

  const userColumns = useMemo<DataTableColumn<UserRow>[]>(
    () => [
      { accessorKey: "username", header: "User" },
      { accessorKey: "role", header: "Role" },
      {
        accessorKey: "active",
        header: "Active",
        cell: (info) => String(info.getValue()),
      },
      {
        accessorKey: "last_login_utc",
        header: "Last Login",
        cell: (info) => String(info.getValue() ?? "never"),
      },
      {
        id: "action",
        header: "Action",
        enableSorting: false,
        cell: ({ row }) => (
          <button
            type="button"
            className="plat-btn danger"
            onClick={() => deleteUserMut.mutate(row.original.username)}
          >
            Delete
          </button>
        ),
      },
    ],
    [deleteUserMut],
  );

  const keyColumns = useMemo<DataTableColumn<KeyRow>[]>(
    () => [
      {
        accessorKey: "prefix",
        header: "Prefix",
        cell: (info) => `${String(info.getValue())}…`,
      },
      { accessorKey: "label", header: "Label" },
      { accessorKey: "role", header: "Role" },
      {
        id: "budget",
        header: "Budget",
        accessorFn: (r) => r.budget?.max_calls ?? Number.POSITIVE_INFINITY,
        cell: ({ row }) => (row.original.budget?.max_calls ? `${row.original.budget.max_calls} calls` : "∞"),
      },
      {
        accessorKey: "revoked",
        header: "Status",
        cell: ({ row }) => (
          <span className={`plat-badge ${row.original.revoked ? "denied" : "ok"}`}>
            {row.original.revoked ? "revoked" : "active"}
          </span>
        ),
      },
      {
        id: "action",
        header: "Action",
        enableSorting: false,
        cell: ({ row }) =>
          !row.original.revoked ? (
            <button type="button" className="plat-btn danger" onClick={() => revokeKeyMut.mutate(row.original.id)}>
              Revoke
            </button>
          ) : null,
      },
    ],
    [revokeKeyMut],
  );

  const auditColumns = useMemo<DataTableColumn<AuditRow>[]>(
    () => [
      { accessorKey: "ts_utc", header: "Time (UTC)" },
      { accessorKey: "principal", header: "Principal" },
      { accessorKey: "role", header: "Role" },
      { accessorKey: "origin", header: "Origin" },
      { accessorKey: "op", header: "Op" },
      {
        id: "verdict",
        header: "Verdict",
        accessorFn: (r) => (r.allowed ? "allow" : `deny: ${r.reason ?? ""}`),
        cell: ({ row }) => (
          <span className={`plat-badge ${row.original.allowed ? "ok" : "denied"}`}>
            {row.original.allowed ? "allow" : `deny: ${row.original.reason ?? ""}`}
          </span>
        ),
      },
      {
        accessorKey: "duration_ms",
        header: "ms",
        cell: (info) => (info.getValue() === null || info.getValue() === undefined ? "—" : String(info.getValue())),
      },
    ],
    [],
  );

  return (
    <div className="plat-view">
      <div className="plat-head">
        <div>
          <div className="plat-title">Security &amp; Access</div>
          <div className="plat-sub">
            Manage accounts, mint scoped API keys for clients and cluster peers, and read the audit trail.
          </div>
        </div>
        <button type="button" className="plat-btn" onClick={refreshAll}>
          {auditQ.isFetching || usersQ.isFetching ? "Refreshing…" : "Refresh"}
        </button>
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
            <button type="button" className="plat-btn good" onClick={() => { void navigator.clipboard?.writeText(mintedSecret); status("Copied API key"); }}>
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
            <button type="button" className="plat-btn primary" disabled={upsertUserMut.isPending} onClick={() => upsertUserMut.mutate()}>
              Add / Update
            </button>
          </div>
          <DataTable
            data={users}
            columns={userColumns}
            ariaLabel="Users table"
            emptyText="No users found."
            getRowId={(u) => u.username}
          />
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
            <button type="button" className="plat-btn primary" disabled={createKeyMut.isPending} onClick={() => createKeyMut.mutate()}>
              Mint Key
            </button>
          </div>
          <DataTable
            data={keys}
            columns={keyColumns}
            ariaLabel="Scoped API keys table"
            emptyText="No API keys minted."
            getRowId={(k) => k.id}
          />
        </div>
      </div>

      {/* Virtualized, Sortable, Filterable Audit Log */}
      <div className="plat-card">
        <div className="plat-card-head">
          <span className="plat-title">Structured Audit Log ({audit.length})</span>
          <label className="plat-check">
            <input
              type="checkbox"
              checked={deniedOnly}
              onChange={(e) => setDeniedOnly(e.target.checked)}
            />
            <span>Denied / Forbidden only</span>
          </label>
        </div>
        <DataTable
          data={audit}
          columns={auditColumns}
          searchPlaceholder="Filter audit log by principal, op, origin, verdict…"
          ariaLabel="Structured audit log"
          emptyText="No audit entries."
          virtualized
          maxHeight={340}
          getRowId={(a) => String(a.seq)}
        />
      </div>
    </div>
  );
}
