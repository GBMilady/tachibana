# Security, Authentication, RBAC & Audit

Tachibana separates local developer convenience (`tachibana web`) from networked multi-user deployment (`tachibana serve`), while routing **every** call through one central authorization check in `Call::run` (`src/bus.rs` → `src/auth.rs`).

## Authentication Surfaces

### 1. Local Single-User Mode (`tachibana web`)
- Binds strictly to `127.0.0.1`.
- Opens browser sessions via a single-use 256-bit `?k=` URL code, setting an `HttpOnly; SameSite=Strict` cookie and injecting a per-session CSRF token into `<meta name="tachibana-token">`.
- Enforces `Host`, `Origin`, `Sec-Fetch-Site`, and rejects `OPTIONS` with `405` (see [docs/web.md](web.md)).

### 2. Production Network Mode (`tachibana serve`)
- Gates every `/api/*` and `/mcp` endpoint behind authentication (returns `401 Unauthorized` when unauthenticated).
- **Web Login Gate**: Serves the SPA shell so users sign in via `POST /api/auth/login` (Argon2id password check) or `POST /api/auth/token-login` (scoped Bearer API key exchange). Login sets `HttpOnly; SameSite=Strict` (plus `Secure` when TLS or `--trust-proxy` HTTPS is active) and returns a CSRF token required in `X-Tachibana-Token`.
- **Programmatic Clients & Agents**: Authenticate via `Authorization: Bearer tch_<secret>` on `/api/v1/call`, `/api/v1/cancel`, `/api/v1/events`, and `/mcp`.
- **Brute-Force Protection**: Per-IP sliding-window rate limiter blocks IPs after 10 failed logins in 5 minutes (`429 Too Many Requests`). When `--trust-proxy` is enabled, the rightmost reverse-proxy-appended `X-Forwarded-For` address is used so clients cannot spoof past the limiter. Argon2id password hashing and verification execute off the global auth lock and on Tokio blocking workers.
- **Session Freshness**: Browser session cookies store only the principal reference and re-resolve live user/key state on every request, so role demotions, account deactivation, and key revocations take effect immediately rather than waiting for cookie expiry.
- **Bootstrap & Offline Management**: On first start with an empty auth store, `tachibana serve` creates an initial admin user (using `--admin-user` / `--admin-password` / `TACHIBANA_ADMIN_PASSWORD`, or printing a generated random password). Manage credentials offline with `tachibana auth init|user|key`.

## RBAC Privilege Tiers

Every operation in the registry maps explicitly to a minimum tier in `src/auth.rs` (**fail-closed**: any unlisted operation is denied by default). Remote peer routing (`"node"` on `/api/v1/call`, `cluster_dispatch`, and `cluster_broadcast`) enforces both `cluster_dispatch` permission and full inner-operation RBAC, op-scope, sandbox, budget, and audit checks locally before forwarding with a peer token.

| Tier | Capabilities | Example Operations |
|---|---|---|
| `viewer` | Read-only discovery, telemetry, inspection, transforms, artifact reads | `models`, `model_info`, `tokenize`, `describe`, `resources`, `cluster_nodes`, `workflow_list`, `workflow_load`, `notebook_list`, `schedule_list`, `artifacts_list`, `artifact_read`, `auth_whoami` |
| `researcher` | All `viewer` ops plus inference, evals, tracing, 3D `trace_flow`, steering, chats, runs, workflows, scripts, harness runs, cluster dispatch & broadcast, creating schedules | `generate`, `compare`, `eval`, `bench`, `trace_flow`, `steer_fit`, `workflow_run`, `workflow_save`, `script_run`, `notebook_save`, `schedule_create`, `harness_run`, `cluster_dispatch`, `cluster_broadcast` |
| `operator` | All `researcher` ops plus cache/adapter/policy management, cluster membership, API key lifecycle, audit logs, schedule control, harness approval gates | `resources_policy`, `model_unload`, `adapter_load`, `settings_set`, `cluster_node_add`, `cluster_node_remove`, `auth_keys`, `auth_key_create`, `auth_key_revoke`, `audit_log`, `schedule_control`, `harness_control` (`approve`/`reject`), `workflow_delete` |
| `admin` | Unrestricted access including user account CRUD, arbitrary settings file writes, and server shutdown (`/api/quit`) | `auth_users`, `auth_user_upsert`, `auth_user_delete`, `settings_write` |

## Scoped API Keys & Execution Budgets

API keys (`auth_key_create` or `tachibana auth key create`) carry:
- **192 bits of OS entropy** (`tch_...`), hashed with SHA-256 on disk (`auth.json`, mode `0600`) and verified in constant time. The plaintext token is returned once at creation.
- **Role ceiling & monotonic attenuation**: Callers can never mint a key higher than their own tier, expand outside their own `allow_ops`, remove inherited `deny_ops`, or exceed their remaining `max_calls` / `max_wall_ms` budget.
- **Explicit op scoping**: Optional `allow_ops` (restricts the key to an exact subset of operations) and `deny_ops`.
- **Persistent execution budgets**: Optional `max_calls` and `max_wall_ms` enforced at every call (`403 Forbidden` once exhausted) and persisted to `auth.json` across daemon restarts.
- **Expiration & instant revocation**: Optional RFC-3339 `expires_utc`; `auth_key_revoke` invalidates the key and any browser sessions derived from it immediately.

## Filesystem Path Sandboxing & Tenant Bus Isolation

Under `tachibana serve`, non-admin principals (`viewer`, `researcher`, `operator`) are bound to a `PathPolicy` and tenant-isolated event bus:
- **Recursive read-path enforcement**: Every path-bearing argument (`path`, `file`, `files`, `dir`, `store`, `script_path`, `adapter`, `vector`, `session_file`, etc.) and any filesystem path supplied as a model reference is checked recursively against the models root and configured `--data-dir` directories, plus defense-in-depth inside `Ctx::resolve`.
- **Write-path enforcement**: Every output in `guard::OUTPUTS` must resolve inside configured `--data-dir` directories (default: `<root>/reports`, `<root>/files`, `<root>/flags`) and never into the models root itself.
- **Canonicalization**: Targets are canonicalized via nearest existing ancestor (`canonical_or_ancestor`) to block `..` and symlink traversal escapes.
- **Tenant Bus & SSE Hardening**: Every event on tenant-scoped topics (`call:`, `run:`, `chat:`, `job:`, `harness:`, `workflow:`, `script:`, `schedule:`) is stamped with its owning principal and filtered on `/api/events`, `/mcp`, and the `events` op (admins see all topics). Call IDs carry CSPRNG entropy and `/api/cancel` checks principal ownership. SSE clients fan out asynchronously from a single shared broadcast channel with global and per-principal caps; TLS accepts enforce a 10-second handshake timeout and connection cap.

## Audit Trail

Every login, allowed operation, and denied/forbidden attempt is recorded with `{seq, ts_utc, principal, role, origin, op, allowed, reason, duration_ms, node}` in memory (2,048 entries) and appended to `--audit-file` (`audit.jsonl`). Inspect via `audit_log` or the web `0 Security` console.
