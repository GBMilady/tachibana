# Security, Threat Model, RBAC & Operations

Tachibana separates local single-user convenience (`tachibana web`) from networked multi-user deployment (`tachibana serve`), while routing **every** operation call through one central authorization gate in `Call::run` (`src/bus.rs` -> `src/auth.rs`). For low-level wire, header, and cryptographic implementation details, see [technical-reference.md](technical-reference.md#7-security-and-networking).

## Threat Model Across Surfaces

| Surface | Exposure & Trust Boundary | Primary Controls |
|---|---|---|
| Local browser (`tachibana web`) | Loopback `127.0.0.1` only; untrusted browser tabs / cross-origin pages on the same machine | Single-use 256-bit `?k=` URL login code, `HttpOnly; SameSite=Strict` cookie, `<meta name="tachibana-token">` CSRF token, strict `Host` / `Origin` / `Sec-Fetch-Site` validation, `OPTIONS` -> `405` ([web.md](web.md)) |
| Production daemon (`tachibana serve`) | Multi-user LAN / VPN / reverse-proxied HTTPS; untrusted remote clients and multi-tenant API keys | Mandatory auth on `/api/*` and `/mcp` (`401` otherwise), Argon2id password hashing + timing equalization, scoped Bearer `tch_<secret>` keys, fail-closed RBAC, recursive path sandbox, tenant-isolated bus/SSE, native Rustls TLS (`10 s` handshake timeout, `512`-connection cap), `16 MiB` request body cap |
| MCP (`tachibana mcp` & `/mcp`) | Local stdio agent process or remote Streamable HTTP agent client | `tools/list` filtered per principal; every `tools/call`, `resources/list`, and `resources/read` passes RBAC, budget, ownership, and audit checks; `GET /mcp` SSE stream filtered by tenant |
| Outbound external providers | `openai` and `llama_hyperopt` HTTP/SSE bridges talking to upstream inference servers | SSRF blocking of cloud metadata/IMDS and link-local ranges, redacted/non-serialized credentials (`X-Steering-Token`, `X-Shadow-Token`, Bearer keys), `16 MiB` streamed body cap, `4 MiB` SSE line cap, prefill-aware timeouts ([glassbox-providers.md](glassbox-providers.md)) |

## Authentication Surfaces

### Local Single-User Mode (`tachibana web`)
- Binds strictly to `127.0.0.1`.
- Opens browser sessions via a single-use 256-bit `?k=` URL code, setting an `HttpOnly; SameSite=Strict` cookie and injecting a per-session CSRF token into `<meta name="tachibana-token">`.
- Enforces `Host`, `Origin`, and `Sec-Fetch-Site`, and rejects `OPTIONS` with `405` (see [web.md](web.md)).

### Production Network Mode (`tachibana serve`)
- Gates every `/api/*` and `/mcp` endpoint behind authentication (`401 Unauthorized` when unauthenticated). Public probes are limited to `GET /healthz`, `GET /readyz`, and `GET /api/v1/info`.
- **Web Login Gate**: Serves the SPA shell so users sign in via `POST /api/auth/login` (Argon2id password verification) or `POST /api/auth/token-login` (scoped Bearer API key exchange). Login sets `HttpOnly; SameSite=Strict` (plus `Secure` when native TLS or `--trust-proxy` HTTPS is active) and returns a CSRF token required in `X-Tachibana-Token`.
- **Programmatic Clients & Agents**: Authenticate via `Authorization: Bearer tch_<secret>` on `/api/v1/call`, `/api/v1/cancel`, `/api/v1/events`, and `/mcp`.
- **Brute-Force Protection**: Per-IP sliding-window rate limiter blocks IPs after 10 failed logins in 5 minutes (`429 Too Many Requests`). When `--trust-proxy` is enabled, the **rightmost** reverse-proxy-appended `X-Forwarded-For` address is extracted so clients cannot spoof past the limiter. Argon2id hashing and verification run off the global auth lock on Tokio blocking workers.
- **Session Freshness**: Browser session cookies store only a principal reference and re-resolve live user/key state on every request (four-hour idle timeout), so role demotions, account deactivation, and key revocations take effect immediately.
- **Bootstrap & Offline Management**: On first start with an empty auth store, `tachibana serve` creates an initial admin user (using `--admin-user` / `--admin-password` / `TACHIBANA_ADMIN_PASSWORD`, or printing a generated random password). Manage credentials offline with `tachibana auth init|user|key`.

## RBAC Privilege Tiers

Every operation in the registry maps explicitly to a minimum tier in `src/auth.rs` (**fail-closed**: any unlisted operation is denied by default). Remote peer routing (`"node"` on `/api/v1/call`, `cluster_dispatch`, and `cluster_broadcast`) enforces both `cluster_dispatch` permission and full inner-operation RBAC, op-scope, path-sandbox, budget, and audit checks locally before forwarding with a peer token (see [cluster.md](cluster.md)).

| Tier | Capabilities | Example Operations |
|---|---|---|
| `viewer` | Read-only discovery, telemetry, inspection, transforms, artifact reads | `models`, `model_info`, `tokenize`, `describe`, `resources`, `cluster_nodes`, `workflow_list`, `workflow_load`, `notebook_list`, `schedule_list`, `artifacts_list`, `artifact_read`, `auth_whoami`, `interocept`, `gpu_guard_status` |
| `researcher` | All `viewer` access plus inference, evals, tracing, 3D `trace_flow`, steering, chats, runs, workflows, scripts, harness runs, cluster dispatch & broadcast, creating schedules | `generate`, `compare`, `eval`, `bench`, `trace_flow`, `steer_fit`, `steer_apply`, `tuned_lens`, `prefix_splice_eval`, `workflow_run`, `workflow_save`, `script_run`, `notebook_save`, `schedule_create`, `harness_run`, `cluster_dispatch`, `cluster_broadcast` |
| `operator` | All `researcher` access plus cache/adapter/policy management, cluster membership, API key lifecycle, audit logs, schedule control, harness approval gates, global `steer_guard` relief transitions | `resources_policy`, `model_unload`, `adapter_load`, `settings_set`, `cluster_node_add`, `cluster_node_remove`, `auth_keys`, `auth_key_create`, `auth_key_revoke`, `audit_log`, `schedule_control`, `harness_control` (`approve`/`reject`), `workflow_delete` |
| `admin` | Unrestricted access including user account CRUD, arbitrary settings file writes, server shutdown (`/api/quit`), cross-tenant visibility, and `steer_guard` kill-switch / Tier-4 latch reset | `auth_users`, `auth_user_upsert`, `auth_user_delete`, `settings_write`, `steer_guard` (`set_mutation_enabled`, `admin_reset_tier4`) |

## Scoped API Keys & Execution Budgets

API keys (`auth_key_create` or `tachibana auth key create`) carry:
- **192 bits of OS entropy** (`tch_...`), hashed with SHA-256 on disk (`auth.json`, mode `0600`) and verified in constant time. The plaintext token is returned once at creation.
- **Role ceiling & monotonic attenuation**: Callers can never mint a key higher than their own tier, expand outside their own `allow_ops`, remove inherited `deny_ops`, or exceed their remaining `max_calls` / `max_wall_ms` budget.
- **Explicit op scoping**: Optional `allow_ops` (restricts the key to an exact subset of operations) and `deny_ops`.
- **Persistent execution budgets**: Optional `max_calls` and `max_wall_ms` enforced on every call (`403 Forbidden` once exhausted) and persisted to `auth.json` across daemon restarts.
- **Expiration & instant revocation**: Optional RFC-3339 `expires_utc`; `auth_key_revoke` invalidates the key and any browser sessions derived from it immediately.

## Filesystem Path Sandboxing & Tenant Bus Isolation

Under `tachibana serve`, non-admin principals (`viewer`, `researcher`, `operator`) are bound to a `PathPolicy` and tenant-isolated event bus:
- **Recursive read-path enforcement**: Every path-bearing argument (`path`, `file`, `files`, `dir`, `store`, `ledger`, `registry`, `script_path`, `adapter`, `vector`, `session_file`, etc.) and any filesystem path supplied as a model reference is checked recursively against the models root and configured `--data-dir` directories, plus defense-in-depth inside `Ctx::resolve`.
- **Write-path enforcement**: Every output in `guard::OUTPUTS` must resolve inside configured `--data-dir` directories (default: `<root>/reports`, `<root>/files`, `<root>/flags`) and never into the models root itself.
- **Canonicalization**: Targets are canonicalized via their nearest existing ancestor (`canonical_or_ancestor`) to block `..` and symlink traversal escapes.
- **Tenant Bus & SSE Hardening**: Every event on tenant-scoped topics (`call:`, `run:`, `chat:`, `job:`, `harness:`, `workflow:`, `script:`, `schedule:`) is stamped with its owning principal and filtered on `/api/events`, `/mcp`, and the `events` op (admins see all topics). Call IDs carry CSPRNG entropy and `/api/cancel` verifies principal ownership. SSE clients fan out asynchronously from a shared broadcast channel with global (`128`) and per-principal (`16`) stream caps (`503` / `429` when exceeded).

## Steering Guard, Consent Leases and Emergency Kill Switch

Live activation editing and steering are guarded by `steer_guard` (`src/steer/guard.rs`; full mechanics in [mechinterp.md](mechinterp.md)):

- **Lease & Dose Invariants**: `steer_guard {action: "engage"}` fails closed unless explicit consent (`consent_opt_in: true` or `offline_eval: true`), a sparse layer mask, bounded TTL (`1..=300 s`), cooldown (`15 s`), relative perturbation norm (`||alpha * v|| / ||h_l||` within `[0.01, 0.15]`), cumulative session dose ceiling (`0.50`), and optional CAS `expected_epoch` all pass. When disarmed, paused, expired, or latched, `active_layer_mask()` is empty so forward passes incur zero extra work.
- **Enforcement Across All Six Edit/Patch Operations**: Every mutating interpretability operation passes through `enforce_steer_guard` before touching activations:
  1. `trace_patch`
  2. `trace_flow` (when `interventions` or `doses` are non-empty)
  3. `neuron_edit`
  4. `steer_apply`
  5. `steer_sweep`
  6. `prefix_splice_eval` (when any trial arm supplies `edits`)
  Any call to these six edit/patch operations is rejected with `forbidden` while `steering_mutation_enabled` is `false` or a Tier-4 `session_latched_tier4` latch is active.
- **Admin RBAC & Principal-Derived `admin_id`**: Privileged control actions (`set_mutation_enabled` and `admin_reset_tier4`) require the `admin` tier. The recorded `admin_id` is derived strictly from the authenticated principal; any caller-supplied `admin_id` that does not match the authenticated principal is rejected with `forbidden` to prevent audit spoofing. For `observe_token`, callers below `operator` write only to their own per-principal interoception window and cannot mutate or trip the shared global Tier-4 relief state.
- **Always-Work Emergency Kill Switch**: Disabling steering (`steer_guard {action: "set_mutation_enabled", enabled: false}`) flips `steering_mutation_enabled` to `false` and advances `steering_epoch` immediately, **even if no audit log is attached or disk write/`fsync` fails** (recording `audit_errors` and returning `audit_warning`). Re-enabling (`enabled: true`) stays strictly fail-closed when `fail_closed_audit` is enabled and audit persistence fails.
- **Hash-Chained Audit Log**: Persisted by default to `<root>/.tachibana/steering_audit.jsonl` (overridable via `TACHIBANA_STEERING_AUDIT_LOG`). Every append is serialized across threads (per-path `Mutex`) and OS processes (`flock(LOCK_EX)`), SHA-256 hash-chained from a zero genesis anchor, flushed, and `fsync`-ed (`sync_all`). To bound disk and verification memory, string fields are truncated at `4 KiB` (`4,096` bytes) and `verify_audit` enforces a `1 MiB` (`1,048,576`-byte) line cap while rejecting modified fields, broken links, or deleted lines.

## GPU/UMA Lock Security

Single-GPU and Apple Silicon UMA hosts face driver wedges when heavy inference engines collide. `gpu_guard_status` and `acquire_gpu_lock` (`src/providers/gpu_guard.rs`; see [glassbox-providers.md](glassbox-providers.md)) harden the exclusivity lock file (`<temp>/tachibana-gpu-metal.lock` by default, mode `0600`) against local tampering and race conditions:

- **Symlink & Descriptor Safety**: Lock files are opened with `O_NOFOLLOW | O_CLOEXEC`, preventing symlink redirection attacks (no target file is ever truncated or overwritten) and child-process descriptor leaks.
- **File Type & Ownership Checks**: After open, descriptor metadata is verified to be a regular file (`is_file()`) owned by the current effective user (`uid == geteuid()`) before any `flock`, seek, or write occurs.
- **Non-Blocking Lock + Process-Local Table**: Acquires `flock(LOCK_EX | LOCK_NB)` fronted by an in-process canonical-path lock registry so concurrent attempts within the same daemon also fail closed immediately.
- **Post-Lock TOCTOU Re-Scan**: Heavy GPU engines (`llama-server`, `ollama`, `vllm`, `sglang`) are scanned both *before* locking (catching live processes as well as `?E` / `Z` kernel-exiting zombies rendered as `(llama-server)`) and **again immediately after acquiring `flock`**. If an external engine spawned in the race window, the lock is rolled back and released fail-closed.
- **Explicit Override Visibility**: Setting `TACHIBANA_ALLOW_CONCURRENT_GPU=1` bypasses exclusivity checks and is recorded verbatim in `gpu_guard_status`.

## External Provider Secrets & Response Caps

Outbound `openai` and `llama_hyperopt` bridges (`src/providers/openai.rs`, `src/providers/llama_hyperopt.rs`; see [glassbox-providers.md](glassbox-providers.md)) enforce defense-in-depth against SSRF, credential leakage, and rogue upstream responses:

- **Cloud Metadata & Link-Local SSRF Guard**: `validate_provider_url` permits `http://` and `https://` endpoints on loopback and private LAN lab hosts, while rejecting cloud metadata hostnames (`metadata.google.internal`, `metadata.goog`, `metadata.azure.internal`, `metadata.aws.internal`) and IPv4/IPv6 link-local or IMDS addresses (`169.254.0.0/16`, `fe80::/10`, `fd00:ec2::254`).
- **Scoped Upstream Credentials**: `api_key` (Bearer), `steering_token` (`X-Steering-Token` on `/steering-vector` and `/draft-lora-adapters`), and `shadow_token` (`X-Shadow-Token` on `/shadow/stream` and `/telemetry`) are skipped during serialization, redacted as `[REDACTED]` in `Debug` output, and never returned by `providers` or `provider_add`.
- **Streamed Body & SSE Line Caps**: Non-streaming and accumulated streaming HTTP responses are hard-capped at `16 MiB` (`MAX_STREAM_RESPONSE_BYTES`), and every SSE line is bounded at `4 MiB` (`MAX_SSE_LINE_BYTES`) to prevent unbounded memory growth from malformed or hostile upstreams.
- **Prefill-Aware Timeouts**: Standard requests enforce `timeout_secs` (default `300 s`), while streaming SSE clients size the transport read timeout to `max(stream_read_timeout_ms, stream_max_idle_ms, timeout_secs)` so long-context prefills complete without premature socket aborts while idle telemetry streams still time out cleanly.

## Artifact Resource Authorization & Browser CSP

- **Artifact Ownership & RBAC (`tachibana://artifact/<id>`)**: Artifacts registered by harness runs, workflows, scripts, and scheduled jobs record the creating principal's `owner_id`. Both `artifacts_list` / `artifact_read` and MCP `resources/list` / `resources/read` enforce RBAC (`viewer`+) and restrict reads and listings to artifacts owned by the calling principal (or unowned system artifacts); cross-principal reads fail closed with `forbidden` (JSON-RPC `-32003` over MCP). Only `admin` principals can enumerate or read artifacts across all principals.
- **Content-Security-Policy**: Both `tachibana web` and `tachibana serve` ship a strict script-isolation CSP with zero inline script execution (`default-src 'none'; script-src 'self'; font-src 'self'; img-src 'self' data: blob:; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'`). Self-hosted fonts load exclusively under `font-src 'self'`. Every HTML `GET /` response mints a fresh 128-bit cryptographic nonce for `style-src-elem 'self' 'nonce-<nonce>'` (used by CodeMirror 6 `style-mod`), keeping zero un-nonced inline `<style>` tags while API, asset, and error responses retain the non-nonced baseline policy. See [technical-reference.md](technical-reference.md#7-security-and-networking) for exact header strings.

## General Audit Trail

Every login, allowed operation, denied/forbidden attempt, and MCP resource access is recorded with `{seq, ts_utc, principal, role, origin, op, allowed, reason, duration_ms, node}` in memory (2,048 entries) and appended to `--audit-file` (`audit.jsonl`). Inspect via `audit_log` or the Web **`0 Security`** console.
