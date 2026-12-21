# Security Policy

## Supported Versions

Security fixes are applied directly to the `main` branch (`0.2.x`).

## Supported Surfaces

Tachibana exposes three inbound surfaces plus an outbound external-provider surface:

| Surface | Binding / Direction | Authentication & Isolation | Intended Use |
|---|---|---|---|
| `tachibana web` | `127.0.0.1` loopback only | Single-use 256-bit `?k=` URL code + `HttpOnly; SameSite=Strict` cookie + `X-Tachibana-Token` CSRF | Local single-user browser sessions |
| `tachibana serve` | Configurable (`--bind`), optional native Rustls TLS (`--tls-cert` / `--tls-key`) | Timing-equalized Argon2id user accounts + `HttpOnly; SameSite=Strict` session cookies + attenuated Bearer API keys (`tch_...`) + per-IP login rate limiting | Multi-user lab/homelab daemons, remote TUI/CLI/MCP, and Cluster Mesh federation |
| `tachibana mcp` (stdio) | Local process stdin/stdout | Inherits local OS user (or remote Bearer token with `--connect`) | Local IDE / agent harness bridge |
| External providers (`llama_hyperopt`, OpenAI, Sidecar) | Outbound HTTP/SSE (`--provider`, `provider_add`) | URL/SSRF validation (redirects disabled), redacted `api_key` / `X-Steering-Token` / `X-Shadow-Token`, `16 MiB` streamed response cap, `4 MiB` SSE line cap, prefill-aware timeouts | Live glass-box inspection and inference delegation |

## Core Security Controls

- **Single Enforcement Door (`src/auth.rs`, `src/ops/mod.rs`)**: All authorization (`AuthManager::authorize_call`), fail-closed RBAC tiers (`viewer`, `researcher`, `operator`, `admin`), per-key op scoping, execution budgets (`max_calls`, `max_wall_ms`), and canonicalized recursive filesystem path sandboxing (`PathPolicy`) execute centrally inside `Ctx::call` / `Call::run`, including every remote cluster hop (`dispatch_remote`).
- **Credential Storage**: User passwords are hashed with Argon2id (`argon2`) with dummy-hash timing equalization for unknown usernames. API keys use 192-bit OS randomness (`tch_...`), are hashed with SHA-256 on disk (`0600`), and compared in constant time (`subtle`).
- **Steering Safety & Hash-Chained Audit (`src/steer/guard.rs`)**: Activation-editing operations (`steer_apply`, `steer_sweep`, `neuron_edit`, `trace_patch`, `trace_flow` edits, `prefix_splice_eval` edits) are gated by `steer_guard` consent leases, hard dose caps, an Admin-only RBAC boundary with principal-derived `admin_id`, and a cross-process `flock`-locked & `fsync`-ed SHA-256 hash-chained JSONL audit log (`1 MiB` line cap). Emergency disable / kill-switch actions always take effect immediately even if audit storage is unavailable.
- **GPU/UMA Exclusivity Lock (`src/providers/gpu_guard.rs`)**: Lock files open with `O_NOFOLLOW | O_CLOEXEC`, regular-file and `uid == geteuid()` checks, non-blocking `flock`, kernel-zombie (`?E`/`Z`) detection, and post-lock TOCTOU re-scan.
- **Artifact Resource Authorization (`src/mcp/mod.rs`, `src/harness.rs`)**: `tachibana://artifact/<id>` reads enforce per-principal ownership and RBAC before returning payload bytes.
- **Zero-XSS Embedded Frontend (`src/web/http.rs`, `tests/web_page.rs`)**: Strict CSP (`script-src 'self'`, `font-src 'self'`, per-request 128-bit `style-src-elem` nonce, zero inline script) and zero-raw-color stylesheet discipline enforced statically in CI by ESLint (`web/eslint.config.js`) and `tests/web_page.rs`.
- **Audit Logging**: Every allowed and denied bus call is recorded in an in-memory ring and appended to `audit.jsonl` (queryable via `audit_log`).

For the full threat model and operational hardening checklist, see [docs/security.md](docs/security.md) and [docs/technical-reference.md](docs/technical-reference.md#7-security-and-networking).

## Reporting a Vulnerability

Please report security issues privately to the repository maintainers with reproduction steps and the affected commit SHA rather than opening a public issue.
