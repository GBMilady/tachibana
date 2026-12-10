# Security Policy

## Supported Surfaces

Tachibana exposes two distinct HTTP modes plus stdio MCP:

| Surface | Binding | Authentication | Intended Use |
|---|---|---|---|
| `tachibana web` | `127.0.0.1` loopback only | Single-use 256-bit `?k=` URL code + `HttpOnly; SameSite=Strict` cookie + `X-Tachibana-Token` CSRF | Local single-user browser sessions |
| `tachibana serve` | Configurable (`--bind`), optional native Rustls TLS (`--tls-cert` / `--tls-key`) | Argon2id user accounts + `HttpOnly; SameSite=Strict` session cookies + scoped Bearer API keys (`tch_...`) + per-IP login rate limiting | Multi-user lab/homelab daemons, remote TUI/CLI/MCP, and Cluster Mesh federation |
| `tachibana mcp` (stdio) | Local process stdin/stdout | Inherits local OS user (or remote Bearer token with `--connect`) | Local IDE / agent harness bridge |

## Core Security Controls

- **Single Enforcement Door**: All authorization (`AuthManager::authorize_call`), RBAC tiers (`viewer`, `researcher`, `operator`, `admin`), per-key op scoping, execution budgets (`max_calls`, `max_wall_ms`), and filesystem path sandboxing (`PathPolicy`) execute centrally inside `Ctx::call` / `Call::run`.
- **Credential Storage**: User passwords are hashed with Argon2id (`argon2`). API keys use 192-bit OS randomness (`tch_...`), are hashed with SHA-256 on disk (`0600`), and compared in constant time (`subtle`).
- **Audit Logging**: Every allowed and denied call is recorded in an in-memory ring and appended to `audit.jsonl` (queryable via `audit_log`).
- **Zero-XSS Frontend**: Enforced statically in CI by both ESLint (`web/eslint.config.js`) and Rust (`tests/web_page.rs`).

## Reporting a Vulnerability

Please report security issues privately to the repository maintainers with reproduction steps and affected commit SHA rather than opening a public issue.
