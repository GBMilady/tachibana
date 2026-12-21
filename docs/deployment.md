# Deployment & Operations

Tachibana deploys cleanly as a single self-contained release binary (`target/release/tachibana`) with the web SPA embedded inside it.

## Building for Production

```bash
# Full release binary with embedded Web SPA (3D Observatory, DAG Compositor, Notebook, Cluster, Harness, Security)
make build

# Headless binary without Node.js (serves API, /mcp, and CLI/TUI; web notice page unless --assets is given)
make release
```

## Running the Network Daemon (`tachibana serve`)

```bash
# 1. Initialize credentials offline (or let `tachibana serve` bootstrap on first start)
tachibana auth init --admin-user admin --admin-password 'change-me-strong-password'

# 2. Mint scoped API keys for remote clients, agents, and cluster peers
tachibana auth key create --label lab-tui --role operator
tachibana auth key create --label agent-interp --role researcher --max-calls 500

# 3. Start the production daemon
tachibana serve \
  --bind 0.0.0.0:7164 \
  --node-name lab-studio-1 \
  --node-tag arm64 --node-tag primary \
  --data-dir /var/lib/tachibana/work \
  --tls-cert /etc/tachibana/cert.pem \
  --tls-key /etc/tachibana/key.pem
```

### Reverse Proxy Mode (Caddy, Nginx, Tailscale Serve)

Bind to loopback (`--bind 127.0.0.1:7164`) and pass `--trust-proxy` so Tachibana honors the rightmost proxy-appended `X-Forwarded-For` address (for login rate limiting) and `X-Forwarded-Proto: https` (for `Secure` session cookies):

```bash
tachibana serve --bind 127.0.0.1:7164 --trust-proxy --node-name homelab-1
```

Example Caddyfile:

```text
tachibana.lab.internal {
    reverse_proxy 127.0.0.1:7164 {
        flush_interval -1
    }
}
```

(`flush_interval -1` ensures SSE streams on `/api/events`, `/api/v1/events`, and `/mcp` flush immediately.)

## Connecting Network Clients (`--connect`)

Any Tachibana client can drive a remote `tachibana serve` daemon or cluster over HTTPS + SSE:

```bash
export TACHIBANA_URL="https://tachibana.lab.internal"
export TACHIBANA_TOKEN="tch_..."

# Remote interactive TUI (ratatui over HTTPS + SSE)
tachibana

# Remote headless CLI
tachibana models
tachibana --node auto call trace_flow '{"model":"tiny-dense","text":"Explain residual streams"}'

# Remote stdio MCP bridge for local IDE/agent harnesses
tachibana mcp --connect "$TACHIBANA_URL" --token "$TACHIBANA_TOKEN"
```

For homelab self-signed certificates, pass `--insecure` alongside `--connect`.

## Registering `llama_hyperopt` and External Providers

Tachibana bridges out-of-process inference engines (`llama-server`, `qwen4-proxy`, `vLLM`, `SGLang`, `Ollama`) alongside the built-in pure-Rust `native` engine (see [glassbox-providers.md](glassbox-providers.md) for the full glass-box protocol and endpoint matrix).

### Startup CLI Flags (OpenAI-Compatible Endpoints)

Attach repeatable `ID=URL` providers at startup with `--provider` (or comma-separated `$TACHIBANA_PROVIDERS`):

```bash
tachibana serve \
  --bind 127.0.0.1:7164 \
  --provider llama=http://127.0.0.1:8080 \
  --provider-key "$UPSTREAM_API_KEY" \
  --provider-logprobs \
  --provider-timeout 300
```

### Runtime Registration for `llama_hyperopt` (`provider_add`)

For glass-box `llama_hyperopt` servers (passive `/health` and `/v1/models` probes that never wake sleeping proxies, `/telemetry`, `/shadow/stream`, `/steering-vector`, and `/draft-lora-adapters`), register via `provider_add` with `kind: "llama_hyperopt"`:

```bash
tachibana call provider_add '{
  "id": "hyperopt",
  "url": "http://127.0.0.1:8080",
  "kind": "llama_hyperopt",
  "steering_token": "steer-secret",
  "shadow_token": "shadow-secret",
  "timeout_secs": 300,
  "probe": true
}' --json
```

- `steering_token` is sent only as `X-Steering-Token` on steering and draft-LoRA control endpoints.
- `shadow_token` is sent only as `X-Shadow-Token` on `/shadow/stream` and `/telemetry`.
- `timeout_secs` (default `300`) sets the prefill-aware request ceiling for long-context prompts and deep reasoning turns.
- Credentials are never echoed back by `providers` or `provider_add`. Remove an external provider at runtime with `provider_remove`.

## GPU Lock File & Sleep/Wake Monitoring

On unified-memory (Apple Silicon) and single-GPU hosts, use `gpu_guard_status` to monitor GPU exclusivity and passive node sleep/wake state without waking cold endpoints (see [glassbox-providers.md](glassbox-providers.md) and [security.md](security.md#gpuuma-lock-security)):

```bash
tachibana call gpu_guard_status '{}' --json
```

- **Advisory lock file**: Defaults to `<temp>/tachibana-gpu-metal.lock` (customizable via `lock_path`), opened fail-closed with `O_NOFOLLOW | O_CLOEXEC`, regular-file and `uid == geteuid()` checks, non-blocking `flock`, and post-lock TOCTOU re-scan against watched engines (`llama-server`, `ollama`, `vllm`, `sglang`, including `?E` / `Z` kernel-exiting processes that indicate a wedged driver requiring reboot).
- **Concurrency escape hatch**: Set `TACHIBANA_ALLOW_CONCURRENT_GPU=1` only on multi-GPU or intentionally shared hosts; `gpu_guard_status` records the override verbatim.
- **Sleep/wake lifecycle**: Passive probes keep idle nodes at `0 B` GPU memory (`Cold` / `Sleeping`) and never trigger model wakeups; graceful yield walks `Warm` -> `ResidencyYielded` -> `Checkpointing` -> `Cold` only when `active_reqs == 0`.
- **HTTP `409 Conflict` Steering Epoch Conflicts**: Both `llama_hyperopt` (`POST /steering-vector` with `expected_epoch`) and local `steer_guard` (`engage` with `expected_epoch`) enforce compare-and-swap epoch checks. A `409` or epoch-mismatch rejection means another operator or relief-valve transition updated steering state concurrently; re-read `steer_guard {action: "status"}` (or `GET /steering-vector`) before retrying.

## Observability & Operational Probes

- `GET /healthz` — unauthenticated liveness probe (`200 {"ok": true, "status": "healthy"}`).
- `GET /readyz` — unauthenticated readiness probe (`200 {"ok": true, "status": "ready", "node": "<name>", "models": N}`).
- `GET /api/v1/info` — public daemon identity (`name`, `version`, `mode`, `tls`, `mcp_endpoint: "/mcp"`, `node: {id, name, tags}`). Used by cluster peers during mesh discovery.
- **Structured Logging**: `tachibana serve` emits `tracing` logs to stderr when `RUST_LOG` is configured (default filter: `tachibana=info,tower_http=info`).
- **Security & Telemetry Inspection**: Query `audit_log` for auth/RBAC/call history, `resources` for live memory reservations and headroom, and `cluster_nodes` for mesh health and latency.

## Persistence, Backup & Restore

Persistent state files live under `<config>/tachibana/` by default (secret-bearing files are created with mode `0600`):

| File | Flag / Env | Contents | Mode |
|---|---|---|---|
| `auth.json` | `--auth-file` | Argon2id user hashes, scoped API key hashes, persistent execution budgets | `0600` |
| `cluster.json` | `--cluster-file` | Registered peer URLs, local tags, `insecure_tls` flags, peer Bearer tokens | `0600` |
| `schedules.json` | `--schedules-file` | Persisted cron, interval, and one-shot workflow/script/harness timers | `0600` / user |
| `audit.jsonl` | `--audit-file` | Append-only JSONL auth, RBAC, and call audit log | append-only |
| `steering_audit.jsonl` | `TACHIBANA_STEERING_AUDIT_LOG` (default `<root>/.tachibana/steering_audit.jsonl`) | `flock`-serialized, `fsync`-ed SHA-256 hash-chained steering guard audit log | append-only |
| `workflows/*.json`, `notebooks/*.tnb.json` | `<config>/tachibana/` | Saved Lab DAG workflows and Jupyter-style notebooks | user |

### Backup Procedure
1. Quiesce or stop `tachibana serve` (or snapshot the filesystem atomically) so `auth.json`, `cluster.json`, `schedules.json`, `audit.jsonl`, and `steering_audit.jsonl` are captured at a consistent point in time.
2. Archive the configuration directory and `steering_audit.jsonl` while preserving file permissions (`tar -cpf` or encrypted off-host backup; treat `auth.json` and `cluster.json` as secrets).

### Restore Procedure
1. Restore the files onto the target host and verify `chmod 600` on `auth.json` and `cluster.json` before starting `tachibana serve`.
2. Start the daemon and verify liveness (`GET /readyz`), credential integrity (`tachibana auth user list`, `tachibana auth key list`), and peer connectivity (`cluster_nodes {refresh: true}`).
3. Verify the steering audit chain has not been truncated or tampered with in transit:
   ```bash
   tachibana call steer_guard '{"action":"verify_audit","path":"/path/to/steering_audit.jsonl"}' --json
   ```
