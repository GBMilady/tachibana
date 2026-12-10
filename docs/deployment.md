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

Bind to loopback (`--bind 127.0.0.1:7164`) and pass `--trust-proxy` so Tachibana honors `X-Forwarded-For` (for login rate limiting) and `X-Forwarded-Proto: https` (for `Secure` session cookies):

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
tachibana --node auto call trace_flow '{"model":"lain-dense","text":"Present day"}'

# Remote stdio MCP bridge for local IDE/agent harnesses
tachibana mcp --connect "$TACHIBANA_URL" --token "$TACHIBANA_TOKEN"
```

For homelab self-signed certificates, pass `--insecure` alongside `--connect`.

## Operational Probes & Persistence

- `GET /healthz` — liveness probe (`200 {"ok": true, "status": "healthy"}`).
- `GET /readyz` — readiness probe (`200 {"ok": true, "status": "ready", "node": "...", "models": N}`).
- `GET /api/v1/info` — public daemon identity, version, TLS status, and `/mcp` endpoint path.
- Persistent state files (default under `<config>/tachibana/`, mode `0600` for secrets):
  - `auth.json` (`--auth-file`) — Argon2id users & hashed API keys.
  - `audit.jsonl` (`--audit-file`) — append-only structured security & call audit log.
  - `cluster.json` (`--cluster-file`) — registered cluster peer URLs, tags, and peer tokens.
  - `schedules.json` (`--schedules-file`) — persisted cron, interval, and one-shot workflow/script timers.
  - `workflows/*.json` and `notebooks/*.tnb.json` — saved Lab DAG workflows and Jupyter-style notebooks.
