# Multi-Node Cluster Mesh

Tachibana daemons running across lab workstations or homelab machines can federate into a **Tachibana Cluster Mesh**, giving researchers, the 3D Observatory, Lab DAG Workflows, TachibanaScripts, and autonomous agents a unified view across every node's models, CPU cores, and RAM.

## Forming a Cluster & Peer Registration

1. Start `tachibana serve` on each machine with a distinct `--node-name` and optional repeatable `--node-tag` labels:
   ```bash
   tachibana serve \
     --bind 0.0.0.0:7164 \
     --node-name worker-gpu-1 \
     --node-tag arm64 --node-tag metal \
     --tls-cert /etc/tachibana/cert.pem --tls-key /etc/tachibana/key.pem
   ```
2. Mint a least-privilege scoped Bearer API key on each worker node (typically `researcher`, or `operator` only if remote administrative actions are required):
   ```bash
   tachibana auth key create --label mesh-peer --role researcher
   ```
3. Register peers on your coordinator node in any of three ways:
   - **Startup flags**: pass repeatable `--peer NAME=URL` alongside `--peer-token tch_...` (sets the default Bearer token for startup `--peer` entries).
   - **Runtime operation (`cluster_node_add`)**: requires `operator` or `admin` role and accepts `{name, url, token?, tags?, insecure_tls?, probe?}`:
     ```bash
     tachibana call cluster_node_add '{
       "name": "worker-gpu-1",
       "url": "https://10.0.0.42:7164",
       "token": "tch_...",
       "tags": ["lab-rack"],
       "insecure_tls": false,
       "probe": true
     }' --json
     ```
   - **Web UI**: open the **`8 Cluster`** console to register, probe, or remove peers visually.

URLs that resolve back to the local daemon (loopback/wildcard self-bind or matching local `remote_node_id`) are rejected to prevent self-aliasing.

### Tags & Discovery Merging

A node's own tags come from its repeatable `--node-tag` flag (duplicates dropped, order preserved). In `cluster_nodes`, each peer's `tags` combine the locally configured tags supplied to `cluster_node_add` followed by the tags the peer advertises in its public `GET /api/v1/info` document; advertised tags are refreshed on every probe and are never written back to `cluster.json`.

## Peer Token Lifecycle & TLS Verification

- **Storage & Redaction**: Peer tokens are stored only in memory and in `cluster.json` (mode `0600`). API responses never echo peer tokens back—snapshots expose only the boolean `has_token`.
- **Rotation**: To rotate a peer credential with zero downtime, mint a new API key on the worker (`auth_key_create`), update the existing peer in place by calling `cluster_node_add` with the same `name` and the new `token`, confirm `cluster_nodes {refresh: true}` reports `online`, and then revoke the old key on the worker (`auth_key_revoke`).
- **TLS (`ca_cert_path` / `insecure_tls`)**: By default (`insecure_tls: false`), outbound peer requests verify TLS certificates against `rustls`'s bundled Mozilla WebPKI root certificates. For private/internal CAs, pass `ca_cert_path` pointing to a PEM CA bundle file on `cluster_node_add` instead of weakening verification. Set `insecure_tls: true` on a peer only for isolated homelab deployments using self-signed certificates.
- **Persistent Ed25519 Node Identity & Attestation**: When configured with a store path, each node persists an Ed25519 signing key under `<store_dir>/node_identity/` (mode `0600`), derives a stable `node_id = node-<identity_id[..12]>`, and advertises its hex public key in `GET /api/v1/info` (`node.pubkey`). Pass `expected_pubkey` on `cluster_node_add` to pin a peer's key (mismatches are flagged `pubkey_mismatch` and excluded from `"auto"` placement), and pass `attest: true` on `cluster_dispatch` to attach an Ed25519 signature over `{op, node, arguments_sha256, result_sha256, nonce}`.

## Live Probes, Health & Resource Aggregation

Calling `cluster_nodes {refresh: true}` probes every registered peer concurrently (default 6-second probe timeout) and caches the latest `NodeSnapshot` per peer:

1. **Identity & Liveness (`GET /api/v1/info`)**: Captures `version`, `remote_node_id`, and advertised `tags`, and verifies the peer is not an alias of the local node.
2. **Model Discovery (`POST /api/v1/call` -> `models`)**: Collects all supported runnable model IDs on the peer.
3. **Memory & CPU Telemetry (`POST /api/v1/call` -> `resources`)**: Captures `total_bytes`, `available_bytes`, `cores`, and currently resident `loaded_models`.

Each node snapshot reports round-trip `latency_ms`, `last_seen_utc`, and a live `status`:
- `online` — `/api/v1/info`, `models`, and `resources` succeeded.
- `degraded` — `/api/v1/info` succeeded, but the authenticated `models` probe failed (e.g. missing/revoked peer token or insufficient peer key permissions).
- `pubkey_mismatch` — `/api/v1/info` advertised a public key different from the peer's pinned `expected_pubkey`; excluded from `"auto"` placement.
- `offline` — unreachable, HTTP error from `/api/v1/info`, TLS handshake failure, or peer resolved to the local node ID.
- `unknown` — peer registered without an initial probe and queried with `refresh: false`.

`cluster_nodes` also returns an `aggregate` summary summing `total_bytes`, `available_bytes`, and `cores` across all online nodes.

## Cluster Operations

| Operation | Kind | Purpose |
|---|---|---|
| `cluster_nodes` | sync | Lists the local node and every registered peer with live status (`online` / `degraded` / `offline` / `unknown`), round-trip latency, runnable & loaded models, and aggregated total/free RAM and CPU cores. |
| `cluster_node_add` | sync | Registers or updates a remote `tachibana serve` peer (`name`, `url`, `token`, `tags`, `insecure_tls`, `probe`). Requires `operator`+. |
| `cluster_node_remove` | sync | Removes a peer node from the mesh. Requires `operator`+. |
| `cluster_dispatch` | sync | Executes any operation on `"local"`, a named peer, or `"auto"` placement (`node?`, `op`, `arguments?`, `timeout_s?`). |
| `cluster_broadcast` | sync | Fans out an operation in parallel across specified `nodes` (or all `online` nodes when omitted) and returns per-node `{node, ok, duration_ms, result \| error}` entries. |

## Placement (`"auto"`) & Broadcast Fan-Out

- **`"auto"` Placement (`cluster_dispatch {node: "auto", ...}`)**: Refreshes the mesh, filters to `online` nodes that hold `arguments.model` (if the operation specifies a model), and picks the node maximizing `(already_loaded, available_bytes)`. A node where the model is already resident in RAM wins over a cold node; ties break by highest free memory.
- **Parallel Broadcast (`cluster_broadcast`)**: Spawns one worker thread per target node (preserving hop context) and aggregates `{total, succeeded, failed, results}` so one offline or failing peer never aborts results from healthy peers.

## RBAC Enforcement on Remote Dispatch (`dispatch_remote`)

Cluster forwarding never escalates privilege or bypasses tenant controls. Before `dispatch_remote` sends any request over the wire with a peer token, the coordinator enforces every local policy check on the calling principal:

1. **Dispatch Permission**: Caller must be permitted to call `cluster_dispatch` (`researcher`+ and not blocked by `allow_ops`/`deny_ops`).
2. **Known Inner Operation**: The target `op` must exist in the local registry (fail-closed; unknown ops are refused and audited).
3. **Full Inner-Op Authorization**: Calls `AuthManager::authorize_call` on the inner `op` and its `arguments`, checking minimum RBAC tier, API-key `allow_ops` / `deny_ops`, recursive filesystem `PathPolicy` sandboxing, and persistent `max_calls` / `max_wall_ms` execution budgets.
4. **Loop & Hop Protection**: Enforces `MAX_CLUSTER_HOPS` (`4`) and cycle detection via `X-Tachibana-Hop` and `X-Tachibana-Visited` headers, plus local `remote_node_id` alias rejection.
5. **Metering & Audit**: Records elapsed remote wall time against the caller's `max_wall_ms` budget (`record_wall_ms`) and writes a structured entry to `audit.jsonl` tagged with the destination peer name (`node`).

On the receiving worker node, the peer's own Bearer token is then independently checked against the worker's RBAC, path sandbox, and memory governor.

## Transparent Routing Across the Stack

- **Web UI (`8 Cluster`)**: Clicking **Target This Node** or **Route: Auto** transparently sets the `"node"` field on `/api/call`, routing Playground, Arena, Lab, and the **3D Observatory** straight to that cluster peer.
- **Lab Visual DAG Compositor**: Every `op` and `fanout` node carries its own `node` target (`local`, `auto`, or peer name), allowing a single DAG to run parallel branches across different machines simultaneously.
- **TachibanaScript**: Route any call inline with `@op@peer_name(...)` or `@op@auto(...)`:
  ```text
  let a = @generate@node-alpha(model: "tiny-dense", prompt: "Explain residual streams", max_new: 16)
  let b = @generate@node-beta(model: "tiny-moe", prompt: "Explain residual streams", max_new: 16)
  emit({alpha: a.text, beta: b.text})
  ```
- **Remote CLI / TUI**: Pass `--node <peer|auto>` with `--connect <url>` to pin calls to a specific node.

## Failure Modes & Recovery

| Symptom | Cause | Resolution |
|---|---|---|
| Peer shows `degraded` with `401` / `models probe failed` | Peer token missing, expired, revoked, or lacks `models` permission | Mint a fresh `researcher` key on the worker and update the peer via `cluster_node_add` |
| Peer shows `offline` with `peer resolves to local node` | Peer URL points back to the same daemon instance | Remove the self-alias with `cluster_node_remove` and register the remote host's address |
| `cluster forwarding exceeded max hop limit (4)` or `loop detected` | Cyclic peer routing (`A -> B -> A`) or chain longer than four hops | Target the worker directly instead of chaining indirect dispatches |
| `cluster auto-placement found no online node with model ...` | No online node advertises the requested model ID | Run `cluster_nodes {refresh: true}` to verify model inventory and peer health |
| TLS handshake error on peer probe or dispatch | Self-signed certificate without `insecure_tls: true`, or expired cert | Install a trusted CA certificate or pass `insecure_tls: true` for isolated homelab peers |
| Partial failures in `cluster_broadcast` | Individual peer timed out, refused by memory guard, or returned an op error | Inspect per-node `ok` and `error` entries in `results`; healthy peers still return full payloads |
