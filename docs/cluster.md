# Multi-Node Cluster Mesh

Tachibana daemons running across lab workstations or homelab machines can federate into a **Tachibana Cluster Mesh**, giving researchers, the 3D Observatory, Lab DAG Workflows, TachibanaScripts, and autonomous agents a unified cone of vision across every node's models, CPU cores, and RAM.

## Forming a Cluster

1. Start `tachibana serve` on each machine with a distinct `--node-name`.
2. Mint a scoped `researcher` (or `operator`) Bearer API key on each worker node:
   ```bash
   tachibana auth key create --label mesh-peer --role researcher
   ```
3. Register peers on your primary node via startup flags (`--peer worker1=https://10.0.0.42:7164 --peer-token tch_...`), via the `cluster_node_add` op, or visually in the Web **`8 Cluster`** console.

Peer tokens are persisted only inside `cluster.json` (`0600`) and are never echoed back in API responses.

A node's tags come from its repeatable `--node-tag` flag (duplicates dropped, order kept). A peer's tags in `cluster_nodes` are the ones given to `cluster_node_add` followed by the ones the peer advertises in its `/api/v1/info`; the advertised ones are read on each probe and are not written to `cluster.json`.

## Cluster Operations

| Operation | Kind | Purpose |
|---|---|---|
| `cluster_nodes` | sync | Lists the local node and every registered peer with live status (`online` / `degraded` / `offline`), round-trip latency, runnable & loaded models, and aggregated total/free RAM and CPU cores. |
| `cluster_node_add` | sync | Registers or updates a remote `tachibana serve` peer (`name`, `url`, `token`, `tags`, `insecure_tls`, `probe`). |
| `cluster_node_remove` | sync | Removes a peer node from the mesh. |
| `cluster_dispatch` | sync | Executes any operation on a named peer, `"local"`, or `"auto"` (automatically selects the online node that holds the requested model—preferring nodes where it is already resident—with the highest free RAM). |
| `cluster_broadcast` | sync | Fans out any operation in parallel across specified (or all online) nodes and returns per-node results and latencies. |

## Transparent Routing Across the Stack

- **Web UI (`8 Cluster`)**: Clicking **Target This Node** or **Route: Auto** transparently sets the `"node"` field on `/api/call`, routing Playground, Arena, Lab, and the **3D Observatory** straight to that cluster peer.
- **Lab Visual DAG Compositor**: Every `Op` and `Fanout` node has its own `node` target (`local`, `auto`, or peer name), allowing a single DAG to run parallel branches across different machines simultaneously.
- **TachibanaScript**: Route any call inline with `@op@peer_name(...)` or `@op@auto(...)`:
  ```text
  let a = @generate@node-alpha(model: "tiny-dense", prompt: "Present day", max_new: 16)
  let b = @generate@node-beta(model: "tiny-moe", prompt: "Present day", max_new: 16)
  emit({alpha: a.text, beta: b.text})
  ```
- **Remote CLI / TUI**: Pass `--node <peer|auto>` with `--connect <url>` to pin calls to a specific node.
