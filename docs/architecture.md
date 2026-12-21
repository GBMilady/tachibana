# Architecture

Tachibana is organized around **one operations registry** (`src/ops/mod.rs`, 141 operations), **one bus** (`src/bus.rs`), and **one authorization door** (`Ctx::call` / `Ctx::open_call`). Every front end—TUI, headless CLI, local `tachibana web`, production `tachibana serve`, stdio MCP, Streamable HTTP `/mcp`, Cluster Mesh peers, Lab DAG Workflows, TachibanaScript notebooks, and scheduled timers—calls the exact same operations through the exact same enforcement layer.

## System Topology

```mermaid
flowchart TB
    subgraph Clients["Clients (Local or Remote over HTTPS + SSE)"]
        TUI["Native TUI (ratatui)"]
        WEB["Web SPA (React 19 + Three.js + DAG Compositor)"]
        CLI["Headless CLI"]
        MCP["External AI Agents (Streamable HTTP /mcp or stdio)"]
    end

    subgraph Daemon["Tachibana Core Daemon (tachibana serve / local Ctx)"]
        AXUM["Axum + Tokio + Rustls TLS"]
        AUTH["AuthManager: Argon2id, Sessions, Scoped tch_ Keys, RBAC, Path Sandbox, Audit"]
        BUS["Bus: Ctx::call / open_call + Ordered Event Ring (SSE)"]
        REG["128-Op Registry (OPS)"]
        ENG["Model Engine (Lain64 Dense & MoE, FP32 / N64-QAT, Cart-LoRA)"]
        GOV["Memory Governor & Job Manager"]
        WF["Lab DAG Workflow Compositor + TachibanaScript Kernel + Scheduler"]
        HRN["Autonomous Agent Harness + Artifact Registry"]
        MESH["ClusterManager (Peer Mesh, Auto-Dispatch, Broadcast)"]
    end

    PEER["Remote Tachibana Peers (Lab / Homelab Nodes)"]

    TUI --> AXUM
    WEB --> AXUM
    CLI --> AXUM
    MCP --> AXUM
    AXUM --> AUTH --> BUS --> REG
    REG --> ENG
    REG --> GOV
    REG --> WF
    REG --> HRN
    REG --> MESH
    MESH <-->|Bearer Auth HTTPS| PEER
```

## Core Subsystems

| Module | Responsibility |
|---|---|
| `src/ops/` | Single source of truth for all 141 operations, JSON schemas, uniform envelopes (`schema`, `tool`, `generated_utc`, `provenance`), and result-view adapters (`src/ops/view.rs`). |
| `src/bus.rs` | Single call door (`Ctx::open_call` / `Call::run`), caller/principal propagation via `CallFrame`, cancellation, and the 65,536-event ordered ring buffer (`Bus::subscribe`). |
| `src/auth.rs` | Argon2id password hashing, 192-bit SHA-256-hashed Bearer API keys (`tch_...`), browser sessions with CSRF tokens, four built-in RBAC tiers, per-key call/wall budgets, canonicalized filesystem path sandboxing, login rate limiting, and JSONL audit logging. |
| `src/server.rs` | Production async HTTP/1.1 + HTTP/2 + SSE network daemon (`tachibana serve`) on Tokio, Axum, Tower-HTTP, and optional native Rustls TLS. Serves `/api/auth/*`, `/api/v1/*`, `/mcp`, `/healthz`, `/readyz`, and the embedded SPA. |
| `src/client.rs` | Authenticated HTTP + SSE network client (`RemoteClient`) powering `tachibana --connect <url> --token <tok>` for TUI, CLI, and stdio-to-HTTP MCP bridging. |
| `src/cluster.rs` | Multi-node peer registry, concurrent health/RAM/model probing, `"auto"` least-loaded dispatch (`cluster_dispatch`), and parallel fan-out sweeps (`cluster_broadcast`). |
| `src/workflow.rs` | Visual DAG workflow engine with Kahn topological wave scheduling, concurrent branch execution, JSON-pointer wire data shuttling, pure transforms (`data_transform`), and reusable workflow storage. |
| `src/script.rs` | `TachibanaScript` lexer, parser, evaluator, persistent Jupyter-style notebook kernels, and bi-directional compiler (`script_compile`) to/from `WorkflowGraph`. |
| `src/scheduler.rs` | Background worker executing saved workflows, scripts/notebooks, harness playbooks, or ops on recurring intervals, 5-field UTC cron expressions, or one-shot timers. |
| `src/harness.rs` | Autonomous research playbook runner with `$steps` templating, budgets, human-in-the-loop approval gates, and structured `tachibana://artifact/<id>` indexing (exposed via MCP `resources`). |
| `src/model.rs`, `src/trace/`, `src/steer/`, `src/latent/` | Pure-Rust Lain64 Dense & MoE forward pass, fake-quantization parity, 3D residual-stream `trace_flow`, logit lens, DLA, attention, patching, neuron surgery, steering vectors, and latent PCA. |

## Machine-Checked Contracts

- **Web Contract (`tests/web_page.rs`, `tools/gen_web.sh`)**: Generates `web/src/gen/ids.ts`, `web/src/gen/ops.ts`, and scrubbed `web/src/fixtures/*.json` straight from the Rust registry and fails CI on drift.
- **Doc Verification (`tools/check_docs.py`, `make check-docs`)**: Checks generated blocks, op counts, setting keys, CLI flags, and cross-links across `README.md` and `docs/*.md`.
