# Changelog

## 0.2.0 — Production Platform, 3D Observatory, Visual DAG Compositor, TachibanaScript & Cluster Mesh

### Added
- **Production Async Network Daemon (`tachibana serve`)**: Built on Tokio, Axum, Tower-HTTP, and optional native Rustls TLS (`--tls-cert`, `--tls-key`, `--trust-proxy`, `--allow-origin`, `/healthz`, `/readyz`, `/api/v1/info`).
- **Authentication, RBAC/ACL, Path Sandboxing & Audit (`src/auth.rs`, `src/ops/auth_ops.rs`)**: Argon2id user accounts, scoped Bearer API keys (`tch_...`), four built-in RBAC tiers (`viewer`, `researcher`, `operator`, `admin`), per-key execution budgets, canonicalized non-admin filesystem path sandboxing, per-IP login rate limiting, structured JSONL audit log, offline `tachibana auth` CLI, and Web Login Gate + `0 Security` console.
- **Network Client Mode (`--connect`, `src/client.rs`)**: Native TUI, headless CLI, and stdio MCP bridge (`tachibana mcp --connect <url> --token <tok>`) now connect cleanly over HTTPS + SSE to remote `tachibana serve` daemons and clusters.
- **Multi-Node Cluster Mesh (`src/cluster.rs`, `src/ops/cluster_ops.rs`, `8 Cluster`)**: Peer registration, live health/latency/model/RAM aggregation, targeted or `"auto"` placement (`cluster_dispatch`), parallel multi-node fan-out (`cluster_broadcast`), and UI target-node routing.
- **Autonomous Agent Harness & Streamable HTTP MCP (`src/harness.rs`, `POST/GET /mcp`, `9 Harness`)**: Streamable HTTP `/mcp` with Bearer auth, tool safety annotations, MCP `resources/list` & `resources/read` (`tachibana://artifact/<id>`), declarative playbooks with `$steps` templating, budgets, and human-in-the-loop approval gates (`approve` / `reject` / `pause` / `resume` / `cancel`).
- **Lab Visual DAG Workflow Compositor (`src/workflow.rs`, `src/ops/workflow_ops.rs`)**: Drag-and-drop node-graph studio inside Lab with click-and-drag Bézier wires, JSON-pointer data shuttling, parallel topological wave execution, cluster-targeted nodes, `data_transform`, `prompt_template`, `batch_fanout`, and portable JSON workflow export/import.
- **TachibanaScript & Jupyter-Style Notebooks (`src/script.rs`, `src/ops/script_ops.rs`)**: Composable interpretability DSL (`@op(...)`, `@op@peer(...)`, loops, pipes `|>`, `${expr}`, `emit()`, `artifact()`), persistent notebook kernels, and bi-directional compilation (`script_compile`) between Notebooks and Visual DAG Workflows.
- **Built-in Cron, Interval & One-Shot Scheduler (`src/scheduler.rs`)**: Schedule any Visual DAG Workflow, TachibanaScript/Notebook, Harness Playbook, or Operation on recurring intervals, 5-field UTC cron expressions, or one-shot timers.
- **Three.js 3D Interpretability Observatory (`7 3D`, `trace_flow`)**: Obsidian-black HDR bloom Holo Lattice default mode, molten-gold wispy residual stream trail, cinematic 3rd-person chase camera, ultra-slow playback, 6 3D views, interactive neuron surgery & steering dosing, 12-slot experiment bank, A/B comparison suite, and TUI `trace_flow` result renderer.

## 0.1.0 — Initial Release
- Pure-Rust Lain64 model engine matched to `library/reference/lain_model.py`, ratatui TUI, local `tachibana web`, stdio MCP server, memory governor, Cart-LoRA adapters, eval/precision/trace/steer/latent/flag suites.
