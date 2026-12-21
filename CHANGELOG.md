# Changelog

## Unreleased

### Added
- **Inference Core Extraction (`crates/tachibana-core/`)**: Extracted the portable pure-Rust inference core (`config`, `tok`, `quant`, `model`, `model/probe`, `gen`, `sample`, `blas`, `lora`, `state`, `gguf`, `quant_kernels`, `arch`, `backend`) into a standalone Cargo workspace crate re-exported from `tachibana`.
- **Frontier Mechanistic Interpretability & Safety Controls (`src/ops/mechinterp_ops.rs`, `docs/mechinterp.md`)**: Expanded the registry to **141 operations** across 22 Lab groups with:
  - `static_xray` (`src/steer/xray.rs`): 0-GPU local-seek whole-brain weight X-Ray over SafeTensors and all 12 native GGML tensor types with final RMSNorm weighting and calibrated multi-contrast unembedding nulls (`n_null_axes = 32` default).
  - `tuned_lens` (`src/trace/tuned_lens.rs`): Honest Logit Lens basis-rotation guard, deduplicated validation-KL ridge selection for mid-generation Tuned Lens translators, train/eval prefix overlap detection, and LM-head-free depth projection (`suppression_gap`).
  - `steer_controls` (`src/steer/controls.rs`): Scenario-paired diff-in-means, neutral PCA denoising, scenario-disjoint held-out & LODO splits, cluster-aware refitted `B=1000` permutation null, matched orthogonal null synthesis, baseline-checked dose–coherence windows, and `llama.cpp`-compatible GGUF v3 control-vector pair export.
  - `steer_guard` & `interocept` (`src/steer/guard.rs`): Sparse non-contiguous `layer_mask` consent leases, relative-norm (`0.01`–`0.15`) and cumulative (`0.50`) dose caps, 4-tier in-stream relief valve + token-loop detector, cross-process `flock`-serialized & `fsync`-ed SHA-256 hash-chained audit log (`1 MiB` line cap), always-work emergency kill switch enforced across all six edit/patch operations, and per-principal read-only windowed interoception.
  - `flight_recorder` (`src/trace/flight_recorder.rs`): Synchronized multi-track DAW replay archive (`manifest.json`, `neural.jsonl`, `events.jsonl`, optional `logit_lens_replay.jsonl`) with atomic writes and corrupt-tail tolerance.
  - `hybrid_anatomy` (`src/trace/hybrid.rs`) & 7th Observatory mode (`7 Hybrid`): GDN/SSM, SparseAttn/QSA, DenseAttn, PLE, multi-stream Hyper-Connections, and Shared+Routed MoE inspection.
  - `prefix_splice_eval` (`src/eval/prefix_splice.rs`): O(1) Copy-on-Write KV page sharing across isolated suffix arms with zero-doubling raw-page SHA-256 verification and deterministic argmax tie-breaking.
- **Glass-Box External Providers & GPU Exclusivity (`src/providers/llama_hyperopt.rs`, `src/providers/gpu_guard.rs`, `docs/glassbox-providers.md`)**:
  - `llama_hyperopt` provider: strictly passive `/health` & `/v1/models`, live `/telemetry` + DFlash2 metrics, epoch-checked `/steering-vector` (`X-Steering-Token`, `409` conflict), `/shadow/stream` SSE (`X-Shadow-Token`), `/draft-lora-adapters` hot-swap, slot `.state` checkpoints, `16 MiB` streamed body cap, `4 MiB` SSE line cap, and prefill-aware streaming timeouts.
  - `gpu_guard_status`: fail-closed `O_NOFOLLOW | O_CLOEXEC` + `uid == geteuid()` non-blocking `flock` lock, live + kernel-exiting (`?E`/`Z`) scanner, post-lock TOCTOU re-scan, and passive-probe sleep/wake lifecycle.
- **Web Workbench Modernization & Gzip Asset Pipeline (`build.rs`, `web/`)**:
  - Compile-time `flate2` gzip embedding (`FILES_GZ`) with `Content-Encoding: gzip`, `font-src 'self'` CSP, and `.woff2`/`.woff`/`.ttf` MIME serving.
  - Self-hosted `@fontsource-variable/geist` & `@fontsource-variable/geist-mono` typography, `tokyo-night` as the default theme across Web & TUI, and a sharp zero-radius tonal-hairline architectural design system.
  - Apache ECharts 6 scientific plotting (Lin/Log Y, 2x PNG export), lazy AST Rich Markdown + GFM + KaTeX, CodeMirror 6 Merge/Lint/Markdown, `@dagrejs/dagre` LR/TB DAG auto-layout, Radix UI primitives, `react-resizable-panels` v4 docking, `@media print` reports, and 3D Observatory FXAA + 2x DPR CanvasTexture labels + Axis Orientation Gizmo + honest live telemetry.
- **Documentation Overhaul**: Added dedicated guides [docs/mechinterp.md](docs/mechinterp.md) and [docs/glassbox-providers.md](docs/glassbox-providers.md), updated all manuals and topic guides for `crates/tachibana-core/` and the 141-operation registry, and added visual tour screenshots in `docs/assets/`.

### Hardened & Fixed
- Closed cross-process `HashChainAuditLog` append races (`flock` + live-tail verification) and unbounded writer lines (`1 MiB` write/read cap + `4 KiB` string truncation), and guaranteed emergency steering kill-switch actions succeed even if audit storage fails.
- Enforced `steer_guard` consistently across `steer_apply`, `steer_sweep`, `neuron_edit`, `trace_patch`, `trace_flow` edits, and `prefix_splice_eval` edits.
- Added hard OOM/DoS caps and EOF pre-allocation validation to `static_xray` (`MAX_XRAY_AXES = 256`, `MAX_XRAY_TOP_K = 4096`, `64M` score elements) and bounded HTTP response readers in `llama_hyperopt`.
- Separated prefill wait (`timeout_secs`) from post-first-token stream stall detection in `llama_hyperopt`, corrected platform `O_NOFOLLOW` constants across Linux ARM/ARM64/PPC/m68k/x86_64/macOS in `gpu_guard`, calibrated Tuned Lens validation-KL selection and overlap checks, eliminated KV doubling during `prefix_splice_eval` hashing, and restored single-rebuild classic 3D step scrubbing alongside zero-rebuild `Hybrid` playback.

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
- **Three.js 3D Interpretability Observatory (`7 3D`, `trace_flow`)**: Obsidian-black HDR bloom Holo Lattice default mode, molten-gold wispy residual stream trail, cinematic 3rd-person chase camera, ultra-slow playback, 7 modes (including Hybrid), interactive neuron surgery & steering dosing, 12-slot experiment bank, A/B comparison suite, and TUI `trace_flow` result renderer.

## 0.1.0 — Initial Release
- Pure-Rust Lain64 model engine matched to `library/reference/lain_model.py`, ratatui TUI, local `tachibana web`, stdio MCP server, memory governor, Cart-LoRA adapters, eval/precision/trace/steer/latent/flag suites.
