# Architecture

Tachibana is organized around **one operations registry** (`src/ops/mod.rs`, 154 operations), **one bus** (`src/bus.rs`), and **one authorization door** (`Ctx::call` / `Ctx::open_call`). Every front end—TUI, headless CLI, local `tachibana web`, production `tachibana serve`, stdio MCP, Streamable HTTP `/mcp`, Cluster Mesh peers, Lab DAG Workflows, TachibanaScript notebooks, and scheduled timers—calls the exact same operations through the exact same enforcement layer.

## System Topology

```mermaid
flowchart TB
    subgraph Clients["Clients (Local or Remote over HTTPS + SSE)"]
        TUI["Native TUI (ratatui)"]
        WEB["Web SPA (React 19 + Three.js + DAG Compositor)"]
        CLI["Headless CLI"]
        MCP["External AI Agents (Streamable HTTP /mcp or stdio)"]
    end

    subgraph Daemon["Tachibana Platform Crate (tachibana serve / local Ctx)"]
        AXUM["Axum + Tokio + Rustls TLS"]
        AUTH["AuthManager: Argon2id, Sessions, Scoped tch_ Keys, RBAC, Path Sandbox, Audit"]
        BUS["Bus: Ctx::call / open_call + Ordered Event Ring (SSE)"]
        REG["147-Op Registry (OPS)"]
        PROV["Providers: Native, OpenAI HTTP+SSE, Sidecar, llama_hyperopt, GPU Guard"]
        MI["Interpretability: trace/, steer/, latent/, eval/prefix_splice"]
        GOV["Memory Governor & Job Manager"]
        WF["Lab DAG Workflow Compositor + TachibanaScript Kernel + Scheduler"]
        HRN["Autonomous Agent Harness + Artifact Registry"]
        MESH["ClusterManager (Peer Mesh, Auto-Dispatch, Broadcast)"]
    end

    subgraph Core["Workspace Crate: crates/tachibana-core (Zero Server Deps)"]
        ENG["Pure-Rust Engine: Lain64 & StandardTransformer, Paged CoW KV, Quant, Probes"]
    end

    PEER["Remote Tachibana Peers (Lab / Homelab Nodes)"]
    EXT["External Backends (llama-server / vLLM / SGLang / Ollama / Sidecars)"]

    TUI --> AXUM
    WEB --> AXUM
    CLI --> AXUM
    MCP --> AXUM
    AXUM --> AUTH --> BUS --> REG
    REG --> PROV
    REG --> MI
    REG --> GOV
    REG --> WF
    REG --> HRN
    REG --> MESH
    PROV --> ENG
    MI --> ENG
    PROV <-->|HTTP+SSE / stdio / Unix Socket| EXT
    MESH <-->|Bearer Auth HTTPS| PEER
```

## Workspace and `tachibana-core`

Tachibana is a two-member Cargo workspace (`Cargo.toml`: `members = [".", "crates/tachibana-core"]`):

- **`crates/tachibana-core/` (inference engine crate):** A standalone, embeddable pure-Rust library with zero networking, async runtime, or UI dependencies (`anyhow`, `serde`, `serde_json`, `safetensors`, plus `libc` on Unix and optional `wgpu`/`pollster`). It owns model configs, `Lain64` and `StandardTransformer` architectures, `mmap` SafeTensors and GGUF v2/v3 tensor loaders, fused quantized matmul kernels, N64-QAT fake-quantization parity, paged Copy-on-Write KV and recurrent state (`state.rs`), `LNKT` and HuggingFace `tokenizer.json` tokenizers, chat templates, `LNLR` and PEFT adapters, streaming generation, continuous batching, compute backends (CPU SIMD/WorkPool, Apple Accelerate, optional `gpu-metal`/`gpu-cuda`/`gpu-rocm`/`gpu-wgpu`), and white-box probe/edit hooks (`model/probe.rs`).
- **Root `tachibana` crate (`src/`):** The lab and production platform layer (operations registry, unified bus, auth/RBAC/sandbox, memory governor, interpretability suites, external providers, workflows, scripting, scheduler, harness, cluster federation, TUI, embedded Web SPA server, production Axum daemon, and MCP server).
- **Stable re-exports:** `src/lib.rs` publicly re-exports every `tachibana_core` module (`arch`, `backend`, `batch`, `blas`, `capabilities`, `chat_template`, `config`, `gen`, `gguf`, `gpu`, `lora`, `model`, `peft`, `quant`, `quant_kernels`, `sample`, `state`, `tensor`, `tok`, `tokenizer`, `transformer`, `variant`, `workspace`) so internal callers and downstream consumers keep one flat module hierarchy while `cargo build` stays pure Rust by default.

## External Inference Providers

`src/providers/` places both native and external inference runtimes behind a single `InferenceProvider` / `ProviderModel` / `ProviderRegistry` contract with typed `EngineCapabilities` (`LogitSupport`, `SiteSupport`, and per-site manifests) and structured `capability_unsupported` diagnostics:

- **`native.rs` (`NativeProvider`):** Wraps `tachibana-core` with full white-box probes, activation edits, weight introspection, quantization grids, and CoW state forking.
- **`openai.rs` (`OpenAiHttpProvider`):** Connects over HTTP+SSE to OpenAI-compatible servers (`vLLM`, `SGLang`, `llama-server`, `Ollama`) for streaming generation and top-K logprobs.
- **`sidecar.rs` (`SidecarProvider`):** Bridges external Python/PyTorch/MLX/JAX research processes over newline-delimited JSON-RPC (`tachibana-sidecar/v1`) on stdio or Unix sockets, optionally exposing full logits and white-box probes.
- **`llama_hyperopt.rs` (`LlamaHyperoptProvider`):** Glass-box bridge for `llama-server` / `qwen4-proxy` endpoints supporting passive non-waking discovery, live `/telemetry`, token-authenticated `/steering-vector` control, live `/draft-lora-adapters` hot-swapping, slot `.state` checkpoint/restore, and `/shadow/stream` SSE telemetry.
- **`gpu_guard.rs` & `ffi.rs`:** Fail-closed GPU/UMA exclusivity locking (`O_NOFOLLOW` advisory `flock` plus live/zombie process scanning) and zero-waste node sleep/wake lifecycle management, alongside optional feature-gated in-process FFI adapters (`backend-llamacpp`, `backend-candle`).

See [Glass-Box Providers](glassbox-providers.md) for provider protocols, telemetry schemas, and GPU exclusivity rules.

## Interpretability Substrate

White-box and glass-box mechanistic interpretability sits directly on top of `crates/tachibana-core/src/model/probe.rs` and `state.rs`, exposed through the unified bus via `src/ops/interp_ops.rs` and `src/ops/mechinterp_ops.rs`:

- **Tracing (`src/trace/`):** Logit lens, affine tuned lens and depth projections (`tuned_lens.rs`), direct logit attribution (DLA), attention inspection, activation patching, 3D residual-stream `trace_flow`, structured telemetry flight recording (`flight_recorder.rs`), and hybrid attention/recurrent anatomy (`hybrid.rs`).
- **Steering & Weight X-Ray (`src/steer/`):** Neuron discovery and surgery, contrastive steering vectors, MoE router dual-gear analytics, 0-GPU local-seek static whole-brain weight X-Ray with calibrated null ensembles (`xray.rs`), skeptical probe controls and neutral-PCA denoising (`controls.rs`), and the lease-bounded sparse-mask steering guard with 4-tier relief valve, loop alarm, windowed dual-label interoception, and hash-chained audit log (`guard.rs`).
- **Prefix Splicing & Latents (`src/eval/prefix_splice.rs`, `src/latent/`):** Warm-prefix CoW state splicing trials over paged KV/recurrent state, plus latent activation capture, PCA projection, neighbours, and directional scans.

See [Mechanistic Interpretability](mechinterp.md) for methodology, safety bounds, and operation workflows.

## Request Lifecycle

Every request—whether from the TUI, browser SPA, CLI, stdio/HTTP MCP client, workflow wave, script kernel, scheduler timer, or cluster peer—authenticates at its transport edge into a `Caller` carrying a live `Principal`, enters the single bus door (`Ctx::call` or `Ctx::open_call` / `Call::run`) with a thread-local `CallFrame`, and passes fail-closed RBAC, scoped API-key budget/op checks, and recursive canonicalized path sandboxing before `ops::run_op` dispatches to the target subsystem. Long-running work admits through the memory governor (`src/resources.rs`) and runs on worker threads that re-enter the captured `CallFrame`, streaming principal-stamped progress and token deltas into the 65,536-event ordered ring buffer and returning a uniform self-describing JSON envelope (`schema`, `tool`, `generated_utc`, and `provenance` whenever weights are touched).

## Core Subsystems

| Module | Responsibility |
|---|---|
| `crates/tachibana-core/` | Standalone zero-server-dependency inference core: `model.rs`, `model/probe.rs`, `arch.rs`, `transformer.rs`, `state.rs` (paged CoW KV/recurrent state), `tensor.rs`, `gguf.rs`, `quant.rs`, `quant_kernels.rs`, `backend.rs`, `blas.rs`, `gpu.rs`, `tok.rs`, `tokenizer.rs`, `chat_template.rs`, `lora.rs`, `peft.rs`, `gen.rs`, `sample.rs`, `batch.rs`, `workspace.rs`, and `capabilities.rs`. |
| `src/ops/` | Single source of truth for all 154 operations (including `mechinterp_ops.rs`, `axon_ops.rs`, `xray_ops.rs`, and `provider_ops.rs`), JSON schemas, uniform envelopes (`schema`, `tool`, `generated_utc`, `provenance`), and result-view adapters (`src/ops/view.rs`). |
| `src/bus.rs` | Single call door (`Ctx::open_call` / `Call::run`), caller/principal propagation via `CallFrame`, cancellation, and the 65,536-event ordered ring buffer (`Bus::subscribe`). |
| `src/auth.rs` | Argon2id password hashing, 192-bit SHA-256-hashed Bearer API keys (`tch_...`), browser sessions with CSRF tokens, four built-in RBAC tiers, per-key call/wall budgets, canonicalized filesystem path sandboxing, login rate limiting, and JSONL audit logging. |
| `src/providers/` | Unified `InferenceProvider` / `ProviderRegistry` layer: `native.rs`, `openai.rs`, `sidecar.rs`, `llama_hyperopt.rs`, `gpu_guard.rs`, and feature-gated `ffi.rs`. |
| `src/server.rs` | Production async HTTP/1.1 + HTTP/2 + SSE network daemon (`tachibana serve`) on Tokio, Axum, Tower-HTTP, and optional native Rustls TLS. Serves `/api/auth/*`, `/api/v1/*`, `/mcp`, `/healthz`, `/readyz`, and the embedded SPA. |
| `src/client.rs` | Authenticated HTTP + SSE network client (`RemoteClient`) powering `tachibana --connect <url> --token <tok>` for TUI, CLI, and stdio-to-HTTP MCP bridging. |
| `src/cluster.rs` | Multi-node peer registry, concurrent health/RAM/model probing, `"auto"` least-loaded dispatch (`cluster_dispatch`), and parallel fan-out sweeps (`cluster_broadcast`). |
| `src/workflow.rs` | Visual DAG workflow engine with Kahn topological wave scheduling, concurrent branch execution, JSON-pointer wire data shuttling, pure transforms (`data_transform`), and reusable workflow storage. |
| `src/script.rs` | `TachibanaScript` lexer, parser, evaluator, persistent Jupyter-style notebook kernels, and bi-directional compiler (`script_compile`) to/from `WorkflowGraph`. |
| `src/scheduler.rs` | Background worker executing saved workflows, scripts/notebooks, harness playbooks, or ops on recurring intervals, 5-field UTC cron expressions, or one-shot timers. |
| `src/harness.rs` | Autonomous research playbook runner with `$steps` templating, budgets, human-in-the-loop approval gates, and structured `tachibana://artifact/<id>` indexing (exposed via MCP `resources`). |
| `crates/tachibana-core/src/model.rs`, `crates/tachibana-core/src/model/probe.rs`, `src/trace/`, `src/steer/`, `src/latent/`, `src/eval/prefix_splice.rs` | Pure-Rust Lain64 Dense & MoE and standard transformer forward passes, fake-quantization parity, tuned lens, flight recorder, hybrid anatomy, 3D residual-stream `trace_flow`, DLA, attention, patching, 0-GPU static X-Ray, skeptical controls, lease-bounded steering guard, warm-prefix splicing, and latent PCA. |

## Machine-Checked Contracts

- **Web Contract (`tests/web_page.rs`, `tools/gen_web.sh`)**: Generates `web/src/gen/ids.ts`, `web/src/gen/ops.ts`, and scrubbed `web/src/fixtures/*.json` straight from the Rust registry and fails CI on drift.
- **Doc Verification (`tools/check_docs.py`, `make check-docs`)**: Checks generated blocks, op counts, setting keys, CLI flags, and cross-links across `README.md` and `docs/*.md`.
