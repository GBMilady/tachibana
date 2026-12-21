# Technical Reference

This is the implementation reference for Tachibana: the subsystems, the protocols,
the invariants and the constants that the code is built around. It is written for
engineers who need to reason about the system rather than just drive it. For
day-to-day use see the [User Manual](user-manual.md); for the build and contribution
workflow see the [Developer Guide](developer-guide.md).

Tachibana is a pure-Rust model lab and workbench. It loads small transformer
checkpoints from a *models root*, runs inference and interpretability operations on
them, and exposes those operations through one registry to several front ends: a
terminal UI, a browser UI, a headless CLI, an MCP server, a networked daemon, a DAG
workflow engine, a scripting kernel and a scheduler.

## 1. Design Principles

1. **One registry.** Every capability is an operation in `ops::OPS` (`src/ops/mod.rs`),
   a function from a JSON argument object to a JSON result object. No front end
   implements model logic of its own.
2. **One door.** Every call, from every transport, passes through the bus
   (`src/bus.rs`) and the authorization check attached to it (`src/auth.rs`).
3. **One event stream.** Work publishes deltas to an ordered ring; state operations
   are the source of truth after a gap.
4. **Bytes are budgeted.** No hard cap on concurrency; the memory governor decides
   whether a plan fits without swapping.
5. **Results are self-describing.** Every result is an object carrying `schema`,
   `tool` and `generated_utc`, with `provenance` when weights were involved.

## 2. System Architecture

### 2.1 Layers

| Layer | Location | Responsibility |
|---|---|---|
| Inference core | `crates/tachibana-core/src/` | Standalone pure-Rust models, architectures, paged CoW state, quantized tensors, tokenizers, chat templates, adapters, compute backends, generation, sampling, white-box probes (re-exported by `src/lib.rs`) |
| Platform library | `src/lib.rs` and `src/*.rs` | Operations, providers, GPU guard, interpretability suites, bus, auth, resources, settings, workflows, scripts, scheduling, harness, cluster |
| Operation registry | `src/ops/` | One `OpDef` per operation, JSON Schemas, guard rails, result-view adapters (`mechinterp_ops.rs`, `provider_ops.rs`, etc.) |
| Binary | `src/main.rs` | Argument parsing, CLI rendering, TUI entry, subcommands |
| Terminal UI | `src/tui/` | A client of the bus, one module per view |
| Local web server | `src/web/` | HTTP on the standard library, loopback only, single-use session code |
| Production server | `src/server.rs` | Tokio, Axum, Tower-HTTP, optional Rustls TLS, SSE, `/mcp` |
| Remote client | `src/client.rs` | Authenticated HTTP and SSE for `--connect` |
| MCP server | `src/mcp/` | JSON-RPC over stdio, modern and legacy protocol eras |
| Web page | `web/` | React and TypeScript SPA, compile-time gzipped into the binary by `build.rs` |

### 2.2 Request Flow

A browser or agent request is authenticated by the server, converted into a
`Caller` carrying a `Principal`, and handed to the bus. The bus runs the operation
through the registry, which may load models through the governor, open a chat
session, start a job, run a DAG, evaluate a script, or dispatch to a cluster peer.
Events published during the call are stamped with the principal and fanned out to
subscribers. The result travels back through the same stack as a JSON object.

```
client ── HTTP/SSE or stdio ──► server / mcp / tui
                                   │  authenticate
                                   ▼
                              Caller + Principal
                                   │  Ctx::call / open_call
                                   ▼
                                  Bus ──► event ring ──► SSE / MCP notifications / TUI
                                   │
                                   ▼
                             ops::run_op (141 operations)
                                   │
       ┌───────────┬───────────────┼────────────────┬───────────────┐
       ▼           ▼               ▼                ▼               ▼
    models     governor         jobs           workflows        cluster
```

### 2.3 Module Map

| Path | Contents |
|---|---|
| `crates/tachibana-core/src/config.rs` | Model configuration, metadata types, and `PrecisionCapabilities` |
| `crates/tachibana-core/src/tok.rs`, `tokenizer.rs`, `chat_template.rs` | `LNKT` binary tokenizer, pure-Rust HuggingFace `tokenizer.json` / GGUF tokenizers, and chat template presets + Jinja2 subset |
| `crates/tachibana-core/src/quant.rs`, `quant_kernels.rs` | N64-QAT fake-quantization parity kernels and fused packed quantized matvec/matmul kernels |
| `crates/tachibana-core/src/tensor.rs`, `gguf.rs` | `WeightTensor` over `mmap` SafeTensors and GGUF v2/v3 blocks |
| `crates/tachibana-core/src/model.rs`, `arch.rs`, `transformer.rs` | Checkpoint loader, `Lain64` and `StandardTransformer` architectures, incremental forward step (`Session::step`) |
| `crates/tachibana-core/src/model/probe.rs` | Probe sites, activation edits, streaming `TraceSink`, and tracing hooks inside the forward pass |
| `crates/tachibana-core/src/state.rs` | Opaque `LayerState`, paged Copy-on-Write `PagedKvLayer` (`F32`/`F16`/`Q8_0`), `RecurrentLayerState`, online FlashAttention, and zero-allocation `visit_raw_pages` |
| `crates/tachibana-core/src/gen.rs`, `sample.rs`, `batch.rs` | Streaming generation, deterministic sampling, and continuous `BatchScheduler` |
| `crates/tachibana-core/src/blas.rs`, `backend.rs`, `gpu.rs`, `pool.rs`, `workspace.rs`, `capabilities.rs` | `ComputeBackend` (CPU SIMD/WorkPool, Accelerate, optional Metal/CUDA/ROCm/wgpu), reusable `Workspace`, `ExecutionPolicy`, and `EngineCapabilities` |
| `crates/tachibana-core/src/lora.rs`, `peft.rs` | `LNLR` Cart-LoRA and HuggingFace PEFT multi-adapter stacks and weight merging |
| `src/registry.rs`, `src/hash.rs` | Model discovery, support classification, and SHA-256 provenance hashing |
| `src/providers/` | External and native providers (`native.rs`, `openai.rs`, `sidecar.rs`, `llama_hyperopt.rs`, `gpu_guard.rs`, `ffi.rs`) |
| `src/resources.rs` | Memory governor: probe, estimates, reservations, policy scopes |
| `src/settings.rs` | Settings table, file, profiles, argument filling (default `display.theme`: `tokyo-night`) |
| `src/bus.rs` | Call door, caller frame, event ring, subscriptions, cancellation |
| `src/auth.rs` | Users, roles, API keys, sessions, path sandbox, audit, rate limiting |
| `src/ops/` | Registry, schemas, guard, request context, result views, per-domain ops (including `mechinterp_ops.rs` and `provider_ops.rs`) |
| `src/runs.rs` | Playground and arena runs as bus sessions |
| `src/chat.rs`, `src/chat/` | Multi-turn chat engine, KV modes, chat-lab operations |
| `src/agent.rs` | Agent memory, tag protocol, memory card |
| `src/eval/` | Cross-entropy, perplexity, sparsity, expert load, suites, and warm-prefix CoW splicing (`prefix_splice.rs`) |
| `src/precision/` | Precision ablation, what-if, KV precision, reports |
| `src/bulk/` | Prompt matrices, bulk generation, soft-target dumps |
| `src/trace/` | Logit lens, DLA, attention, patching, 3D flow, tuned lens (`tuned_lens.rs`), flight recorder (`flight_recorder.rs`), hybrid anatomy (`hybrid.rs`) |
| `src/steer/` | Neuron find/edit, steering vectors, MoE router analytics, 0-GPU weight X-Ray (`xray.rs`), skeptical controls (`controls.rs`), lease-bounded steering guard (`guard.rs`) |
| `src/latent/` | Capture, statistics, projection, neighbours, directions |
| `src/flag.rs`, `src/flag/` | Flag ledger and export |
| `src/rl/` | Environments and rewards |
| `src/corpus/` | Validation, repair, routing, dedupe |
| `src/workflow.rs` | DAG types, validation, wave execution, port catalog |
| `src/script.rs` | TachibanaScript lexer, parser, evaluator, kernels, compiler |
| `src/scheduler.rs` | Cron, interval and one-shot timers |
| `src/harness.rs` | Autonomous playbooks and the artifact registry |
| `src/cluster.rs` | Peer registry, probing, dispatch, broadcast |
| `src/ui.rs`, `src/themes.rs` | Shared front-end tables and themes |
| `src/web/` | Local web server, sessions, streaming, compile-time gzipped embedded assets (`FILES_GZ`) |
| `src/server.rs` | Production daemon |
| `src/client.rs` | Remote HTTP and SSE client |
| `src/mcp/` | MCP JSON-RPC implementation |

## 3. The Unified Bus

### 3.1 Callers and Principals

A `Caller` (`src/bus.rs`) records:

- `origin`: `tui`, `web`, `mcp` or `cli`.
- `client`: one TUI instance, one browser window, one MCP connection.
- `scope`: an optional memory-guard scope label.
- `interactive`: whether this is a user's own front end (may save settings).
- `principal`: the authenticated identity, role, scopes, budget and path policy.

`Principal::local_admin()` is used by in-process local callers and by the CLI;
network callers get a principal resolved from a session cookie or Bearer key.

### 3.2 The Call Door

- `Ctx::call(caller, call_id, op, arguments)` runs a synchronous operation on the
  calling thread or queues a job operation on the job manager.
- `Ctx::open_call(...)` validates and authorizes on the request thread and returns
  a `Call`; `Call::run()` executes it on a worker thread.
- The call's frame is stored in a thread-local (`CallFrame`) so operations can read
  `bus::caller()` without an extra argument. A thread spawned by an operation does
  not inherit the frame; it captures `CallFrame::current()` and re-enters it.

### 3.3 Events

The bus owns an ordered ring of 65,536 events. Each event has a monotonic sequence
number, topic, kind, timestamp, payload and an owning principal. Subscribers read
from a cursor and receive a `gap` event when they have fallen behind the ring.

| Topic | Kinds |
|---|---|
| `call:<call_id>` | `started`, `loading`, `progress`, `item`, `finished` |
| `run:<run_id>` | `primed`, `token`, `marker`, `done`, `state`, `flag`, `closed` |
| `chat:<session_id>` | `prime`, `primed`, `token`, `shift`, `done`, `changed` |
| `job:<job_id>` | `state`, `loading`, `progress`, `partial`, `item` |
| `resources` | `changed`, `warning` |
| `settings` | `changed` |
| `models` | `rescanned` |
| `workflow:<run_id>` | `started`, `node_started`, `node_done`, `finished` |
| `scheduler` | `created`, run events |

Tenant-scoped topics are visible only to their owning principal; admins see all.
Call IDs carry CSPRNG entropy, and cancellation checks principal ownership, so one
tenant cannot cancel another's work.

## 4. Memory Governor

`src/resources.rs` decides whether a plan fits in memory without swapping.

- **Plan.** A caller describes what it is about to do: load models, open sessions,
  start jobs, keep captures.
- **Estimate.** A model's resident size follows from `config.json` and the
  safetensors header; a session's from model geometry and context cap; captures from
  what they keep. A safety factor (default 1.10) is applied.
- **Verdict.** `Ok`, `Warn` or `Refuse`, with numbers, a message, and the ways to
  override.
- **Policy.** `enforce` (default), `warn` or `off`. The most specific scope wins:

  1. the invocation (a `mem_guard` field on the request),
  2. the batch job,
  3. the session (an MCP connection, chat session or TUI run),
  4. the process (until exit),
  5. the environment (`TACHIBANA_MEM_GUARD`),
  6. the selected settings profile,
  7. the saved settings,
  8. the built-in default.

- **Reservations.** Admission checks and reserves in one call. A refused plan never
  starts; a warned plan runs and reports `resource_warning`.
- **Unloading.** Dropping a model credits its bytes to the next admission
  immediately, so unload-then-load does not wait for the OS counter.

CPU oversubscription is reported as advice and never changes a verdict.

## 5. Settings and Profiles

`src/settings.rs` holds one table of every setting (`DEFS`), one file, and one place
where a setting fills an operation argument.

- **File.** `settings.json` in the user's configuration directory
  (`$XDG_CONFIG_HOME/tachibana` or `~/.config/tachibana` on Unix-like systems). It has
  members `values`, `profiles` and `tui`, and a schema tag. A file that is not JSON, or
  whose schema is missing or another version, is refused whole and left untouched. A
  bad value is ignored for that key, reported, and kept on rewrite.
- **Scopes.** `app` settings are read by the user's own front end only. `shared`
  settings are read by it and by headless runs started with `--settings`. `profile`
  settings are read by it, and by a headless run only from a profile that sets them.
- **Precedence.** Call argument, session value, environment variable, selected
  profile, saved value, built-in default.
- **Writers.** A save re-reads the file and lays over it only what this run changed,
  so two front ends do not undo each other.
- **Profiles.** A profile is a named partial set that extends `shared` (or another
  named base). Profiles can be created, renamed, copied, deleted and selected; a run
  selects one with `--profile`.
- **Argument filling.** `Settings::fill` maps a setting to the operation argument it
  supplies. `--settings shared|FILE`, `--profile NAME`, `--no-settings` and
  `--settings-write` control what a run reads and may write.
- **Built-in theme default.** `display.theme` defaults to `tokyo-night` across both TUI
  and Web front ends.

## 6. Inference and Quantization Engine

### 6.1 Model and Session

`crates/tachibana-core/src/model.rs` loads `config.json` and `model.safetensors`,
validates the tensor inventory against the configuration, and builds a model.
Inference is a single incremental KV-cache step (`Session::step`) used by every path,
including parity tests. Playground and arena stop at the trained context length; a
longer prompt keeps its most recent tokens. Eval cuts long documents into context
windows.

### 6.2 Precision Modes

Two weight views are kept: full precision (FP32) and a fake-quantized view
("N64-QAT"). The quantizer (`crates/tachibana-core/src/quant.rs`) supports:

| Family | Description |
|---|---|
| `Q4-gN` | Symmetric 4-bit, one max-abs/7 scale per group of N columns |
| `P4-gN` | Four-level alphabet `{-3,-1,+1,+3}`, one max-abs/3 scale per group |
| `T3-gN` | Ternary `{-1,0,+1}`, one absmean scale per group |
| `T3-row` / `T3-col` / `T3-head` | Scale-free ternary with one scale per row, column or head |
| BF8 activation | 8-bit block floating activation quantization |
| INT8 KV | 8-bit KV-cache quantization |

Weight quantization is applied once at load; activations and KV are quantized per
step. KV-cache precision is selectable, and the precision suite measures its cost.

#### Precision Capability Detection (`PrecisionCapabilities`)

`ModelConfig::precision_capabilities` (`crates/tachibana-core/src/config.rs`) inspects each checkpoint's
training flags (`qat_q4`, `ternary_scalefree`, `act_bf8_qat`, `kv_int8_qat`,
`quant_scheme`) and optional manifest `fp_counterpart` metadata to compute exact
execution capabilities, surfaced on `models` and `model_info` under `"precision"`:

- `native_quant` (`"fp32"` or `"n64"`), `quant_scheme` (e.g. `T3-SF + BF8 + KV8`, `Q4-g64`, `FP32`).
- `is_qat_trained`, `is_scalefree_ternary`, `supports_fp32`, `supports_n64`,
  `supported_precisions`, and `can_compare_fp32_same_model`.
- **QAT-only guards:** Checkpoints trained exclusively under QAT (`qat_q4: true` or
  `ternary_scalefree: true`) store STE shadow weights rather than calibrated full-precision
  weights. Accordingly `supports_fp32` is `false`: `eval::default_variants` and
  `bench_variants` omit `FP32`, `runs::plan` rejects explicit `FP32` requests and clamps
  auto defaults to native `N64-QAT` without fabricating invalid same-model FP32 twins,
  and the Web UI disables `FP32` controls on QAT-only models. Quantization comparisons
  require a paired full-precision checkpoint (`fp_counterpart`).

### 6.3 Steering, Probes and Latent Work

`crates/tachibana-core/src/model/probe.rs` exposes named sites inside the forward pass. Tracing
(`src/trace/`), steering (`src/steer/`) and latent capture (`src/latent/`) all read
or write those sites:

- **Lens** reads the residual stream at each layer as logits.
- **DLA** attributes a target logit to each layer's attention, feed-forward, expert
  and anchor contributions.
- **Patching** copies a site from a clean run into a corrupt run.
- **Flow** captures residual trajectories (3D PCA), neuron landscapes, attention
  arcs and router flows in one instrumented pass.
- **Neuron surgery** ablates, scales, clamps or forces experts at hidden units.
- **Steering vectors** are fitted as the difference of mean activations between two
  document groups and applied at their site during generation.

### 6.4 MoE Router Analytics and the Dual-Gear Margin-to-Gain Signal

`src/steer/router.rs` reports, per layer, expert selection share, selection
entropy, mean gate weight, top-k margin, near-tie rate and pairwise co-selection.
For Mixture-of-Experts models it also compares two top-k *gears* (by default k=2
and k=4, the gears alternating training uses):

- `subset_rate`: how often the low gear's selected experts are all inside the high
  gear's selection.
- `top1_same_rate`: how often both gears rank the same expert first.
- **Gain** at a position is the low gear's next-token cross-entropy minus the high
  gear's: what the high gear buys.
- **Margin** is the low gear's gap between its k-th and (k+1)-th selection score:
  what a runtime policy cruising in the low gear can read *before* running any
  expert.
- **Margin-to-gain upshift.** The per-layer Spearman rank correlation between
  margin and gain, and a pooled variant, say whether a narrow margin predicts where
  the high gear pays. At shares of 10%, 25%, 50% and 75% of positions (narrowest
  pooled margin first) the report gives the cross-entropy of "shift up there, stay
  low elsewhere" and the oracle cross-entropy of choosing by gain itself. When the
  margin policy's number sits well below the random choice, the margin is a usable
  upshift signal.

The two gears are measured as separate teacher-forced passes. A live mid-sequence
shift would run on a prefix built in the other gear; that case is not what these
numbers measure.

### 6.5 Paged CoW State and Quantized Tensors

`crates/tachibana-core/src/state.rs` stores per-layer session memory behind an opaque
`LayerState` (`Kv(PagedKvLayer)`, `Recurrent(RecurrentLayerState)`, or `Hybrid`):

- **Paged Copy-on-Write KV (`PagedKvLayer`):** Splits keys and values into
  `KV_PAGE_TOKENS = 32` token pages wrapped in `Arc<KvPage>` with `F32`, `F16`, or
  `Q8_0` storage. `Session::fork()` clones only `Vec<Arc<KvPage>>` handles in
  O(pages) with zero float copies; subsequent writes clone only the mutated page via
  `Arc::make_mut`.
- **Zero-allocation raw streaming (`visit_raw_pages`):** `PagedKvLayer::visit_raw_pages`
  and `LayerState::visit_raw_pages` stream raw little-endian page bytes directly from
  `Arc<KvPage>` storage through a stack-buffered 4 KiB chunk writer without
  materializing flat diagnostic copies (`diag_flat`).
- **Quantized tensors (`tensor.rs`, `gguf.rs`, `quant_kernels.rs`):** `WeightTensor`
  backs SafeTensors (`F32`/`F16`/`BF16`/`FP8`) and GGUF v2/v3 blocks (`Q4_0`, `Q4_K`,
  `Q6_K`, `Q8_0`, `TQ1_0`, `TQ2_0`) with `mmap` storage and fused quantized
  matvec/matmul kernels, keeping resident memory separate from optional fake-quant
  views.

### 6.6 Mechanistic Interpretability Operations

`src/ops/mechinterp_ops.rs` wires the Wave 1 mechanistic interpretability modules
into the unified bus:

- **Tuned Lens & Depth Projections (`src/trace/tuned_lens.rs`):** Fits per-layer
  affine residual translators and evaluates mid-generation concept trajectories.
- **Flight Recorder & Hybrid Anatomy (`src/trace/flight_recorder.rs`, `src/trace/hybrid.rs`):**
  Captures structured token/event telemetry sessions and maps mixed attention/recurrent
  layer sites.
- **0-GPU Static Whole-Brain Weight X-Ray (`src/steer/xray.rs`):** Row-selectively
  streams SafeTensors, GGUF, or loaded `Model` weights onto concept axes without a
  forward pass or GPU context, calibrated against an empirical null ensemble.
- **Skeptical Controls & Steering Guard (`src/steer/controls.rs`, `src/steer/guard.rs`):**
  Matched orthogonal nulls, neutral-PCA denoising, dose-coherence summaries, and
  lease-bounded sparse-mask steering with a 4-tier relief valve, periodic token-loop
  alarm, and windowed dual-label interoception.
- **Warm-Prefix CoW Splicing (`src/eval/prefix_splice.rs`):** Runs paired trial arms
  over forked `LayerState` prefixes to isolate mid-conversation interventions.

See [Mechanistic Interpretability](mechinterp.md) for the full contract and workflows.

### 6.7 External Providers and GPU Exclusivity

`src/providers/` places native and external runtimes behind `InferenceProvider`,
`ProviderModel`, and `ProviderRegistry` with explicit `EngineCapabilities`
(`LogitSupport`, `SiteSupport`, and per-site manifests) and structured
`capability_unsupported` errors:

- **`NativeProvider` (`native.rs`):** Local `tachibana-core` execution with full
  white-box capabilities.
- **`OpenAiHttpProvider` (`openai.rs`) and `SidecarProvider` (`sidecar.rs`):**
  Out-of-process HTTP+SSE servers (`vLLM`, `SGLang`, `llama-server`, `Ollama`) and
  stdio/Unix-socket research bridges (`tachibana-sidecar/v1`).
- **`LlamaHyperoptProvider` (`llama_hyperopt.rs`):** Glass-box bridge adding passive
  non-waking discovery, `/telemetry`, `/steering-vector`, `/draft-lora-adapters`,
  slot `.state` checkpoint/restore, and `/shadow/stream` SSE telemetry.
- **GPU Exclusivity & Zero-Waste Lifecycle (`gpu_guard.rs`):** Advisory `flock` lock
  and process scanner protecting single-GPU / unified-memory hosts from concurrent
  engine contention, paired with the `Cold` / `Sleeping` / `Warm` / `ResidencyYielded`
  / `Checkpointing` node lifecycle.

See [Glass-Box Providers](glassbox-providers.md) for endpoints, capabilities, and
lifecycle details.

## 7. Security and Networking

### 7.1 Authentication Surfaces

- **Local web (`tachibana web`).** Binds `127.0.0.1` only. A single-use 256-bit code
  in the printed URL is exchanged for an `HttpOnly`, `SameSite=Strict` cookie; the
  page receives a per-session CSRF token. `Host`, `Origin` and `Sec-Fetch-Site` are
  checked. There is no CORS.
- **Production (`tachibana serve`).**
  - Every `/api/*` and `/mcp` route requires authentication.
  - Browser login: `POST /api/auth/login` (password) or `POST /api/auth/token-login`
    (API key exchange). The response sets a session cookie and returns a CSRF token
    required in `X-Tachibana-Token`.
  - Programmatic clients: `Authorization: Bearer tch_<secret>` on `/api/v1/call`,
    `/api/v1/cancel`, `/api/v1/events` and `/mcp`.
  - Bootstrap: on first start with an empty auth store, an admin is created from
    `--admin-user` / `--admin-password` or a generated password. Offline management is
    `tachibana auth init|user|key`.

### 7.2 Argon2id and Timing Equalization

Passwords are hashed with Argon2id. Verification runs outside the global auth lock,
on blocking workers. Unknown usernames still execute an Argon2id verification against
a cached dummy hash, so the response time does not reveal whether a user exists. The
test `nonexistent_user_still_executes_argon2_equalizer` enforces that both paths do
real work.

### 7.3 Fail-Closed RBAC

`required_role(op)` maps every operation to a minimum tier and returns `None` for
anything unlisted, which is denied. The four built-in tiers are:

| Tier | Rank | Capabilities |
|---|---|---|
| `viewer` | 0 | Read-only discovery, telemetry, inspection, transforms, artifact reads |
| `researcher` | 1 | Inference, evals, tracing, steering, chats, runs, workflows, scripts, harness runs, cluster dispatch |
| `operator` | 2 | Policy, cache and adapter management, cluster membership, API keys, audit, destructive deletes, schedule control |
| `admin` | 3 | User CRUD, arbitrary settings writes, shutdown |

A role satisfies a requirement when its rank is at least the required rank.

### 7.4 Scoped API Keys and Attenuation

Keys are `tch_` plus 48 hexadecimal characters (192 bits of OS entropy). Only a
SHA-256 hash is stored, in a file created with mode `0600`, and compared in constant
time. A key carries:

- a role ceiling;
- optional allowed-op and denied-op sets;
- optional call and wall-clock budgets, persisted across restarts;
- an optional expiry.

Creation is monotonically attenuating: a caller can never mint a key above its own
role, outside its own allowed ops, re-allow a denied op, or exceed its remaining
budget. Exhausted budgets return `403`. Revocation invalidates derived sessions
immediately.

### 7.5 Sessions

Session cookies store only a principal reference. Every request re-resolves live
user and key state, so role demotion, deactivation and revocation take effect at
once. Sessions have a four-hour idle timeout and a CSRF token.

### 7.6 Recursive Path Sandbox

Under `tachibana serve`, non-admin principals get a `PathPolicy` with read and write
roots. Paths are canonicalized through their nearest existing ancestor
(`canonical_or_ancestor`), so `..` and symlink tricks cannot escape.

- Every path-bearing argument is checked recursively: `path`, `file`, `files`,
  `dir`, `store`, `ledger`, `registry`, `adapter`, `vector`, `session_file`, and any
  model reference that looks like a filesystem path.
- Every write argument in the ops layer's `OUTPUTS` table must resolve inside a
  configured data directory (defaults under the models root's `reports`, `files`
  and `flags`), and never into the models root itself.
- A schema audit test, `every_schema_path_argument_is_covered_by_sandbox`, walks all
  operation schemas and fails when a property looks filesystem-like but is covered by
  neither the read-key set, `OUTPUTS`, nor an explicit non-filesystem exemption.

### 7.6.1 Tenant Isolation and Cancellation

Events on tenant topics carry their owner. `/api/events`, `/mcp` and the `events`
op filter by principal (admins see all). Call IDs carry entropy, and cancel checks
ownership before stopping a call.

### 7.7 Bounded Asynchronous SSE

The production server bridges the bus to one shared Tokio broadcast channel
(capacity 4096) rather than one OS thread per subscriber. SSE streams are capped at
128 globally and 16 per principal; a stream over the cap gets `503`, a principal over
its cap `429`. A lagging subscriber receives a `gap` event. TLS connections are
capped at 512, with a 10-second handshake timeout. Request bodies are capped at
16 MiB.

### 7.8 Reverse Proxies and `--trust-proxy`

With `--trust-proxy`, the server reads `X-Forwarded-For` and `X-Forwarded-Proto`.
The client IP is the **rightmost** address appended by the proxy chain, not the
leftmost client-supplied one, so a client cannot spoof past the login rate limiter
(10 failures per IP per 5 minutes). HTTPS from the proxy also makes session cookies
`Secure`.

### 7.9 Browser Content-Security-Policy (Split Nonce Model) and Embedded Assets

Both `tachibana serve` and `tachibana web` enforce a strict script-isolation CSP with
zero inline script execution (`script-src 'self'`, `object-src` / `default-src 'none'`,
`font-src 'self'`, `base-uri 'none'`, `frame-ancestors 'none'`). Web fonts are
self-hosted (`@fontsource-variable/geist` and `@fontsource-variable/geist-mono`) under
`font-src 'self'` with zero third-party font fetches. On every `GET /` document
response, the server mints a fresh 128-bit cryptographic hex nonce via `OsRng`,
injects it into `<meta name="tachibana-csp-nonce" content="...">`, and sends a
matching `style-src-elem 'self' 'nonce-<nonce>'` directive so dynamic style-sheet
engines (CodeMirror 6 `style-mod`) inject only nonced stylesheets while
`style-src-attr 'unsafe-inline'` permits canvas/overlay transform attributes (React
Flow, Radix UI, TanStack Virtual). All API, asset, and error responses retain the
non-nonced baseline policy. At compile time, `build.rs` keeps `web/dist/index.html`
uncompressed (for per-request nonce and theme injection) and gzip-compresses
`web/dist/assets/*` (`Compression::best()`) into `FILES_GZ`.

### 7.10 Cluster Dispatch Under RBAC

Remote routing (`"node"` on a call, `cluster_dispatch`, `cluster_broadcast`)
requires the dispatch permission *and* enforces the inner operation's RBAC, op
scope, sandbox, budget and audit checks locally before forwarding with a peer
token. A peer token is never echoed in a response.

### 7.11 Steering Safety, GPU Lock, and Provider Hardening

- **Steering-guard hash-chained audit & emergency kill switch (`src/steer/guard.rs`):**
  Every steering state change appends a SHA-256 hash-chained JSONL record serialized
  across threads (per-path `Mutex`) and processes (`flock(LOCK_EX)`) with `fsync`
  (`File::sync_all`). Enabling or engaging steering is strictly fail-closed on audit
  errors, whereas emergency shutoff paths (disabling mutations, `disarm`, `pause_hold`,
  `latch_tier4`) always succeed immediately even if audit disk writes fail, recording
  the warning on `audit_errors`.
- **GPU lock symlink/TOCTOU protection (`src/providers/gpu_guard.rs`):** Opens the
  advisory lock with `O_NOFOLLOW | O_CLOEXEC` (mode `0600`), verifies the descriptor
  is a regular file owned by the current effective UID before locking or writing, and
  scans `ps` for both live and kernel-exiting (`?E`) / zombie (`Z`) GPU processes.
- **`llama_hyperopt` provider bounds (`src/providers/llama_hyperopt.rs`):** Validates
  provider URLs, disables HTTP redirects (`Policy::none()`), redacts `api_key`,
  `X-Shadow-Token`, and `X-Steering-Token` from debug/serialized output, and enforces
  bounded streaming body (`16 MiB`) and SSE line (`4 MiB`) reads.

For the full threat model and hardening checklist, see [Security](security.md).

## 8. Workflow DAG Execution Model

### 8.1 Graph

A `WorkflowGraph` (`schema: tachibana/workflow/v1`) has an id, name, description,
tags, nodes and edges. A node has:

- `id`, `label`, `kind`;
- `op` (for `op` and `fanout`);
- `node` target (`local`, `auto` or a peer name);
- `arguments` (static defaults or configuration);
- `position` (canvas coordinates);
- `continue_on_error`.

An edge has `from_node`, `from_path`, `to_node` and `to_arg`.

### 8.2 Node Kinds

| Kind | Behaviour |
|---|---|
| `input` | Provides typed inputs and constants; runtime overrides merge by node id or top-level key |
| `op` | Invokes any registered operation locally or on a cluster peer; finished job results are auto-unwrapped |
| `transform` | Pure JSON dataflow: `extract`, `merge`, `template`, `math`, `filter`, `sort_top`, `diff_json`, `switch` |
| `fanout` | Maps an operation over an array in parallel (`items`, `item_arg`, `base_arguments`) |
| `script` | Evaluates inline TachibanaScript with connected inputs bound as variables |
| `branch` | Compares `value` against `compare_to` with `truthy`, `eq`, `ne`, `gt`, `gte`, `lt`, `lte` or `contains`, and routes to `true_out` / `false_out` |
| `output` | Collects a value into a named output and registers a `tachibana://artifact/<id>` record |

### 8.3 Execution

1. `workflow_validate` checks node ids, op names, edge endpoints, self-loops and
   acyclicity, and runs Kahn's algorithm to group nodes into parallel waves.
2. `workflow_run` executes waves in order. Every node of a wave runs on its own
   thread concurrently; a node starts only when all incoming waves have finished.
3. Incoming edges are applied before the node runs: `from_path` is extracted from
   the upstream result (RFC 6901 JSON Pointer or dot path), and `to_arg` is written
   into the downstream argument object (dot path, e.g. `spec.prompt`). An empty
   `to_arg` merges an object into the root, or writes under `value`.
4. A failed node aborts the run unless `continue_on_error` is set.
5. Outputs, artifact URIs and per-node results are recorded in the run view, and
   `workflow:<run_id>` events are published.

### 8.4 Typed Port Catalog

`node_catalog()` returns a `NodeDescriptor` for every Flow & Control node and every
registered operation. Each descriptor has typed input and output `PortDescriptor`s
(name, label, port type, required, description, default, enum values), derived from
the operation's live JSON Schema on the input side and from an explicit output map
(`op_output_ports`) on the output side. Socket types are `model`, `string`,
`number`, `boolean`, `array`, `object`, `json` and `any`. The Visual Compositor uses
these descriptors to decide which wires are legal.

## 9. TachibanaScript Reference

`src/script.rs` implements a small, sandboxed language and a stateful notebook
kernel.

### 9.1 Syntax

```text
# comments start with # or //
let x = 41
x = x + 1
if x > 40 { emit("large") } else { emit("small") }
let rows = []
for p in ["alpha", "beta"] {
    let tok = @tokenize(text: p, bos: true)
    rows = push(rows, {prompt: p, n: len(tok.ids)})
}
let text = "tokens: ${len(rows)}"
emit(rows) |> ...
artifact("summary", {count: len(rows)})
```

- Values: null, booleans, numbers (integers and floats), strings, arrays and
  objects.
- Statements: `let`, assignment, `if`/`else`, `for x in array`, expression
  statements.
- Operators: `==`, `!=`, `<`, `<=`, `>`, `>=`, `&&`, `||`, `!`, `+`, `-`, `*`, `/`,
  `%`, indexing `a[i]`, field access `a.b`, and the pipe `|>`.
- Strings interpolate with `${expr}`.
- `@op(key: value, ...)` calls any registered operation. `@op@peer(...)` and
  `@op@auto(...)` route it to a cluster node.
- Built-ins include `len`, `keys`, `values`, `str`, `num`, `json`, `range`, `push`,
  `min`, `max`, `abs`, `round`, `join`, `split`, `get`, `merge`, `contains`, `lower`,
  `upper`, `slice`, `sum`, `emit`/`print` and `artifact`.

### 9.2 Stateful Kernel Semantics

`script_run` evaluates source either in an ephemeral kernel or, with `kernel_id`, in
a persistent kernel whose variables survive between calls (a Jupyter-style
notebook). `reset: true` clears the kernel's scope. At most 64 kernels are kept; the
oldest is evicted. Execution is capped at 20,000 evaluation steps. Kernels are
per-process state and are not shared between daemons.

### 9.3 Notebooks

A notebook is `.tnb.json`: an ordered set of cells. `notebook_save`, `notebook_load`
and `notebook_list` manage saved and built-in starter notebooks; the Web and TUI Lab
Notebook modes run cells against a kernel.

### 9.4 Bi-Directional Compilation

`script_compile` translates TachibanaScript source into a connected `WorkflowGraph`, or
a `WorkflowGraph` back into source. The compiler is intentionally conservative: a
construct that has no faithful graph representation is reported rather than
silently approximated.

## 10. Scheduler

`src/scheduler.rs` runs saved work on a background worker.

- **Triggers:** `interval` (`every_s`, minimum 5 seconds), `once` (`run_at_utc`,
  RFC 3339, or a delay), and `cron` (five fields: minute, hour, day of month, month,
  day of week, in UTC).
- **Targets:** a workflow (saved id or inline graph), a script or notebook, a
  harness playbook, or a single operation with arguments and an optional node.
- **Ownership:** a scheduled run executes under its creator's `Principal`, so the
  same RBAC, sandbox, budget and audit rules apply.
- **Persistence:** schedules live in `schedules.json`; each record keeps its next
  and last run time, status, error, run count, optional maximum runs and a bounded
  history of the last 20 runs.
- **Control:** `schedule_create`, `schedule_list` and `schedule_control` (enable,
  disable, run now, delete).
- **Events:** published on the `scheduler` topic.

## 11. HTTP API, SSE and MCP

### 11.1 Routes (`tachibana serve`)

| Method and path | Purpose |
|---|---|
| `GET /` | SPA shell (login gate when unauthenticated) |
| `GET /themes.css` | Theme stylesheet |
| `GET /assets/{name}` | Embedded or configured page asset |
| `GET /api/v1/info` | Public daemon identity, version, TLS status, `/mcp` endpoint |
| `GET /healthz` | Liveness probe |
| `GET /readyz` | Readiness probe with node and model count |
| `GET /api/auth/me` | Current principal, CSRF token, node identity (or `401`) |
| `POST /api/auth/login` | Username and password login |
| `POST /api/auth/token-login` | Exchange a Bearer key for a session |
| `POST /api/auth/logout` | End the session |
| `POST /api/call`, `POST /api/v1/call` | Run an operation |
| `POST /api/cancel`, `POST /api/v1/cancel` | Cancel a call by id |
| `GET /api/events`, `GET /api/v1/events` | SSE event stream |
| `POST /api/quit` | Stop the daemon |
| `POST /mcp`, `GET /mcp` | Streamable HTTP MCP; `GET` opens SSE |

### 11.2 Call Envelope

Request body (JSON): `{op, arguments, call_id?, scope?, node?}`.

Response: `{"ok": true, "result": ...}` or
`{"ok": false, "error": {"kind", "message", "assessment"?}}`.

The `node` field routes the call to a cluster peer (`local`, `auto` or a name) and
is subject to the RBAC checks in §7.10.

### 11.3 SSE Protocol

`GET /api/events?after=<seq>&topics=<prefixes>` streams:

```
id: <sequence>
event: <kind>
data: {"topic": "...", "at_ms": ..., "data": {...}}
```

The `id` is the sequence number, so a reconnect with `after` resumes. Topic
prefixes filter what is delivered. A subscriber that fell behind receives a `gap`
event. A heartbeat keeps the connection alive.

### 11.4 MCP

- **Streamable HTTP:** `POST /mcp` for JSON-RPC, `GET /mcp` for server
  notifications over SSE. Bearer authentication, RBAC and artifact resources apply.
- **stdio:** `tachibana mcp` runs a local server, or bridges to a remote daemon with
  `--connect`.
- **Protocol eras:** the modern revision (2026-07-28) sends protocol version and
  client capabilities in per-request metadata and uses `server/discover`. Legacy
  `initialize` handshakes (2025-11-25 and earlier) are still answered.
- **Methods:** `tools/list`, `tools/call`, `resources/list`, `resources/read` and
  `server/discover`. Tool definitions are generated from the registry and carry
  safety annotations (`readOnlyHint`, `destructiveHint`, `idempotentHint`,
  `openWorldHint`) derived from the RBAC policy.

### 11.5 Artifact URIs

Structured outputs (workflow outputs, harness steps, script `artifact(...)` calls,
scheduled runs) are indexed as `tachibana://artifact/<id>`. They are listed by
`artifacts_list` and read by `artifact_read`, and exposed as MCP resources.

## 12. Result Envelope

Every operation returns a JSON object with:

- `schema`: an identifier of the result shape;
- `tool`: `{name, version}`;
- `generated_utc`: an RFC 3339 timestamp;
- operation-specific fields;
- `provenance` when a model was involved: SHA-256 and size of the weights and of
  the tokenizer, so a number can be traced to the exact bytes that produced it.

Errors carry a kind (`bad_args`, `forbidden`, `cancelled`, `failed`, and the
resource refusal) and a message; a memory refusal also carries the structured
`assessment`.

## 13. Limits and Constants

| Constant | Value | Where |
|---|---|---|
| Event ring | 65,536 events | `src/bus.rs` |
| SSE broadcast channel | 4,096 events | `src/server.rs` |
| SSE streams, global / per principal | 128 / 16 | `src/server.rs` |
| TLS connections / handshake timeout | 512 / 10 s | `src/server.rs` |
| HTTP request body | 16 MiB | `src/server.rs` |
| Login failures per IP per window | 10 per 5 minutes | `src/auth.rs` |
| Session idle timeout | 4 hours | `src/auth.rs` |
| API key entropy | 192 bits | `src/auth.rs` |
| Workflow runs kept | 128 | `src/workflow.rs` |
| Script evaluation budget | 20,000 steps | `src/script.rs` |
| Persistent script kernels | 64 | `src/script.rs` |
| Schedule history | 20 runs | `src/scheduler.rs` |
| Minimum interval | 5 seconds | `src/scheduler.rs` |
| Local web connections | 32 | `src/web/` |
| Steering guard relative-norm dose window | 0.01–0.15 (cumulative ceiling 0.50) | `src/steer/guard.rs` |
| Steering audit line / string truncation caps | 1 MiB (`MAX_AUDIT_LINE_BYTES`) / 4 KiB (`MAX_AUDIT_STRING_BYTES`) | `src/steer/guard.rs` |
| Static X-Ray axes / top-K / null axes | `MAX_XRAY_AXES = 256` / `MAX_XRAY_TOP_K = 4,096` / `n_null_axes` `1..=64` (default 32) | `src/steer/xray.rs` |
| Static X-Ray score buffer cap | 64M elements (`MAX_XRAY_SCORE_ELEMENTS`) | `src/steer/xray.rs` |
| `llama_hyperopt` streamed body / SSE line caps | 16 MiB (`MAX_STREAM_RESPONSE_BYTES`) / 4 MiB (`MAX_SSE_LINE_BYTES`) | `src/providers/llama_hyperopt.rs` |
| `llama_hyperopt` prefill-aware streaming timeout | `timeout_secs` (default 300 s) for headers & first token, then `stream_read_timeout_ms` / `stream_max_idle_ms` | `src/providers/llama_hyperopt.rs` |

These are implementation limits, not policy: they are chosen so that a hostile or
buggy client cannot exhaust the daemon, and they are covered by tests.
