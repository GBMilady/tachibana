# External Inference Providers, Glass-Box Bridge & GPU Exclusivity

Tachibana's inference layer (`src/providers/mod.rs`) unifies the built-in pure-Rust
`tachibana-core` engine with out-of-process HTTP+SSE servers, glass-box `llama_hyperopt`
endpoints, and JSON-RPC research sidecars under one `InferenceProvider` / `ProviderModel`
trait hierarchy. Every backend advertises explicit `EngineCapabilities`, and operations
requiring unsupported features fail closed with a structured `capability_unsupported` JSON
error envelope rather than silently degrading.

## Provider Ecosystem & Lifecycle

Models are addressed either as qualified `provider_id:model_id` (e.g. `llama:qwen4-27b`)
or bare `model_id` (which checks the built-in `native` provider first, then registered
external providers).

| Provider kind | Module | Transport | Advertised capabilities | Intended use |
|---|---|---|---|---|
| `native` | `src/providers/native.rs` | In-process (`tachibana-core`) | Full white-box: generation, full logits, full probes & activation edits, weight introspection, quant grids, Cart-LoRA, CoW state fork | Local N64-QAT / safetensors / GGUF models; cannot be removed |
| `openai` | `src/providers/openai.rs` | HTTP+SSE (`/v1/*`, optional `llama-server` `/health` & `/props`) | `text_generation`, optional top-k logprobs (`supports_logprobs`) | Standard `llama-server`, `vLLM`, `SGLang`, `Ollama`, or OpenAI-compatible servers |
| `llama_hyperopt` | `src/providers/llama_hyperopt.rs` | HTTP+SSE + glass-box control plane | `text_generation`, `TopK` logprobs (default `max_k = 20`), `Subset` probes & activation edits, `adapter_hotswap`, `cow_state_fork`, batched prefill/decode | Glass-box `llama-server` / `qwen4-proxy` with passive discovery, live telemetry, steering, draft LoRA hot-swap, and slot checkpoints |
| `sidecar` | `src/providers/sidecar.rs` | JSON-RPC 2.0 (`tachibana-sidecar/v1`) over stdio child process or Unix socket | Negotiated on `handshake` (can advertise full `logits` and `whitebox_probes`) | Out-of-process Python (PyTorch / TransformerLens / MLX / JAX) or custom research runtimes |
| FFI (opt-in) | `src/providers/ffi.rs` | In-process (`backend-llamacpp`, `backend-candle`) | Feature-gated (disabled by default; listed in `compiled_ffi`) | Optional native FFI embedding without affecting default pure-Rust builds |

### Startup Flags & Runtime Operations

Attach standard `openai` providers at process startup with repeatable CLI flags (or the
`TACHIBANA_PROVIDERS` environment variable):

```bash
tachibana \
  --provider llama=http://127.0.0.1:8080 \
  --provider-key "$UPSTREAM_API_KEY" \
  --provider-logprobs \
  --provider-timeout 300 \
  providers --json
```

At runtime (CLI, MCP, web, or `tachibana serve` — `provider_add` and `provider_remove`
require the `operator` role), manage providers through the ops in
`src/ops/provider_ops.rs` ([mcp.md](mcp.md)):

| Op | Key arguments | Behaviour |
|---|---|---|
| `provider_add` | `id`, `url`, `kind?` (`"openai"` default, or `"llama_hyperopt"`), `api_key?`, `shadow_token?`, `steering_token?`, `default_model?`, `supports_logprobs?`, `timeout_secs?` (default `300`), `probe?` (default `true`) | Validates the URL, registers the provider, and optionally probes health & `/v1/models` (probe timeout clamped to `1..=15 s`). Rejects empty IDs, whitespace, `:`, and `"native"`. |
| `providers` | `discover?` (default `true`) | Lists `ProviderHealth` for every registered provider and optionally runs `discover_all()`. Offline peers emit entries in `warnings[]` without blocking healthy providers. |
| `provider_remove` | `id` | Unregisters an external provider. Refuses `"native"`. |

Example glass-box registration:

```bash
tachibana call provider_add '{
  "id": "qwen4",
  "url": "http://127.0.0.1:8080",
  "kind": "llama_hyperopt",
  "shadow_token": "shadow-secret",
  "steering_token": "steer-secret",
  "timeout_secs": 300,
  "probe": true
}' --json
```

### URL Validation & SSRF Guard

Both `openai` and `llama_hyperopt` validate base URLs through `validate_provider_url`
(`src/providers/openai.rs`) and configure `reqwest` with `redirect::Policy::none()`:

- Only `http://` and `https://` schemes with a valid host are accepted.
- Localhost and LAN homelab addresses are permitted.
- Cloud metadata hostnames (`metadata.google.internal`, `metadata.goog`,
  `metadata.azure.internal`, `metadata.aws.internal`, `*.metadata.google.internal`) and
  link-local / IMDS IP ranges (IPv4 `169.254.0.0/16`, IPv6 `fe80::/10`, IPv4-mapped
  link-local addresses, and `fd00:ec2::254`) are rejected fail-closed.
- `api_key`, `shadow_token`, and `steering_token` are omitted from serialization
  (`skip_serializing`) and printed as `[REDACTED]` in debug output.

## `llama_hyperopt` Glass-Box Endpoints

`LlamaHyperoptProvider` (`src/providers/llama_hyperopt.rs`) bridges Tachibana to
glass-box `llama-server` and `qwen4-proxy` deployments without disturbing sleeping
on-demand proxies.

| Endpoint | Method | Auth headers | Client method | Purpose & semantics |
|---|---|---|---|---|
| `/health` | `GET` | Optional `Authorization: Bearer` | `probe_passive_health` | **Strictly passive.** Reads `state`/`status` into `ProxyHealthState` (`ok`, `sleeping`, `loading`, `unavailable`, `unknown`) plus `slots_idle`, `slots_processing`, and `uptime_secs`. Never wakes a sleeping proxy. Both `ok` and `sleeping` report `is_reachable() == true`; only `ok` reports `is_ready() == true`. |
| `/v1/models` | `GET` | Optional `Authorization: Bearer` | `list_models` | **Strictly passive.** Calls only `/v1/models` (never `/props` or completion routes) so sleeping proxies remain asleep. Falls back to `default_model` if the list is empty. |
| `/telemetry` | `GET` | Optional Bearer + `X-Shadow-Token` | `fetch_telemetry` | Fetches a `LiveTelemetrySnapshot`: affect/activation telemetry (`valence`, `arousal`, `turbulence`, `suppression_gap`, `layer_metrics[]`), DFlash2 speculative decoding metrics (`draft_n`, `draft_n_accepted`, `mean_len`, `acceptance_rate`, `predicted_per_second`), `cold_kv_hit_rate`, `wired_gpu_bytes`, and `timestamp_ms`. |
| `/steering-vector` | `GET` | Optional Bearer + `X-Steering-Token` | `get_steering_state` | Reads live `RemoteSteeringState` (`active`, `label`, `alpha`, `layers`, `steering_epoch`, `session_latched_tier4`, `steering_mutation_enabled`). |
| `/steering-vector` | `POST` | Optional Bearer + `X-Steering-Token` | `set_steering_vector` | Sends an atomic `SteeringCommand` (`action`: `engage` \| `step_down` \| `disarm`, plus optional `label`, `alpha`, `layers`, `vector` / `vector_path`, `step_delta`, and `expected_epoch`). On HTTP `409 Conflict`, returns typed `SteeringEpochConflict` (`expected_epoch`, `current_epoch`, `current_state`, `message`) so concurrent controllers cannot clobber each other. |
| `/shadow/stream` | `GET` | Optional Bearer + `X-Shadow-Token` | `stream_shadow` | Opens an SSE stream (`Accept: text/event-stream`) yielding typed `ShadowEvent` frames (`token`, `neural_metrics`, `steering`, `speculative`, `heartbeat`, `done`, `other`). Returns `ShadowStreamSummary { events_received, tokens_seen, cancelled, saw_done }`. |
| `/draft-lora-adapters` | `POST` | Optional Bearer + `X-Steering-Token` | `hot_swap_draft_lora` | Runtime hot-swap of draft LoRA adapters (typical 5–25 ms latency). Payload is an array of `DraftLoraSpec { id?, path, scale }` (default `scale = 1.0`). |
| `/slots/{id}?action=save` and `restore` | `POST` | Optional Bearer | `checkpoint_state` / `restore_state` | Zero-loss `.state` slot checkpoint save and restore (`{"filename": "..."}`). `validate_slot_filename` enforces bare filenames and rejects empty strings or path traversal (`..`, `/`, `\`). |
| `/v1/chat/completions`, `/v1/completions` | `POST` | Optional Bearer | `generate` / `generate_cancelable` | Standard and streaming OpenAI-compatible generation. Captures `reasoning_content` / inline `<think>` blocks, top-k logprobs, `usage`, and `timings` (updating `LlamaHyperoptModel::last_speculative_stats()`). |
| `/tokenize`, `/detokenize` | `POST` | Optional Bearer | `tokenize` / `detokenize` | Direct access to the remote server's tokenizer (`parse_special: true`). |

## Hardened HTTP & Streaming Invariants

Both `LlamaHyperoptProvider` and `OpenAiHttpProvider` enforce bounded resource and
timeout invariants so a misbehaving or stalled upstream server cannot OOM or wedge
Tachibana:

- **16 MiB accumulated response cap (`MAX_STREAM_RESPONSE_BYTES`):** Streaming completions
  track both total streamed SSE line bytes and accumulated `text + reasoning` bytes,
  failing closed if either exceeds `16 * 1024 * 1024` bytes.
- **4 MiB per-line SSE cap (`MAX_SSE_LINE_BYTES`):** Every SSE reader (`stream_shadow`,
  `generate_cancelable`, and `OpenAiHttpProvider`'s `read_bounded_sse_line`) enforces a
  `4 * 1024 * 1024`-byte cap per line.
- **Prefill-aware initial timeout vs post-first-token stall timeout:**
  - Before the first token arrives (connection, headers, and long-context prefill),
    `generate_cancelable` honors `prefill_timeout = max(timeout_secs, stall_timeout)`
    (default `timeout_secs = 300 s`), so deep prefills do not trip short read timeouts.
  - Once the first token arrives, the deadline tightens to
    `stall_timeout = min(stream_read_timeout_ms, stream_max_idle_ms)` (default
    `stream_read_timeout_ms = 15,000 ms`, `stream_max_idle_ms = 300,000 ms`), aborting
    stalled decodes promptly instead of waiting 300 s.
  - On `GET /shadow/stream`, each read polls with `stream_read_timeout_ms` and exits
    cleanly once cumulative silence reaches `stream_max_idle_ms`.
- **Bounded non-streaming & error bodies:** All blocking JSON/text/error reads
  (`read_bounded_body`) and async SSE error reads (`read_bounded_async_error_text`) cap
  consumption at `MAX_STREAM_RESPONSE_BYTES` (16 MiB) and fail closed or truncate cleanly.
- **Cooperative cancellation:** `generate_cancelable` and `stream_shadow` poll an
  `AtomicBool` cancel flag at `poll_step <= 50 ms` intervals and between SSE lines,
  returning `finish_reason: "cancelled"` or `ShadowStreamSummary { cancelled: true, .. }`
  without leaking the connection.

## GPU/UMA Exclusivity Guard & Zero-Waste Node Lifecycle

Unified-memory hosts (Apple Silicon UMA) and single-GPU workstations can wedge drivers or
OOM if two heavy inference engines allocate GPU memory concurrently.
`src/providers/gpu_guard.rs` pairs a fail-closed host guard with a deterministic node
power state machine.

### Fail-Closed GPU/UMA Exclusivity Guard

- **Default lock path:** `<temp>/tachibana-gpu-metal.lock` (resolved via
  `std::env::temp_dir().join("tachibana-gpu-metal.lock")`).
- **Hardened file open (`open_lock_file_nofollow` on Unix):** Opens with
  `O_NOFOLLOW | O_CLOEXEC` (platform-verified constants for macOS/iOS and Linux
  x86_64/aarch64/arm/powerpc/m68k) and mode `0o600` on create, then verifies
  `meta.file_type().is_file()` (regular file only; symlinks, FIFOs, and device nodes are
  rejected) and `meta.uid() == geteuid()` before any lock, truncation, or write.
- **Process-local mutex + non-blocking `flock`:** A process-local lock table
  (`canonical_lock_key`) prevents intra-process races across separate open file
  descriptions before invoking non-blocking `flock(LOCK_EX | LOCK_NB)` with an `EINTR`
  retry loop. Dropping the returned RAII `GpuLockHandle` truncates the PID/timestamp
  record to zero bytes while still holding `LOCK_EX`, then calls `flock(LOCK_UN)` without
  unlinking the path on Unix (avoiding the classic `flock` + `unlink` inode-split race).
- **Live & kernel-zombie (`?E` / `Z`) process scanner:** Scans for conflicting heavy GPU
  engines (`DEFAULT_WATCHED_PROCESSES`: `llama-server`, `ollama`, `vllm`, `sglang`,
  always excluding self PID). Reads `/proc/<pid>/stat` directly on Linux and runs
  `ps -Ao pid=,state=,comm=` on macOS/other Unix. Unwraps parenthesized comm names such
  as `(llama-server)` and detects kernel-exiting (`E`, e.g. macOS `P_WEXIT` `?E` / `UE`),
  zombie (`Z`), and dead (`X`) tasks that `pgrep -x` misses. When any kernel-zombie GPU
  process is present, `GpuGuardError::ConflictingProcesses` sets `reboot_required: true`
  with exact PIDs and host reboot guidance.
- **Post-lock TOCTOU re-scan:** `acquire_gpu_lock` executes in four strict steps:
  1. Pre-scan host processes; fail closed immediately on any live or `?E`/`Z` conflict.
  2. Acquire the process-local reservation, open via `O_NOFOLLOW | O_CLOEXEC`, and acquire
     `flock(LOCK_EX | LOCK_NB)` (failing closed with `GpuGuardError::WouldBlock` if held).
  3. **Re-scan host processes after holding the lock** to close the TOCTOU window where an
     external engine spawned between steps 1 and 2; if a conflict appeared, unlock and
     fail closed.
  4. Truncate and write `pid=<pid>` and RFC-3339 `started_at=<timestamp>`, returning
     `GpuLockHandle`.
- **Explicit override:** Setting `TACHIBANA_ALLOW_CONCURRENT_GPU=1` (accepts `1`, `true`,
  `yes`, case-insensitive) or `GpuGuardConfig::allow_concurrent = true` bypasses
  exclusivity enforcement, logs a warning, and records `override_active: true` plus
  `override_reason` verbatim in `GpuGuardStatus`.

### Inspecting Guard Status (`gpu_guard_status`)

`gpu_guard_status` (`src/ops/mechinterp_ops.rs`, `viewer` read-only tier) performs a
non-destructive probe without creating or locking the lock file:

```bash
tachibana gpu_guard_status --json
tachibana call gpu_guard_status '{"scan_processes": true, "watched_processes": ["llama-server", "ollama"]}' --json
```

It returns two blocks:

- `gpu_guard`: `lock_path`, `lock_held`, `lock_contended`, `lock_holder`,
  `override_active`, `override_reason`, `conflicting_processes[]`, `reboot_required`,
  `process_scan_performed`, `safety_note`, and `safe_to_acquire`.
- `node_lifecycle`: live power-state counters when a managed node is active in-process;
  otherwise `lifecycle_active: false`, `state: "unmanaged"`, and an explicit note that
  external GPU servers are not tracked by the local state machine.

### Passive-Probe Zero-Waste Node Lifecycle

`NodeLifecycle` (`src/providers/gpu_guard.rs`) keeps idle managed nodes at `0 B` GPU/RAM
footprint without waking them on monitoring traffic:

| `NodePowerState` | Memory footprint | Behaviour |
|---|---|---|
| `cold` | `0 B` | Initial state; weights unloaded. Passive probes stay `cold`. Active requests transition to `waking`. |
| `waking` | Allocating | Loading weights. `complete_wake()` moves to `warm`; `fail_wake()` fails closed back to `cold`. |
| `warm` | Resident + KV | Actively serves requests (`ServeNow`). |
| `residency_yielded` | Yielded, KV intact | Entered when `active_reqs == 0` and idle >= `yield_after_secs` (default `60 s`) or VM pressure >= `yield_on_vm_pressure` (default `warning`, mapping macOS `kern.memorystatus_vm_pressure_level` `1=normal, 2=warn, 4=critical`). Active requests resume directly to `warm` (`ResumedFromYield`) with KV intact. |
| `checkpointing` | Persisting `.state` | Entered when `active_reqs == 0` and idle >= `idle_shutdown_secs` (default `300 s`) with `checkpoint_before_cold: true` (or on `request_sleep`). Active requests arriving mid-checkpoint return `DeferredDuringCheckpoint` and wake once checkpoint finishes. |
| `sleeping` | `0 B` | Voluntarily quiesced via `request_sleep(0)`. Passive probes return `PassiveNoWake`; active requests wake to `waking`. |

Explicit `request_sleep(active_reqs)` refuses mid-turn sleep with
`SleepError::Busy(active_reqs)` whenever `active_reqs > 0`, and `tick(...)` never yields
or shuts down while any request is in flight.

## Failure Modes & Deployment Checklist

| Symptom / Error | Cause | Action |
|---|---|---|
| `capability_unsupported` | White-box probe, full-logit, or weight-surgery op dispatched to an `openai` or `llama_hyperopt` model lacking that capability | Load the model via `native` (`tachibana-core`) or a white-box `SidecarProvider`; for `llama_hyperopt` steering/telemetry, use its glass-box endpoints. |
| `SteeringEpochConflict` (HTTP `409`) | Another controller mutated `/steering-vector` between `GET` and `POST` | Re-read `GET /steering-vector` (or inspect `current_state` / `current_epoch` on the error) and retry with the updated `expected_epoch`. |
| `GpuGuardError::ConflictingProcesses` with `reboot_required: true` | A GPU engine is stuck in kernel-exiting (`?E`/`UE`) or zombie (`Z`) state, indicating a wedged GPU driver | Reboot the host before allocating GPU memory. Do not bypass unless you accept a potential kernel/driver hang. |
| `GpuGuardError::ConflictingProcesses` (live) or `WouldBlock` | Another GPU server is active or holds `<temp>/tachibana-gpu-metal.lock` | Stop the conflicting PID listed in the error, wait for it to release the lock, or set `TACHIBANA_ALLOW_CONCURRENT_GPU=1` only on multi-GPU hosts with headroom. |
| `failed to safely open GPU lock file (O_NOFOLLOW)` | Lock path is a symlink, non-regular file, or owned by another UID | Remove the unexpected path or point `GpuGuardConfig::lock_path` to a user-owned runtime directory. |
| `SSE streaming response ... timed out` | Upstream stalled past `prefill_timeout` (`timeout_secs`) before first token, or past `stall_timeout` (`stream_read_timeout_ms`) after first token | Increase `timeout_secs` for long-context prefills; inspect upstream server logs and `GET /health` for stalled decode slots. |
| `SSE line exceeded ...` or `exceeded 16777216 byte limit` | Single SSE frame exceeded 4 MiB or streamed response exceeded 16 MiB | Lower `max_tokens` or verify the upstream proxy is not emitting unbounded payloads. |
| `provider url targets blocked ...` | Base URL resolves to a cloud metadata hostname or link-local IP | Use a routable loopback, LAN, or private host address. |
| `slot checkpoint filename must be a bare filename` | `filename` passed to `checkpoint_state`/`restore_state` contained `/`, `\`, or `..` | Pass a bare filename such as `session-01.state`. |

### Deployment Checklist

1. **Isolate control tokens:** Configure distinct `shadow_token` (`X-Shadow-Token`) and
   `steering_token` (`X-Steering-Token`) credentials on `llama_hyperopt` providers, and
   keep `provider_add` / `provider_remove` restricted to `operator` or `admin` principals
   under `tachibana serve` ([security.md](security.md)).
2. **Verify passive probes before enabling sleep/wake:** Confirm `GET /health` returns
   `sleeping` without loading weights and `GET /v1/models` does not trigger wakeups.
3. **Gate single-GPU / UMA hosts with `gpu_guard_status`:** Run `gpu_guard_status` in
   pre-flight health checks and automation pipelines to catch `?E`/`Z` driver wedges
   before launching workloads; keep `TACHIBANA_ALLOW_CONCURRENT_GPU` unset on single-GPU
   machines.
4. **Coordinate memory and reverse proxies:** Pair the GPU exclusivity guard with the
   memory governor ([resources-policy.md](resources-policy.md)), configure reverse proxies
   with unbuffered SSE flushing ([deployment.md](deployment.md)), and see
   [mechinterp.md](mechinterp.md) for glass-box steering and mechanistic interpretability
   workflows.
