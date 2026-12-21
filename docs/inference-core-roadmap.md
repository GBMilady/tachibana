# Tachibana Inference Core — Shipped Architecture Record

All five phases of the `tachibana-core` extraction and portability architecture are
shipped and live in the Cargo workspace (`Cargo.toml`). This document records the
design decisions, workspace boundaries, shipped phases, and verification invariants
of the pure-Rust inference core and external provider layer. For operational subsystem
details, limits, and protocols, see the [Technical Reference](technical-reference.md),
[Architecture](architecture.md), [Glass-Box Providers](glassbox-providers.md), and
[Mechanistic Interpretability](mechinterp.md).

---

## 1. Guiding Principles

1. **Native Rust core first, external runtimes as first-class fallbacks.**
   `crates/tachibana-core` owns white-box probes, activation surgery, weight
   introspection, per-layer quantization grids, and zero-dependency portability across
   OS and hardware targets. External runtimes (`llama-server` / `qwen4-proxy` via
   `LlamaHyperoptProvider`, `vLLM` / `SGLang` / `Ollama` via `OpenAiHttpProvider`,
   Python/PyTorch/MLX sidecars via `SidecarProvider`, and optional feature-gated FFI
   adapters) sit behind the same `InferenceProvider` / `ProviderModel` boundary with
   explicit capability advertisement.
2. **Default build stays pure Rust.**
   `cargo build` and `cargo test` at the workspace root require only a Rust
   toolchain—zero C/C++, CMake, CUDA, or Node dependencies by default.
3. **Bit-exact parity is explicit.**
   `ExecutionPolicy` (`ParityStrict` vs `Fast` in
   `crates/tachibana-core/src/capabilities.rs`) separates bit-exact PyTorch/N64
   emulation (arm64 `cascade_sum`, stepped BF8 rounding, non-reassociating `f32`)
   from SIMD FMA, batched GEMM prefill, fused quantized kernels, and GPU execution.
4. **Zero-regression compatibility.**
   `src/lib.rs` re-exports every `tachibana_core` module, keeping serialized JSON
   schemas (`Site`, `ExtSite`, `Probe`, `Trace`, `QuantPlan`, `QuantGrid`), `LNKT`,
   `LNLR`, and the 147-op registry stable across every front end.

---

## 2. Shipped Workspace & Module Topology

The root `Cargo.toml` defines a two-member workspace (`members = [".", "crates/tachibana-core"]`)
so `cargo build --release`, `Makefile`, and `target/release/tachibana` remain unchanged.

```text
tachibana/
├── Cargo.toml                  # Workspace root + platform crate (`tachibana`)
├── src/
│   ├── lib.rs                  # Re-exports all `tachibana_core` modules + platform crates
│   └── providers/              # Native, OpenAI HTTP+SSE, Sidecar, llama_hyperopt, gpu_guard, ffi
└── crates/tachibana-core/      # Standalone pure-Rust inference core (zero server/UI deps)
    ├── Cargo.toml              # Deps: anyhow, serde, serde_json, safetensors (+ libc on Unix)
    └── src/
        ├── arch.rs, model.rs, model/probe.rs, transformer.rs
        ├── backend.rs, blas.rs, gpu.rs, pool.rs, workspace.rs, capabilities.rs
        ├── tensor.rs, gguf.rs, quant.rs, quant_kernels.rs
        ├── state.rs, gen.rs, sample.rs, batch.rs
        └── tok.rs, tokenizer.rs, chat_template.rs, lora.rs, peft.rs, config.rs, variant.rs
```

### Feature Flags

- **`crates/tachibana-core`:** `threads` (persistent `WorkPool`, default on native),
  `accelerate` (Apple Accelerate BLAS/vForce on macOS, default), plus opt-in Tier 2
  GPU backends `gpu-metal`, `gpu-cuda`, `gpu-rocm`, and `gpu-wgpu` (`wgpu`/`pollster`).
  Disabling default features builds cleanly for `wasm32-unknown-unknown`.
- **Root `tachibana`:** Forwards `gpu-metal`, `gpu-cuda`, `gpu-rocm`, and `gpu-wgpu`,
  and exposes opt-in in-process FFI adapters `backend-llamacpp` and `backend-candle`
  (off by default).

---

## 3. Core Architecture Summary

- **Capabilities & policy (`crates/tachibana-core/src/capabilities.rs`):** Every loaded
  model advertises `EngineCapabilities` (`LogitSupport::{None, TopK, Full}`,
  `SiteSupport::{None, Subset, Full}`, and per-site `ModelDescriptor::sites`) so the
  147-op registry, TUI, Web UI, and Observatory gate unsupported operations cleanly
  with structured `capability_unsupported` diagnostics.
- **Compute backends & `Workspace` (`backend.rs`, `blas.rs`, `gpu.rs`, `pool.rs`, `workspace.rs`):**
  Replaces the earlier macOS-only BLAS path with a portable `ComputeBackend` trait
  (CPU SIMD `NEON`/`AVX2+FMA`/`WASM SIMD128`/scalar, `WorkPool` multithreading,
  Accelerate, and opt-in GPU backends) plus reusable per-session `Workspace` scratch
  buffers eliminating per-token heap allocations.
- **Compact tensors & dual-track quantization (`tensor.rs`, `gguf.rs`, `quant.rs`, `quant_kernels.rs`):**
  `WeightTensor` backs `mmap` SafeTensors (`F32`/`F16`/`BF16`/`FP8`, single or sharded)
  and GGUF v2/v3 blocks (`Q4_0`, `Q4_K`, `Q6_K`, `Q8_0`, `TQ1_0`, `TQ2_0`) with fused
  quantized matvec/matmul kernels, while `quant.rs` preserves exact N64-QAT fake-quant
  parity.
- **Composable architectures & paged CoW state (`arch.rs`, `model.rs`, `transformer.rs`, `state.rs`):**
  Unifies `Lain64Arch` and `StandardTransformerArch` (`Llama`, `Qwen2`/`3`, `Mistral`/`Mixtral`,
  `Gemma`/`2`/`3`, `Phi-3`/`4`, and MoE) behind `Architecture` and opaque `LayerState`
  (`PagedKvLayer` with `KV_PAGE_TOKENS = 32` `Arc<KvPage>` CoW forks, `F32`/`F16`/`Q8_0`
  KV compression, online tiled FlashAttention, `RecurrentLayerState`, `LayerState::Hybrid`,
  and zero-allocation `visit_raw_pages` streaming).
- **Probes, tokenizers, templates, & adapters (`model/probe.rs`, `tok.rs`, `tokenizer.rs`, `chat_template.rs`, `lora.rs`, `peft.rs`):**
  Preserves `Site`/`ExtSite` wire compatibility alongside extensible `SiteId` and
  O(1)-RAM streaming `TraceSink`; pairs `LNKT` with pure-Rust `HfJsonTokenizer`
  (ByteLevel BPE, Metaspace Unigram, WordPiece, and GGUF embedded vocab) and
  `ChatTemplate` (presets plus a pure-Rust Jinja2 subset); supports stacked `LNLR`
  Cart-LoRA and HuggingFace PEFT adapters with weight merging.
- **Batching & external providers (`batch.rs`, `gen.rs`, `src/providers/`):**
  Chunked GEMM `prefill` under `Fast` (with automatic stepped `ParityStrict` fallback),
  coalesced `step_batch` / `BatchScheduler`, and unified `NativeProvider`,
  `OpenAiHttpProvider`, `SidecarProvider`, `LlamaHyperoptProvider`, and `gpu_guard`.

| Backend Class | Text | Logits | White-Box Probes & Edits | Weight Introspection | QuantGrid / Requant | CoW Fork |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Native `tachibana-core` (`Lain64`) | Yes | Yes | Yes | Yes | Yes | Yes |
| Native `tachibana-core` (`StandardTransformer`) | Yes | Yes | Yes | Yes | Optional | Yes |
| Glass-Box `LlamaHyperoptProvider` | Yes | Top-K | Glass-Box Telemetry & Steering | No | No | Slot `.state` |
| `SidecarProvider` (PyTorch / MLX / Custom) | Yes | Optional | Optional | Optional | No | Optional |
| In-Process FFI (`backend-llamacpp` / `candle`) | Yes | Yes | Limited / Optional | Optional | No | Yes |
| Remote HTTP (`vLLM` / `SGLang` / `llama-server` / `Ollama`) | Yes | Top-K / Optional | No | No | No | Prefix Cache |

---

## 4. Shipped Implementation Phases

| Phase | Status | Delivered Scope |
| :--- | :--- | :--- |
| **Phase 1: Core Extraction & Compute Foundation** | **Shipped** | Extracted `crates/tachibana-core` with zero server/UI deps; zero-alloc `Workspace`; `ComputeBackend` (CPU SIMD + `WorkPool` + Accelerate); `ExecutionPolicy`; batched GEMM `prefill` with `ParityStrict` fallback. |
| **Phase 2: `WeightTensor`, `Architecture`, & `PagedKvLayer`** | **Shipped** | `mmap` SafeTensors (`F32`/`F16`/`BF16`/`FP8` + sharded); GGUF v2/v3 reader and fused quant kernels; `Lain64Arch` behind `Architecture`; `LayerState` and O(pages) pointer-clone CoW `Session::fork()` with `mapped_bytes()` / `private_bytes()` accounting. |
| **Phase 3: Multi-Arch Transformers, Pure-Rust HF Tokenizers, & PEFT** | **Shipped** | `StandardTransformerArch` (`Llama`, `Qwen2`/`3`, `Mistral`/`Mixtral`, `Gemma`/`2`/`3`, `Phi-3`/`4`, MoE); pure-Rust `HfJsonTokenizer` + GGUF vocab + `ChatTemplate` presets & Jinja2 subset; multi-adapter `LoraAdapter`/`PeftAdapter`/`AdapterStack`; streaming `TraceSink`. |
| **Phase 4: External `Provider` Ecosystem** | **Shipped** | `InferenceProvider`, `ProviderModel`, `ProviderRegistry`; granular `LogitSupport`/`SiteSupport` and per-site manifests; `NativeProvider`, `OpenAiHttpProvider`, `SidecarProvider`, `LlamaHyperoptProvider`, `gpu_guard`, and optional FFI gates; structured `capability_unsupported` diagnostics. |
| **Phase 5: GPU Backends, `wasm32`, & Continuous Batching** | **Shipped** | Native Metal GPU backend (`gpu-metal`, inline MSL on unified memory) plus `gpu-cuda`, `gpu-rocm`, and `gpu-wgpu` feature gates; `wasm32-unknown-unknown` build & CI gate; coalesced `step_batch` and continuous `BatchScheduler`. |

---

## 5. Parity & Verification Invariants

1. **Strict parity gate:** `tests/parity.rs` and `golden_check.json` always execute
   under `ExecutionPolicy::ParityStrict` with unmodified tolerances.
2. **External oracle checks:** `tests/external_oracle.rs` checks `StandardTransformerArch`
   (`llama`, `qwen2`, `gemma2`, `mixtral`) logits and per-site activations against
   PyTorch + HuggingFace `transformers` over `SidecarProvider`
   (`tools/pytorch_hf_oracle_sidecar.py`), and `tools/hf_tokenizer_diff_fuzz.py`
   differential-fuzzes `HfJsonTokenizer` against official HuggingFace `tokenizers`.
3. **Backend cross-checks:** SIMD, Accelerate, and GPU backends are validated against
   `ParityStrict` CPU on deterministic fixtures (within `1e-4` absolute at Lain scale;
   relative tolerance and top-1/top-k agreement on deep 32L+ checkpoints).
4. **Format & public-repo hygiene:** `LNKT`, `LNLR`, and `Site`/`ExtSite` schemas
   remain backwards-compatible, and `crates/tachibana-core/` carries zero private-repo
   references, raw media, credentials, or machine paths.
