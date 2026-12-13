# Tachibana Inference Core — Portability & Extensibility Roadmap (RFC)

This RFC defines the architectural roadmap for evolving Tachibana's inference core from a
single-architecture, macOS-tuned Lain64 N64 parity engine into a **portable, embeddable,
multi-architecture pure-Rust inference core (`tachibana-core`)** with **first-class external
runtime fallbacks**, while preserving bit-exact Lain64 N64-QAT verification and full
compatibility across every existing operation, TUI/Web view, and MCP schema.

---

## 1. Guiding Principles & Locked Decisions

1. **Native Rust Core First, External Engines as First-Class Fallbacks.**
   Integrated pure-Rust inference is always the optimal path: it owns white-box probes,
   activation surgery, weight introspection, per-layer quantization grids, and zero-dependency
   portability across OS and hardware targets. External runtimes (vLLM, SGLang, llama-server,
   Ollama, optional in-process FFI adapters, and custom Python/PyTorch/MLX sidecars) sit
   behind the same `Provider` / `Engine` boundary with explicit capability advertisement for
   specialized environments where hand-tuned throughput overrides white-box introspection.
2. **Default Build Stays Pure Rust.**
   `cargo build` and `cargo test` at the repository root must continue to require only a Rust
   toolchain—zero C/C++, CMake, CUDA, or Node dependencies by default.
3. **Bit-Exact Parity Is Explicit, Never Accidental.**
   An explicit `ExecutionPolicy` (`ParityStrict` vs `Fast`) separates bit-exact PyTorch/N64
   emulation (torch arm64 `cascade_sum`, stepped BF8 rounding, non-reassociating `f32`) from
   high-throughput SIMD FMA, batched GEMM prefill, fused quantized kernels, and GPU execution.
4. **Zero-Regression Migration.**
   Existing public re-exports from `tachibana`, serialized JSON schemas (`Site`, `ExtSite`,
   `Probe`, `Trace`, `QuantPlan`, `QuantGrid`), `make test`, `make test-strict`, and
   `tests/parity.rs` remain green at every phase boundary.

---

## 2. Target Crate & Workspace Topology

Tachibana transitions to a Cargo workspace while keeping the root `tachibana` package as the
workspace root so `cargo build --release`, `Makefile`, and `target/release/tachibana` remain
unchanged.

```text
tachibana/
├── Cargo.toml                     # [workspace] members = [".", "crates/tachibana-core"]
├── src/                           # Lab ops, bus, auth, server, TUI, MCP, cluster, workflows
│   ├── lib.rs                     # Re-exports tachibana_core::{model, quant, tok, lora, ...}
│   └── providers/                 # Out-of-process HTTP/SSE & sidecar providers (uses tokio/reqwest)
└── crates/
    └── tachibana-core/            # Standalone, embeddable pure-Rust inference core
        ├── Cargo.toml             # Zero tokio / axum / ratatui / rustls / reqwest / argon2
        └── src/
            ├── lib.rs
            ├── backend/           # ComputeBackend trait + CPU SIMD/MT + Accelerate + optional GPU
            ├── tensor/            # WeightTensor (mmap SafeTensors, GGUF, LNM2) + quant blocks
            ├── quant/             # Native packed quant kernels + exact N64-QAT fake-quant
            ├── arch/              # Architecture trait + Lain64, Llama/Qwen/Mistral/Gemma/Phi, SSM-ready
            ├── state/             # LayerState, PagedKvLayer (O(pages) CoW fork), Workspace scratchpad
            ├── probe/             # SiteId, EngineCapabilities, Probe, Edit, Trace, TraceSink
            ├── tok/               # Pure-Rust TextTokenizer (LNKT v1, HF tokenizer.json, GGUF) + templates
            ├── adapter/           # Generalized LoraAdapter (LNLR + HF PEFT, multi-stack, merge)
            ├── sample.rs          # Deterministic sampling & logit processors
            └── engine.rs          # Core Architecture / Model / Session traits + ExecutionPolicy
```

### Dependency Budget of `tachibana-core`

- **Always-on dependencies (pure Rust, `wasm32`-clean):** `anyhow`, `serde`, `serde_json`,
  `safetensors` — zero external crates for `F16`/`BF16`/`FP8` math, GGUF parsing, HF tokenizers,
  or Jinja2 chat templates; Unix `mmap` uses `libc` under `#[cfg(unix)]` (already in `Cargo.lock`).
- **Optional Cargo features on `tachibana-core`:**
  - `threads` (default on native targets): parallel CPU GEMM/GEMV and quantized matvec via `std::thread::scope`.
  - `accelerate` (default on macOS): Apple Accelerate BLAS (`cblas_sgemv`, `cblas_sgemm`, `vvexpf`).
  - `gpu-metal`, `gpu-cuda`, `gpu-wgpu`: native and cross-platform GPU compute backends.
  - Default features disabled on `wasm32-unknown-unknown`: pure-Rust `wasm32` profile (disables Unix `mmap` and OS threading).
- **Optional Cargo features on root `tachibana`:**
  - `backend-llamacpp`, `backend-candle`: opt-in in-process FFI external providers, off by default.

---

## 3. Core Architectural Abstractions

### 3.1 `ExecutionPolicy` & `EngineCapabilities`

Every session declares its numerical contract explicitly, and every loaded model advertises
what lab operations it supports so the 129-op registry, TUI, Web UI, and Observatory can
enable or gracefully gate capabilities without hardcoded model checks.

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionPolicy {
    /// Enforces PyTorch arm64 cascade_sum order, stepped BF8 activation rounding,
    /// and non-reassociating f32 accumulation. Required for verify / parity suites.
    ParityStrict,
    /// Enables SIMD FMA, batched GEMM prefill, fused quantized matmul kernels,
    /// and GPU backends. Default for general inference and large models.
    #[default]
    Fast,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LogitSupport {
    #[default]
    None,
    /// Remote APIs returning only top-K token logprobs per step.
    TopK { max_k: usize },
    /// Full vocabulary logit vector [vocab_size].
    Full,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SiteSupport {
    #[default]
    None,
    /// Partial site coverage; exact sites are enumerated in ModelDescriptor::sites.
    Subset,
    /// Full architecture-advertised site coverage (Architecture::describe_sites()).
    Full,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct EngineCapabilities {
    pub text_generation: bool,
    pub logits: bool,
    #[serde(default)]
    pub logit_support: LogitSupport,
    pub whitebox_probes: bool,
    #[serde(default)]
    pub probe_support: SiteSupport,
    pub activation_edits: bool,
    #[serde(default)]
    pub edit_support: SiteSupport,
    pub weight_introspection: bool,
    pub quant_grid: bool,
    pub adapter_hotswap: bool,
    pub cow_state_fork: bool,
    pub batched_prefill: bool,
    pub batched_decode: bool,
}
```

Per-site probe and edit granularity lives directly on `ModelDescriptor::sites: Vec<SiteDescriptor>`
(populated from `Architecture::describe_sites()` for native models or sidecar handshake metadata),
queried via `ModelDescriptor::supports_probe_site(&SiteId)` and `supports_edit_site(&SiteId)`.

| Backend Class | Text | Logits | WhiteBox Probes & Edits | Weight Introspection | QuantGrid / Requant | CoW Fork |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Native `tachibana-core` (Lain64) | Yes | Yes | Yes | Yes | Yes | Yes |
| Native `tachibana-core` (Llama/Qwen/Gemma/SSM) | Yes | Yes | Yes | Yes | Optional | Yes |
| Sidecar Bridge (PyTorch / MLX / Custom) | Yes | Optional | Optional | Optional | No | Optional |
| In-Process FFI (`backend-llamacpp` / `candle`) | Yes | Yes | Limited / Optional | Optional | No | Yes |
| Remote HTTP (`vLLM` / `SGLang` / `llama-server` / `Ollama`) | Yes | Top-K / Optional | No | No | No | Prefix Cache |

---

### 3.2 `ComputeBackend` & Zero-Allocation `Workspace`

Replaces the current macOS-only `src/blas.rs` dispatch and removes all per-token heap
allocations inside `Session::step`.

```rust
/// Reusable per-session scratch buffers allocated once for a given (model, max_batch_tokens).
pub struct Workspace {
    pub hidden: Vec<f32>,      // [max_t * dim]
    pub norm: Vec<f32>,        // [max_t * dim]
    pub qkv: Vec<f32>,         // [max_t * (dim + 2 * kv_dim)]
    pub ffn_a: Vec<f32>,       // [max_t * max_hidden]
    pub ffn_b: Vec<f32>,       // [max_t * max_hidden]
    pub scores: Vec<f32>,      // [n_heads * max_ctx]
    pub act_scratch: Vec<f32>, // BF8 / scale_in staging buffer
    pub rope_cos: Vec<f32>,    // [max_t * rope_dim / 2]
    pub rope_sin: Vec<f32>,
}

pub trait ComputeBackend: Send + Sync {
    fn name(&self) -> &'static str;
    fn device_kind(&self) -> DeviceKind;

    /// Single-token matrix-vector product (decode hot path): y = W x.
    /// Dispatches natively to fused quantized kernels when W is packed (Q4_K, Q8_0, TQ, BF16, ...).
    fn matvec(&self, w: &WeightTensor, x: &[f32], y: &mut [f32], policy: ExecutionPolicy);

    /// Transposed matvec (tied factorized head, attention V-aggregation).
    fn matvec_t(&self, w: &WeightTensor, x: &[f32], y: &mut [f32], policy: ExecutionPolicy);

    /// Batched matrix-matrix product (chunked prefill & multi-sequence decode): Y = X W^T.
    fn matmul(
        &self,
        w: &WeightTensor,
        x: &[f32],       // [batch_tokens, cols]
        batch_tokens: usize,
        y: &mut [f32],   // [batch_tokens, rows]
        policy: ExecutionPolicy,
    );

    fn rmsnorm(&self, x: &[f32], weight: &[f32], eps: f32, out: &mut [f32], policy: ExecutionPolicy);
    fn softmax_inplace(&self, x: &mut [f32]);
    fn silu_mul_inplace(&self, gate: &mut [f32], up: &[f32]);
    fn relu2_inplace(&self, x: &mut [f32]);
    fn rope_inplace(&self, x: &mut [f32], head_dim: usize, cos: &[f32], sin: &[f32], style: RopeStyle);
}
```

**Three Progressive Compute Tiers:**
1. **Tier 1 — Portable CPU (Default):**
   - Portable SIMD kernels (`AVX2`/`AVX-512` on `x86_64`, `NEON`/`dot-prod` on `aarch64`,
     `simd128` on `wasm32`, clean unrolled fallback elsewhere).
   - Multi-threaded row-parallel matvec and tiled GEMM via `std::thread::scope` (disabled cleanly
     under `ParityStrict` where deterministic summation order is required).
   - Apple Accelerate (`cblas_sgemv`, `cblas_sgemm`, `vvexpf`) on macOS for `F32` dense paths.
2. **Tier 2 — Native & Cross-Platform GPU (Feature-Gated):**
   - `gpu-metal` (Apple Silicon unified memory, zero-copy weight residency).
   - `gpu-cuda` (NVIDIA tensor/quantized matmul & FlashDecoding-style attention).
   - `gpu-wgpu` (portable Vulkan/Metal/DX12/WebGPU shader backend for AMD/Intel/browser).
3. **Tier 3 — Embedded / `wasm32` / FFI:**
   - Pure-Rust compilation to `wasm32-unknown-unknown` and an optional C-ABI / PyO3 wrapper
     crate over `tachibana-core`.

---

### 3.3 `WeightTensor` & Dual-Track Quantization

Separates **resident compact weight storage** from **on-demand fake-quant simulation** so
large checkpoints no longer pay 8 bytes/param (`[fp, q]` dual FP32 copies) while Lain64
models retain instant `FP32` / `N64-QAT` / `QuantGrid` / `Requant` switching.

```rust
pub enum TensorStorage {
    /// Zero-copy mmap slice (native targets) or owned byte buffer (wasm32 / synthetic tests).
    Mapped(Arc<MmapRegion>, usize, usize),
    Owned(Arc<[u8]>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightDtype {
    F32,
    F16,
    BF16,
    // Native packed quantization formats (GGUF / cartridge / native)
    Q8_0,
    Q4_0,
    Q4K,
    Q6K,
    TQ1_0,       // Packed 1.6-bit / 2-bit ternary (BitNet / Lain64 scale-free)
    TQ2_0,
    Fp8E4M3,
}

pub struct WeightTensor {
    pub rows: usize,
    pub cols: usize,
    pub dtype: WeightDtype,
    pub storage: TensorStorage,
    /// Optional Eq. (11) NanoQuant/B4v2 boundary scales (scale_in [cols], scale_out [rows]).
    pub scale_in: Option<Arc<[f32]>>,
    pub scale_out: Option<Arc<[f32]>>,
    /// Lazily materialized fake-quantized shadow view when QuantPlan / Requant is active.
    pub fake_quant: Option<Arc<FakeQuantCache>>,
}
```

**Supported Weight Loaders (`WeightSource`):**
- **SafeTensors (`F32`, `F16`, `BF16`, `F8_E4M3`):** Single file or HuggingFace sharded
  `model.safetensors.index.json`, `mmap`-backed on native OSes.
- **GGUF (v2/v3):** Native pure-Rust header + metadata + tensor block reader with fused
  quantized matvec/matmul kernels (`Q4_0`, `Q4_K`, `Q6_K`, `Q8_0`, `TQ1_0`, `TQ2_0`, `F16`, `BF16`).
- **Fake-Quant Parity Layer:** Existing `WeightQuant` (`Q4`, `Pareto4`, `TernaryGroup`,
  `TernaryRow`, `TernaryCol`, `TernaryHead`), `act_quant_g32`, `kv_quant_int8`, and
  `multi_row_sum` remain untouched in `tachibana-core::quant::fake` for bit-exact N64-QAT
  parity and precision-matrix what-if studies.

---

### 3.4 Composable `Architecture` & Opaque `LayerState`

Replaces the hardcoded Lain64 layer struct in `src/model.rs` with a composable architecture
registry where each model family constructs a `LayerStack` and initializes its own per-layer
state.

```rust
/// Per-layer mutable state owned by a Session; supports O(pages) pointer-clone CoW fork (zero KV float copy).
pub enum LayerState {
    /// Paged copy-on-write KV cache (global or sliding window, FP32 / F16 / INT8 / Q4).
    Kv(PagedKvLayer),
    /// Recurrent / State-Space / Mamba / RWKV state (conv buffer + SSM h-state).
    Recurrent(RecurrentLayerState),
    /// Hybrid block combining attention KV + recurrent state.
    Hybrid { kv: PagedKvLayer, recurrent: RecurrentLayerState },
}

pub struct PagedKvLayer {
    pub page_size: usize,            // e.g. 16 or 32 tokens per page
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub dtype: KvQuant,              // Fp32, F16, Int8, Q4
    pub window: usize,               // 0 = global, >0 = sliding window
    pub pages: Vec<Arc<KvPage>>,     // Arc::make_mut on write -> O(pages) CoW Session::fork(), zero float copy
    pub len: usize,
}

pub trait Architecture: Send + Sync {
    fn family(&self) -> &'static str;
    fn capabilities(&self) -> EngineCapabilities;
    fn describe_sites(&self) -> Vec<SiteDescriptor>;
    fn new_layer_states(&self, cap: usize, kv_dtype: KvQuant) -> Vec<LayerState>;

    /// Chunked prefill (T >= 1 tokens) via GEMM when policy == Fast and no stepped-only
    /// parity constraint applies; falls back to token-by-token stepping when required.
    fn forward_chunk(
        &self,
        tokens: &[u32],
        start_pos: usize,
        states: &mut [LayerState],
        ctx: &mut StepContext<'_>,
        logits_out: &mut [f32],
    ) -> Result<()>;

    /// White-box geometry helpers (return None if not supported by this architecture).
    fn unembed(&self, resid: &[f32], plan: &QuantPlan) -> Option<Vec<f32>>;
    fn classifier_row(&self, token: u32, plan: &QuantPlan) -> Option<Vec<f32>>;
    fn head_write(&self, layer: usize, head: usize, head_out: &[f32], plan: &QuantPlan) -> Option<Vec<f32>>;
    fn hidden_unit_direction(&self, site: &SiteId, unit: usize, plan: &QuantPlan) -> Option<Vec<f32>>;
}
```

**First-Class Native Architecture Families:**
1. **`Lain64Arch`:** Exact port of current `LainModel` (Dense, GQA, RDRAM-MoE, Block-Sparse
   ReLU2, Scale-Free Ternary, `expert_gain`, anchor spine, U-Net skips, `x0_residual`,
   `value_residual`, interleaved partial RoPE, `qk_temp`, `emb_factor_dim`, BF8 act quant,
   Eq. (11) boundary scales).
2. **`StandardTransformerArch` (Configurable Block Composition):** Covers HuggingFace & GGUF
   `Llama`, `Mistral`, `Qwen2`/`Qwen3`, `Gemma2`/`Gemma3`, `Phi-3`/`Phi-4`, and `Mixtral`/
   `DeepSeek`-style MoE via declarative block descriptors:
   - Norm kind (`RMSNorm`, `RMSNorm(+1 offset for Gemma)`, `LayerNorm`) and placement
     (`PreNorm`, `SandwichNorm` / post-attn + post-ffn norms).
   - Attention options: GQA/MQA, QKV biases, QK-Norm, sliding window, attention logit
     soft-capping, final logit soft-capping, half-split vs interleaved RoPE, YaRN / LongRoPE /
     NTK scaling.
   - FFN/MoE options: `SwiGLU`, `GeGLU`, `ReLU2`, dense or Top-K MoE with optional shared expert.
3. **Future Non-Transformer / Hybrid Plug-In Ready:** Because `Session` stores
   `Vec<LayerState>` and dispatches through `Architecture::forward_chunk`, adding `Mamba2Arch`,
   `RwkvArch`, or `JambaHybridArch` requires zero changes to `Session`, `Workspace`, or the
   129-op lab registry.

---

### 3.5 Unified `SiteId` & Backwards-Compatible Probe Contract

Eliminates `ExtSite` enum proliferation while guaranteeing zero breaking changes for
serialized `Probe` / `Trace` JSON or existing Rust match arms.

```rust
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SiteId {
    /// All first-pass canonical sites (Embed, ResidPre, AttnOut, ResidMid, FfnHidden,
    /// ExpertHidden, AnchorHidden, FfnOut, ResidPost, FinalNorm, Logits, AttnPattern,
    /// Router, RouterTopK).
    Base(Site),
    /// All second-pass extended sites (HeadOut, LoraDelta, FfnGained, ExpertGained,
    /// SparseMask, ExpertGates).
    Ext(ExtSite),
    /// Architecture-specific sites (e.g. "ssm_state.3", "conv_out.1", "post_attn_norm.0")
    /// advertised dynamically by Architecture::describe_sites().
    Custom { kind: String, layer: Option<usize>, index: Option<usize> },
}

pub struct SiteDescriptor {
    pub id: SiteId,
    pub shape_hint: Vec<usize>,
    pub editable: bool,
    pub semantic_role: SiteRole, // Residual, Attention, Ffn, Router, RecurrentState, Logits
}
```

- Existing `Site`, `ExtSite`, `AnySite`, `Probe`, `Edit`, and `Trace` types stay re-exported
  with identical serde wire format; `SiteId` adds custom site capture/edit fields marked
  `skip_serializing_if = "Vec::is_empty"` so existing fixtures and golden traces remain
  byte-for-byte identical.
- **Streaming `TraceSink` (`compute -> hand off -> drop`):** For long-context sweeps and
  agent-mapped slices where buffering every token's activations in `Trace` hits RAM limits,
  callers attach a `TraceSink` via `Session::set_probe_with_sink` /
  `TransformerSession::set_probe_with_sink`. Each captured site is handed directly as `&[f32]`
  with zero in-session `Vec<f32>` retention (O(1) probe RAM across arbitrary sequence lengths).

---

### 3.6 Pure-Rust `Tokenizer`, Chat Templates, & Generalized `Adapter`

- **`TextTokenizer` Trait (Zero C Dependencies):**
  - `LnktTokenizer`: Existing `LNKT v1` binary tokenizer with O(L log L) heap merge.
  - `HfJsonTokenizer`: Pure-Rust, zero-external-crate loader for HuggingFace `tokenizer.json`
    supporting ByteLevel BPE, Metaspace/SentencePiece Unigram (with `fuse_unk`), WordPiece,
    normalizers, and longest-match added/special tokens. Differential-fuzzed against official
    HuggingFace `tokenizers` (`tools/hf_tokenizer_diff_fuzz.py`, `tests/external_oracle.rs`).
  - `HfJsonTokenizer::from_gguf`: Reads embedded vocab, merges, scores, and control tokens
    directly from GGUF metadata.
- **Chat Template Engine:**
  - Replaces hardcoded `<|sys|>…<|user|>…<|lain|>` formatting in `src/gen.rs` with a
    `ChatTemplate` abstraction: built-in zero-overhead presets (`LainNavi`, `ChatML`, `Llama3`,
    `Gemma`, `Mistral`) plus a pure-Rust, zero-dependency Jinja2 template subset evaluator for
    `tokenizer_config.json` / GGUF `tokenizer.chat_template`.
- **`Adapter` Trait (Multi-LoRA & PEFT):**
  - Supports both `LNLR` (Cart-LoRA binary + routing metadata) and HuggingFace PEFT
    (`adapter_config.json` + `adapter_model.safetensors`) with arbitrary layer counts, ranks,
    and target names (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`,
    `down_proj`, and MoE experts).
  - `Session` supports a **stack of active adapters** (`Vec<(Arc<dyn Adapter>, f32)>`) instead
    of a single slot, plus offline/runtime `merge_into_weights` when white-box delta probing
    isn't needed.

---

### 3.7 Two-Layer External `Provider` Architecture

All inference execution—local native or external—conforms to one `Provider` / `ModelHandle`
boundary in the root `tachibana` crate:

```rust
#[async_trait] // or boxed future trait in root tachibana (never in tachibana-core)
pub trait InferenceProvider: Send + Sync {
    fn id(&self) -> &str;
    fn discover_models(&self) -> Result<Vec<ModelDescriptor>>;
    fn load(&self, model_id: &str, opts: &LoadOptions) -> Result<Arc<dyn LoadedModel>>;
}
```

1. **Always-Compiled Out-of-Process Providers (Zero C/C++ Build Cost):**
   - `NativeProvider`: Wraps `tachibana-core` (full capabilities, white-box probes, CoW fork).
   - `OpenAiHttpProvider`: Connects to `vLLM`, `SGLang`, `llama-server`, `Ollama`, or remote
     inference APIs over HTTP+SSE (text generation + top-k logprobs + streaming).
   - `SidecarProvider`: Lightweight newline-delimited JSON-RPC / binary-frame protocol over
     stdio or Unix socket so external Python (PyTorch / TransformerLens / MLX / JAX) or custom
     research processes can register models and optionally stream full logits, activations,
     and probe edits into Tachibana's Lab and 3D Observatory.
2. **Optional Feature-Gated In-Process FFI Providers (Off by Default):**
   - `backend-llamacpp`: Direct `llama.cpp` bindings for maximal quantized GPU throughput when
     compiled explicitly with that feature enabled.
   - `backend-candle`: Optional HuggingFace `candle` runtime adapter.

---

### 3.8 Batching, CoW Fork, & Memory Governor Integration

- **`Session::prefill(&mut self, tokens: &[u32])`:**
  - Under `ExecutionPolicy::Fast` (and when no position-dependent edit requires single-step
    intervention), runs chunked GEMM prefill (configurable chunk size, e.g. 64–512 tokens)
    across the prompt, populating `PagedKvLayer` in bulk.
  - Under `ExecutionPolicy::ParityStrict`, automatically executes token-by-token to preserve
    exact Lain64 stepped BF8 / KV INT8 rounding.
- **`Session::fork(&self) -> Session`:**
  - Clones `Vec<Arc<KvPage>>` handles in O(pages), sharing read-only prompt prefixes across
    A/B Arena sides, Eval suite variants, RL rollouts, and branching Chat sessions with zero
    KV duplication until a page is mutated (`Arc::make_mut`).
- **`Engine::step_batch(&self, sessions: &mut [&mut Session], tokens: &[u32])`:**
  - Optional continuous-batching entry point used by `tachibana serve` and `bulk` runners to
    amortize weight reads across concurrent decode streams using the same `ComputeBackend::matmul`.
- **Memory Governor (`src/resources.rs`):**
  - `Model::resident_bytes()` and `Session::resident_bytes()` distinguish `mmap` file-backed
    bytes from private heap bytes and count CoW-shared `KvPage` allocations accurately.

---

## 4. Phased Implementation Plan

Each phase is self-contained, keeps `make test` and `make check-docs` green, and delivers
immediate standalone value.

| Phase | Status | Scope | Key Deliverables & Acceptance Gates |
| :--- | :--- | :--- | :--- |
| **Phase 1: Core Extraction & Compute Foundation** | **Shipped** | Extract `crates/tachibana-core`; zero-alloc `Workspace`; `ComputeBackend` trait; `ExecutionPolicy` | Root workspace compiles cleanly with zero new default native toolchains; `tachibana-core` has zero `tokio`/`axum`/`ratatui` deps; CPU SIMD (`NEON`/`AVX2+FMA`/`WASM SIMD128`/scalar) + `std::thread::scope` + Accelerate backend; batched `prefill` GEMM + `ParityStrict` fallback; 100% of existing `make test` & `tests/parity.rs` pass unchanged. |
| **Phase 2: Unified `WeightTensor`, `Architecture` Trait & `PagedKvLayer`** | **Shipped** | `mmap` SafeTensors (`F32`/`F16`/`BF16`/`FP8` + sharded); GGUF v2/v3 reader + fused quant kernels (`F16`/`BF16`/`FP8`/`Q4_0`/`Q4_K`/`Q6_K`/`Q8_0`/`TQ1_0`/`TQ2_0`); `Lain64Arch` behind `Architecture`; `LayerState` + O(pages) pointer-clone CoW `Session::fork()` (zero KV float copy) | Lain64 passes all golden/parity tests with zero regressions; `Session::fork()` eliminates duplicate prefix prefill in Arena (`gen::run`); `LoadOptions::compact()` drops non-dual-mode RAM by ~2x; `WeightTensor` and `Model` separate `mapped_bytes()` vs `private_bytes()`. |
| **Phase 3: Multi-Architecture Transformers, Pure-Rust HF Tokenizers & PEFT** | **Shipped** | `StandardTransformerArch` (Llama, Qwen2/3, Mistral/Mixtral incl. HF v5 fused 3D MoE, Gemma/2/3, Phi-3/4, MoE from `mmap` SafeTensors & `GGUF`); pure-Rust `HfJsonTokenizer` (BPE/Unigram/WordPiece) + GGUF embedded vocab + `ChatTemplate` (presets + pure-Rust Jinja2 subset); generalized multi-adapter `LoraAdapter` / `PeftAdapter` / `AdapterStack` / `merge_into_weight`; unified `load_architecture`; streaming `TraceSink` | Externally verified against official PyTorch + HuggingFace `transformers` (`tools/pytorch_hf_oracle_sidecar.py` over `SidecarProvider`, `tests/external_oracle.rs`) across Llama, Qwen2, Gemma2, and Mixtral for both logits (~2e-7) and per-site activations; `HfJsonTokenizer` differential-fuzzed 84/84 bit-exact against official HF `tokenizers`; zero C libraries in default build. |
| **Phase 4: External `Provider` Ecosystem** | **Shipped** | `InferenceProvider` + `ProviderModel` + `ProviderRegistry` (`Ctx::providers`); typed `LogitSupport::{None, TopK, Full}` & `SiteSupport::{None, Subset, Full}` + per-site `ModelDescriptor::sites`; `NativeProvider`; `OpenAiHttpProvider` (vLLM/SGLang/llama-server/Ollama HTTP+SSE + top-K logprobs); `SidecarProvider` (`tachibana-sidecar/v1` JSON-RPC over stdio/Unix socket); optional feature-gated `backend-llamacpp` / `backend-candle`; structured `capability_unsupported` diagnostics (`ops::guard::capability_unsupported_json`) | External HTTP and sidecar models register alongside native models in `ProviderRegistry` (`provider_id:model_id` or bare id), stream completions, advertise granular `LogitSupport` / `SiteSupport` / per-site manifests, and return structured `capability_unsupported` diagnostics for unsupported ops while keeping default `cargo build` 100% pure Rust. |
| **Phase 5: GPU Backends, `wasm32`, & Continuous Batching** | **Shipped** | Native Apple Silicon Metal GPU backend (`gpu-metal`, zero external crates, inline MSL shaders on unified memory, headless `MTLCopyAllDevices()` fallback + RAII `AutoreleasePool`) + opt-in `gpu-cuda` / `gpu-wgpu` feature gates + `select_backend`; `wasm32-unknown-unknown` build & CI gate in `.github/workflows/ci.yml`; coalesced multi-session `Session::step_batch`, `TransformerSession::step_batch`, and continuous iteration-level `BatchScheduler` (`batched_decode = true`) | `tachibana-core` compiles cleanly to `wasm32-unknown-unknown` with zero warnings; Metal GPU kernels & full multi-layer inference match `ParityStrict` CPU within `1e-4` at Lain scale (relative tolerance + top-1 agreement recommended for 32L+ deep models); continuous `BatchScheduler` & `step_batch` across heterogeneous KV lengths match single-stream decoding identically. |

---

## 5. Parity & Verification Invariants

1. **Non-Negotiable Parity Gate:** `tests/parity.rs` and `golden_check.json` verification
   always run under `ExecutionPolicy::ParityStrict` and must never have their tolerances
   loosened.
2. **External Oracle Verification (Non-Lain Architectures & Tokenizers):**
   - `tests/external_oracle.rs` verifies `StandardTransformerArch` (`llama`, `qwen2`, `gemma2`,
     `mixtral`) logits and per-site activations against official PyTorch + HuggingFace
     `transformers` served live through `SidecarProvider` (`tools/pytorch_hf_oracle_sidecar.py`).
   - `tools/hf_tokenizer_diff_fuzz.py` differential-fuzzes `HfJsonTokenizer` (ByteLevel BPE,
     Metaspace Unigram, WordPiece) against official HuggingFace `tokenizers` on an adversarial
     Unicode/punctuation/special-token corpus.
3. **Fast vs Strict & GPU Cross-Check:** Every `ComputeBackend` (SIMD, Accelerate GEMM, Metal,
   CUDA, wgpu) is verified against `ExecutionPolicy::ParityStrict` on deterministic fixtures
   within documented floating-point bounds (`1e-4` absolute at Lain scale; relative tolerance
   and top-1 / top-k agreement on deep 32L+ checkpoints where FP32 FMA rounding accumulates).
4. **Wire & Format Stability:** `LNLR`, `LNKT`, and `Site`/`ExtSite` JSON schemas are strictly
   backwards-compatible.
5. **Public Repo Hygiene:** All examples, tests, and fixtures committed to `tachibana/` and
   `crates/tachibana-core/` contain zero private-repo references, raw media, credentials, or
   machine paths.
