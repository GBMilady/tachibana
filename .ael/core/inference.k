import ael
import ael.impl
import ael.ref

# =============================================================================
# tachibana_core: Inference Core, Quantization, COW KV-Cache, Probes
# =============================================================================

ael.Config(ref.component("tachibana_core"), "kv_dtype") {
    title = "KV-cache storage dtype"
    set_at = "dynamic"
    values = ["f32", "f16", "q8_0"]
    default = "f32"
    statement = "Selects the per-page numeric precision used to store paged KV-cache tensors inside inference sessions."
}

ael.State(ref.component("tachibana_core"), "model_weights") {
    title = "Loaded checkpoint weight views"
    form = "model"
    persistence = "memory"
    access = "shared_read"
    concurrency = "immutable"
    statement = "Holds validated model configuration, optional mmap tensor storage, and FP32 or fake-quantized N64 weight matrices shared across sessions."
    preserves = [ref.invariant("qat_only_fp32_guard")]
}

ael.State(ref.component("tachibana_core"), "kv_session") {
    title = "Paged copy-on-write KV session"
    form = "cache"
    persistence = "memory"
    access = "owner_only"
    concurrency = "single_owner"
    invalidation = "Truncate, shift, or clear mutates only private or copy-on-write cloned pages; dropping the session releases shared page Arc references."
    statement = "Stores per-layer paged KV tensors and recurrent SSM states for one incremental token sequence with copy-on-write page sharing on fork."
    preserves = [ref.invariant("cow_fork_parity")]
}

ael.Invariant("qat_only_fp32_guard") {
    title = "QAT-only checkpoints disallow uncalibrated FP32"
    category = "safety"
    statement = "Checkpoints trained exclusively with QAT or scale-free ternary weights report supports_fp32 as false because stored weights are STE shadows."
    scope = [ref.component("tachibana_core")]
}

ael.Invariant("cow_fork_parity") {
    title = "COW session forks match fresh sessions"
    category = "consistency"
    statement = "Forking an inference session shares immutable prefix KV pages and yields logits identical to a fresh session without mutating the parent."
    scope = [ref.component("tachibana_core")]
}

ael.Invariant("fused_quant_kernel_parity") {
    title = "Fused quantized kernels match dequantized reference"
    category = "safety"
    statement = "Fused quantized matvec and matmul kernels produce outputs matching explicit dequantization across every supported quantization dtype."
    scope = [ref.component("tachibana_core")]
    assumes = [ref.assumption("deterministic_floating_point_kernels")]
}

ael.Decision("cow_paged_kv_cache") {
    title = "Copy-on-write paged KV cache"
    statement = "Sessions store KV history in fixed-token Arc-shared pages so forked branches share prompt prefixes without copying memory."
    rationale = "Branching evaluations, beam sweeps, and activation patching reuse long shared prompts with minimal RAM overhead while keeping branch mutations isolated."
    motivated_by = [ref.requirement("portable_inference_and_probes"), ref.requirement("swap_safe_memory_governance")]
    governs = [ref.component("tachibana_core").state("kv_session"), ref.component("tachibana_core").operation("fork_session")]
    rejected_alternatives = {
        contiguous_kv_clone = "Deep-copying flat KV buffers per branch multiplies memory usage linearly with concurrent forks."
    }
}

ael.Decision("ste_shadow_weight_guard") {
    title = "Explicit QAT precision capability guard"
    statement = "ModelConfig computes explicit PrecisionCapabilities flags that block default FP32 execution on QAT-only checkpoints."
    rationale = "Running raw straight-through-estimator shadow weights in FP32 yields garbage perplexity that misleads researchers comparing variants."
    motivated_by = [ref.invariant("qat_only_fp32_guard")]
    governs = [ref.component("tachibana_core").operation("load_model")]
    rejected_alternatives = {
        allow_fp32_always = "Silently executing STE shadow weights as FP32 produces invalid benchmark numbers."
    }
}

ael.Assumption("deterministic_floating_point_kernels") {
    title = "Consistent IEEE-754 rounding across backends"
    statement = "CPU SIMD, Apple Accelerate, and optional GPU compute backends preserve finite IEEE-754 arithmetic within quantization parity tolerances."
    if_broken = "Fused quantized inference or golden checkpoint verification diverges across hardware targets or produces NaN logits."
}

ael.Operation(ref.component("tachibana_core"), "load_model") {
    title = "Load and validate checkpoint"
    interface = ref.interface("core_inference_api")
    statement = "Reads config.json and safetensors or GGUF archives, validates tensor inventory and shapes, and constructs immutable weight views."
    effects = ["io", "allocates"]
    writes = [ref.component("tachibana_core").state("model_weights")]
    post = [
        "Every expected tensor name and shape matches ModelConfig."
        "PrecisionCapabilities accurately reflects QAT-only vs calibrated FP32 support."
    ]
    errors = {
        InvalidConfig = "Malformed config.json or incompatible MoE/head dimensions fails before allocating weight buffers."
        MissingTensor = "Missing or mismatched safetensors/GGUF tensor fails cleanly with no partial model returned."
    }
    satisfies = [ref.requirement("portable_inference_and_probes")]
    preserves = [ref.invariant("qat_only_fp32_guard")]
}

ael.Operation(ref.component("tachibana_core"), "step_session") {
    title = "Run incremental forward step"
    interface = ref.interface("core_inference_api")
    statement = "Advances a session by one token or batch, applying quantization, optional LoRA deltas, and probe captures or activation edits."
    effects = ael.EffectSpec {
        has = ["allocates"]
        forbids = ["io", "blocking"]
    }
    reads = [ref.component("tachibana_core").state("model_weights"), ref.component("tachibana_core").state("kv_session")]
    writes = [ref.component("tachibana_core").state("kv_session")]
    post = ["Returns finite next-token logits and records any configured probe site activations."]
    errors = {
        ContextOverflow = "Advancing past configured session capacity is refused or requires prior shift/truncate."
    }
    satisfies = [ref.requirement("portable_inference_and_probes"), ref.requirement("mechanistic_interpretability")]
    preserves = [ref.invariant("fused_quant_kernel_parity")]
}

ael.Operation(ref.component("tachibana_core"), "fork_session") {
    title = "Fork KV session copy-on-write"
    interface = ref.interface("core_inference_api")
    statement = "Clones a session handle sharing immutable prefix KV pages via Arc so subsequent writes copy only touched tail pages."
    effects = ael.EffectSpec {
        has = ["allocates"]
        forbids = ["io", "blocking"]
    }
    reads = [ref.component("tachibana_core").state("kv_session")]
    writes = [ref.component("tachibana_core").state("kv_session")]
    satisfies = [ref.requirement("portable_inference_and_probes")]
    preserves = [ref.invariant("cow_fork_parity")]
}

# ---- Bindings ----

impl.Bind(ref.component("tachibana_core").state("model_weights")) {
    code = [impl.symbol("Model", file="crates/tachibana-core/src/model.rs", purpose="Holds immutable checkpoint weights, config, and quantization views.")]
}

impl.Bind(ref.component("tachibana_core").state("kv_session")) {
    code = [impl.symbol("PagedKvLayer", file="crates/tachibana-core/src/state.rs", purpose="Stores Arc-shared paged KV tensors supporting copy-on-write fork, shift, and truncate.")]
}

impl.Bind(ref.component("tachibana_core").config("kv_dtype")) {
    code = [impl.symbol("KvDtype", file="crates/tachibana-core/src/state.rs", purpose="Enumerates f32, f16, and q8_0 KV-cache page encodings.")]
}

impl.Bind(ref.component("tachibana_core").operation("load_model")) {
    code = [
        impl.symbol("Model::load", file="crates/tachibana-core/src/model.rs", purpose="Loads and validates safetensors checkpoint into immutable Model.")
        impl.symbol("ModelConfig::precision_capabilities", file="crates/tachibana-core/src/config.rs", purpose="Computes QAT-only vs FP32 precision capabilities.")
    ]
    verified_by = [
        impl.symbol("mmap_safetensors_single_and_sharded_archive_load_and_compute", purpose="Verifies single and sharded mmap safetensors loading and logit equivalence.")
        impl.symbol("transformer_config_and_moe_3d_validation_reject_invalid_shapes", purpose="Verifies malformed config and MoE 3D tensor shapes fail validation.")
    ]
}

impl.Bind(ref.component("tachibana_core").operation("step_session")) {
    code = [
        impl.symbol("Session::step", file="crates/tachibana-core/src/model.rs", purpose="Executes one incremental transformer forward step with probes and quantization.")
        impl.symbol("ProbeState::visit", file="crates/tachibana-core/src/model/probe.rs", purpose="Applies registered captures and edits at named probe sites.")
    ]
    verified_by = [
        impl.symbol("compact_load_halves_memory_and_matches_native_logits", purpose="Verifies compact quantized loading matches native forward logits.")
        impl.symbol("gguf_v3_mmap_reader_and_fused_quant_matvec_matmul", purpose="Verifies GGUF v3 mmap loading and fused quantized matvec/matmul forward steps.")
    ]
}

impl.Bind(ref.component("tachibana_core").operation("fork_session")) {
    code = [
        impl.symbol("PagedKvLayer::clone", file="crates/tachibana-core/src/state.rs", purpose="Shares immutable KV pages via Arc on session fork.")
    ]
    verified_by = [
        impl.symbol("paged_kv_cow_fork_shares_prefix_pages_and_isolates_mutations", purpose="Verifies forked KV pages share prefix storage and isolate child mutations.")
    ]
}

impl.Bind(ref.invariant("qat_only_fp32_guard")) {
    verified_by = [
        impl.symbol("detects_scalefree_qat_vs_standard_qat_vs_fp32_capabilities", purpose="Asserts supports_fp32 is false on QAT-only and scale-free ternary configs and true on FP32 checkpoints.")
    ]
}

impl.Bind(ref.invariant("cow_fork_parity")) {
    verified_by = [
        impl.symbol("cow_session_fork_shares_prefix_pages_and_matches_fresh_sessions_across_all_architectures", purpose="Verifies forked sessions share prefix pages and match fresh sessions across dense, MoE, and hybrid architectures.")
        impl.symbol("hybrid_gated_deltanet_ssm_and_moe_shared_expert_parity_and_cow_fork", purpose="Verifies COW fork parity on hybrid Gated DeltaNet SSM + MoE models.")
    ]
}

impl.Bind(ref.invariant("fused_quant_kernel_parity")) {
    verified_by = [
        impl.symbol("fused_kernels_match_dequant_for_every_dtype", purpose="Checks fused quantized kernels against explicit dequantized math across all supported dtypes.")
        impl.symbol("q8_0_kv_page_handles_inf_and_nan_without_producing_nan", purpose="Ensures quantized KV pages sanitize non-finite values without propagating NaN.")
    ]
    unverified = [
        impl.Gap { reason = "Optional Tier-2 GPU backends (gpu-metal, gpu-cuda, gpu-rocm, gpu-wgpu) are feature-gated and not exercised in default CPU cargo test runs." }
    ]
}
