# Frontier mechanistic interpretability and safety controls

This guide covers the frontier interpretability, statistical control, runtime safety,
telemetry archive, hybrid architecture, and warm-prefix evaluation operations exposed
through the unified bus (`src/ops/mechinterp_ops.rs`) and library modules
(`tachibana::steer::{xray, controls, guard}`,
`tachibana::trace::{tuned_lens, flight_recorder, hybrid}`, and
`tachibana::eval::prefix_splice`).

| Operation | Module | Schema(s) | Role | Purpose |
|---|---|---|---|---|
| `static_xray` | `steer::xray` | `tachibana/static-xray/v1` | Researcher | 0-GPU streaming weight scan with calibrated unembedding null |
| `tuned_lens` | `trace::tuned_lens` | `tachibana/tuned-lens/v1`, `tachibana/tuned-lens-report/v1`, `tachibana/depth-projection/v1` | Researcher | Basis-rotation guard, ridge-tuned affine lens, LM-head-free depth projection |
| `steer_controls` | `steer::controls` | GGUF v3 (`controlvector`) | Researcher | Paired diff-in-means, neutral PCA denoise, LODO + permutation null, dose windows, GGUF pair export |
| `steer_guard` | `steer::guard` | JSONL SHA-256 hash chain | Researcher / Operator / Admin | Lease-bounded sparse steering guard, 4-tier relief valve, loop alarm, fail-closed audit |
| `interocept` | `steer::guard` | per-principal snapshot | Viewer | Read-only windowed dual-label activation telemetry |
| `flight_recorder` | `trace::flight_recorder` | `tachibana/flight-recorder/v1` | Researcher | Multi-track generation/event/offline-lens archive and event-pin jump |
| `hybrid_anatomy` | `trace::hybrid` | `tachibana/hybrid-anatomy/v1` | Viewer | GDN/SSM, QSA, DenseAttn, PLE, HC, and MoE anatomy map + `HYBRID_GRAMMAR` |
| `prefix_splice_eval` | `eval::prefix_splice` | `tachibana/prefix-splice/v1` | Researcher | O(1) CoW warm-prefix multi-arm evaluation with zero-bleed isolation |

## Shared vocabulary

- **Probe sites.** Standard transformer and MoE sites follow the unified dot-delimited
  grammar parsed by `AnySite::parse` and formatted by `AnySite::label`
  (`crates/tachibana-core/src/model/probe.rs`, [engine-probes.md](engine-probes.md)).
  Hybrid sequence architectures add the seven-pattern `HYBRID_GRAMMAR` (`HybridSite` in
  `src/trace/hybrid.rs`).
- **Quantization plans and `exact`.** Forward-pass tools (`tuned_lens`,
  `prefix_splice_eval`) accept `quant` (`"fp32"` or `"n64"`, mapped to `QuantMode` /
  `QuantPlan`). Reports carry `exact`, which is `true` only in FP32; under N64 plans
  activations and cached K/V are quantized between probe sites.
- **Report envelopes and resource accounting.** Every bus operation wraps its payload via
  `Ctx::finish` with provenance and canonical versioned `schema` strings. Long-running
  operations honour cooperative `AtomicBool` cancellation (`JobCtl::cancel` -> `Cancelled`),
  and trace-retaining operations (`tuned_lens`, `prefix_splice_eval`) reserve session and
  capture bytes with the memory governor before stepping tokens.

## Static whole-brain X-Ray (`static_xray`)

`src/steer/xray.rs` (`tachibana/static-xray/v1`) projects static model weights onto unit
concept axes without running a forward pass, allocating a GPU context, or loading a full
checkpoint into RAM.

- **Sources and 0-GPU streaming.** Accepts either a loaded library `model` (FP32) or a
  local `path` pointing to a single `.safetensors` file, a sharded
  `.safetensors.index.json`, a SafeTensors directory, or a GGUF v2/v3 file. On disk, only
  the header/index, requested unembedding rows, optional final RMSNorm vector, and one
  weight row at a time are read via `File` + `Seek` with `O(hidden * n_axes)` scratch
  memory.
- **Scanned unit classes.** Shared/dense FFN down-projections (`w2` / `down_proj` /
  `ffn_down_shexp` -> `ffn_hidden.L`), dense anchor spines (`ffn.anchor_w2.weight` ->
  `anchor_hidden.L`), MoE router gates (`router_w` / `router.weight` / `gate.weight` /
  `ffn_gate_inp` -> `router.L`), and—when `include_routed_experts: true`—routed MoE expert
  down-projections (`experts.*.w2`, `ffn_down_exps`, `ffn_down.{E}.weight` ->
  `expert_hidden.L.E`). Optional `layers` restricts scanning to a layer subset.
- **All twelve native GGML tensor types.** GGUF scanning resolves dtypes via
  `GgmlType::to_weight_dtype_opt` (`crates/tachibana-core/src/gguf.rs`), supporting
  `F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q4K`, `Q5K`, `Q6K`, `Iq4Nl`, `TQ1_0`, `TQ2_0`,
  and `Mxfp4` via row-wise `dequantize_raw_row` (SafeTensors supports `F32`, `F16`, `BF16`,
  `F8_E4M3`). Unsupported quant types or mismatched shapes are skipped cleanly rather than
  panicking, incrementing `skipped_tensors` and recording details in `warnings`.
- **Final RMSNorm weighting.** For token-contrast axes (`positive_tokens` /
  `negative_tokens`), unembedding rows (`output.weight`, `lm_head.weight`, `wcls.weight`,
  or tied embeddings, including factorized `tok_emb.weight` + `emb_proj.weight`) are
  multiplied elementwise by the final RMSNorm gain (`output_norm.weight`,
  `final_norm.weight`, `model.norm.weight`, etc.) when present and finite, aligning static
  cosine projections with the pre-norm residual stream.
- **Calibrated multi-contrast unembedding null.** Each distinct concept signature draws an
  ensemble of `n_null_axes` null directions (default `32`, bounded `1..=64`, deterministic
  `SplitMix64` from `seed`, default `20261220`):
  - Token-contrast axes draw matched random token-set contrasts of the same `(n_pos, n_neg)`
    cardinality from the norm-weighted unembedding matrix (excluding concept tokens when the
    vocabulary allows) and set `null_calibrated: true`.
  - Explicit residual `direction` axes (or fallback paths) synthesize two-pass Modified
    Gram-Schmidt orthogonalized isotropic Gaussian directions, set `null_calibrated: false`,
    and append an explicit warning because isotropic nulls may not match anisotropic weight
    geometry.
  - Each `XrayAxisSummary` reports `shared_hits`, `router_hits`, `routed_hits`,
    `null_shared_mean`, `null_router_mean`, `null_routed_mean`, `layer_histogram`,
    `max_abs_score`, `null_max_abs_score`, the Laplace-smoothed one-sided empirical p-value
    `(1 + exceed) / (n_null + 1)` (`empirical_p_value`), and the Laplace-smoothed
    enrichment ratio `(obs_hits + 0.5) / (null_mean + 0.5)` (`enrichment_ratio`).
- **Hard OOM/DoS bounds and cooperative cancel.** Enforces `MAX_XRAY_AXES = 256`,
  `MAX_XRAY_TOP_K = 4096`, `MAX_XRAY_NULL_AXES = 64`, `MAX_XRAY_LAYERS = 4096`,
  `MAX_XRAY_D_MODEL = 65536`, `MAX_XRAY_UNITS_PER_TENSOR = 4194304`, and a 64M-element
  accumulator ceiling (`MAX_XRAY_SCORE_ELEMENTS = 64_000_000` for
  `(n_axes + n_nulls) * n_units`). File parsers bound SafeTensors headers to `128 MiB`
  (`MAX_ST_HEADER_BYTES`) with EOF checks and canonical shard-directory escape validation
  for `.index.json`, and bound GGUF headers to `131_072` tensors, `65_536` KV entries,
  `16_777_216` string/array lengths, rank `<= 8`, and pre-allocation EOF checks (skipping
  large metadata arrays via `seek_relative`). Cancellation is polled every 64 rows/units
  (`CANCEL_CHECK_MASK = 63`) and between layers and tensors.

**What is not checked / limitations.** Static weight cosine measures linear write/gate
alignment only; it does not evaluate activation gating (`silu`/`relu2`), attention
composition, or input-conditional firing rates. Explicit `direction` axes are not
unembedding-calibrated (`null_calibrated: false`), and skipped tensors (`skipped_tensors`)
must be reviewed when scanning exotic GGUF quantizations.

## Tuned lens and depth projection (`tuned_lens`)

`src/trace/tuned_lens.rs` exposes three modes under the `tuned_lens` operation to avoid
misreading basis-rotated intermediate residual streams as literal token predictions:

1. **`diagnose`** — runs the raw logit lens and attaches `BasisRotationDiagnostic`.
2. **`fit_and_eval`** — fits per-layer residual-preserving diagonal + low-rank affine
   translators `h' = h + diag_scale * h + U (V^T h) + bias` (`TunedLensModel`, schema
   `tachibana/tuned-lens/v1`) and runs side-by-side raw vs. tuned evaluation
   (`TunedLensReport`, schema `tachibana/tuned-lens-report/v1`).
3. **`depth_projection`** — bypasses the LM head completely, projecting residuals across
   depth onto named concept vectors (`ConceptBasis`, `DepthProjectionReport`, schema
   `tachibana/depth-projection/v1`).

- **Basis-rotation honest guard (`BasisGuardThresholds`).** Classifies every depth as
  `BasisRotatedNoise`, `EmergentPrecursor`, or `AlignedSurface` using default thresholds
  `noise_kl_nats = 5.5` (`noise_max_top1 = 0.05`, `noise_max_top5 = 0.15`) and
  `aligned_max_kl_nats = 1.5` (`aligned_min_top1 = 0.50`, `aligned_min_top5 = 0.75`). The
  final surface depth (`metrics.len() - 1`) is excluded from reliability calculations
  because it is trivially self-compared (`KL = 0`, 100% top-1 agreement).
  `first_reliable_layer` and `first_aligned_layer` report the earliest *intermediate* depth
  from which every subsequent intermediate depth remains in `AlignedSurface`, or `None`
  with an explicit warning if none qualifies.
- **Turn-boundary filter, deduplicated holdout, and ridge selection.**
  - `MidGenFilter` drops leading/trailing boundary tokens (`skip_first_n_positions = 1`,
    `skip_last_n_positions = 0`), optional `excluded_target_tokens`, and requires
    `min_unique_targets = 4` and `max_dominant_target_share = 0.65` (failing closed when
    `strict = true`) so translators cannot collapse to a structural turn-start token.
  - `deduplicate_sequences` removes exact duplicate training sequences via SHA-256 before
    creating a deterministic 20% sequence-level validation holdout (when at least two
    active unique sequences exist).
  - Small-sample rank clamping enforces `n_samples >= (rank * 2).max(16)` (clamping to
    `rank = 0` when `n_samples < 16`) and falls back to `rank = 0` with a warning if
    Cholesky factorization fails.
  - Ridge `lambda` is selected per layer over `[1e-2, 1e-1, 1.0, 10.0]` (plus any explicit
    `ridge_lambda`) by minimizing held-out validation `KL(final || tuned)` (`val_kl_tuned`)
    when unembedding logits are available, falling back to held-out MSE otherwise.
  - Sets `overfit_warning = true` whenever held-out `val_kl_tuned >= val_kl_raw` or
    `val_mse_tuned >= val_mse_raw`.
  - Records SHA-256 digests of unique training sequences (`train_sequence_hashes`) and
    rolling prefixes of lengths `2..=4` (`train_prefix_hashes`, capped at `4096`).
    `run_tuned_lens` sets `train_eval_overlap = true` and warns on exact matches, shared
    prefix matches, or when an entire training sequence is a prefix of the evaluation input.
- **LM-head-free depth projection (`depth_projection`).** Projects residuals (unit-norm
  cosine-normalized by default) across selected layers (and optional `embed`) onto
  `ConceptBasis` (optionally orthonormalized via two-pass Modified Gram-Schmidt). Reports
  per-depth `adjacent_cosine_drift` (`1 - cos(h_prev, h_curr)`),
  `adjacent_cosine_similarity`, per-concept `ConceptTrajectory`, and
  `suppression_gap = early_or_mid_peak - surface_score` (ranked in `top_suppressed`) to
  surface concepts that peak mid-network and are attenuated before output.

**What is not checked / limitations.** Translators optimize ridge-regularized residual
least squares with holdout-KL hyperparameter selection rather than full gradient-based KL
minimization. Supplying a single unique training sequence prevents sequence-level holdout
validation (reported in `warnings`). Prefix overlap detection checks lengths `2..=4` (up
to `4096` hashes) and exact-prefix matches, not arbitrary interior substrings. Concept
projections depend on the validity of the supplied basis directions.

## Skeptical controls (`steer_controls`)

`src/steer/controls.rs` implements bias-resistant direction estimation, leakage-free
validation, matched orthogonal null controls, dose–coherence safe windows, and
`llama.cpp`-compatible GGUF v3 control-vector I/O via four actions: `evaluate`,
`orthogonal_null`, `dose_curve`, and `export_gguf_pair`.

- **Scenario-paired difference-in-means (`paired_difference_in_means`).** Groups samples by
  `scenario_id` and subtracts each scenario's neutral mean from its positive mean *before*
  averaging across scenarios, canceling additive domain and prompt-template offsets.
  Unpaired scenarios are skipped cleanly and counted in `unpaired_scenarios`.
- **Single-allocation neutral PCA denoising (`neutral_pca_denoise`).** Centers neutral
  activations in a single contiguous `[n * dim]` buffer, extracts up to
  `MAX_DENOISE_COMPONENTS = 64` principal nuisance directions via matrix-free power
  iteration with two-pass Modified Gram-Schmidt deflation, and projects them out of the
  steering vector (`cosine_retention`, `variance_removed`, `direction_energy_removed`).
  During cross-validation, denoising is fitted strictly inside each training split.
- **Scenario-disjoint held-out and LODO splits (`evaluate_probe_controls`).**
  - Pre-aggregates multi-token/repeated samples to scenario-level paired means in flat
    buffers (`ScenarioTable`) with zero per-fold sample cloning.
  - Splits train and validation strictly by `scenario_id` (`scenario_leakage_count == 0`).
  - Runs Leave-One-Domain-Out (`lodo_domains`, `lodo_macro_auroc`) zero-shot cross-domain
    transfer whenever at least two domains are present.
- **Cluster-aware within-scenario refitted permutation null.** Runs `n_perm` permutations
  (`DEFAULT_PERMUTATIONS = 1000`, hard cap `MAX_PERMUTATIONS = 10_000`). In every
  permutation, positive/neutral labels are flipped strictly *within* each `scenario_id`
  cluster (`sign_s` in `{-1, +1}`), the fold direction (and optional neutral PCA
  denoising) is refitted on the permuted training split, and the held-out fold is scored.
  Reports `p_value = (1 + exceedances) / (n_perm + 1)`, `null_mean`, `null_std`,
  `null_p95`, `null_p99`, `null_max`, and `passed_skeptical_gate` (requiring
  `scenario_leakage_count == 0`, `p_value < alpha_p_value` [default `0.01`], and
  `lodo_macro_auroc >= min_lodo_auroc` [default `0.65`], or `grouped_heldout_auroc` when
  fewer than two domains exist).
- **Matched orthogonal random-direction null synthesis (`orthogonal_null`).**
  `matched_orthogonal_null` and `matched_orthogonal_null_layers` draw deterministic
  Gaussian vectors (`SplitMix64`, layer-salted per layer), orthogonalize via two-pass
  Modified Gram-Schmidt against `target` and any `subspace_basis` (`|cos| < 1e-6`), and
  rescale to the exact target L2 norm.
- **Baseline-checked dose–coherence safe windows (`dose_curve`).**
  `summarize_dose_curve` evaluates paired `DosePoint` sweeps indexed by relative
  perturbation norm `rel_norm = ||alpha * v|| / ||h_l||`. Each point is judged on
  `net_shift = target_shift - null_target_shift`,
  `margin_over_null = target_shift - |null_target_shift|`, `ppl_ratio`,
  `repetition_rate`, and `task_accuracy` drop relative to baseline (defaults:
  `min_net_shift = 0.05`, `min_target_shift = 0.05`, `min_margin_over_null = 0.05`,
  `max_ppl_ratio = 1.15`, `max_repetition_rate = 0.15`, `max_task_accuracy_drop = 0.05`).
  A `rel_norm == 0` baseline point is mandatory: if absent, `baseline_missing = true` and
  `safe_window` is refused (`None`) with a warning. Safe points must lie strictly below
  `collapse_onset_rel_norm`.
- **GGUF v3 target+null control-vector export and import (`export_gguf_pair`).**
  `write_control_vector_gguf`, `read_control_vector_gguf`, and `export_calibrated_pair`
  write `llama.cpp`-compatible GGUF v3 files (`32`-byte alignment,
  `general.type = "controlvector"`, `general.architecture = "controlvector"`,
  `controlvector.model_hint`, `controlvector.layer_count`, `tachibana.label`,
  `tachibana.calibrated_dose`, `tachibana.is_null_control`, and 1D `F32` tensors
  `direction.<layer>`). Layer `0` (`direction.0`) is rejected for `llama.cpp` GGUF v3
  compliance (`layer >= 1`). `export_calibrated_pair` emits `<slug>.target.gguf` and
  `<slug>.null.gguf` (auto-synthesizing `null_layers` when omitted), verifies
  `|cos(target, null)| < 1e-3` and L2 norm agreement within `1%` at every layer, and
  returns SHA-256 digests for both files.

**What is not checked / limitations.** `steer_controls` operates on supplied activation
samples and dose-sweep measurements rather than executing model forward passes. Passing
`evaluate` proves linear separability across held-out scenarios/domains, not causal
behavioral controllability; live generation sweeps and dose–coherence checks remain
required before deployment.

## Steering guard, relief valve and interoception (`steer_guard`, `interocept`)

`src/steer/guard.rs` and `src/ops/mechinterp_ops.rs` enforce fail-closed lease boundaries,
in-stream automated escalation, cryptographic audit logging, Admin RBAC, and isolated
windowed telemetry.

- **Sparse non-contiguous consent leases (`SteeringGuard`, `GuardPolicy`).**
  - `layer_mask` accepts arbitrary non-contiguous layer lists (sorted and deduplicated).
    When disarmed, paused, expired, or latched, `active_layer_mask()` returns an empty
    slice and `effective_alpha()` returns `0.0` (zero extra forward-pass work).
  - Every `engage` checks ten policy invariants before committing: master kill switch
    (`steering_mutation_enabled`), Tier-4 latch clear, no active Tier-3 pause, optional
    CAS `expected_epoch == steering_epoch`, consent (`consent_opt_in`, or `offline_eval`
    when `allow_offline_eval` is enabled), non-empty `layer_mask`, finite non-zero `alpha`
    within relative-norm bounds `min_safe_dose = 0.01` to `max_safe_dose = 0.15`,
    cumulative session cap `max_cumulative_dose = 0.50`, TTL `1..=max_lease_secs` (default
    `300` s, with `single_turn` auto-disarm and `check_expiry` auto-expiry), and
    inter-engage cooldown (`cooldown_secs = 15`).
  - A fail-closed audit preflight write + `fsync` must succeed *before* live guard state
    mutates.
- **4-Tier Relief Valve and periodic token-loop detector (`ReliefValve`).**
  - **Tier 1 (`Warn`)**: advisory telemetry event only (`warn_turbulence = 1.5`,
    `warn_suppression_gap = 0.45`); no alpha reduction.
  - **Tier 2 (`StepDown`)**: immediate 50% monotonic alpha cut
    (`step_down_turbulence = 2.5`, `step_down_suppression_gap = 0.70`; escalates to Tier 3
    after `step_downs_before_pause = 2`).
  - **Tier 3 (`PauseHold`)**: zeroes active steering for the remainder of the turn
    (`pause_turbulence = 3.5`, `pause_suppression_gap = 0.90`, or
    `sustained_tokens_for_pause = 4` consecutive elevated tokens).
  - **Tier 4 (`SessionLatch`)**: hard disarm + persistent session latch requiring explicit
    admin reset (`latch_turbulence = 5.0`, any non-finite telemetry, or
    `pauses_before_latch = 2` Tier-3 triggers).
  - **Periodic token-loop alarm (`detect_token_loop`)**: inspects the rolling token ring
    (capacity `64`, `DEFAULT_MAX_LOOP_PERIOD = 16`) for exact trailing cycles: period `1`
    requires `>= 6` identical tokens, periods `2..=7` require `>= 3` full cycles, and
    periods `8..=max_period` require `>= 2` full cycles. A detected loop triggers Tier 3
    `PauseHold` and increments the session pause counter so repeated loops latch Tier 4.
- **Cross-process `flock` + `fsync` SHA-256 hash-chained audit log (`HashChainAuditLog`).**
  - Appends canonical JSONL entries (`seq`, `ts_utc`, `prev_sha256`, `entry_sha256`,
    `action`, `epoch`, `payload`) chained from `AUDIT_GENESIS_SHA256` (64 zeros).
  - Serializes appends with both a process-local per-canonical-path `Mutex` and Unix
    exclusive advisory `flock(LOCK_EX)`. Under the lock, `append_at` re-reads and verifies
    the live file tail before computing the next sequence number and hash, writes, flushes,
    and calls `File::sync_all()` (`fsync`).
  - Enforces a `1 MiB` line cap (`MAX_AUDIT_LINE_BYTES`) on both read (`verify_chain`) and
    write (oversized payloads fall back to a compact truncated record), `4 KiB` string
    truncation (`MAX_AUDIT_STRING_BYTES = 4096`), `256`-byte key/action caps, `256`-item
    collection caps, and max nesting depth `8`.
- **Always-work emergency kill switch.** Disabling steering (`set_mutation_enabled` with
  `enabled: false`) and `disarm` always mutate safety state *first* and log best-effort,
  so emergency shutdown succeeds even if the audit filesystem fails (incrementing
  `audit_errors` and returning `audit_warning`). Re-enabling (`enabled: true`), `engage`,
  and `admin_reset_tier4` stay strictly fail-closed on audit errors.
- **Admin RBAC and principal-derived `admin_id`.** `admin_reset_tier4` and
  `set_mutation_enabled` require `Role::Admin`. The recorded `admin_id` is derived strictly
  from the authenticated principal (`"local"` for local callers); supplying a mismatched
  `admin_id` is rejected as `Forbidden`. `observe_token` mutates the global guard/valve
  only for local callers or `Role::Operator` / `Role::Admin`; lower-privilege callers write
  only to their own per-principal interoception window (`global_guard_applied: false`).
- **Enforcement across all six edit operations.** `Ctx::enforce_steer_guard` blocks with
  `Forbidden` whenever `session_latched_tier4` is set or `steering_mutation_enabled` is
  `false` across all six activation-editing operations: `steer_apply`, `steer_sweep`,
  `neuron_edit`, `trace_patch`, `trace_flow` (whenever `interventions` or `doses` are
  non-empty), and `prefix_splice_eval` (whenever any arm specifies `edits`).
- **Read-only windowed dual-label `interocept` (`Role::Viewer`).** Maintains isolated
  per-principal rolling windows (up to `1024` principals, default window `32`,
  `DEFAULT_MIN_WINDOW_TOKENS = 8`). Returns outlier-resistant `WindowStats` (`mean`,
  `median`, 20% `trimmed_mean`, `min`, `max`, `std_dev`), emits `low_sample_warning` when
  undersampled, and pairs every metric with distinct empirical `measurement_label` and
  hypothetical `interpretation_label` strings plus an explicit `calibration_disclaimer`.
  Passing `min_window_tokens` adjusts the returned stability threshold without mutating
  server state.

**What is not checked / limitations.** `Ctx::enforce_steer_guard` gates the six bus edit
operations on the kill switch and Tier-4 latch; offline `steer_apply` and `steer_sweep`
calls log `exceeds_guard_safe_dose` to the audit trail rather than clamping arbitrary
offline sweep scales. OS `flock` serialization is Unix-specific (other platforms serialize
in-process via the per-path mutex). `interocept` aggregates pushed telemetry and is never
a ground-truth diagnostic.

## Flight recorder (`flight_recorder`)

`src/trace/flight_recorder.rs` (`tachibana/flight-recorder/v1`) defines a self-contained
multi-track archive directory and replay/navigation API (`demo`, `load`, `save`, `jump`):

- **Archive layout.**
  - `manifest.json` — `SessionManifest` (`schema`, `session_id`, `model_id`, `created_utc`,
    `quant_label`, `prompt`, `total_frames`, `total_events`, `duration_s`,
    `has_offline_lens`, `lens_type`, `metadata`).
  - `neural.jsonl` — per-token `NeuralFrame` telemetry (`t_mono_s`, `ts_utc`, `n_gen`,
    `turn_id`, `token`, `in_think`, `valence`, `arousal`, `turbulence`, `suppression_gap`,
    `layer_metrics`).
  - `events.jsonl` — synchronized `EventPin` markers (`t_mono_s`, `n_gen`, `turn_id`,
    `kind`: `steering`, `relief_alarm`, `tool_call`, `suppression_spike`, `checkpoint`;
    `label`, `severity`, `detail`).
  - `logit_lens_replay.jsonl` — optional zero-live-tax post-hoc `OfflineLensFrame` records
    (`t_mono_s`, `n_gen`, `turn_id`, `spoken_token`, `lens_type`, per-layer top-k
    `LensCandidate { tok, p }`).
- **Multi-track synchronization (`turn_id` + 1 s join window).** `EventPin` and
  `OfflineLensFrame` records resolve onto `neural.jsonl` indices by matching `n_gen` and
  `turn_id` (when present) within `MAX_NGEN_JOIN_DELTA_S = 1.0` s, falling back to the
  nearest `t_mono_s` (preferring the same `turn_id`).
- **Atomic writes, sanitization, and corrupt-tail tolerance.** Every archive file is
  written to a PID+sequence temp file, flushed, and atomically renamed into place.
  Non-finite floats (`NaN`/`Inf`) are sanitized to `0.0` prior to serialization, and saving
  a session with no offline lens frames deletes any stale `logit_lens_replay.jsonl`. The
  `save` bus action requires an explicit `session` object and never silently persists
  synthetic demo data. `load_session_dir` tolerates truncated or corrupt trailing JSONL
  lines across all three tracks, counting them in `warnings` and `warning_messages`.
- **Event-pin timeline jumps.** `jump` (`direction: "next" | "prev"`, `current_idx`,
  optional `kind`) returns the next or previous matching frame index, frame payload, and
  co-located event pins.

**What is not checked / limitations.** Atomic temp-file renames flush file data but do not
`fsync` the parent directory. Corrupt-line recovery applies to the JSONL tracks only; a
present `manifest.json` must still be valid JSON. The `demo` action generates deterministic
synthetic telemetry for preview and UI testing rather than live model output.

## Hybrid anatomy (`hybrid_anatomy`)

`src/trace/hybrid.rs` (`tachibana/hybrid-anatomy/v1`) maps heterogeneous modern sequence
architectures to a layer-by-layer `HybridArchitectureMap` and validates hybrid probe sites
(`Role::Viewer`, read-only).

- **Inputs.** Accepts exactly one of: a library `model` (`ModelConfig` + `cfg.extra`), a
  local GGUF checkpoint `path` (`try_from_gguf_metadata`), or `demo: true` (the 40-layer
  reference blueprint: 30 GDN/SSM + 10 SparseAttn/QSA, `period_pattern = "RRRS"`, PLE on
  layer 0, `4` Hyper-Connection streams, shared + 64 routed MoE experts, `top_k = 8`).
- **Architectural coverage.**
  - Mixers: `RecurrentSsm` (GDN / Mamba / DeltaNet with `state_size` and `conv_kernel`),
    `SparseAttn` (QSA + Lightning Indexer `top_k_blocks`), `DenseAttn`, and in-layer
    `Hybrid`.
  - **Jamba-style zero-KV detection**: layers where `attention.head_count_kv[l] == 0` are
    automatically classified as `RecurrentSsm`.
  - **DeepSeek-style leading dense blocks**: `leading_dense_block_count` /
    `first_k_dense_replace` marks leading layers dense before MoE expert routing starts.
  - Tracks Per-Layer Embeddings (`has_ple`), multi-stream Hyper-Connections (`hc_streams`),
    shared + routed MoE (`moe_routed_experts`, `moe_top_k`, `has_shared_expert`),
    `compress_ratio`, and minimal repeating `period_pattern` (`R`/`S`/`D`/`H`).
- **`HYBRID_GRAMMAR` validation.** Seven dot-delimited probe targets (`HybridSite::parse`
  and `HybridSite::is_valid_for`): `hc_stream.L.S`, `ssm_state.L.H`, `ssm_gate.L`,
  `qsa_indexer.L`, `ple.L`, `shared_ffn.L`, `routed_expert.L.E`. Rejects signed indices
  (`+1`), whitespace, out-of-range layers/streams/experts, and mixer mismatches.
- **Metadata OOM/DoS bounds.** `MAX_HYBRID_LAYERS = 4096`, `MAX_HC_STREAMS = 64`,
  `MAX_MOE_ROUTED_EXPERTS = 65_536`, `MAX_HYBRID_SITE_INDEX = 65_535`.
  `try_from_gguf_metadata` rejects out-of-bounds values cleanly before allocating.

**What is not checked / limitations.** `hybrid_anatomy` inspects configuration and GGUF
header metadata only; it does not read tensor payloads or verify that the inference engine
implements execution kernels for every described mixer. When exact per-layer SSM head
counts are absent from metadata, `ssm_state.L.H` head validation is bounded only by
`MAX_HYBRID_SITE_INDEX`.

## Warm-prefix CoW splicing (`prefix_splice_eval`)

`src/eval/prefix_splice.rs` (`tachibana/prefix-splice/v1`) eliminates redundant
`O(N * prefix_len)` prefill work when comparing multiple suffixes, ablations, or steering
arms on a shared context.

- **O(1) Copy-on-Write prefix sharing.** Prefills `prefix_tokens` once into an immutable
  `PrefixCheckpoint` (`WarmPrefixSplicer`), then runs each `TrialArm` on an O(1) CoW
  `Session::fork` clone. Mutations inside an arm copy only touched KV pages and drop cleanly
  before the next arm runs. Reports `total_tokens_saved = (arms.len() - 1) * prefix_len`
  and `estimated_prefill_speedup = (N * P + sum(S_i)) / (P + sum(S_i))`.
- **Zero-doubling raw-page SHA-256 hashing.** `session_state_sha256` hashes `pos`,
  `capacity`, `top_k`, exact IEEE-754 logit bits, and every layer's paged KV / recurrent
  state directly through `LayerState::visit_raw_pages` in 4 KiB stack-buffered chunks,
  never materializing `PagedKvLayer::diag_flat` (verified via `diag_flat_unallocated()`).
- **Page-identity isolation check.** After each arm drops its fork,
  `verify_page_identity()` confirms unchanged `pos`, `capacity`, `top_k`, `logits_sha256`,
  and exact `Arc<KvPage>` / recurrent state pointer identities in O(pages). Setting
  `verify_full_rehash(true)` (or any page-identity mismatch) triggers a full cryptographic
  re-hash of checkpoint KV state. Every arm reports `isolation_verified` and
  `post_trial_checkpoint_sha256`, rolled up into `all_arms_isolated`.
- **Per-arm activation and routing edits.** Each arm accepts validated `edits` (`add`,
  `scale`, `set`, `zero`, `replace`, `force_experts`, `ban_experts`, with `when`:
  `"always"`, `{"from": pos}`, or `{"at": pos}`). Edits apply strictly to that arm's forked
  suffix and continuation steps (`pos >= prefix_len`), never leak to sibling arms or the
  checkpoint, and enforce `Ctx::enforce_steer_guard()`.
- **Deterministic argmax, sampling, and cooperative cancellation.** `deterministic_argmax`
  picks the highest finite logit with lowest-index tie-breaking (ignoring `NaN`, falling
  back to `+inf`, `-inf`, then `0`). Providing `top_p` with `temperature` omitted defaults
  temperature to `1.0` so nucleus sampling takes effect; explicit `temperature <= 0.0`
  forces deterministic argmax. Continuation length is capped at `MAX_GEN_TOKENS = 65_536`.
  Cooperative `AtomicBool` cancellation halts cleanly between arms.

**What is not checked / limitations.** Per-arm edits apply only after the shared prefix
(`pos >= prefix_len`) and cannot rewrite K/V already cached during prefix prefill.
Cancellation is checked between arms rather than mid-token inside a single suffix. On the
hot path, `verify_full_rehash` defaults to `false` (relying on O(pages) CoW page identity
and `logits_sha256` unless enabled or triggered by an identity mismatch).

## Security and statistical invariants

| Subsystem | Hard caps & DoS bounds | Statistical / isolation / security invariant |
|---|---|---|
| `static_xray` | `MAX_XRAY_AXES = 256`, `MAX_XRAY_TOP_K = 4096`, `MAX_XRAY_NULL_AXES = 64`, `MAX_XRAY_LAYERS = 4096`, `MAX_XRAY_D_MODEL = 65536`, `MAX_XRAY_UNITS_PER_TENSOR = 4194304`, `64M` score elements, `128 MiB` ST header, `131_072` GGUF tensors, `65_536` KV, `16_777_216` array/string len | Matched norm-weighted unembedding null (`n_null_axes` default `32`); `empirical_p_value = (1 + exceed) / (n_null + 1)`; `null_calibrated: false` + warning on explicit directions; canonical shard-path escape check; pre-allocation EOF bounds |
| `tuned_lens` | Capture bytes reserved via memory governor; `MAX_TRAIN_PREFIX_HASHES = 4096`; rank clamped when `n_samples < (rank * 2).max(16)` | Basis-rotation guard (`noise_kl = 5.5`, `aligned_max_kl = 1.5`) excludes self-compared final depth and requires `AlignedSurface`; `MidGenFilter` blocks boundary collapse; `deduplicate_sequences` + 20% holdout selects ridge `lambda` on val KL and flags `overfit_warning`; SHA-256 sequence + prefix overlap check |
| `steer_controls` | `MAX_PERMUTATIONS = 10_000` (default `1000`); `MAX_DENOISE_COMPONENTS = 64` | Single-alloc neutral PCA fitted strictly inside train folds; `scenario_leakage_count == 0`; cluster-aware within-scenario refitted permutation null; `baseline_missing` refuses `safe_window`; GGUF v3 rejects layer `0` and requires `\|cos\| < 1e-3` + `<= 1%` null norm error |
| `steer_guard` / `interocept` | Dose `[0.01, 0.15]`, cumulative `<= 0.50`, TTL `<= 300` s, cooldown `15` s; audit line `<= 1 MiB` (read & write), strings `<= 4 KiB`, depth `<= 8`; `1024` principals | Fail-closed audit (`flock` + `fsync` SHA-256 chain) before engage/enable/reset; always-work kill switch on disable; Admin RBAC with principal-derived `admin_id` (anti-spoof); enforced across all six edit ops; per-principal read-only dual-label `interocept` |
| `flight_recorder` | `MAX_NGEN_JOIN_DELTA_S = 1.0` s | Atomic temp+rename writes; `NaN`/`Inf` sanitized to `0.0`; corrupt-tail JSONL recovery; explicit `session` required on `save` |
| `hybrid_anatomy` | `MAX_HYBRID_LAYERS = 4096`, `MAX_HC_STREAMS = 64`, `MAX_MOE_ROUTED_EXPERTS = 65_536`, `MAX_HYBRID_SITE_INDEX = 65_535` | Strict pre-allocation metadata bounds (`try_from_gguf_metadata`); `HYBRID_GRAMMAR` mixer/index validation; read-only (`Role::Viewer`) |
| `prefix_splice_eval` | `MAX_GEN_TOKENS = 65_536`; session memory held via governor | O(1) CoW fork; zero-doubling `visit_raw_pages` SHA-256 (`diag_flat` never materialized); O(pages) page-identity isolation check; deterministic tie-broken argmax; `steer_guard` enforced on arm edits |
