# Neuron steerer (`tachibana::steer`)

Find the FFN units and MoE experts that fire for a prompt set or a token class, change them
and measure what that does to CE, logits and generated text, build and apply residual
steering vectors, and read the MoE router. Each entry point of the library takes a serde
spec, a cancel flag and (for the long ones) a progress callback, and returns a serde report
with a `schema` string. Its inputs are token IDs. The ops over it are `neuron_find`,
`neuron_edit`, `steer_fit`, `steer_apply`, `steer_sweep` and `moe_router`
([mcp.md](mcp.md)), run from the CLI, the MCP server and the TUI's lab view; they take
text as well (`texts`, `*_texts`) and tokenize it.

| Entry point | Schema | What it does |
|---|---|---|
| `find::run(model, docs, contrast, &FindSpec, cancel, progress)` | `lain-eval/steer-find/v1` | per-unit statistics over every hidden site for an "in" group of positions against an "out" group |
| `edit::run(model, &EditSpec, cancel, progress)` | `lain-eval/steer-edit/v1` | interventions, measured as CE, last-position logits and generation, base against edited |
| `vector::fit` / `apply` / `sweep` | `lain-eval/steer-vector/v1`, `steer-apply/v1`, `steer-sweep/v1` | contrast-mean residual vector; generation with and without it; scale x quant sweep |
| `router::run(model, docs, &RouterSpec, cancel, progress)` | `lain-eval/moe-router/v1` | per-layer expert share, entropy, top-k margin, co-selection, gear agreement, health verdict |

Every report carries the model ID, the quant mode (`fp32` or `n64`), the probe sites used
and `exact`, true only for FP32. `edit` and `vector::sweep` report both modes side by side:
an effect measured in FP32 is not a statement about the cartridge.

## What a hidden activation is here

Activations, means, clamps and examples refer to **the value multiplied into `W2`**: after
ReLU² (SwiGLU: `silu(w1 x) * w3 x`), after the block top-K mask, after `expert_gain`. It is
the tensor a torch `forward_pre_hook` on `w2` sees, before the BF8 rounding of that input.

The engine's `FfnHidden` / `ExpertHidden` sites sit *before* `expert_gain`
(`docs/engine-probes.md`). So `find` multiplies captures by the gain, and a clamp to `v` is
handed to the engine as `Set(v / gain)`. Zeroing and scaling commute with the gain. A unit
whose gain is 0 cannot be clamped to a non-zero value (argument error).

In a MoE layer `ffn_hidden.L` is the shared expert; an intervention names it with
`"target": "shared"`, a routed expert with `"expert": E`, the dense anchor spine with
`"target": "anchor"`.

## Site names: one grammar

A site name is read by the engine's `AnySite::parse` and printed from `AnySite::label`
(`crates/tachibana-core/src/model/probe.rs`, `docs/engine-probes.md`). `trace`, `steer` and `latent` keep no
parser of their own: `site_name` and `parse_site` in all three are the same two functions
of `trace::site`, and `trace::site::resolve` is `parse_site` with an error that lists the
grammar. The grammar is the fourteen first-pass sites and the six extended ones:

`embed`, `resid_pre.L`, `attn.L.H`, `head_out.L.H`, `lora_delta.L.T`, `attn_out.L`,
`resid_mid.L`, `router.L`, `router_topk.L`, `expert_gates.L`, `sparse_mask.L`,
`ffn_hidden.L`, `ffn_gained.L`, `expert_hidden.L.E`, `expert_gained.L.E`,
`anchor_hidden.L`, `ffn_out.L`, `resid_post.L`, `final_norm`, `logits`.

The tools print an attention pattern as `attn.L.H`, as they always have; the engine's own
label `attn_pattern.L.H` is read too. Every other printed name is the engine's label. An
index is a plain number (`resid_post.+2` is refused). The `probe_sites` op returns this
list (`site_grammar`, and `grammar` with the vector, the capture-only flag and how edits
there stand against the reference) and, per model, what each tool takes
(`patchable_sites`, `steer_vector_sites`, `latent_sites`, `ext_sites`).

What the steerer does with the extended sites:

| Entry point | Extended sites |
|---|---|
| `vector::fit` / `apply` / `sweep` | `head_out.L.H` is accepted: a vector `head_dim` wide, added to one head's output before `wo`. `ffn_gained.L`, `expert_gained.L.E`: refused, hidden activations (units are changed with `edit`). `expert_gates.L`, `sparse_mask.L`: refused, capture only. `lora_delta.L.T`: refused, the steerer runs without an adapter. `vector::vector_width(model, site)` gives the width or the reason |
| `edit` | none by name: an intervention names units by `layer`, `expert` and `target`, not by site, and is mapped onto `ffn_hidden.L` / `expert_hidden.L.E` / `anchor_hidden.L` as before. A clamp of a gain-0 unit through `ffn_gained.L` is not built; it stays an argument error |
| `find`, `router` | none: they read the hidden sites and the router sites they always read |

## `find`

- **Selector.** `all` (with a contrast document set as the "out" group, or none), or a
  token class matched on the current or the next token: `special` (ID < 32, the bucket of
  `eval_lain_val_ce`), `action` (IDs 10..=24, the SFT weight rule) or an explicit ID list.
- **Per unit:** `mean_in`, `mean_out`, `freq_in`, `freq_out` (share of positions with
  activation > 0), `selectivity` (difference of means over the pooled standard deviation),
  `max`, the highest-activating positions, and for block-sparse models the unit's block and
  a survival rate.
- **Routed experts** are counted only at positions where they ran, so their `n_in` /
  `n_out` are smaller than the group sizes.
- `dead`: units per layer that never fired at a visited position. `experts`: selection
  share per group and mean gate.
- `find::collect` returns the raw sums (`SiteStats`) when every unit is wanted, not only the
  ranked top.

The block survival rate is the share of visited positions at which the unit's block has any
unit above zero after the cap. The probe sees the activation after the mask, so a block
that survived with every unit at zero counts as not surviving.

## `edit`

Interventions (`Intervention`, tagged by `kind`):

| `kind` | Engine edit | Fields |
|---|---|---|
| `ablate` | `Zero` | `layer`, `expert?` / `target?`, `indices` |
| `boost` | `Scale` per unit | `…`, `factor` |
| `clamp` | `Set(value / gain)` per unit | `…`, `value` |
| `force_experts` | `ForceExperts` | `layer`, `experts` |
| `ban_experts` | `BanExperts` | `layer`, `experts` |

Argument errors, not silent clamps: a layer, expert or unit out of range; an expert on a
dense model; a MoE unit edit without `expert` or `target: shared`; an expert listed twice;
experts both forced and banned in one layer; and **a ban that leaves fewer than `top_k`
experts** (bans on one layer add up across interventions).

Gate weights under forced experts follow the model's router mode, as the engine applies the
reference rule over the forced set: a logit-bias router softmaxes the raw logits of the
forced experts; the probability-bias router and the plain router gather the un-biased
probabilities of the forced experts and renormalize.

Measurements, per requested mode (default both):

- **CE** over `docs`, base and edited, with `eval::stats::paired_bootstrap` over documents
  (`delta = edited - base`, 95 % interval, `significant`). Documents are scored by
  `eval::score::score_doc` with consecutive windows.
- **Logits** after each prompt: logit and log-probability of every target token, base and
  edited, `KL(base || edited)` and both argmaxes.
- **Generation** from each prompt, base and edited from one seed, with the first
  divergence. Edits act on the prompt and on generated steps.
- **`experts_after`** (MoE): selection share per layer over everything the mode stepped.

## `vector`

- `fit`: mean of a residual-width site (`embed`, `resid_pre.L`, `resid_mid.L`,
  `resid_post.L`, `attn_out.L`, `ffn_out.L`), or of one head's output `head_out.L.H`, over
  the positive set minus the mean over the negative set, at the last token, all positions
  or a token class. The file keeps the raw difference, its norm and the mean norm of the
  site's vector (`mean_resid_norm`; `dim` is the residual width, or `head_dim` for a head);
  `norm_matched_scale()` is the scale at which the vector is as long as a typical residual.
- `apply`: `Edit::Add` on every generated step, and on the prompt too with
  `include_prompt`. `norm_matched` puts `scale` in units of the mean residual norm.
- `sweep`: scales x modes -> `target_logprob_shift`, `kl_to_base`, `ce_pos`, `ce_neg`,
  `sample`. The vector acts at every position.
- `model_sha256` is the model file's hash when the caller supplies it (the library sees a
  loaded model, not its file). `source.weights_fingerprint` is always there: a SHA-256 over
  the FP32 weights. `apply` and `sweep` report `same_weights`, and a vector fitted in one
  mode and applied in the other is flagged `cross_mode`.

**Steering and QAT.** An added residual vector is not quantized itself. In a model trained
with BF8 activations every quantized linear behind it rounds its normed input per 32 values
with a max-abs scale, so one large component coarsens the other 31 of its group; a unit
clamp or boost passes through the same rounding of `W2`'s input. That is the reason for the
side-by-side modes.

## What the reference never checked, in the result

`edit`, `vector::apply` and `vector::sweep` change the forward pass, so their reports carry
`edits_reference_checked` and `unchecked_edits` (`trace::site::EditReference`):

```json
{ "edits_reference_checked": false,
  "unchecked_edits": [{ "site": "expert_hidden.1.3", "quant": "n64", "reason": "edits at this site were compared with the PyTorch reference in FP32 only, not under quantization" }] }
```

One entry per edited site and requested mode in which no edit at that site was compared
with the reference; `edits_reference_checked` is true when there is none. The list is read
from the engine edits, not from `sites`: forced and banned experts put `router.L` under
`sites`, but they are a routing rule, not an edit of the router logits (which no reference
ever checked). The rule itself was compared with the reference in FP32 only, so under
`n64` it is listed once per layer, under the name `router.L`, with that reason. By site
(`trace::site::edit_standing`; read from which edits `tests/probe.rs` runs, as its output
names them per model, and `docs/engine-probes.md`):

| Edit | fp32 | n64 |
|---|---|---|
| `ffn_hidden.L`, `resid_pre.L`, `resid_post.L`, `attn_out.L`, `head_out.L.H` | checked | checked |
| `anchor_hidden.L`, `expert_hidden.L.E` | checked | unchecked |
| forced / banned experts | checked | unchecked |
| `embed`, `resid_mid.L`, `ffn_out.L` | unchecked | unchecked |

The field is about where the edits sit: the engine's edit at that site against a torch
hook at the same place. It does not make CE deltas, intervals, generated text or sweep rows
reference-checked numbers; the next two sections say what is and is not compared.

## `router`

Per layer: `share` (selections per expert, sums to 1), its entropy, mean gate, the mean gap
between the k-th and (k+1)-th selection score (`topk_margin`; the scores are the ones top-k
is taken over: logits + bias for a logit-bias router, probabilities + bias otherwise), the
share of near-ties, and the co-selection matrix. `gear_agreement` runs two top-k gears
(default 2 and 4, the dual-gear pair) and reports how often the low gear's experts are all
among the high gear's; each gear is its own forward pass, so beyond the first layer the
gears see different residual streams.

`gear_agreement.signal` asks whether a runtime policy could decide the gear from the router
alone. Both gears score the documents teacher-forced; `gain` at a position is the low
gear's next-token cross-entropy minus the high gear's (nats), and the margin is the low
gear's gap between its k-th and (k+1)-th selection score, which the router has before any
expert runs. It reports `ce_low`, `ce_high`, `mean_gain`, `gain_rate` (share of positions
where the high gear is strictly better), and the Spearman rank correlation between margin
and gain per layer (`per_layer_rank_corr`) and for the pooled margin (`pooled_rank_corr`:
each layer's margin over that layer's mean, averaged over layers). Negative means narrow
margins are where the high gear helps; near zero means the margin is the wrong signal.
`upshift` then estimates "run the high gear at the 10 / 25 / 50 / 75 % of positions with
the narrowest pooled margin": the pooled-margin `threshold` that gives the share, the mean
loss `ce`, and the same share chosen at random (`random_ce`) and by the gain itself
(`oracle_ce`, the best any signal could do). These are estimates from two pure-gear passes:
a live shift in the middle of a sequence runs on a prefix and KV cache made in the other
gear, which this does not measure.

`health` uses training's bounds (min share >= 0.03 and
max share <= 0.30, `moe_health_report`) and prints `OK` or `COLLAPSE` as the ablation does.
Training tracks an exponential moving average of the load over training batches; this is the
plain share over the documents given, so judge it on a real corpus.

## Checked against PyTorch

`tools/gen_steer_fixtures.py <models root>` (torch; the reference is
`<models root>/reference/lain_model.py`) writes `tests/fixtures/steer/`; `tests/steer.rs`
compares in FP32 on eight tiny models (dense with gain and anchor, block-sparse, SwiGLU;
MoE in all three router modes, with and without a shared expert):

- **ablate / boost / clamp** on FFN, anchor, shared-expert and routed-expert units: a
  `forward_pre_hook` on that `w2` editing its input; logits at every position, 1e-4 MAE
  (measured worst 1.3e-6);
- **forced and banned experts**: `torch.topk` wrapped for one layer's router call; logits at
  every position, same tolerance;
- **residual add**: a forward hook on one block's output;
- **`find`**: per-unit mean and firing frequency of every hidden site over a document set,
  and the in / out split for the `special` class on sites every position reaches, to 1e-5.

Fixtures stay under 32 tokens per sequence: from 32 flat tokens on, the reference MoE takes a
fused path that never calls the expert modules, so hooks on them would not fire.

Not compared with the reference, only checked for self-consistency: every N64 number,
generated text, CE deltas and their intervals, steering vectors (the fit is checked against
direct captures, at residual sites and at a head output), the router report, selectivity,
and the class split for routed experts (the reference hook does not say which tokens an
expert saw). A vector added at `embed`, `resid_mid.L` or `ffn_out.L` sits at a site where
no edit was ever compared with the reference at all, and the report lists it under
`unchecked_edits`.

Stored files: `tests/fixtures/steer/vectors-v1` holds vector files written by `fit` and by
`latent_direction` before the tools shared the engine's parser. They load, name the same
site and apply, and the same fit today gives the same file (the test holds the floats to
1e-5; on the machine that wrote them they are the same bytes).

## Static whole-brain X-Ray (`static_xray`)

`steer::xray` (`tachibana/static-xray/v1`) finds candidate FFN units, anchor units, MoE
router gates, and optional routed experts directly from static model weights—zero GPU, no
forward pass, and streaming `File` + `Seek` I/O over `.safetensors` (single or sharded),
GGUF v2/v3 (all twelve native GGML dtypes via `GgmlType::to_weight_dtype_opt`), or a loaded
`Model`. Token-contrast axes weight unembedding rows by final RMSNorm and are calibrated
against a matched random token-contrast null ensemble (`n_null_axes`, default `32`, bounded
`1..=64`) reporting Laplace-smoothed empirical p-values and enrichment ratios; explicit
vector directions set `null_calibrated: false` with a geometry warning. Hard OOM/DoS caps
(`MAX_XRAY_AXES = 256`, `MAX_XRAY_TOP_K = 4096`, `64M` score elements, header/EOF bounds)
and cooperative cancellation apply throughout. See
[mechinterp.md](mechinterp.md#static-whole-brain-x-ray-static_xray) for full schemas,
bounds, and limitations.

## Skeptical controls (`steer_controls`)

`steer::controls` wraps steering-vector discovery with leakage-free statistical controls
and `llama.cpp`-compatible GGUF v3 export (`evaluate`, `orthogonal_null`, `dose_curve`,
`export_gguf_pair`):

- **Direction estimation:** scenario-paired difference-in-means cancels additive domain
  offsets before averaging, and single-allocation neutral PCA denoising (up to `64`
  components, fitted strictly inside training splits) strips nuisance variance.
- **Validation:** scenario-disjoint held-out splits (`scenario_leakage_count == 0`),
  Leave-One-Domain-Out (LODO) cross-domain transfer, and a cluster-aware within-scenario
  refitted permutation null (`DEFAULT_PERMUTATIONS = 1000`, cap `10_000`).
- **Nulls, dose windows, and GGUF v3:** synthesizes norm-matched orthogonal random nulls,
  certifies baseline-checked dose–coherence safe windows (`rel_norm == 0` required), and
  exports/imports paired `<slug>.target.gguf` + `<slug>.null.gguf` control vectors
  (rejecting layer `0` and verifying `|cos| < 1e-3` and `<= 1%` norm agreement).

See [mechinterp.md](mechinterp.md#skeptical-controls-steer_controls) for exact fields,
criteria defaults, and caveats.

## Steering guard, relief valve and interoception (`steer_guard`, `interocept`)

`steer::guard` protects live steering and activation editing with fail-closed consent
leases, automated escalation, and cryptographic auditing:

- **Leases and caps:** sparse non-contiguous `layer_mask` (zero forward-pass overhead when
  disarmed), relative-norm dose bounds (`0.01` to `0.15`), cumulative session cap (`0.50`),
  bounded TTL (`<= 300` s), inter-engage cooldown (`15` s), and CAS `expected_epoch`.
- **4-Tier Relief Valve and loop alarm:** escalates monotonically across `Warn`, `StepDown`
  (50% alpha cut), `PauseHold` (zero for turn), and `SessionLatch` (hard disarm requiring
  Admin reset), paired with periodic token-loop detection (`detect_token_loop`).
- **Audit, kill switch, RBAC, and enforcement:** appends to a cross-process
  `flock`-serialized, `fsync`-ed SHA-256 hash-chained JSONL log (`1 MiB` line cap, `4 KiB`
  string truncation). Disabling the master kill switch always works even if audit storage
  fails; privileged admin actions (`admin_reset_tier4`, `set_mutation_enabled`) require
  `Role::Admin` with principal-derived `admin_id`. `Ctx::enforce_steer_guard` gates all six
  activation-editing operations (`steer_apply`, `steer_sweep`, `neuron_edit`,
  `trace_patch`, `trace_flow` edits, and `prefix_splice_eval` edits).
- **Interoception (`interocept`):** read-only (`Role::Viewer`) per-principal rolling-window
  telemetry with `low_sample_warning` and distinct empirical `measurement_label` vs.
  hypothetical `interpretation_label` fields.

See
[mechinterp.md](mechinterp.md#steering-guard-relief-valve-and-interoception-steer_guard-interocept)
for full invariants and limitations.
