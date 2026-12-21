# Residual stream tracing (`tachibana::trace`)

Five tools on top of the engine probes (`docs/engine-probes.md`). They read or edit the
forward pass through `Probe`s and never change it. The ops `trace_lens`, `trace_dla`,
`trace_attn`, `trace_patch`, `trace_flow` and `probe_sites` (`src/ops/interp_ops.rs`) run them.

| Tool | Question | Entry point | Schema |
|---|---|---|---|
| Lens | where in depth does a prediction form? | `trace::lens::run` | `lain-eval/trace-lens/v1` |
| DLA | which component wrote this logit? | `trace::dla::run` | `lain-eval/trace-dla/v1` |
| Attention | what does each head attend to? | `trace::attn::run` | `lain-eval/trace-attn/v1` |
| Patching | which (site, position) carries the difference between two prompts? | `trace::patch::run` | `lain-eval/trace-patch/v1` |
| Flow | how do residual streams, neurons, attention, MoE routers, and interventions evolve across steps and depth in 3D? | `trace::flow::run` | `lain-eval/trace-flow/v1` |

Every `run` is `(&Arc<Model>, &Spec, cancel: &AtomicBool, progress: &mut dyn FnMut(Progress))
-> Result<Report, TraceError>`. Specs and reports are serde types. Inputs are token IDs; the
caller tokenizes (the ops also take `text`). `TraceError` is `Cancelled` or
`Invalid(message)`.

Each tool steps its prompt once under a capturing probe and keeps one trace per stepped
position until it returns: the lens every position at every depth plus the logits, DLA the
prefix up to the explained position, attention the selected heads' rows (and, with
`include_patterns`, the copy in the report), patching both runs at every patched site plus
their difference. The ops book those bytes with the memory governor as a `capture`
reservation before a token is stepped (`ops::interp_ops::{lens, dla, attn,
patch}_capture_bytes`, checked value by value against real traces on every tiny model), so
a long prompt that would not fit is refused like a load.

Every spec takes `quant` (a `QuantPlan`; FP32 when omitted) and `top_k` (MoE override).
Every report starts with the same header: `schema`, `model_id`, `quant`, `quant_label`,
`exact`, `sites` (probe sites read or edited, by name), `top_k`.

`exact` is true only in FP32. With any N64 quantization on, activations are rounded
between the sites (BF8 on linear inputs, INT8 on cached K/V), so a decomposition or a patch
describes the rounded model approximately. What still holds exactly under quantization:
attention rows sum to 1, the last lens depth is the model's own distribution, and DLA
components sum to the logit (the residual stream itself is never rounded).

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

What the four tools do with the extended sites:

| Tool | Extended sites |
|---|---|
| Lens, DLA, attention | none: they choose their own sites and take no site name. Per-head DLA is not built (see Limits) |
| Patching | `head_out.L.H` is accepted (head patching). `lora_delta.L.T`: refused, the tool runs without an adapter. `expert_gained.L.E`: refused, it exists only where the router picked the expert. `expert_gates.L`, `sparse_mask.L` (and `router_topk.L`): refused, capture only. `ffn_gained.L`: refused, a hidden activation, as `ffn_hidden.L` is |

## Lens

`LensSpec { tokens, quant, top_k, k = 5, positions?, include_mid = true }`.

Depths, in order: `embed`, then per layer `resid_mid.L` (where the model has it and
`include_mid`) and `resid_post.L`. Each is read through `Model::unembed` (final norm +
classifier). A position is scored against the next input token; the last position against
the model's own top token.

```json
{ "schema": "lain-eval/trace-lens/v1", "model_id": "...", "exact": true, "sites": ["embed", "resid_mid.0", "resid_post.0", "..."],
  "tokens": [{"id": 0}], "positions": [0, 1], "targets": [744, 1603],
  "depth": ["embed", "resid_mid.0", "resid_post.0"],
  "cells": [[{ "top": [{"id": 289, "logprob": -1.2}], "target_logprob": -3.4, "target_rank": 7, "entropy": 4.1, "kl_to_final": 2.3 }]],
  "summary": { "first_layer_top1": [6, 9] } }
```

`cells` is `[depth][position]`. `kl_to_final` is KL(final ‖ this depth) in nats.
`first_layer_top1[i]` is the first layer from which `resid_post.L` has the final top token
and keeps it to the end.

A view should show a depth x position grid coloured by `target_logprob` (or rank), the top
token per cell on hover, and the `first_layer_top1` line.

## Direct logit attribution

`DlaSpec { tokens, quant, top_k, position? (last), target? (next token, or the top token at
the last position), baseline?, split_experts = true, split_anchor = false }`.
With `baseline` the explained quantity is `logit[target] - logit[baseline]`.

Components: `embed`, each `attn_out.L`, and per layer either `ffn_out.L`, or for a MoE with
`split_experts` the shared expert `shared.L` and each routed expert times its gate
`expert.L.E` (ascending by expert), or for a dense model with an anchor and `split_anchor`
`ffn_main.L` and `anchor.L`.

The residual stream of this family is not a plain sum of sublayer outputs: each layer after
the first rescales the stream and blends the embedding back in
(`x = x_resid[i] * x + x0_resid[i] * x0`), and the decoder half re-adds the stream as it
stood at the mirrored encoder layer (U-Net skips). So every component is carried as a
`dim`-vector through those linear steps: all components are scaled by `x_resid[i]`, the
embedding component gains `x0_resid[i] * x0`, and a decoder layer adds `unet_skip[j]` times
a snapshot of the whole decomposition taken at encoder layer `j`. The value-residual path
stays inside `attn_out`. The final RMSNorm is linearised by freezing its scale at the
observed value (`frozen_norm_scale`), after which the classifier is linear in the stream.

```json
{ "schema": "lain-eval/trace-dla/v1", "position": 12, "target": 289, "baseline": null,
  "components": [{ "name": "expert.3.7", "kind": "expert", "layer": 3, "expert": 7, "gate": 0.41, "logit": 0.83, "share": 0.12 }],
  "sum": 9.6632, "logit": 9.6632, "residual_error": -4e-7, "frozen_norm_scale": 0.21 }
```

`share` is `logit / sum of |logit|` over all components (signed). `residual_error` is
`sum - logit`: float error only. A split is rebuilt from the hidden activations and each
unit's down-projection (`Model::hidden_unit_direction`); in a plan with BF8 activation
rounding the down-projection's input is rounded after the site, so the parts no longer
rebuild `ffn_out` exactly and the difference is kept as a `ffn_out.L.remainder` component.
That keeps the attribution complete in every plan.

A view should show a signed bar per component grouped by layer, the sum against the logit,
and for a MoE the gate beside each expert.

## Attention patterns

`AttnSpec { tokens, quant, top_k, layers?, heads?, include_patterns = true }`.
Past 128 tokens a layer and / or head selection is required when the weights are returned
(`include_patterns: false` returns only the summaries at any length).

```json
{ "schema": "lain-eval/trace-attn/v1", "tokens": 44, "layers": [0, 3], "head_ids": [0, 1], "window": [32, 0],
  "patterns": [[[[1.0], [0.3, 0.7]]]],
  "heads": [{ "layer": 0, "head": 0, "kv_head": 0, "entropy_mean": 1.9, "prev_token_score": 0.21, "bos_score": 0.08, "self_score": 0.33, "max_key": [0, 1] }] }
```

`patterns` is `[layer][head][query][key]` with `key` in `0..=query`. `window[i]` is the
sliding window of read layer `i` (`0` = global): a sliding layer's query `q` reads keys
`q + 1 - window ..= q`, and the entries before that are outside the window, not zero
weight. `kv_head` is the shared K/V head the query head reads. `bos_score` averages only
the queries whose window still contains position 0.

A view should show a query x key heat map per head, with the window boundary drawn on
sliding layers, and a sortable table of the head summaries.

## Activation patching

`PatchSpec { clean, corrupt, quant, top_k, metric, sites?, positions?, threads = 0, top = 10 }`.
`clean` and `corrupt` have the same number of tokens. `metric` is
`{"kind": "logit_diff", "a": id, "b": id}` or `{"kind": "target_logprob", "token": id}`,
measured at the last position. Default sites are `resid_pre.L`, `attn_out.L` and
`ffn_out.L` for every layer; `resid_mid.L`, `resid_post.L`, `embed` and one head's output
before `wo`, `head_out.L.H`, are accepted. `patch::patchable(model, site)` says whether a
site can be patched and, when not, why; the error of a refused spec is that reason.

For each (site, position): run corrupt with that site at that position replaced by its
clean value and record `(patched - corrupt) / (clean - corrupt)`.

```json
{ "schema": "lain-eval/trace-patch/v1", "metric": {"kind": "logit_diff", "a": 289, "b": 297},
  "clean": 2.46, "corrupt": 0.09, "patched": ["resid_pre.0", "attn_out.0"], "positions": [0, 1],
  "effect": [[0.0, 0.31]], "patched_metric": [[0.09, 0.82]],
  "top": [{ "site": "resid_pre.2", "pos": 11, "effect": 0.97 }], "degenerate": false, "steps": 1218,
  "edits_reference_checked": false,
  "unchecked_edits": [{ "site": "embed", "quant": "FP32", "reason": "no edit at this site was compared with the PyTorch reference: ..." }] }
```

### What the reference never checked, in the result

A patch is an edit, so the report says where its edits stand against the PyTorch
reference. `unchecked_edits` lists every patched site at which no edit was compared with
the reference in the plan the run used, with the reason; `edits_reference_checked` is true
when that list is empty. The rule (`trace::site::edit_unchecked`), by site:

| Site | FP32 | full N64 plan | partial plan |
|---|---|---|---|
| `resid_pre.L`, `resid_post.L`, `attn_out.L`, `head_out.L.H` | checked | checked | unchecked |
| `ffn_out.L` | checked for a patch (this tool's fixtures, below) | unchecked | unchecked |
| `embed`, `resid_mid.L` | unchecked | unchecked | unchecked |

"Checked" for the first row is `tests/probe.rs`: an edit at that site against a torch hook
at the same place, in FP32 and with the whole N64 plan on (`docs/engine-probes.md`). The
operation compared there is not always the `Add` at one position a patch uses. `ffn_out.L`
is in the engine's own "not compared" list; it counts as checked here only for a patch in
FP32, because `tests/trace.rs` compares exactly that with a hook.

The field is about where the edits sit. `edits_reference_checked: true` does not make the
normalized effects reference-checked numbers; what is compared with torch is in the table
under "Checked against PyTorch". A report saved before the field existed reads back with
`false` and an empty list: it claims nothing.

Mechanics: one clean and one corrupt run capture every patched site. A patch is
`Edit::Add { site, vector: clean - corrupt, when: At(position) }` (`Edit::Ext` with
`EditOp::Add` at `head_out.L.H`). Each worker holds a
session primed with the corrupt prompt and walks positions from last to first:
`truncate(position)`, attach the edit, re-step the suffix. Going backwards keeps the cached
prefix the untouched corrupt run, so nothing is restored between patches. Cost is
`sites x sum over positions of (T - position)` steps, reported as `steps`; the result does
not depend on the thread count. `degenerate` is set when clean and corrupt give the same
metric, and the effects are then all 0.

`resid_pre.L` behaves as a hook on the block's input does in the reference: the copy the
U-Net keeps for the mirrored decoder layer is taken before the site, so a `resid_pre`
patch in the encoder half does not change what the decoder re-adds.

A view should show a site x position heat map of `effect`, the `top` list, and the clean
and corrupt metric values.

## Checked against PyTorch

`python3 tools/gen_trace_fixtures.py <reference dir> tests/fixtures/trace` (torch; both
paths are arguments). Three tiny fixture models in FP32, 28 tokens: `tiny-p2-siliconmax`
(MoE, x0 blend, U-Net), `tiny-untied-parallel-t3qk` (parallel blocks, untied classifier),
`tiny-qknorm-embfactor-sf` (factorized head, anchor, 4Q/2KV). `tests/trace.rs`:

| Check | Reference | Tolerance | Worst seen |
|---|---|---|---|
| Lens `target_logprob`, every depth and position | hooks on each block output and the stream between attention and FFN, through `final_norm` and the model's head | 1e-4 | 1.0e-5 |
| DLA component logits, 3 cases per model (two positions, one logit difference) | hooks on `blk.attn`, `blk.ffn` / `blk.moe`, `moe.shared` and each expert, carried through the reference's blend and skip scalars | 1e-4 | 1.1e-6 |
| DLA completeness `\|sum - logit\|`, all 12 tiny models, FP32 and N64 | none needed | 1e-4 | 1.2e-6 |
| Attention weights, 28 tokens and 44 tokens (32-token window engaged) | `scaled_dot_product_attention` replaced in the reference module's namespace by the same computation written out | 1e-5 | 9.1e-6 |
| Metric after each patch: `resid_pre`, `attn_out`, `ffn_out`, `resid_post`, every layer and position | a hook overwriting that site at that position on the full-sequence forward | 1e-4 | 4.5e-6 |
| `unembed(resid_post.last)` equals the logits bit for bit, FP32 and N64 | engine only | exact | exact |
| Metric after a patch at `head_out.L.H`, first and last layer, two positions, three models | engine only: the corrupt run with the clean head output put there by `EditOp::Replace` | 1e-4 | not a torch comparison |

Not compared with torch by this package: patches at `embed`, `resid_mid.L` and
`head_out.L.H`, and every patch under a quantized plan. The report's `unchecked_edits`
says so for the first two and for quantized plans; a head output is a site whose edits
`tests/probe.rs` compares with a hook (a zeroed head), so it is not listed, but the head
patch itself has only the engine-side check in the table.

The routed experts' gates in the DLA fixture are solved from
`moe_out = shared + sum gate_e * expert_e` by least squares, not recomputed from the router.

Two things differ from the spec this package was written to:

- The attention swap moves the reference's logits by up to 1.2e-5, not under 1e-6. No
  written-out form of `scaled_dot_product_attention` is bit-identical to torch's kernel
  (outputs differ in the last bit), and four layers of O(1) random weights amplify that.
  The script accepts the swap under 1e-4; the weights themselves match to 1e-5.
- N64 results are not asserted to be within 0.5 nats of FP32. On the random-init tiny
  models the mean lens gap between N64 and FP32 is 0.64 to 0.85 nats (ternary on random
  weights is far from the FP32 function), and on the real QAT-trained exports FP32 is the
  worse side by more than a nat. The N64 tests assert finiteness, `exact: false`, and the
  identities listed at the top.

## Limits and requests to the engine

- Head patching is there (`head_out.L.H`). Per-head attribution is not: DLA's finest
  attention component is still `attn_out.L`. The engine now has what a `split_heads` needs
  (`ExtSite::heads`, `Model::head_write`), but its numbers would have no reference fixture
  yet, so it was left out.
- Patching and the other tools run without a LoRA adapter, so `lora_delta.L.T` is refused
  everywhere. The adapter ops ([lora.md](lora.md)) attach an adapter for `generate`,
  `score`, `compare` and chat sessions; the tracing, steering and latent ops take no
  `adapter`, so a delta cannot be read or edited through them.
- An MoE or anchor split under BF8 carries a remainder, because `ffn_hidden` /
  `expert_hidden` sit before the activation rounding of the down-projection's input. A
  site after that rounding would make the split exact in N64 plans.
- Patches replace a site's value; they cannot rewrite K/V that earlier positions cached
  (the engine has no site for cached K/V).
- A lens cell costs one classifier pass (`vocab x dim`); the report reads every depth at
  every selected position.

## Flow (`trace_flow`, `lain-eval/trace-flow/v1`)

`trace_flow` (`src/trace/flow.rs`) performs a single instrumented forward pass across
every depth (`embed`, `L0..Ln`, `final`) designed for 3D latent & residual-stream
exploration ([observatory.md](observatory.md)):

- **Inputs (`FlowSpec`)**: `text` (or `tokens`), `quant`, `lens_top_k`, `top_neurons`,
  `neuron_bins`, `embed_cloud`, plus optional live surgical `edits` (`ablate` / `boost` /
  `clamp`), steering `doses` (`layer`, `vector`, `scale`), and MoE `force_experts` /
  `ban_experts`.
- **Outputs (`FlowReport`)**: per-layer `residual_norm`, 3D PCA trajectory coordinates
  `(x, y, z)`, `kl_to_final`, `entropy`, `top_logits`, top firing `neurons`, binned neuron
  activation terrain, top attention arcs, MoE router weights, and (when interventions are
  active) exact baseline-vs-intervened diffs.
- Rendered interactively in Three.js in the Web **3D Observatory** (`7 3D`) and as a
  residual-norm bar chart plus layer trajectory table in the TUI Lab (`src/ops/view.rs`).

## Tuned lens and depth projection (`tuned_lens`)

`trace::tuned_lens` addresses basis rotation in raw logit-lens probing via three modes
(`diagnose`, `fit_and_eval`, and `depth_projection`):

- **Basis-rotation guard:** classifies each depth as `BasisRotatedNoise`,
  `EmergentPrecursor`, or `AlignedSurface` (default `noise_kl_nats = 5.5`,
  `aligned_max_kl_nats = 1.5`), excluding the trivially self-compared final surface depth
  when computing `first_reliable_layer`.
- **Ridge-tuned affine translators (`tachibana/tuned-lens/v1`,
  `tachibana/tuned-lens-report/v1`):** guarded by `MidGenFilter` against turn-boundary
  collapse, `deduplicate_sequences` + 20% sequence holdout for ridge `lambda` selection on
  held-out validation KL, `overfit_warning`, and SHA-256 sequence/prefix train-eval overlap
  checks.
- **LM-head-free depth projection (`tachibana/depth-projection/v1`):** projects residuals
  onto named (or orthonormalized) concept vectors across depth, reporting adjacent-layer
  cosine drift and `suppression_gap` (`early_or_mid_peak - surface_score`).

See [mechinterp.md](mechinterp.md#tuned-lens-and-depth-projection-tuned_lens) for details.

## Flight recorder (`flight_recorder`)

`trace::flight_recorder` (`tachibana/flight-recorder/v1`) persists and replays synchronized
multi-track telemetry sessions under one directory: `manifest.json`, `neural.jsonl`,
`events.jsonl`, and optional zero-live-tax `logit_lens_replay.jsonl`. Event pins
(`steering`, `relief_alarm`, `tool_call`, `suppression_spike`, `checkpoint`) and offline
lens frames join onto neural frames by `n_gen` + `turn_id` within a `1.0` s window (with
nearest-timestamp fallback). Writes are atomic temp-file renames with non-finite float
sanitization, loads tolerate corrupt trailing JSONL lines with warnings, and the `jump`
action steps directly to the next or previous matching event pin. See
[mechinterp.md](mechinterp.md#flight-recorder-flight_recorder) and
[observatory.md](observatory.md).

## Hybrid anatomy (`hybrid_anatomy`)

`trace::hybrid` (`tachibana/hybrid-anatomy/v1`) builds a layer-by-layer
`HybridArchitectureMap` from a library `model`, a GGUF checkpoint `path`, or the 40-layer
reference `demo`, covering GDN/SSM (`RecurrentSsm`, including Jamba-style zero-KV layers),
`SparseAttn` / QSA, `DenseAttn`, Per-Layer Embeddings (`PLE`), multi-stream
Hyper-Connections (`hc_streams`), and shared + routed MoE (including DeepSeek-style leading
dense blocks). It validates the seven-pattern `HYBRID_GRAMMAR` (`hc_stream.L.S`,
`ssm_state.L.H`, `ssm_gate.L`, `qsa_indexer.L`, `ple.L`, `shared_ffn.L`,
`routed_expert.L.E`) under strict pre-allocation metadata bounds. See
[mechinterp.md](mechinterp.md#hybrid-anatomy-hybrid_anatomy) and
[observatory.md](observatory.md).
