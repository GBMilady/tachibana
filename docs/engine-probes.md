# Engine probes, quantization plans and what-if requantization

Everything here lives in `crates/tachibana-core/src/model.rs` and
`crates/tachibana-core/src/model/probe.rs` and is re-exported from `tachibana::model`. It
is the engine side of residual-stream tracing, neuron steering, activation patching,
mechanistic interpretability ([mechinterp.md](mechinterp.md)), the latent-space tools and
the precision suite. A session without a probe behaves and performs as before: each site
costs one `Option` check.

## Probe sites

A site is a place in `Session::step`. There are two enums: `Site` is the first engine
pass's list, and `ExtSite` holds the sites added since. They are separate because the tools
built on the first pass match `Site` exhaustively, so `Site` keeps exactly its first-pass
variants and means what it always did; `AnySite` (`Base(Site)` / `Ext(ExtSite)`, with
`From` for both) names either. Each site is visited once per token, in this order:

| Site | Vector | Where |
|---|---|---|
| `Embed` | `[dim]` | the token's residual input, after `emb_proj` if the embedding is factorized. It is also the `x0` later layers blend back in, so an edit here changes `x0` too |
| `ResidPre(l)` | `[dim]` | block input, after the x0 blend and the U-Net skip add. The encoder copy kept for the U-Net skip is taken before this site, so an edit here does not reach the mirrored decoder layer |
| `AttnPattern(l, h)` | `[attended]` | softmax weights of query head `h`; entry 0 is position `max(0, pos + 1 - window)`, the last is the current position. Edited weights are used as they are (not renormalized) |
| `ExtSite::HeadOut(l, h)` | `[head_dim]` | query head `h`'s output `sum(weights * V)`, before `wo` mixes the heads. Visited right after that head's `AttnPattern`. `Model::head_write` turns it into the head's share of `AttnOut` |
| `ExtSite::LoraDelta(l, t)` | `[out]` | what the active adapter adds to one linear's output (`t` indexes `LORA_TARGETS`: q, k, v, o, w1, w2, w3), visited right after that linear, only when an adapter with that target is attached. See `docs/lora.md` |
| `AttnOut(l)` | `[dim]` | attention output after `wo`, before it joins the stream |
| `ResidMid(l)` | `[dim]` | stream between attention and FFN (not in parallel attn+ffn blocks) |
| `Router(l)` | `[n_experts]` | raw router logits, before bias and top-k; an edit changes the selection and the gates |
| `RouterTopK(l)` | `[2k]` | capture only: selected experts in rank order, then their gate weights |
| `ExtSite::ExpertGates(l)` | `[n_experts]` | capture only: the gate weight of every expert, 0 for those that did not run (the reference's dense `gate_w`), so it compares with torch entry by entry |
| `ExtSite::SparseMask(l)` | `[hidden / block]` | capture only, block-sparse FFNs: 1 for a block the top-K cap kept, 0 for one it zeroed (all ones when the layer has blocks but no cap is active) |
| `FfnHidden(l)` | `[hidden]` | main FFN hidden activation: post-ReLU², after the block-sparse cap, before `expert_gain` (SwiGLU: `silu(w1 x) * w3 x`). In a MoE layer this is the shared expert |
| `ExtSite::FfnGained(l)` | `[hidden]` | the same activation after `expert_gain`: exactly what `w2` is given, before its BF8 rounding. Equal to `FfnHidden` where there is no gain (SwiGLU included). An edit here sets a unit's contribution whatever its gain, so a gain-0 unit can be clamped |
| `ExpertHidden(l, e)` | `[moe_hidden]` | `FfnHidden` for routed expert `e`, visited only when it ran |
| `ExtSite::ExpertGained(l, e)` | `[moe_hidden]` | `FfnGained` for routed expert `e`, visited only when it ran |
| `AnchorHidden(l)` | `[shared_hidden]` | hidden activation of the dense Q4 anchor spine |
| `FfnOut(l)` | `[dim]` | what the FFN / MoE adds to the stream (anchor and shared expert included) |
| `ResidPost(l)` | `[dim]` | stream after the block |
| `FinalNorm` | `[dim]` | final-norm output, the classifier input |
| `Logits` | `[vocab]` | next-token logits |

`Site::all(cfg)` lists the `Site`s a model has (so `Probe::capture_all` records what it
always did); `Site::residual_stream(cfg)` is `Embed` plus every `ResidPost`.
`ExtSite::all(cfg)` lists the extended sites a model visits without an adapter,
`ExtSite::heads(cfg)` every `HeadOut`; a `LoraDelta` is named directly.

### Site names

`Site::label()` and `Site::parse(&str)` name the first-pass sites:
`embed`, `resid_pre.L`, `attn_pattern.L.H`, `attn_out.L`, `resid_mid.L`, `router.L`,
`router_topk.L`, `ffn_hidden.L`, `expert_hidden.L.E`, `anchor_hidden.L`, `ffn_out.L`,
`resid_post.L`, `final_norm`, `logits`. `parse` also takes the tools' shorter `attn.L.H`
(`label` is unchanged and still prints `attn_pattern.L.H`). It returns `None` for an
unknown name, a missing or extra index, or an index that is not a plain number; indices are
not checked against a model. `ExtSite::label()` / `ExtSite::parse`: `head_out.L.H`,
`lora_delta.L.T` (`T` one of `q k v o w1 w2 w3`), `ffn_gained.L`, `expert_gained.L.E`,
`sparse_mask.L`, `expert_gates.L`. `AnySite::parse` tries both, `AnySite::label`,
`AnySite::layer`, `capture_only()`.

The tools (`trace`, `steer`, `latent` and the ops over them) do not use the two enums' own
pairs: they name every site through `AnySite`, in one module, `tachibana::trace::site`.
Nothing there parses a name itself; it adds what the tools share on top of the engine's
grammar:

- `site_name(site)`: the name a tool prints. It is `AnySite::label`, except that an
  attention pattern is printed `attn.L.H`; the engine reads that spelling as well, so
  every printed name parses.
- `parse_site(name)` is `AnySite::parse`; `resolve(name)` is the same with an error text
  that lists the grammar. `steer` and `latent` re-export `site_name` and `parse_site`, so a
  name one tool prints is read by all three, first-pass or extended.
- `GRAMMAR` / `grammar_string()`: every kind of site, for the `probe_sites` op;
  `absent(model, site)`: why a model does not visit a site, if it does not;
  `capture_probe(sites)`: a probe recording any mix of first-pass and extended sites.
- `edit_standing(site)` and `EditReference`: how an edit at a site stands against the
  PyTorch reference (`fp32_and_n64`, `fp32_only`, `never`, `capture_only`), which the
  tools put on their reports (`edits_reference_checked`, `unchecked_edits`) and
  `probe_sites` lists per kind of site (`grammar[].edits_reference`). It restates the
  section "What is verified, and against what" below.

## Capturing and editing

```rust
let mut s = Session::new(model.clone(), QuantMode::N64);
s.set_probe(Some(Probe::capture(Site::residual_stream(&model.cfg))
    .with_edit(Edit::add(Site::ResidPost(4), steer, 2.0).when(When::From(12)))));
let traces: Vec<Trace> = s.trace_tokens(&tokens);       // one Trace per position
let lens = model.unembed(QuantMode::N64, traces[5].get(Site::ResidPost(3)).unwrap());
```

- `Probe { capture: Vec<Site>, edits: Vec<Edit>, capture_ext: Vec<ExtSite> }`;
  `Session::set_probe(Option<Probe>)`. `Probe::capture_ext(sites)`,
  `with_capture_ext(site)`. `capture_ext` is left out of the serialized form when empty,
  so a first-pass probe serializes byte for byte as before.
  Attaching or removing a probe does not touch the KV cache, so a probe can start acting
  mid-sequence on an unedited prefix.
- `Session::take_trace()` returns the last step's `Trace { pos, token, sites, ext }`
  (`Trace::get(site)`, `get_ext(ext_site)`, `get_any(either)`; `ext` is likewise left out
  of the serialized form when empty); `Session::trace_tokens(&tokens)` steps a run and collects one trace
  per position.
- Edits run in list order, **before** the site is recorded and before anything downstream
  reads it: `Add { site, vector, scale }`, `Scale { site, index, factor }`,
  `Set { site, index, value }`, `Zero { site, indices }`, `ForceExperts { layer, experts }`
  (route to exactly these; gates come from the router rule over the forced set),
  `BanExperts { layer, experts }` (top-k over the rest), `Replace { site, vector }` (the
  site becomes this vector: activation patching). Each takes a `When`: `Always`,
  `From(pos)`, `At(pos)`; the position is the index of the token being stepped.
- An extended site is edited with `Edit::Ext { site: ExtSite, op: EditOp, when }`
  (`Edit::ext(site, op)`), where `EditOp` is `Add { vector, scale }`, `Scale { index,
  factor }`, `Set { index, value }`, `Zero { indices }` or `Replace { vector }`
  (`EditOp::add(..)`, `scale`, `set`, `zero`, `replace`, and `apply(&mut [f32])`):
  `Edit::ext(ExtSite::HeadOut(2, 1), EditOp::zero(units))`. The capture-only sites ignore
  edits. `Edit::patch_run_ext` is `patch_run` for an extended site.
- `Edit::patch_run(site, first, vectors)` is one `Replace` per position (`vectors[i]` at
  `first + i`), so a whole patched run is a single pass: no probe swap, no truncate, no
  re-step. The edit list is scanned at every site, so a patch over thousands of positions
  costs a scan of that length per site visit.
- Scoping an edit by swapping the probe still works and is exact: replacing the probe
  between two steps, or `truncate(n)` and stepping again under another probe, gives bit for
  bit what a straight run under those probes gives, K/V included.
- The sparsity statistics count hidden units after edits at `FfnHidden` / `ExpertHidden`,
  so a zeroed unit is inactive. They are taken before `expert_gain`, so an edit at
  `FfnGained` / `ExpertGained` does not move them.
- `Probe`, `Site`, `ExtSite`, `AnySite`, `Edit`, `EditOp`, `When` and `Trace` are serde
  types.

## Edits and QAT rounding

In N64-QAT (or any plan with `act_bf8` / `kv_int8`) an edit that lands before a rounding
step is rounded with everything else:

| Edit at | What happens next |
|---|---|
| `Embed`, `ResidPre`, `ResidMid`, `ResidPost` | the stream itself is never quantized. Its consumers normalize it and, in BF8 models, round the normed vector per 32 values before `wq/wk/wv`, `w1` and the anchor; the edit reaches them through that |
| `AttnOut`, `FfnOut` | added to the stream as is; no rounding after |
| `FfnHidden`, `ExpertHidden`, `AnchorHidden` | lands before `expert_gain` and before the BF8 rounding of the down-projection's input: the edited value is rounded to its 32-group's 127-level grid, and if it becomes the group's largest value it also changes the step size for its 31 neighbours |
| `AttnPattern` | the head's output `sum(weights * V)` is BF8-rounded before `wo` in BF8 models. Cached V is already INT8 |
| `FfnGained`, `ExpertGained` | lands after `expert_gain` and before the same BF8 rounding of the down-projection's input, so the value set is what gets rounded |
| `HeadOut` | lands before the BF8 rounding of `wo`'s input, which is done over the concatenated heads in groups of 32 values: an edited head shares rounding groups with its neighbours when `head_dim` is not a multiple of 32 |
| `LoraDelta` | added to the linear's output as is. The delta itself was computed from the same (BF8-rounded, in BF8 models) input the base linear read; a `k` / `v` delta lands before QK-norm, RoPE and the KV rounding |
| `Router` | no rounding (the router reads the un-quantized activation) |
| `FinalNorm`, `Logits` | no rounding after |

Cached K and V have no site (`Session::kv_cache(layer, kv_head)` reads them). An edit never
rewrites what earlier positions put in the KV cache; it changes what this position writes:
an edit at `ResidPre(l)` at position `p` changes the K and V that layer `l` and every layer
above it cache at `p`, nothing cached before `p`, and nothing in the layers below. Under
the INT8 cache the edited K / V are rounded like any other. One exception is by design of
the model, not the probe: a value-residual layer whose blend weight (`v_res_alpha`, clamped
to `[0, 1]`) saturates at 1 caches layer 0's V whatever its own input is, so only its K
moves. Layer 2 of the tiny fixture models is like that (alpha 1.3).

## Logit lens and direct effects

- `Model::unembed(quant, resid)`: final norm + classifier on a residual vector from any
  layer. On `ResidPost(last)` it equals the step's logits bit for bit.
- `Model::classify(quant, h)`: classifier on an already-normed vector (`FinalNorm`).
- `Model::classifier_row(quant, token)`: the `[dim]` direction whose dot product with the
  classifier input is that token's logit.
- `Model::hidden_unit_direction(quant, site, unit)`: what one hidden unit of `FfnHidden`,
  `AnchorHidden` or `ExpertHidden` writes into the stream per unit of activation (its
  down-projection column times `expert_gain`). Summed over the hidden activations, and the
  gate weights for routed experts, it rebuilds `FfnOut`. `Model::hidden_width(site)` is the
  unit count.
- `Model::gained_unit_direction(quant, ext_site, unit)`: the same for a unit of `FfnGained`
  / `ExpertGained`: the down-projection column without the gain, so it exists for a gain-0
  unit.
- `Model::head_write(quant, layer, head, head_out)`: one head's `HeadOut` vector through
  its columns of `wo`. Summed over the heads it is `AttnOut` (FP32; in a BF8 plan `wo`
  reads the rounded concatenation, so the sum is approximate). With `unembed` this is
  per-head direct logit attribution.
- `Model::embedding(quant, token)`, `embedding_dim()`, `final_norm()`,
  `residual_scalars()`, and the public `layers` (norm weights, projections).

`quant` is anything that converts to a `QuantPlan` (`QuantMode::FP32`, `QuantMode::N64`, a
plan); it picks the weight set of the component involved.

## Quantization plans

`QuantPlan { emb, attn, ffn, anchor_shared, router, act_bf8, kv_int8 }` switches the N64
quantization on per component. `QuantMode::FP32` is all off and `QuantMode::N64` all on
(`From<QuantMode>`), so every existing caller is unchanged; `Session::with_plan(model, plan,
cap)`, `set_plan`, `plan()`. `QuantPlan::only("ffn")`, `without("kv_int8")`,
`COMPONENTS`, `label()`.

| Component | Covers |
|---|---|
| `emb` | `tok_emb` (also the tied classifier), `emb_proj`, untied `wcls` |
| `attn` | `wq`, `wk`, `wv`, `wo` |
| `ffn` | main FFN and routed MoE experts |
| `anchor_shared` | dense anchor spine, MoE shared expert |
| `router` | router matrix (only quantized in models trained with `router_qat_q4`) |
| `act_bf8` | BF8 rounding of linear inputs (only in models trained with `act_bf8_qat`) |
| `kv_int8` | INT8 KV cache |

The plan is the single source of truth for a session: `Session::quant()` is derived from
it (`QuantPlan::mode`), there is no second `kv_int8` switch.

### Per-layer plans and the attention halves

`QuantGrid { emb, emb_act_bf8, layers: Vec<LayerQuant> }` is a plan per layer, and
`LayerQuant { attn_qk, attn_vo, ffn, anchor_shared, router, act_bf8, kv: KvQuant }` splits
`attn` into its two halves (`wq`/`wk` and `wv`/`wo`, which carry different quantizers on
`ternary_qk` models). `QuantPlan` is unchanged, and its `attn` still means both.

- `QuantGrid::uniform(plan, n_layers)` is exactly `plan` (bit for bit); `as_plan()` gives
  the plan back when the grid is uniform and expressible as one, `summary()` the coarsest
  description (a component is on when any layer has it on), `label()` a name.
- `grid.set(role, Some(layer) | None, on)` switches one cell or a whole row; roles are
  `QuantGrid::ROLES`: the seven plan components plus `attn_qk` and `attn_vo`.
  `grid.get(role, layer)`, `grid.set_kv(layer, KvQuant)`.
- `Session::with_grid(model, grid, cap)`, `set_grid(grid)` (resets the session when the
  grid changes, as `set_plan` does), `grid()` (the uniform grid of the plan when none was
  set). `set_plan` drops a grid. `plan()` is the grid's summary while one is set.

### KV cache precision

`KvQuant::{Fp32, Int8, Q4}` per layer. `Int8` is the cartridge's cache
(`fake_quant_kv_int8_ste`) and **the only choice with a reference behind it**. `Q4` is a
what-if after section C4 of `PHASE-C-CONTEXT-AND-MEMORY-ARCHITECTURE.md`: symmetric 4-bit
per head and position (scale `max_abs / 7`, levels `-8..=7`). Nothing in the reference or
on the cartridge implements it, so its numbers say how such a cache would behave under
this definition, not how a shipped one does; the scale is kept in f32 (the doc's BF16
scale storage is not modelled). `KvQuant::n64_bytes_per_value()` is 4 / 1 / 0.5.

## What-if requantization

`Model::requantized(&Requant { emb, attn_qk, attn_vo, ffn_up, ffn_down, anchor_shared,
router })` returns a model over the same FP32 tensors whose QAT weight set is rebuilt with
the given `WeightQuant` per role (`None` keeps the trained one, `Some(WeightQuant::None)`
leaves the role in FP32). Nothing is reloaded; the FP32 set is shared with the original.

## Byte counts

`Model::resident_bytes()` (both weight sets, a set shared between FP32 and QAT counted
once), `Session::resident_bytes()` (KV as allocated, logits, last trace) and
`Session::estimate_bytes(cfg, positions)` (before creating one) are for the memory governor.
`Trace::bytes()` sizes a capture and `Adapter::resident_bytes()` an adapter. The governor's
`resources::Kind` has `Capture` (traces a probe run keeps), `WhatIf` (a requantized weight
set) and `Adapter` beside `Model` / `Session` / `Job` / `Worker` / `Other`.

## What is verified, and against what

`tools/gen_probe_fixtures.py <models root>` dumps the reference with torch hooks; `tests/probe.rs`
compares on six tiny models and one real model.

In FP32, at every dumped position, to the FP32 tolerance (MAE <= 1e-4 and max <= 1e-3 of the
reference's rms; worst seen 9e-6):

- every site's capture, `HeadOut`, `FfnGained`, `ExpertGained` and `ExpertGates`
  included; `SparseMask` equals the reference's top-K mask exactly (on the block-sparse
  tiny model, where the cap drops half the blocks);
- edits: `Add` at `ResidPost` (everywhere and at one position); `Zero` at `FfnHidden`,
  `AnchorHidden`, `ExpertHidden` and over a whole `HeadOut`; `Scale` at `ResidPost` and
  `FfnHidden`; `Set` at `AttnOut`, `FfnHidden`, `FinalNorm`, `FfnGained` (a `w2` pre-hook
  writing the value itself) and `ExpertGained`; `Replace` at `ResidPre` at
  one position; forced and banned experts;
- the weight components of a plan one at a time, `attn_qk` and `attn_vo` separately, and
  single cells of the grid (`attn` in one layer, `ffn` in one layer), with the reference's
  own per-module switches set to match.

Under rounding (`act_bf8`, `kv_int8`, the full N64 plan), strict at the first position and
bounded after it, because activation rounding can flip a level on a 1-ulp difference (see
`tests/parity.rs`):

- the `act_bf8` and `kv_int8` plans, and `kv_int8` in one layer only;
- the edits above at `ResidPre`, `ResidPost`, `AttnOut`, `FfnHidden`, `FfnGained`,
  `HeadOut` and `FinalNorm` with the full N64 plan on (`Add`, `Scale`, `Set`, `Zero`,
  `Replace`, a zeroed head, `Set` at `FfnGained`). Not among them: the `Zero` at
  `AnchorHidden` and at `ExpertHidden`, and forced and banned experts, which are compared
  in FP32 only (`steering_edits_match_the_reference`). The reference hook sits where the site sits: a pre-hook on `w2`
  or `wo` sees its input before the BF8 rounding inside `QatLoraLinear.forward`, a block
  hook sees the stream. This is what confirms the table in "Edits and QAT rounding" for
  `ResidPre`, `ResidPost`, `AttnOut`, `FfnHidden`, `FfnGained`, `HeadOut` and `FinalNorm`. All but
  `Replace` act at the first position, so they are held to the strict tolerance there.
  Every edit is also checked where the reference's edit moves the logits most: the
  engine's error against the edited reference must be under a fifth of the edit's whole
  effect (seen: 2e-6 on most fixtures, 0.07 at worst, on a BF8 model at a late position).

In the engine alone (the reference has no KV cache to look into):

- an edit reaches the K / V cached at its position and nothing before it (A1), FP32 and N64;
- probe swap + `truncate` re-steps bit for bit (A2), FP32 and N64, with edits at `Site`s
  and at extended sites;
- `Site::parse` / `ExtSite::parse` / `AnySite::parse` invert `label` for every site of
  every fixture model, read the `site_name` strings of `trace`, `steer` and `latent`, and
  refuse malformed names; a probe or trace without extended sites serializes exactly as
  before;
- a run patched with another run's last residual gives that run's logits bit for bit, and
  a run patched with its own activations is unchanged (`Edit::patch_run`);
- a uniform `QuantGrid` equals its plan bit for bit; `head_write` over the heads rebuilds
  `AttnOut`; the logit lens on the last residual is the step's logits in every plan.

Not compared with the reference: edits at `Embed`, `ResidMid`, `FfnOut`, `AttnPattern`,
`Router`, `Logits` (self-consistency only), with one exception outside `tests/probe.rs`:
the activation patch of `trace::patch`, an `Add` of clean minus corrupt at one position,
is compared in FP32 with a torch hook overwriting the site, at `ResidPre`, `AttnOut`,
`FfnOut` and `ResidPost` on three tiny models (`tests/trace.rs`,
`patching_matches_reference_hooks`). So a patch at `FfnOut` is reference-checked in FP32,
and no other edit there is. Edits at `AnchorHidden` and `ExpertHidden`, and forced and
banned experts, under any quantization (FP32 only, above); an edit at `ExpertGained`
under QAT (FP32
only: the reference's routed-expert hook needs the per-expert dispatch of a short run);
`ExpertGained` and `ExpertGates` captures are compared with the reference's rule written
out in the generator (the reference computes them only inside its fused dispatch), not
with a hook; `KvQuant::Q4`, which has no reference at all
(checked: it runs, has at most 16 levels per head-position, and is coarser than INT8 on the
same K / V); requantized what-ifs (the quantizers themselves are bit-checked in
`tests/parity.rs`). `act_bf8` is exercised only on the tiny models that train with it; the
real fixture model does not.
