# Precision / quant suite

`tachibana::precision` answers four questions about a model, on the eval suite's datasets
and with intervals:

1. Which quantized component costs how many nats? (`precision::matrix`)
2. What would another precision cost, without retraining? (`precision::whatif`)
3. What does the INT8 KV cache cost, and does it grow with context? (`precision::kv`)
4. Does the model pass training's QAT gate? (`matrix` cells, joined in `precision::report`)

It is a library module with serde specs and reports. Nothing here prints, writes files or
loads models: the caller passes `&[(Entry, Arc<Model>)]` and `&[Dataset]` (token-id
documents from `eval::data`), a cancel flag and a progress closure, exactly as
`eval::suite::run` takes them. The ops `precision_matrix`, `precision_whatif`,
`precision_kv` and `precision_report` ([mcp.md](mcp.md)) load the models and the datasets
through the memory governor and call these functions with the caller's `spec`; the CLI,
the MCP server and the TUI's lab view all run those ops.

```rust
use tachibana::precision::{matrix, report, whatif, kv};

let rep = report::run(&models, &datasets, &report::PrecisionSpec::default(), &cancel, &mut |p| { /* p.stage, p.tokens_done / p.tokens_total */ })?;
if let Some(rep) = rep {            // None: cancelled
    rep.to_json(); rep.to_markdown(); rep.training_rows();
}
```

Any number of models go into one run. Work is cut into (model, plan, document) units for a
pool of workers (`threads`, 0 = every core), so several models and plans are in flight at
once, and results are merged in a fixed order: a report is byte-identical for 1 thread and
8 apart from its timing fields (`without_timing()`).

## The component map (`precision::roles`)

Components are the engine's `QuantPlan` switches. The map must match training;
`tests/precision.rs` pins it against the reference module roles and against
`fake_quant_weight_ste`, tensor by tensor and bit for bit.

| Component | What training quantizes | `reference/lain_model.py` |
|---|---|---|
| `emb` | `tok_emb` on the functional path, plus `emb_proj` and an untied `wcls` (both `attn`-role modules), all at the attention bit width | `LainModel.forward`, `LainModel.__init__` |
| `attn` | `wq wk wv wo` (role `attn`); with `ternary_qk`, `wq` / `wk` are role `attn_qk_t3`, a different quantizer | `set_qat`, `LainAttention.__init__` |
| `ffn` | FFN and routed-expert `w1` / `w2` (`w3`) at the FFN bit width; scale-free ternary is per-row `w1`, per-column `w2`, and needs `expert_gain` | `set_qat`, `ReLU2FFN.__init__` |
| `anchor_shared` | the dense anchor spine and the MoE shared expert (role `shared`), attention bit width | `ReLU2FFN.__init__`, `RdramMoE.__init__` |
| `router` | Q4 on the router matrix, only with `router_qat_q4` | `RdramMoE.forward` |
| `act_bf8` | per-32 max-abs rounding of the input of every flagged linear | `QatLoraLinear.forward`, `fake_quant_act_g32_ste` |
| `kv_int8` | K and V after RoPE, one scale per head position | `LainAttention.forward`, `fake_quant_kv_int8_ste` |

`emb`, `attn` and `anchor_shared` all read `cfg.qat_bits_attn` in the reference, so the
config cannot separate them; the plan can, because it selects between the two weight sets
every tensor already holds. That is also why the matrix allocates no weights.

- `roles::describe(model)`: per component, whether it is present (switching it changes
  something), its trained quantizer (`mixed` when it has more than one: attention on a
  `ternary_qk` model, the scale-free FFN's `T3-row+T3-col`), tensor and weight counts, bits
  per weight and N64 bytes.
- `roles::trained_plan(model)`: the corner the config says the weights were trained at.
- `roles::bits_per_weight(q)`: level bits plus one 16-bit scale per group. Q4-g64 4.25,
  Q4-g32 4.50, 2-bit g64 2.25, scale-free and per-head ternary 2.00, unquantized 16. These
  are training's own figures.
- `roles::hot_rdram_mib(cfg)`: a port of `estimate_hot_rdram_mib` (`ablate_codesign.py`),
  equal to the training function on every tiny config and every exported model
  (`tests/fixtures/precision/hot_rdram.json`).

## Ablation matrix (`precision::matrix`, `lain-eval/precision-matrix/v1`)

Per model, dataset and MoE top-k, the same documents are scored under: all off (FP32), all
on (N64-QAT), each present component alone on, and all on except each component. That is
`2 + 2 x present` scorings (16 with all seven). Deltas are signed and paired over documents
(the eval suite's paired bootstrap):

| Field | Meaning |
|---|---|
| `cost_out` | `CE(N64-QAT) - CE(N64-QAT without the component)`: the cost of quantizing it given everything else is quantized. **The headline.** |
| `cost_in` | `CE(only the component) - CE(FP32)` |
| `total` | `CE(N64-QAT) - CE(FP32)` |
| `interaction` | `total - sum(cost_in)` |
| `trained_plan` | the corner the weights were trained at |
| `plans` | every scored plan: CE, interval, all-token and Lain-turn CE, the three buckets, MoE health |
| `gate_qat` | training's G-QAT gate (below) |
| `train_val_ce`, `train_plain_lain_ce` | training's numbers from `config.json`, measured on training's data |

Exports trained under QAT score **worse** in FP32, so `total` and several `cost_in` are
negative. `cost_out` is the number to read: it is measured at the trained corner.

`MatrixSpec`: `mask` (`all` or `lain_turns`), `action_weight`, `leave_one_in`,
`leave_one_out`, `top_k` (MoE values to cross with; empty is the model's own),
`qat_ppl_delta_pct` (3.0), `threads`, `bootstrap`. `matrix::compare(model, datasets, a, b,
..)` gives the paired delta between any two plans.

**G-QAT**, as `eval_lain.py` computes it: `100 * (ppl_q4_kv8 - ppl_bf16) / ppl_bf16 <= 3.0`
on the Lain-turn mask with action weight 1.0. The report carries the signed percentage, the
interval of the paired CE delta taken through `100 * (exp(d) - 1)`, and a verdict of `pass`,
`fail` or `inconclusive` (the interval straddles the threshold; 3 % of PPL is 0.0296 nats).
`as_training` is false, with a note, when the dataset has no Lain turns (the gate is then
over every token) or the action weight is not 1.0. A note also says so when FP32 is the
worse side.

**MoE health** is reported under every plan: the smallest and largest per-layer share of
selections any expert took on these documents, healthy inside `[0.03, 0.30]`
(`moe_health_report`), at each requested top-k.

## What-if requantization (`precision::whatif`, `lain-eval/precision-whatif/v1`)

One role under another quantizer (`Model::requantized`), everything else at the trained
N64-QAT plan, compared with the trained plan on the same documents.

Every row is **post-training quantization** (`ptq: true`): weights trained under one
quantizer are requantized from FP32 with no retraining. A row bounds what that precision
loses without retraining; it is not what QAT at that precision would reach. The trained
quantizer's row is the baseline (`trained: true`, delta 0, not scored).

Roles are finer than the plan's: `emb`, `attn_qk`, `attn_vo`, `ffn` (up and down
projections together), `anchor_shared`, `router`. Candidates: `FP`, `Q4-g32`, `Q4-g64`,
`P4-g64`, `T3-g64`; `T3-row/col` for `ffn`; `T3-head` for `attn_qk`. A candidate the
reference would not accept is listed as `skipped` with the reason: a group that does not
divide the tensor's columns, or scale-free ternary on an FFN trained without `expert_gain`.
The `FP` rows of `attn_qk` and `attn_vo` are how attention's two halves are separated,
which the plan's single `attn` switch cannot do.

Models are requantized and dropped one at a time; `whatif::extra_bytes(model)` is what one
adds while alive (for the memory governor).

## KV cache (`precision::kv`, `lain-eval/precision-kv/v1`)

The four corners of weights x KV (`FP32`, `KV-INT8`, `QAT-W`, `N64-QAT`), the cost of the
cache on FP32 weights and on quantized weights, overall and by context position: a target
at window offset `j` is predicted from `j + 1` cached positions, in ranges 0-63, 64-255 and
256+. The cell lists sliding-window and global layers and the N64 KV bytes at `seq_len`
(`chat::n64_kv_bytes`). KV is its own table because training can run QAT without it
(`--no-kv-int8-qat`) while the ablation harness always turns it on.

## Joined report (`precision::report`, `lain-eval/precision/v1`)

`PrecisionSpec { matrix, whatif, kv }` (each optional) -> `PrecisionReport` with a model
summary (roles, trained plan, hot RDRAM, training's numbers), the three tables, `gates`,
`to_markdown()`, and `training_rows()`: one row per scored plan with the key names of
training's ablation rows (`ablation` = the plan, `label` = the model, `total_params`,
`hot_rdram_mib`, `val_ce`, `val_ppl`, `val_bpb`, `lain_val_ce`, `lain_buckets`,
`moe_health`, plus `dataset` and `top_k`), so one consumer can read both. `val_ce` there is
the all-token CE on the named dataset, not training's shard sample.

## What is checked against PyTorch

`tools/gen_precision_fixtures.py <models root> --train-tools <Lain-Language-Model/tools/train>`
(training repository, not distributed with this crate)
writes `tests/fixtures/precision/`; `tests/precision.rs` then checks, on the twelve tiny
models:

- the role map: every weight tensor is filed under the component the reference's module
  role implies, with the trained quantizer, and its quantized values are bit-identical
  (SHA-256) to the reference's;
- isolated roles: logits of a 12-token sequence with one role quantized, with every weight
  role but one quantized, and with the full plan minus one component, the reference's own
  switches set to match. Plans without activation or KV rounding agree to 1e-4 at every
  position; the others are held to the QAT tolerance of `tests/parity.rs` (strict at the
  first position, bounded after, because a rounding level can flip on a 1-ulp difference);
- what-if: for every admissible (role, quantizer) the requantized weights are bit-identical
  to `fake_quant_weight_ste` with the same arguments (310 weight sets over the tiny models),
  and inadmissible ones are skipped with the same reason. The tiny models only produce the
  `expert_gain` reason (9 cases); the group-size and head-size reasons are not exercised by
  a fixture;
- `hot_rdram_mib` equals training's `estimate_hot_rdram_mib`, imported from the training
  tools.

Identities are tested in Rust: all-off is `QuantMode::FP32` and all-on is `QuantMode::N64`
bit for bit, deltas are differences of the scored plans, `interaction == total -
sum(cost_in)`, a plan against itself is 0 with interval `[0, 0]`, and 1 and 8 threads give
the same report.

The what-if *scores* have no torch counterpart (only the requantized weights do). Every
PyTorch check of this suite is on the tiny models; on the real models only the FP32 and
N64-QAT plans have reference logits (`tests/parity.rs`), and every score is the Rust
engine's alone. The reports say so themselves: see the next section.

## What a report says about the reference (`reference`, `reference_notes`)

No number in a precision report is compared with PyTorch while it is produced. What exists
is the test suite above, on fixture models. So that a reader does not have to know it,
every scored row carries `reference` (`precision::RefCheck`): what the tests compare with
the reference **for the kind of path the row ran on**. It is a statement about the tests,
never that the row's own number was verified.

| Field | Words |
|---|---|
| `weights` | `bit_identical`: the quantized tensors equal the reference quantizers' output bit for bit (SHA-256). `not_quantized`: the plan reads the FP32 weights only. |
| `logits` | `strict`: every compared position inside MAE 1e-4, max 1e-3. `prefix_exact`: strict at the first position, bounded after it (a rounding level can flip on a 1-ulp difference). `none`: never compared. |
| `logits_on` | `tiny`: the tiny random-init fixtures only. `tiny_and_real`: also the real exports. `none`. |
| `scores` | `training_metrics_on_tiny`: the CE metrics equal the training code's on one tiny model. `none`: no score on this kind of path has a counterpart. |

Two more words can stand in any field: `not_run` (nothing was computed: a skipped what-if
candidate) and `not_stated` (a report written before the field existed; it never reads back
as checked).

The rows that carry it, and what they say:

| Row | `weights` | `logits` | `logits_on` | `scores` | Evidence |
|---|---|---|---|---|---|
| what-if, scored PTQ row | `bit_identical` | `none` | `none` | `none` | `whatif_weights_match_the_reference`: 310 requantized weight sets equal `fake_quant_weight_ste`. No fixture holds logits or a score of a requantized model. |
| what-if, trained row and `baselines[]` | as the N64-QAT plan | | | | they are the trained plan on the trained weights |
| what-if, skipped row | `not_run` | `not_run` | `not_run` | `not_run` | nothing is built or scored |
| plan `FP32` (matrix `plans[]`, KV corner) | `not_quantized` | `strict` | `tiny_and_real` | `training_metrics_on_tiny` | `tests/parity.rs` (`golden_check.json`, `tests/fixtures/real`, `tests/fixtures/tiny`); `fp32_scores_match_the_training_code` |
| plan `N64-QAT` | `bit_identical` | `prefix_exact` | `tiny_and_real` | `none` | the same files, `qat` variants; `role_map_matches_the_reference` and `qat_weights_bit_identical_to_torch` for the weights |
| one component alone, N64-QAT without one, every weight role but one (KV corners `KV-INT8`, `QAT-W`) | `bit_identical`, or `not_quantized` for `act_bf8` / `kv_int8` alone | `strict` without activation or KV rounding, else `prefix_exact` | `tiny` | `none` | `isolated_roles_match_the_reference_logits`: six tiny models, 12 tokens |
| any other plan (`matrix::compare`) | by the plan | `none` | `none` | `none` | no fixture |
| MoE top-k other than the model's own | by the plan | as above for `FP32` and `N64-QAT` at k = 1, 2, 4; else `none` | | `none` | `logits_fp32_k*` / `logits_qat_k*` in `tests/fixtures/tiny` and `tests/fixtures/real` |

`training_rows()` copies its plan's `reference` into each row: the key names there are
training's, the numbers are this engine's.

Numbers that are not one scored path are listed per report under `reference_notes`
(`precision::RefNote { fields, check, note }`), with `check` one of `reference` (compared
with PyTorch or the training code in the tests), `partial` (the note says which part),
`self_consistency` (tested as identities in Rust only) or `per_row` (each row carries its
own `reference`). `to_markdown()` prints them under "Reference checks", and the what-if
table has a "Reference check" column.

| Report | Fields | `check` | Why |
|---|---|---|---|
| matrix | `total`, `interaction`, `cost_in`, `cost_out` and their intervals | `self_consistency` | differences of scored plans and a paired bootstrap; `matrix_identities` tests them as identities |
| matrix, joined | `gate_qat`, `gates[]` | `partial` | `ppl_fp32` equals `log(compute_eval_ppl)` in FP32 on a tiny model; `ppl_n64`, the percentage, its interval and the verdict were never compared with `eval_lain.py` under QAT. `as_training` is about the mask and the action weight, not about a check |
| matrix | `plans[].moe_health` | `partial` | expert counts equal the reference's in FP32 on the fixture sequences (`tests/parity.rs`); not under a quantized plan, not on these documents |
| matrix, joined | roles: `role`, `present`, `quantizer`, `tensors`, `weights` | `reference` | `role_map_matches_the_reference` |
| matrix, joined, what-if | `bits_per_weight`, `bytes` | `self_consistency` | training's figures held as constants; `bytes` is arithmetic on them |
| what-if | `ce`, `delta_nats`, `ci95`, `significant` of PTQ rows | `partial` | weights bit-identical, scores without a counterpart |
| what-if | `skipped` | `partial` | only the `expert_gain` reason is exercised by a fixture |
| KV | `corners[].by_position` | `self_consistency` | the split by window offset is computed here; the isolated-KV reference logits cover 12 positions |
| KV | `kv_cost` | `self_consistency` | differences of corners |
| KV | `kv_bytes_at_seq_len` | `self_consistency` | `chat::n64_kv_bytes`, a formula; not training's estimate |
| joined | `models[].hot_rdram_mib` | `reference` | `hot_rdram_matches_training` |

The N64-QAT golden of one real export (the BF8 scale-free model) is outside the strict
tolerance today, a known open item; the label describes the comparison that exists, not
its outcome per model.

## Not available

| Cut | Needs |
|---|---|
| Role x layer grid (`per_layer`) | a plan per layer in the engine |
| `attn_qk` / `attn_vo` in the matrix | the plan has one `attn` switch; the what-if `FP` rows separate them, and the matrix marks the row `mixed` on `ternary_qk` models |
| KV precisions other than INT8 | a KV quantizer in the engine |
| What-if on activation precision (BF8 group size, bits) | an activation quantizer parameter in the engine |

## A measured table

> Reproducibility note: the tables below are reference measurements captured on the four
> local real checkpoints using the ignored test command immediately below; reproducing
> them requires those checkpoints under `LAIN_MODELS_ROOT` (not distributed with this
> crate).

`cargo test --test precision real_models_ablation_table -- --ignored --nocapture`, the four
real models, 24 windows of 257 tokens (6144 targets) cut from this crate's own README and
docs, all-token mask, 8 threads. `cost_out` is CE(N64) − CE(N64 without the component),
`cost_in` is CE(only the component) − CE(FP32); nats per token, 95% paired bootstrap
intervals. An interval that contains 0 is not a measured difference.

| model | FP32 CE | N64 CE | total | interaction |
|---|---|---|---|---|
| A10-R2C-k4-MoE | 6.8483 | 5.1310 | -1.7173 [-1.9152, -1.5409] | +0.0396 |
| A10-R2F-8L-Wide1600 | 7.2867 | 5.1426 | -2.1441 [-2.3611, -1.9358] | +0.0901 |
| A10-R2F-BF8-ScaleFree | 6.8790 | 5.1859 | -1.6932 [-1.9442, -1.4777] | -0.0348 |
| A10-R2F-NoAnchor-1408 | 7.1056 | 5.2470 | -1.8586 [-2.0798, -1.6518] | -0.0025 |

| component | k4-MoE out | k4-MoE in | Wide1600 out | Wide1600 in | BF8-ScaleFree out | BF8-ScaleFree in | NoAnchor out | NoAnchor in |
|---|---|---|---|---|---|---|---|---|
| emb | +0.0164 [+0.0037, +0.0330] | -0.0158 [-0.0266, -0.0041] | +0.0244 [+0.0081, +0.0465] | -0.0361 [-0.0531, -0.0204] | +0.0183 [+0.0113, +0.0260] | +0.0523 [+0.0425, +0.0632] | +0.0430 [+0.0219, +0.0725] | +0.0504 [+0.0240, +0.0862] |
| attn | +0.0042 [-0.0041, +0.0110] | +0.0108 [-0.0009, +0.0231] | +0.0082 [-0.0029, +0.0220] | -0.0231 [-0.0309, -0.0158] | -0.0150 [-0.0249, -0.0073] | -0.0176 [-0.0257, -0.0111] | +0.0164 [+0.0051, +0.0295] | +0.0120 [+0.0037, +0.0194] |
| ffn | -1.7075 [-1.9100, -1.5240] | -1.7400 [-1.9414, -1.5613] | -2.0869 [-2.3044, -1.8795] | -2.1744 [-2.4070, -1.9566] | -1.7252 [-1.9774, -1.5103] | -1.6912 [-1.9373, -1.4762] | -1.9222 [-2.1513, -1.7044] | -1.9185 [-2.1611, -1.6941] |
| anchor_shared | -0.0000 [-0.0049, +0.0041] | -0.0038 [-0.0073, -0.0003] | -0.0030 [-0.0114, +0.0035] | -0.0003 [-0.0023, +0.0015] | -0.0053 [-0.0101, -0.0007] | -0.0023 [-0.0041, -0.0003] | not present | not present |
| router | +0.0027 [-0.0023, +0.0073] | -0.0074 [-0.0149, +0.0002] | not present | not present | not present | not present | not present | not present |
| act_bf8 | not present | not present | not present | not present | +0.0007 [-0.0000, +0.0016] | +0.0006 [+0.0002, +0.0010] | not present | not present |
| kv_int8 | -0.0002 [-0.0007, +0.0003] | -0.0007 [-0.0017, +0.0004] | -0.0000 [-0.0004, +0.0003] | -0.0004 [-0.0007, -0.0002] | +0.0005 [-0.0002, +0.0012] | -0.0002 [-0.0004, +0.0000] | +0.0002 [-0.0002, +0.0006] | -0.0001 [-0.0004, +0.0003] |

How to read it:

- The ternary FFN has a negative cost of 1.7 to 2.2 nats: the full-precision weight set of
  these checkpoints is the latent weights the ternary quantizer was trained through, and
  it scores far worse with the FFN left unquantized than with it quantized. FP32 is
  therefore not an upper bound for these models, and `total` is negative for the same
  reason.
- Every other component is within about ±0.05 nats. The embedding quantizer is the only
  one with a positive `cost_out` in all four models (+0.016 to +0.043).
- KV INT8 and BF8 activations are within ±0.001 nats here.
- The text is this crate's documentation, which is out of distribution for the models
  (CE above 5 nats), so the sizes say little about dialogue. The documentation also
  quotes the special tokens, so a few targets fall in "Lain turns" and the gate reports
  the `lain_turns` basis; the gate value on this text (−83% to −97%, pass) follows from
  the FFN effect above and is not training's G-QAT result.
