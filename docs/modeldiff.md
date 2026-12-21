# Model diff (`tachibana::modeldiff`)

"What changed between these two exports." A base export is compared with any number of
others, one pair each.

It is the `model_diff` operation ([mcp.md](mcp.md)): a job op of the CLI, the MCP server
and the TUI's lab view.

```bash
tachibana model_diff --spec '{"base": "exports/step-1000", "others": ["exports/step-2000"]}' \
  --probe-dataset '{"kind": "builtin"}' --json
```

- **`spec`** is the `DiffSpec` below. `spec.base` and `spec.others` are export directories
  or model IDs of the models root (the op turns an ID into its directory).
- **`probe_dataset`** (optional) is one dataset of the eval suite (`DatasetSpec`,
  [eval-suite.md](eval-suite.md)): it is tokenized by the op and becomes
  `spec.behaviour.docs`, so the behaviour probe can be given as text. Without it the probe
  documents are token IDs in `spec.behaviour.docs`, or there is no behaviour part.
- **`out_dir`** (optional): `<out_dir>/<job_id>/result.json`. Nothing is written without it.
- The result carries the `DiffReport` under `report`.

The op and the library are the same code:

```rust
use tachibana::modeldiff::{self, BehaviourSpec, DiffSpec};
let mut spec = DiffSpec::new("exports/step-1000", vec!["exports/step-2000".into()]);
spec.behaviour = Some(BehaviourSpec::new(modeldiff::probe_docs_from(&dataset)));   // optional
let report = modeldiff::run(&spec, &cancel, &mut |progress| {})?;                   // None = cancelled
```

`DiffSpec` (serde): `base`, `others`, `weights` (default on), `quant` (default on),
`behaviour` (optional), `top` (length of the ranked list, default 20). The report schema is
`lain-eval/modeldiff/v1`; `DiffReport::to_json` / `to_markdown` render it.

## What a pair reports

| Part | Source | Content |
|---|---|---|
| `config`, `meta` | both `config.json` | every `model_config` field that differs; every other top-level field that differs (`tensor_keys` excluded) |
| `structure` | both safetensors headers | tensors only one side has, tensors whose shape changed, the count comparable |
| `tensors[].a / b / delta` | FP32 file contents | per comparable tensor (all of them, 1-D parameters included): mean, std, min, max, L2 of each side; for the delta L2, relative L2 `‖b−a‖/‖a‖`, cosine, largest and mean absolute change, number of elements whose bits differ |
| `tensors[].n64` | the engine's dequantized N64 weight set | the same statistics on the weights that actually run in N64-QAT mode, the share of each quantization level on each side, how many weights changed level, how many group scales moved (relative change above 1e-6) and by how much |
| `groups` | roll-up | per `embedding`, `layers.N`, `global`, `final_norm`, `head`: parameters, relative L2, cosine, levels changed |
| `ranked` | roll-up | comparable tensors by relative L2 change, largest first |
| `quant` | roll-up | quantized tensors and weights, levels changed (count and %), scales moved, tensors whose two sides use different quantizers |
| `behaviour` | both models run on a probe set | mean KL(A‖B) and KL(B‖A) of the next-token distributions, largest KL, same-argmax rate, mean KL per position, the most divergent documents, and the residual stream distance site by site |

`identical` is true only when the configs are equal, both sides have the same tensors, and
every weight is bit-identical.

### The quantization grid

Levels and scales are recovered from the FP32 weights and the dequantized set the engine
built (`modeldiff::quant_levels`), for every quantizer in
`crates/tachibana-core/src/quant.rs`: Q4 (levels −8…7, scale
max-abs/7 per group), Pareto4 (±1, ±3), and ternary by group, row, column or head (−1, 0,
+1). A unit test checks that level × scale gives back the dequantized weights for each.
Levels are compared only where both exports quantize the tensor the same way; otherwise the
tensor is counted under `quantizer_mismatch` and only the dequantized statistics are given.

Two properties worth knowing when reading the numbers, both asserted in `tests/modeldiff.rs`:
a tensor scaled by a constant keeps every level on a max-abs or absmean grid (all scales
move, no level changes), and sign flips keep every ternary scale (levels change, no scale
moves).

### Behaviour

`BehaviourSpec`: `docs` (token-id documents; `probe_docs_from(&Dataset)` converts a loaded
eval dataset, `synthetic_probe(vocab, docs, len, seed)` makes pseudo-random ones for when no
text is at hand), `quant` (`n64` default, or `fp32`), `top_k` (MoE experts for both sides),
`max_tokens` per document (default 256, also capped by both `seq_len`s), `diverge_threshold`
(default 0.01), `worst_docs`.

The residual part uses the engine probes ([engine-probes.md](engine-probes.md); see also
[mechinterp.md](mechinterp.md)): `embed`, `resid_post.L`
for every layer both models have, and `final_norm`, captured on both models at every
position. Per site it reports the mean relative distance and cosine, and
`first_divergent` names the first site past the threshold: the layer where the two
checkpoints start to disagree. Synthetic documents are far off the training distribution;
they show whether and where two models differ, not which is better.

### Models that differ in structure, or do not load

- Different configs: tensors are matched by name. Unmatched and reshaped ones are listed
  under `structure`; the rest are compared.
- Different vocabularies: the behavioural part is skipped with a note.
- Different widths: KL and agreement still run; the residual part is skipped with a note.
- A model the engine refuses (`load_error` on its `ModelRef`): config, structure and FP32
  statistics still run; the N64 set and behaviour are skipped with a note.
- Relative L2 is kept finite so the report is always valid JSON: 0 when both tensors are
  zero, 1 when only the base is.

## Memory

The diff reads and loads its exports itself, not through the ops layer's model cache: what
it holds is its own copy, beside any copy of the same model a caller has loaded.

- `DiffSpec::loads_models()` says whether `run` loads the exports as models: for the N64
  weight set (`quant`, on by default) and for `behaviour`. With both off only the weight
  files are read.
- `modeldiff::export_cost(dir, &spec, shared)` is what `run` keeps for one export
  (`ExportCost`: the weight file as read, its loaded model, the file once more while the
  loader reads it, the probe's session and captures, the tensor being compared), and
  `modeldiff::cost(&spec, &loaded)` what a whole run keeps at its peak (`DiffCost`: the
  base for the whole run and the costliest of the others, since they are opened one at a
  time). Both read `config.json`, the safetensors header and the file size; no weight.
- `modeldiff::run_with(&spec, &loaded, ..)` is `run` for a caller that already holds some
  of the exports loaded: `loaded` pairs an export directory with its model, and that export
  is not loaded a second time (the checkpoint watcher hands in the export under test).
  `Export::open_with(dir, with_data, load, loaded)` is the same for one export.

The `model_diff` op reserves `modeldiff::cost` with the memory governor as its job's plan,
not keyed by model directory, so a `model_diff` on a model that is already in the cache is
refused when its own copy does not fit ([resources-policy.md](resources-policy.md)).

## Tests

`tests/modeldiff.rs` (9) and two unit tests in the module: a model against itself is all
zeros with 100 % agreement on all twelve tiny fixtures, which between them use every weight
quantizer; a doubled tensor is ranked first with relative L2 exactly 1 and the residual
stream splitting at that layer; sign flips are counted as level changes; two architectures
(tiny, and two real exports when the default models root exists) give a structural report;
a refused export still gets config and weights; several exports against one base, cancel,
and serde round trips.
