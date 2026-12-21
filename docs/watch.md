# Checkpoint watcher (`tachibana::watch`)

A gate verdict on every new export during a training run, hands-off.

It is the `watch` operation ([mcp.md](mcp.md)): a job op of the CLI, the MCP server and
the TUI's lab view.

```bash
tachibana watch --spec "$(cat watch.json)" --json      # the spec below; runs until cancelled, or once with "once": true
tachibana watch --summarize runs/a10/watch/index.jsonl --json   # the trends of a ledger; loads no model
```

- **`spec`** is the `WatchSpec` below; the result carries the `WatchReport` under `report`.
- **`summarize`** (a ledger path) instead of `spec`: the ledger's trends
  (`watch::summarize`), without watching anything.
- Over MCP the call returns a job status at once; `job_status` shows the watcher's
  progress (`waiting for memory` while an export is held back) and `job_cancel` stops it.
- The watcher writes its ledger and artifacts where the spec says (`ledger`,
  `artifacts_dir`); the op takes no `out_dir`.

The op and the library are the same code:

```rust
use tachibana::watch::{self, WatchSpec};
let spec: WatchSpec = serde_json::from_str(include_str!("watch.json"))?;
let report = watch::run(&spec, &cancel, &mut |progress| {})?;
```

Exports must arrive as model directories (`config.json` + `model.safetensors`, as
`export_to_safetensors.py` writes them); the tool cannot read `.pt` checkpoints.

## Spec

```json
{
  "dirs": ["runs/a10/exports"],
  "ledger": "runs/a10/watch/index.jsonl",
  "settle_ms": 2000,
  "poll_ms": 5000,
  "once": false,
  "baseline": "exports/known-good",
  "tokenizer": "tokenizers/lain16k.tok",
  "data_base": ".",
  "steps": [
    {"kind": "verify"},
    {"kind": "suite", "spec": {"datasets": [{"kind": "shards", "dir": "shards", "windows": 64}]}, "max_ce": 3.4},
    {"kind": "regression", "against": "previous", "threshold": 0.01},
    {"kind": "chat_gates", "spec": {"source": {"kind": "jsonl", "path": "lain_val.jsonl"}}},
    {"kind": "diff", "against": "previous", "synthetic_docs": 4}
  ]
}
```

| Field | Meaning |
|---|---|
| `dirs` | Each is an export itself or a parent whose immediate subdirectories are exports. |
| `ledger` | The JSONL ledger, one record per export. |
| `artifacts_dir` | Per-export artifacts; default: the ledger path with extension `artifacts`. |
| `settle_ms` | An export is ready when its files and its directory have not changed for this long (default 2000). |
| `poll_ms` | Polling interval (default 5000). There is no filesystem-event dependency. |
| `once` | Process what is ready now and return. |
| `force` | Run exports again even when the ledger has them (once per run). |
| `max_exports` | Stop after this many exports processed in this run. |
| `baseline` | A known-good export, evaluated first when the ledger does not have it. |
| `tokenizer` | LNKT tokenizer, for text datasets and the chat gates. |
| `data_base` | Base directory for relative dataset paths. |

Paths may start with `~/`.

## When an export is picked up

`watch::readiness(dir, settle, now)` returns `Ready` only when all of these hold, and
otherwise `Pending(reason)`:

1. `config.json` exists, parses, and has a `model_config` object;
2. `model.safetensors` exists and its header parses;
3. the file is exactly as long as its header implies (8 + header length + the largest
   `data_offsets` end), neither shorter nor longer;
4. nothing changed within the settle interval: neither file's modification time nor the
   export directory's own modification or creation time. The directory counts because file
   times survive `cp -p`, `rsync -a` and macOS file copies, so a copy that landed a second
   ago can carry week-old file times; creating or renaming a file in the directory moves
   the directory's time. A writer that streams into an existing file for longer than the
   settle interval without touching it is still caught by rule 3.

A half-written export is therefore never evaluated; it is listed under `pending` and looked
at again on the next poll. Ready exports are processed in arrival order: the directory's
creation time where the filesystem records one (file modification times survive `cp -p` and
`rsync -a`, so they say when the weights were written, not when they arrived), then by path.

## Gate steps

Each step returns `pass`, `fail`, `skipped` or `error`, a message, numbers, and the artifact
it wrote. An export's status is `error` if any step errored, else `fail` if any failed.

| `kind` | What it does | Fails when | Skipped when |
|---|---|---|---|
| `verify` | The export's own `golden_check.json`: fp32, qat_sim, fp32_k2 / fp32_k4 when present, at `mae_tol` 1e-4 / `max_tol` 1e-3 (the comparison of `tests/parity.rs`). | a variant is outside tolerance, or the file is missing and `required` | no golden file |
| `suite` | Eval suite v2 (`eval::suite`) on the spec's datasets, per-document sums kept. Numbers: `ce/<dataset>/<variant>`, `acc1/…`, `qat_delta_pct/<dataset>`, and the headline `ce`. | a QAT gate fails (unless `require_qat_gate: false`), or the headline CE exceeds `max_ce` | |
| `regression` | This export's suite report against the reference's (`eval::compare`, paired bootstrap over documents). `against`: `previous` (default) or `baseline`. | a row's CE rose by more than `threshold` nats with its interval above zero | no reference, or no suite report on either side |
| `chat_gates` | `chat::gates` rollouts: tag syntax, mood-first, slop, loops, role tokens, cap hits, leaked tags. | a judged gate fails | no tokenizer, or its vocabulary differs from the model's |
| `diff` | `modeldiff` of the reference against this export; `behaviour` (probe documents) or `synthetic_docs`. | `max_levels_changed_pct` or `max_kl` is exceeded | no reference, or it is no longer on disk |

The headline CE is the suite row for `headline.dataset` (default: the first dataset) and
`headline.variant` (default `N64-QAT`).

The steps are implementations of a small trait, so a caller can add its own:

```rust
pub trait GateStep {
    fn name(&self) -> String;
    fn run(&self, cx: &mut StepCx<'_>) -> Option<StepResult>;   // None = cancelled
}
watch::run_with(&spec, &[Box::new(MyGate)], &cancel, &mut |_| {})?;
```

`StepCx` gives a step the registry entry, the loaded model, this export's artifact
directory, the previous and baseline records, the tokenizer, a dataset cache, the cancel
flag and a progress callback. `verify` runs `golden::check`, the routine the `verify`
op uses, at the step's own tolerances.

## The ledger

One JSON line per export, schema `lain-eval/watch-record/v1`:

```json
{"schema": "lain-eval/watch-record/v1", "key": "<dir>#<weights sha[..16]><config sha[..8]>",
 "id": "step-2000", "model_id": "A10-R2C-k4-MoE", "dir": "…", "role": "export", "seq": 7,
 "weights_sha256": "…", "weights_bytes": 67034592, "config_sha256": "…", "seen_utc": "…",
 "status": "pass", "steps": [{"step": "suite", "status": "pass", "message": "…", "numbers": {…}, "artifact": "…"}],
 "metrics": {"ce": 3.31, "ce/val/N64-QAT": 3.31, "regression/max_delta": -0.004},
 "previous": "<key>", "artifacts": "…/0007-step-2000", "seconds": 41.2, "tool": "tachibana 0.1.0"}
```

- **The ledger is the state.** An export whose key is in it is not run again unless
  `force` is set, so the watcher can be stopped and restarted freely. The key is the
  directory plus hashes of the weights and the config: new weights written into the same
  directory are a new export.
- `id` is the directory name (unique among siblings); `model_id` is the ID in
  `config.json`, which successive exports of one run usually share.
- An export the engine refuses is recorded once with status `error`, not retried every poll.
- Every file, the ledger included, is written to a temporary file and renamed into place.
  The ledger is rewritten whole on each append. A line that does not parse (a torn write)
  is skipped on read, counted in `bad_ledger_lines`, and dropped by the next append.
- A run cancelled in the middle of an export writes no record for it; artifacts left on
  disk without a ledger line do not count as done.

Artifacts per export, under `<artifacts_dir>/<seq>-<id>/`: `record.json`, and whichever of
`verify.json`, `suite.json`, `suite.md`, `regression.json`, `gates.json`, `diff.json` its
steps wrote.

## Report and trends

`watch::run` returns a `WatchReport` (`lain-eval/watch/v1`): the records written by this
run, how many ready exports the ledger already had, what is pending and why, bad ledger
lines, polls, whether it was cancelled, and `trends`.

`watch::trends(&records)` / `watch::summarize(ledger)` give, over the latest record of each
export in arrival order: counts, the exports that failed, errored or regressed, and per
metric a series with the best and last value and the exports that were worse than the one
before. Accuracy, tag-syntax, mood-first and agreement metrics are higher-is-better;
everything else is lower-is-better.

## Memory

The watcher loads exports itself, one at a time, not through the ops layer's model cache.

- `watch::export_cost(&steps, dir, &references)` is what it holds while it runs its steps
  on one export (`WatchCost`: the loaded export, its file while the loader reads it, one
  session for `verify` and `chat_gates` or one per `suite` worker, and for a `diff` step
  the reference as `modeldiff` reads and loads it plus the file of the export under test,
  whose loaded model the watcher hands in). `watch::cost(&spec)` is the same for the
  costliest export in the watched directories now: a preview. `watch::step_threads(&steps)`
  is the worker threads the steps run at most (the `suite` step's; 1 otherwise).
- `watch::run_admitted(&spec, &cancel, &mut progress, &mut admit)` is `run` with a question
  before each export is loaded: `admit` (`watch::Admit`, a `FnMut(&WatchCost) ->
  Result<Box<dyn Any>>`) is given what the watcher will hold for that export, against the
  reference its `diff` step will really use. `Ok(hold)` lets it go ahead, and `hold` is
  dropped when the export's steps have ended; `Err` leaves the export unloaded. A refused
  baseline, or any refused export of a `once` run, ends the run with that error; otherwise
  the export is listed under `pending` with the reason and asked for again at the next
  poll, and the exports after it wait too.

The `watch` op is `run_admitted` with the memory governor as `admit`: the job's own plan
is its threads, and each export is reserved when it is about to be loaded and released when
its steps end ([resources-policy.md](resources-policy.md)). `resources_preflight` on
`watch` shows `watch::cost`. On single-GPU or unified-memory hosts shared with external
inference servers, pair watch pipelines with `gpu_guard_status`
([glassbox-providers.md](glassbox-providers.md)); for deeper mechanistic inspection of a
regressing export, see [mechinterp.md](mechinterp.md).

## Tests

`tests/watch.rs` (7), on the tiny fixture models staged into a temp directory: readiness
refuses a missing, torn, truncated or over-long export and honours the settle interval, including for a copy that keeps week-old file times; a
complete export is evaluated once; a second is compared with the first; a deliberately
worse one fails the regression step and shows in the trends; a rerun does nothing; a torn
ledger line and an interrupted evaluation are survived; changed weights in the same
directory are a new export; `force` reruns; cancel records nothing; the polling loop picks
up an export that appears while it runs; baseline, `verify`, `chat_gates`, thresholds,
unsupported exports, and a caller-supplied gate.
