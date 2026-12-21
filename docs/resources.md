# Memory governor (`tachibana::resources`)

There is no limit on how many models are loaded or run in parallel. Before anything is
loaded, opened or queued, the caller asks the governor whether the bytes it needs fit in what
the machine can give without swapping. The governor answers `ok`, `warn` or `refuse`, with
the numbers, one paragraph of explanation, and the ways to override.

## Using it

```rust
use tachibana::resources::{self, Kind, Overrides, Plan, Policy};

let gov = resources::global();                       // real machine, env read once
let est = resources::estimate_model(&model_dir)?;    // config.json + safetensors header only
let ses = resources::estimate_session(&cfg, ctx_cap);
let plan = Plan::new("arena: 6 models")
    .model(&est)                                     // keyed by directory: shared models count once
    .load_buffer(&est)                               // transient: the file is in memory while loading
    .sessions("side", &ses, 6)
    .threads(6);

let adm = gov.admit(&plan, &Overrides::none().with_invocation(request.mem_guard));
match adm.into_result() {
    Ok((verdict, reservations)) => { /* show verdict.message() if it is a warning; keep
                                        `reservations` alive while the memory is in use and
                                        call mark_resident() once it is really allocated */ }
    Err(verdict) => return Err(verdict),             // Refuse: serialise it for the caller
}
```

- `preflight` only checks. `admit` checks and books every item in one step, so two callers
  cannot both be told the same memory is free. A refusal books nothing.
- A `Reservation` releases its bytes when dropped. Items with the same kind and `key` share
  one entry: it is counted once and lives until the last holder drops it.
- A reservation starts as *pending* (the OS does not show it as used yet) and counts against
  what is available. `mark_resident()` says the memory is now allocated, so the OS number
  already includes it and it stops being counted twice. Never marking is the safe side.
- `status()` gives the system numbers, reservations by kind, the release credit, and the
  policy at each scope.
- Every item has a `Kind`, and `status().by_kind` (the `resources` op) adds them up under
  its name:

  | Kind | Name | Booked for |
  |---|---|---|
  | `Model` | `model` | a loaded model: keyed by its directory in the model cache; not keyed for a copy `model_diff` or the checkpoint watcher loads itself |
  | `Session` | `session` | a KV cache with its logits and sampler buffers |
  | `Worker` | `worker` | a plan's worker threads (the per-worker overhead) |
  | `WhatIf` | `what_if` | the extra weight set of a what-if requantization |
  | `Capture` | `capture` | activations an op keeps: the probe captures of a behavioural diff, the traces of `trace_lens` / `trace_dla` / `trace_attn` / `trace_patch` / `trace_flow` and `tuned_lens`, the buffered rows, write buffers and covariance accumulators of `latent_capture` (`guard::capture_plan`) |
  | `Adapter` | `adapter` | a loaded Cart-LoRA adapter (an LNLR image or a LoRA state dict), keyed by its file's canonical path |
  | `Job` | `job` | a job as a whole, for callers that book one number |
  | `Other` | `other` | buffers: the file while a model or an adapter loads, a weight file kept as read |
- `mark_release()` / `credit_released(mark, bytes)` tell the governor that really allocated
  memory was just freed (see "Release credit"). `Reservation::fitted()` says whether a
  reservation was admitted by a check that said it fits.
- All request / response types are serde types (`Plan`, `Verdict`, `Assessment`, `Status`,
  `SystemInfo`, `Policy`, the estimates).

## The check

```
needed   = (new plan items + threads x worker overhead) x safety factor
fits     = needed + reserved-but-pending + headroom <= available + release credit
```

| Policy | Fits | Does not fit | Available unknown |
|---|---|---|---|
| `enforce` (default) | ok | **refuse** | warn |
| `warn` | ok | warn | warn |
| `off` | ok | ok | ok |

- Headroom: the larger of 2 GiB and 10 % of RAM, or `TACHIBANA_MEM_HEADROOM_MB`, or, where
  that variable is unset, the setting `memory.headroom_mb` of a run that reads settings.
- Safety factor on estimates: 1.10, or `TACHIBANA_MEM_SAFETY`, or, where that variable is
  unset, the setting `memory.safety`.
- Per-worker overhead: 4 MiB.
- Counts are never limited, only bytes. More worker threads than cores, swap already in use
  and OS memory pressure are reported in `advice` and never change the verdict.
- When the OS does not report available memory the verdict is a warning that says so; only
  `off` silences it.

## Release credit

The OS number shows freed memory only at its next sample (`probe_ttl_ms`, and the OS's own
lag). A caller that frees memory the governor had booked as resident says so:

```rust
let mark = gov.mark_release();          // the OS number, sampled before anything is freed
drop(model);                            // the last holder: the memory is freed now
gov.credit_released(mark, resident_bytes);
```

The bytes then count as available. The credit ends, whichever comes first:

- when the OS number has risen by that much above `mark` (the OS caught up; a rise is
  taken off the credit as it is seen, and a fall lowers the level it is measured from);
- when that many bytes of new reservations have become resident (`mark_resident`): an
  allocation made on the credit takes its place;
- `credit_ttl_ms` (`GovernorConfig`, default 5000; 0 disables credit) after the last release.

Nothing is credited while the OS does not report available memory. Credit only bytes whose
reservation was admitted as fitting (`Reservation::fitted()`): memory forced past the
guard may be in swap, and freeing it frees no RAM. `Status::released_credit_bytes` and
`Assessment::released_credit_bytes` show it.

## Overriding

The most specific scope that is set wins:

| Scope | How | Lasts |
|---|---|---|
| invocation | `Overrides::invocation`, the request field `mem_guard` (`--mem-guard` on the CLI) | one call |
| batch job | `Overrides::job`, `mem_guard` in the job spec | everything the job starts |
| session | a `SessionScope` from `Governor::session(label)`, passed in `Overrides::session` | while the handle lives (MCP connection, chat session, TUI run) |
| process | `Governor::set_process_policy` | until exit |
| environment | `TACHIBANA_MEM_GUARD=off\|warn\|enforce`, read when the governor is created | the whole process; `off` disables the guard completely |
| settings profile | `memory.policy` in the profile a run was started with (`--profile NAME`) | the whole run; only a run that reads settings ([settings.md](settings.md)) |
| saved settings | `memory.policy` in the settings file a run reads (the TUI by default; a headless run with `--settings`) | the same |
| default | `enforce` | |

A more specific scope can also turn the guard back on (`enforce` for one call under
`TACHIBANA_MEM_GUARD=off`). A session handle with no policy set defers to the next scope.

## What is measured

**Available memory.**
- macOS (`vm_stat`, `sysctl`): `free + purgeable + min(file-backed, inactive + speculative)`.
  Free and purgeable pages cost nothing. File-backed pages on the inactive and speculative
  lists can be dropped and read again. The rest of the inactive list is anonymous memory;
  reusing it means compressing or swapping it, which is the thrashing the guard is for, so
  it is not counted. `vm_stat` reports the file-backed total rather than its split by list,
  hence the `min`. If the file-backed line is missing the whole inactive list is counted
  and `available_basis` says so.
- Linux: `MemAvailable` from `/proc/meminfo`.
- Anything the OS does not report is `None`.

**A model** (`estimate_model`, or `estimate_config` before an export exists): the FP32
weight set plus the dequantized N64-QAT copy of every tensor that gets one (embedding,
attention, FFN / experts, anchor, shared expert; the router only with `router_qat_q4`; none
where the bit width is not 4 or 2). While loading, the file is also in memory
(`peak_load_bytes`, `Plan::load_buffer`).

| Model | Estimate (resident) | Measured RSS growth |
|---|---:|---:|
| A10-R2C-k4-MoE | 128 MiB | 193 MiB (first load: includes the 64 MiB file buffer, estimated peak 192 MiB) |
| A10-R2F-8L-Wide1600 | 125 MiB | 126 MiB |
| A10-R2F-BF8-ScaleFree | 128 MiB | 128 MiB |
| A10-R2F-NoAnchor-1408 | 128 MiB | 128 MiB |

The byte counts of both weight sets match the loaded models exactly (`tests/resources.rs`).

**A session** (`estimate_session`): K and V in FP32 for every layer and KV head at the
context cap (the engine stores every position; beyond `seq_len` the vectors grow by
doubling, and the estimate covers the allocation), plus logits, sampler buffers and
per-step temporaries. For the 10-layer MQA models that is 5 KiB per position: 2.5 MiB at
512, 20 MiB at 4096.

**Wave 1 mechanistic interpretability operations:**

- **`tuned_lens`**: reserves the cached model (`model`), one KV session (`session`), and
  session-scoped activation captures (`capture`) sized before stepping for its active mode
  (`diagnose`, `fit_and_eval` training and eval passes, or `depth_projection`); all
  reservations release when the call returns.
- **`prefix_splice_eval`**: reserves the cached model (`model`) and two session budgets
  (`session`) covering the immutable warm prefix checkpoint plus the active Copy-on-Write
  trial arm. Because forked arms share Copy-on-Write KV pages with the parent prefix
  checkpoint, only newly allocated suffix and continuation KV pages count per arm; parent
  prefix KV pages are never duplicated across arms.
- **`static_xray`**: with `path` (a local GGUF or safetensors file), streams weight
  tensors via local file seeks with no resident model weight set and no KV session booked;
  with `model`, uses the cached model (`model`) with no KV session.
- **`steer_guard`**: holds only small in-memory guard, lease, and relief-valve state plus
  its `flock`-serialized hash-chained JSONL audit log on disk, booking no model, session,
  or capture memory.

**`model_diff` and the checkpoint watcher.** Both read and load exports themselves, outside
the model cache, so what they hold is counted on its own (`modeldiff::cost`,
`watch::export_cost`; nothing but `config.json`, the safetensors header and the file size
is read):

| Holder | Part | Bytes |
|---|---|---|
| `model_diff`, per export open (the base, and one of the others at a time) | the weight file as read (`weights`) | file size |
| | its own loaded model (`quant` or `behaviour`) | both weight sets |
| | the file once more while the engine's loader reads it | file size |
| | one tensor being compared: decoded to `f32`, with its quantization levels | 6 bytes per element of the largest tensor |
| | with `behaviour`: a session at the model's context length, and the probe's captures | as a session; 8 bytes x (layers + 2) x width |
| watcher, per export | the loaded export | both weight sets |
| | the file while the loader reads it | file size |
| | sessions: one for `verify` / `chat_gates`, one per `suite` worker | as sessions |
| | `diff` step: the reference as `model_diff` holds it; of the export under test only the file (the diff uses the watcher's loaded model) | as above |

The two loader buffers of a diff are not alive at the same time, but both are counted:
freed pages stay in the process's resident set until the operating system takes them back.

Measured on the real models (64 MiB files, 128 MiB resident each; release build, macOS,
`/usr/bin/time -l`, each run a process of its own; growth over a call that loads nothing).
*Booked* is the plan's items plus its workers; *need* is booked x the safety factor 1.10,
which is what the check compares with the machine. *RSS* is the peak resident set; it also
counts pages the allocator has freed and the operating system has not taken back.
*Footprint* is macOS's peak of what cannot be given back without swapping; it reads low
when freed blocks are used again, so it is a lower bound.

| Run | Booked | Need | Peak RSS | Peak footprint |
|---|---:|---:|---:|---:|
| `model_diff`, one pair, weights and N64 weight set (the default) | 574 MiB | 632 MiB | 570 MiB | 449 MiB |
| the same with a behavioural probe | 580 MiB | 638 MiB | 570 MiB | 448 MiB |
| `model_diff`, one pair, weights only (`quant` off) | 172 MiB | 189 MiB | 171 MiB | 169 MiB |
| `model_diff`, one pair, structure only | 132 MiB | 145 MiB | 129 MiB | 64 MiB |
| watcher, one export, `verify` | 198 MiB | 218 MiB | 197 MiB | 195 MiB |
| watcher, one step: a new export through `verify`, `suite` (4 threads), `regression` and `diff` against the previous export | 604 MiB | 664 MiB | 511 MiB | 379 MiB |
| `model_diff`, three others one after the other, with a probe | 581 MiB | 639 MiB | 889 MiB | 449 MiB |
| watcher, baseline and then one export in one process, `verify` | 198 MiB | 218 MiB | 352 MiB | 196 MiB |
| watcher, four exports in one process, all four steps | 604 MiB | 665 MiB | 785 MiB | 271 MiB |

- One `model_diff` pair and one watcher step: the peak resident set is within the booked
  bytes (0.85 to 1.00 of them). It is close: a test-profile build of the same code measured
  576 MiB against 574 MiB booked and 201 MiB against 198 MiB, inside the need. What is not
  itemised is the process's own working set (the report, the tokenizer); the per-worker
  overhead and the safety factor are there for it.
- With several others, or after several exports in one process, the resident set is above
  the booked bytes, and above the need, by copies that have already been dropped. Nothing
  is booked for memory that has been freed. The structure-only row shows the effect on its
  own: two 64 MiB files are read one after the other and never held together, and the
  resident set peaks at 129 MiB where the footprint peaks at 64 MiB.
- Before these plans the same runs were booked as follows (same binary kind, same
  method): `model_diff` 322 MiB, 255 MiB of it keyed by model directory and so nothing
  when the models were cached, against a measured 658 MiB; the watcher a flat 384 MiB
  against a measured 812 MiB with a `diff` step, where the export under test was loaded
  twice (by the watcher, and again by the diff) beside the reference. Since then the diff
  keeps each weight file instead of the file and a second `f32` copy of every tensor, the
  watcher hands its loaded model to the diff, and it hashes files through a small buffer.

## Tests

`cargo test --test resources` uses an injected probe (`FixedProbe`) for everything except
`the_real_probe_runs`, `estimates_match_the_real_models` and
`measured_peak_rss_of_model_diff_and_a_watcher_step_is_within_the_plans_need` (skipped
without the default models root; the last one also needs `/usr/bin/time`, and runs the
built binary). `the_env_switch_is_honoured` is the only test that sets
`TACHIBANA_MEM_GUARD`. The second half of the file runs the ops layer over a fake machine
and the fixture root: what `model_diff` and the watcher reserve, the kinds `resources`
shows, the adapter in a call's preflight plan, the captures the trace ops and
`latent_capture` reserve, a cancel that lands during admission, and the warning sink.
