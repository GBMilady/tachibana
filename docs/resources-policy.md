# Memory guard policy: no caps, one brake

Nothing in the operations layer limits how many models are loaded, how many jobs run, or
how many chat sessions and RL environments are open. The only brake is the memory governor
(`resources::Governor`, [resources.md](resources.md)): before a model is loaded, a session
is opened or a job starts, the governor is asked whether the memory it needs is there
without swapping. If it is not, the action is refused with the numbers and the ways to go
ahead anyway. The check can be overridden for one call, for one batch job, for one session,
until the process exits, by an environment variable, or in the saved settings and their
profiles.

CPU is never a reason to refuse. When more worker threads are active than the machine has
cores, results say `oversubscribed: true` and `bench` says `contended: true`; nothing is
held back. Use `bench {exclusive: true}` to make a benchmark wait for a quiet machine.

## What is checked, and when

| Action | Plan handed to `Governor::admit` | Held until |
|---|---|---|
| Model load (`Ctx::load`) | resident weights (both weight sets), keyed by the model directory, plus the load buffer (the file) | the model leaves the cache; the buffer until the load ends |
| Session (generate, compare, score, verify, the tracing / steering / latent ops) | one KV cache per session at the model's context length | the call returns |
| Activation captures (`trace_lens`, `trace_dla`, `trace_attn`, `trace_patch`, `trace_flow`, `tuned_lens`, `latent_capture`) | what the op keeps while it runs, kind `capture`, sized from the spec before a token is stepped: one trace per stepped position at the captured sites (`trace_patch`: both runs and their difference; `trace_attn` with `include_patterns`: also the copy the report returns; `tuned_lens`: session-scoped activations for `diagnose`, `fit_and_eval`, or `depth_projection`); for `latent_capture` the rows its workers hold ahead of the writer, a megabyte of write buffer per site and the covariance accumulators (`CaptureSpec::estimate_bytes` without the sessions). Asked for inside the op, after its model and sessions | the call returns, or the job ends |
| Warm-prefix splicing (`prefix_splice_eval`) | the cached model plus two KV sessions covering the immutable warm prefix checkpoint and the active Copy-on-Write trial arm; forked arms share parent CoW KV pages so only newly allocated suffix/generation pages count per arm (parent prefix KV is never duplicated) | the call returns |
| Static weight X-Ray (`static_xray`) | with `path` (local GGUF or safetensors): streamed via local file seeks with no resident model weight set or session booked; with `model`: the cached model (`model`) and no session | the call returns (or model cache eviction for `model`) |
| Steering guard (`steer_guard`) | lightweight in-memory lease/relief-valve state and append-only audit log on disk; no model, session, or capture reservation | process lifetime |
| Adapter load (`adapter_load`, or an `adapter` argument naming a file that is not loaded yet) | the adapter, kind `adapter`, keyed by the file's canonical path, at eight times the file (its size before it is parsed), plus the file as a load buffer. Once loaded the entry is set to the bytes the dequantized matrices hold and the buffer is released | `adapter_unload` (an adapter a chat session or a running op holds stays) |
| Chat session (`chat_open`, `chat_load`) | one KV cache at the session's context cap | `chat_close` |
| Context cap raised (`chat_edit {op: "set_config", args: {ctx_cap}}`) | the extra bytes of the KV cache at the new cap; the session's one reservation then grows to the new size | `chat_close`; a lowered cap gives the difference back at once |
| RL environment (`rl_env_open`) | one session for the policy and one per judge | `rl_env_close` |
| Job (every op of kind *job*) | every model its arguments name (keyed), one session per model and worker thread, the worker threads | the job ends, is cancelled or panics |
| What-if requantization | one extra weight set per model (kind `what_if`) | the job ends |
| Model diff (`model_diff`) | the job's plan, not keyed: the base and the costliest of the others (they are opened one at a time), each as the diff holds it: the weight file as read, its own loaded copy of the model (when `quant` or `behaviour` is on; `quant` is by default), the file once more while the loader reads it; a session and its captures (kind `capture`) per side with `behaviour`; one thread | the job ends |
| Checkpoint watcher (`watch`) | the job's plan is its threads (the `suite` step's). Each export is asked for when it is about to be loaded, not keyed: its own loaded copy, the file while it is loaded, a session per suite worker, and for a `diff` step the reference as the diff reads and loads it plus the file of the export under test | the export's steps end |
| TUI views | a model load goes through `Ctx::load_with`, like any other: resident weights keyed by the model directory, plus the load buffer. A refused load first drops the models the views no longer use and asks again | the views let go of the model and it leaves the cache |
| TUI playground or arena run | one KV cache per pane at the model's context length | the run has ended (finished, stopped, superseded, or its view left) |
| TUI chat view | one KV cache at the view's context cap, from the first turn; a cap change resizes it as `chat_edit` does | the chat view is left, another model is selected, a new conversation or boot is started, or the TUI quits |
| TUI lab view | whatever the op it runs reserves: the lab calls ops, so its runs are the rows above | as for the op |

- `admit` checks and reserves in one step, so two callers are never both told the same
  memory is free. The plan is made from `config.json` and the safetensors header, before
  the weights are read.
- A model is counted once however many jobs, sessions and callers share it: its
  reservation is keyed by the model directory, and the cache holds one.
- Inside a job, the job's own reservation covers its sessions and workers; they are not
  counted a second time. Model loads inside a job still pass through the governor (keyed,
  so they add nothing when the job already reserved them).
- `model_diff` and the watcher do not use the model cache: they read and load exports
  themselves. What they hold is therefore reserved without a key, and a model that is also
  in the cache is counted a second time, because it is in memory a second time. A
  `model_diff` on a model that is already loaded is refused when its own copy does not
  fit. Both are sized from `config.json`, the safetensors header and the file size
  (`modeldiff::cost`, `watch::export_cost`).
- A watcher job can be started before the first export exists, and is idle between
  exports, so it holds nothing for exports it is not working on, and the job itself is
  never queued or refused for memory when it is submitted. When an export is ready it
  asks for that export (against the reference its `diff` step will really use). If it is
  refused, a `once` run ends with the refusal (what was evaluated before is in the
  ledger), and so does any run whose baseline is refused; a watcher that keeps running
  leaves the export `pending` with the reason, reports `waiting for memory` as its
  progress, and asks again at the next poll. Exports are evaluated in arrival order, so
  the ones after it wait too. Such an export waits inside its job, not in the job queue:
  it has no place in the queue's submit order. `resources_preflight` on `watch` shows
  what would be asked for the costliest export in the watched directories now.
- Reservations are RAII guards: completion, cancel, an error and a panic all release them.
  A job whose worker panics becomes `failed` with the panic message; what the job manager
  reserved for it, and what the op reserved itself, is back on the books before the next
  waiting job is asked (tested with a job that panics while holding a model, a session, a
  worker and a buffer).
- A chat session's reservation always matches its context cap. Raising the cap is an
  admission like any other, under the overrides in force for the call (`mem_guard`, then
  the chat session's own policy, then the connection's, the process's, the environment's,
  the settings'):
  refused, it leaves the session, its cap and its reservation as they were; under `warn`
  it goes ahead with `resource_warning`. Lowering the cap needs no room and releases at
  once.
- Before a load is refused, cached models that nobody is using (no session, job or caller
  holds them) are evicted, least recently used first, but only when together they hold at
  least the shortfall: a request that cannot fit does not flush the cache. The evicted
  bytes are credited (next section), so the load is asked again at once; if that is still
  refused it is asked a last time after one probe interval (`probe_ttl_ms`). A model in
  use is never evicted. `model_unload` evicts on request; `models_loaded` shows the cache.

## Release credit

The OS "available" number shows freed memory only at its next sample, so on its own the
governor would refuse a load that follows an unload. It therefore keeps a **release
credit**: bytes it knows this process has just freed count as available.

- **What is credited.** The resident weights of a model dropped from the cache
  (`model_unload`, eviction) and the KV cache a chat session had really allocated when it
  is closed (`chat_close`); in both cases only when nobody else holds the memory, and only
  when the reservation had been admitted as fitting. Memory that was forced past the guard
  (`warn`, `off`) may sit in swap, so freeing it is not credited.
- **How long it lasts.** The credit ends, whichever comes first, when the OS number has
  risen by that much above its level at the release (the OS caught up), when that many
  bytes of new reservations have become resident (a model loaded on the credit uses it
  up), or `credit_ttl_ms` (5 s) after the last release.
- **No double counting.** The level the credit is measured against is sampled before the
  memory is freed, so the same bytes are never counted as credit and in the OS number; and
  because a new resident reservation spends the credit, unloading A and loading B does not
  leave room for a third model that does not fit beside B.
- A session's reservation itself is never marked resident: it leaves the books the moment
  the session is closed, credit or not.

`resources` shows the credit in force as `status.released_credit_bytes`; an assessment
that used it carries `released_credit_bytes` and says so in its message.

## Jobs: concurrent, queued only on memory

Every job runs on its own thread. A job starts when its reservation is granted. A job's
state only moves forward: `queued`, then `running`, then one of `done`, `failed`,
`cancelled`, and a finished state is final. A cancel that arrives while the job is being
admitted either cancels it before it starts (its reservation goes back, the operation never
runs) or finds it running; `running` is never reported after `cancelled`.

- If it fits, it starts at once, beside whatever else is running.
- If it does not fit now but would with nothing else pending, it stays `queued` with
  `waiting_on: "memory"`, `waiting_bytes` and `shortfall_bytes` in `job_status`, and starts
  when enough is released. Waiting jobs start in submit order.
- If it could not fit even alone, the submit is refused (over MCP: a tool error; the job is
  listed as `failed` with `resource_refused`).

The CLI runs a job op inline; it is admitted with the same plan, and refused the same way.

Threads: an op that takes `threads` / `workers` and is not given one gets
`cores / running jobs` (at least 1), unless the setting `threads.default` says otherwise
for a run that reads settings: `all` is every core, a number is that many, `auto` is the
rule above ([settings.md](settings.md)). `resources` shows the count in force as
`default_threads`. Results do not depend on the thread count.
`suite {parallel_models: N}` scores N models at once and shares its thread setting among
them (`threads / N`, at least one each). With `spec.threads` given, that is no more than
the job reserved (one session per model and thread, and the workers); left out, the job
reserves for `parallel_models` workers and scores with the context's default thread count.

## A refusal

A refusal is a result, not a crash (the numbers below are an illustration):

```json
{"error": "resource_refused",
 "message": "Memory guard: \"load A10\" (2 items) needs 190.5 MiB new, but only … Refused under policy \"enforce\" (from default); override it to run anyway.",
 "assessment": {"plan": "load A10", "needed_bytes": 199753728, "available_bytes": 104857600,
                "shortfall_bytes": 2242379776, "headroom_bytes": 2147483648,
                "reserved_pending_bytes": 0, "policy": "enforce", "policy_scope": "default",
                "advice": [], "overrides": ["this call only: …", "this batch job: …",
                "this session: …", "until the process exits: …", "always: …"]}}
```

- CLI: exit code 3. With `--json` the object above is printed on stdout; without it the
  message and the overrides go to stderr.
- MCP: a tool error (`isError: true`) whose `structuredContent` is the object above.
- Policy `warn` goes ahead and adds `resource_warning` (the same assessment) to the result;
  the message also goes to the warning sink: one line on stderr, `[mem-guard] <message>`,
  unless a front end that owns the terminal has set its own with
  `guard::set_warning_sink`. The TUI does, for as long as it runs: the warning is shown on
  its status line (what was let through and by how much it is short), where a worker's
  progress line does not replace it, and stderr is given back when the TUI exits. Policy
  `off` does not check (reservations are still kept, so `resources` stays truthful).

`resources` shows the machine probe, every reservation, the policy in force and where it
comes from. `resources_preflight {op, arguments}` says what the governor would answer to a
call, without loading or reserving anything. In a run that reads settings the arguments
are first filled as the call itself would be ([settings.md](settings.md)), so the plan is
the plan of the call that would run. Its plan is `guard::plan_for`, the one a job
is admitted with: every model the arguments name, one session per model and worker thread,
the threads, and every adapter file they name (`adapter`, on the call or on a side;
`adapter_load`'s `path`; `chat_edit {op: "set_adapter"}`), each as its load would ask for
it: the keyed adapter and its load buffer when it is not loaded yet, nothing new when it
is (the plan of a job op is held until the job ends, so it would leave the buffer out; no
job op takes an adapter today). The adapter ops read a model's `config.json` at most, so their `model` adds no model
and no session to the plan. Not in the plan: a model's load buffer (the file while it
loads, which the load asks for and gives back), and what an op asks for itself while it
runs (activation captures, a raised context cap, the exports of a watcher). So a
preflight that says `ok` is not a promise: a load can still be refused for its buffer, or
an op for its captures. In the other direction, the plan adds up at once what a sync op
asks for step by step, each step with the earlier ones already on the books.

## The override scopes

The most specific scope that is set wins, in either direction: an invocation can loosen a
strict session, and it can enforce inside a process that is otherwise `off`
(`Governor::effective_policy`: invocation, job, session, process, environment, settings
profile, saved settings, default `enforce`). There are seven scopes above the default.

| Scope | CLI | MCP |
|---|---|---|
| **Invocation** | `--mem-guard enforce\|warn\|off` after the command: `tachibana generate … --mem-guard off` (or `"mem_guard"` in `call <op> '<json>'`) | `mem_guard` in the tool arguments; every tool has it |
| **Batch job** | the same flag on a job op covers every load, session and worker the job starts; in `call --batch FILE` a `"mem_guard"` beside `"op"` covers that line | `mem_guard` on a job op is stored on the job, applied to everything it starts, and shown by `job_status` |
| **Session** | `--mem-guard P` *before* the command: the whole run (one CLI process is one session; before `mcp` it is the starting policy of the connection) | `resources_policy {scope: "session", policy}` sets the policy of this connection; `chat_open {mem_guard}` / `chat_load {mem_guard}` give a chat session its own policy until `chat_close` (also `resources_policy {scope: "session", session_id, policy}`) |
| **Until the process exits** | `{"op": "resources_policy", "arguments": {"scope": "process", "policy": "off"}}` as a line of `call --batch` | `resources_policy {scope: "process", policy}` |
| **Environment** | `TACHIBANA_MEM_GUARD=enforce\|warn\|off` in the shell profile | the same variable in the server's `env` block in `.mcp.json` |
| **Settings profile** | `--profile NAME` before the command, when the profile sets `memory.policy` | `--profile NAME` in the server's `args` |
| **Saved settings** | `--settings shared\|FILE` before the command, when the file's saved values set `memory.policy` | the same flag in the server's `args` |

`policy` is `enforce`, `warn` or `off`; `clear` (or `null`) removes the override at that
scope. The last three rows are the persistent forms. The environment variable applies to
every run that sees it. The settings apply only to a run that reads them: the TUI reads
its settings file by default, a headless run only when its command line says so
([settings.md](settings.md)). They sit below the environment variable, so a variable set
for one shell still wins over what is saved. `settings_set` refuses `memory.policy` and
names `resources_policy`: the guard has one path for a session and one for a process.

An assessment and `resources` name the scope that holds as `policy_scope` /
`effective_scope`: `invocation`, `job`, `session`, `process`, `environment`, `profile`,
`settings` or `default`. `resources` shows `status.policy.profile` or
`status.policy.settings` only when a profile or the saved settings set the policy, so its
output is unchanged for a run that reads no settings.

`TACHIBANA_MEM_HEADROOM_MB` and `TACHIBANA_MEM_SAFETY` tune the headroom and the safety
factor ([resources.md](resources.md)). The settings `memory.headroom_mb` and
`memory.safety` do the same for a run that reads settings, and apply where the variable is
unset or does not parse.

In the TUI the policy row of the Settings tab (Memory guard, Policy) is the saved value;
the memory dialog's choices and `Ctrl-G` are the session and process scopes above it and
are never saved ([tui.md](tui.md#the-memory-guard)).

### Where scopes coincide

- A one-shot CLI call is an invocation, a session and a process at once: `--mem-guard off`
  before or after the command, `TACHIBANA_MEM_GUARD=off`, or a profile that sets
  `memory.policy` to `off`, all let it run. They differ
  only in what is reported as `policy_scope`, and in `call --batch`, where the process
  outlives one line.
- Over stdio one MCP connection is one server process, so the session scope and the
  process scope cover the same calls. They are still kept apart: the session policy
  belongs to the connection's `SessionScope`, the process policy to the governor, and a
  session policy that is set wins over the process policy.
- A job's `mem_guard` is the *job* scope for everything inside the job, not an invocation:
  the job outlives the call that submitted it. A job submitted without one runs under the
  session of the connection that submitted it.
- A chat session's own policy applies to its later turns (`chat_send`, `chat_edit`) when
  it is set; otherwise the connection's applies.

### In code

```rust
let ctx = Ctx::open(root)?;                       // the process governor (reads the environment)
let ctx = Ctx::open_with(root, governor)?;        // another governor, e.g. over a FixedProbe
ops::run_op(&ctx, "generate", json!({"model": "A10", "prompt": "…", "mem_guard": "warn"}), &ctl)?;
let ctl = JobCtl::new("id").in_session(&scope);   // a caller's own SessionScope
ctx.jobs.submit_in(&ctx, op, arguments, Some(scope));
match ops::run_op(..) { Err(e) if guard::refusal(&e).is_some() => { /* the Assessment */ } .. }
```

`Ctx::load`, `Ctx::model`, `Ctx::hold_sessions` use the overrides in force for the op
running on the calling thread; `Ctx::load_with` and `Ctx::hold_sessions_with` take them
explicitly (for a caller that is not inside an op, such as the TUI).

```rust
guard::set_warning_sink(Some(Box::new(|message: &str| { /* show it */ })));   // None: stderr again
```

The sink is process-wide and is given the message without the `[mem-guard]` prefix.

## Limits of the check

- Estimates, not measurements: weights and KV caches are computed from the config; the
  safety factor (1.10) and the headroom (the larger of 2 GiB and 10 % of RAM) cover the
  rest. "Available" is defined per OS in [resources.md](resources.md).
- `model_diff` and `watch` read exports themselves (the libraries own that code), so their
  memory is reserved by plan rather than load by load: `model_diff`'s by its job's plan,
  the watcher's export by export, before each export is loaded (see the table). Those
  reservations are never marked resident, so while such a copy is in memory it is counted
  both as pending and in the OS number: the safe side.
- The peak resident set of such a run can be above what it has booked. What is booked is
  what the run holds; the resident set also counts pages the allocator has freed and the
  operating system has not taken back yet. A `model_diff` with several others, or a watcher
  that has gone through several exports, still shows the copies it has already dropped
  ([resources.md](resources.md) has the measurements).
- The TUI loads models through `Ctx::load_with`, so its loads are checked like any other,
  and the sessions of its playground, arena and chat views are reserved (the table). Its
  eval view reserves no session for the variant it is scoring.
- A capture that does not fit is refused inside the op: for a job op that is after the
  job was admitted, so the job ends `failed` with `resource_refused` instead of waiting in
  the queue. The steering ops and the readers of a latent store (`latent_stats`,
  `latent_project`, `latent_neighbors`, `latent_direction`) reserve their model and
  sessions only: what they accumulate or read back is not booked.
- An adapter whose file changed on disk is loaded again by the next call that names it;
  the preflight sees it on the books under its path and shows nothing new for it.
- The release credit is an estimate too: it is what the governor booked for the model or
  session, and it lapses after `credit_ttl_ms`. An allocator that keeps freed pages
  never shows them in the OS number, so a load that comes later than that is judged by
  the OS number alone.
- A job that waits on memory waits for reservations to be released. If the machine's free
  memory shrinks for reasons outside this process, it keeps waiting until cancelled.
