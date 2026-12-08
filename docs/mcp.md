# Operations, CLI and MCP server

`tachibana::ops` holds one implementation of every operation, as a function from a JSON
argument object to a JSON result object. Two thin shells sit on it:

- the CLI: `tachibana <op> [flags]`, `tachibana call <op> '<json>'`;
- the MCP server: `tachibana mcp`, where every operation is a tool.

Both read the registry `ops::OPS` (name, summary, kind, JSON Schema, run function), so a
tool and its subcommand cannot drift apart. `tests/mcp.rs` checks that `call <op> --json`
prints the same object the MCP tool returns.

## Starting the server

```bash
tachibana mcp [--root DIR] [--settings shared|FILE] [--profile NAME] [--settings-write]
```

Transport: stdio, one JSON-RPC 2.0 message per line. Only protocol messages go to stdout;
logs go to stderr. End of input cancels running work and the process exits 0.

Started as `tachibana mcp`, the server reads no settings file: an argument a caller leaves
out gets the operation's own default, on every machine. `--settings shared` (the user's
settings file), `--settings FILE` and `--profile NAME` make it fill such arguments from
saved settings or a profile, and every result that was filled says so
([Every result](#every-result)). The flags go in the server's `args`, before or after
`mcp`; no environment variable selects a file or a profile. `--settings-write` allows
`settings_write` to write the settings file the TUI reads. The three modes, with a
`.mcp.json` entry for each, are in [settings.md](settings.md#the-three-mcp-modes).

Example `.mcp.json` entry (the root is `--root`, else `$LAIN_MODELS_ROOT`, else
the crate's `library/`). `command` is the built binary: `target/release/tachibana` under
the crate directory after `cargo build --release`. Give its absolute path; an MCP client
does not start the server from the crate directory. The server finds the crate's
`library/` from the binary's own location; set `LAIN_MODELS_ROOT` in `env` for another root:

```json
{
  "mcpServers": {
    "tachibana": {
      "command": "<crate directory>/target/release/tachibana",
      "args": ["mcp"],
      "env": {}
    }
  }
}
```

## Protocol

Implemented against the published MCP specification, revision **2026-07-28** (the current
revision when read on 2026-12-07; pages: base protocol, versioning and compatibility,
stdio transport, tools, schema reference).

- **Modern (2026-07-28).** No handshake. Every request carries
  `params._meta["io.modelcontextprotocol/protocolVersion"]` and
  `["io.modelcontextprotocol/clientCapabilities"]`; a request without them is refused with
  `-32602`, an unknown version with `-32022` and `data.supported`. `server/discover` returns
  `supportedVersions`, `capabilities: {tools: {listChanged: false}}`, `instructions`,
  `ttlMs`, `cacheScope`. Every result carries `resultType: "complete"` and
  `_meta["io.modelcontextprotocol/serverInfo"]`.
- **Legacy (2025-11-25, 2025-06-18, 2025-03-26, 2024-11-05).** The server is dual-era: an
  `initialize` request is answered with the negotiated legacy version, and requests without
  per-request metadata are then served for the rest of the process. `ping` is answered.
- **Methods:** `server/discover`, `initialize`, `ping`, `tools/list`, `tools/call`, and the
  notifications `notifications/initialized` and `notifications/cancelled`.
- **Tool results:** `content: [{type: "text", text: <the result object as JSON>}]`,
  `structuredContent: <the result object>`, `isError`.
- **Errors:** an unknown tool or a malformed `tools/call` is a JSON-RPC error (`-32602`); an
  unknown method is `-32601`; a line that is not JSON is `-32700` and the server continues.
  Wrong arguments and failed operations are tool execution errors (`isError: true` with a
  message), as the 2026-07-28 tools page asks, so a model can correct itself.
- **Cancellation:** `notifications/cancelled` with the `requestId` sets the cancel flag of
  that call; a cancelled call gets no response.
- **Concurrency:** every `tools/call` runs on its own thread, so a long poll or a long
  generation never blocks another request.

Not implemented: progress notifications, `subscriptions/listen`, resources, prompts,
multi-round-trip input. Jobs and chat sessions are referenced by explicit IDs, as the
stateless model requires, but they live in the server process and are gone when it exits.

## Operations

A **model** argument is an ID from `models`, or a directory containing `config.json` and
`model.safetensors` (a training run's export directory works without copying it under the
root). A **variant** is `{"quant": "n64" | "fp32", "top_k": int}`; omitted, it is N64-QAT at
the model's own top-k. `quant` is read in any letter case, and `n64-qat` and `qat` are
other spellings of `n64`; an unknown value is refused with a message that lists all four.
An **adapter** argument is the path of a Cart-LoRA adapter file, see
[Cart-LoRA adapters](#cart-lora-adapters).

| Op | Kind | Arguments | Result (main fields) |
|---|---|---|---|
| `models` | sync | `rescan?` | `root`, `tokenizer {vocab_size, sha256}`, `models [{id, dir, arch, geometry, params, seq_len, is_moe, n_experts, native_top_k, n64_tps, rdram_mb, val_ce, support {status, reason?}, …}]` |
| `model_info` | sync | `model` | the model entry + `config`, `quant_summary`, `warnings`, `weights_sha256`, `weights_bytes`, `has_golden_check` |
| `tokenize` | sync | `text` or `ids`, `bos?` | `ids`, `pieces`, `count`, `text` |
| `generate` | sync | `model` (or `models [{model, variant?}]`, any number: the result is then `{seed, prompt, results [...]}` in input order), `prompt`, `variant?`, `temperature?`, `top_p?`, `max_tokens?`, `seed?`, `stop?` (`"eos+end"` / `"none"`), `per_token?`, `chat?`, `system?`, `record?` (adds `record`, a flag `GenerationRecord`, to the result or to each side; under `adapter` the record carries `adapter {name, sha256, source, weight_fmt, scale, reference_checked}`), `adapter?`, `adapter_scale?` | `model_id`, `variant`, `seed`, `prompt_tokens`, `dropped`, `text`, `generated`, `stop_reason`, `mac_tps`, `prime_ms`, `n64_tps`, `n64_est_seconds`, `mean_logprob`, `mean_entropy`, `tokens? [{id, piece, logprob, entropy, rank}]`, `adapter?` |
| `compare` | sync | `a {model, variant?, adapter?, adapter_scale?}`, `b {…}` (or `sides [{…}]`, two or more), `prompt`, sampling, `per_token?`, `adapter?`, `adapter_scale?` (for every side that gives none of its own) | `a`, `b` (as `generate`), `common`, `same_tokens`, `first_divergence`; with `sides`: `sides [...]`, `pairs [{a, b, common, same_tokens, agreement, first_divergence}]` over every pair |
| `score` | sync | `model` (or `models [{model, variant?}]`: the result is then `{results [...]}`), `text`, `file` or `ids` (token IDs scored as given, no `<\|bos\|>` added), `variant?`, `per_token?`, `adapter?`, `adapter_scale?` | `tokens_scored`, `windows`, `ce`, `ppl`, `relu2_active_pct`, `expert_load`, `tokens? [{id, piece, logprob}]`, `adapter?` |
| `verify` | sync | `models?` | `models [{model_id, variants [{variant, top8_mae, max_err, mean_delta, std_delta, argmax_ok, top5_ok, pass, failures}], pass}]`, `pass` |
| `eval` | job | `models?`, `variants?`, `builtin?`, `files?`, `texts?`, **`out_dir`**, `label?`, `parallel_models?` (models evaluated at once; same numbers) | `report` (the `eval::Report`), `artifacts {dir, json, md, status}`, `label` |
| `bench` | job | `models?`, `variants?`, `prompt_tokens? [int]`, `new_tokens?`, `repeats?`, `warmup?`, `seed?`, `out_dir?`, `exclusive?` (wait for a quiet process before measuring) | `host {arch, os, cores}`, `contended`, `exclusive`, `exclusive_waited_s`, `seed`, `rows [{model_id, variant, prompt_tokens, new_tokens, load_ms, gen_tps {median, min, max, stddev}, prime_tps {…}, n64_tps}]` |
| `chat_script` | job | `model`, `variant?`, `config?`, `steps [{user, scripted_reply?}]` or `script_path`, `temperature?`, `top_p?`, `seed?` | `turns [Turn]`, `state` (ChatState), `totals {fed, reused, generated}` |
| `chat_open` | sync | `model`, `variant?`, `config?`, `temperature?`, `top_p?`, `seed?`, `adapter?`, `adapter_scale?` | `session_id`, `model_id`, `config`, `seq_len`, `beyond_seq_len`, `adapter?` |
| `chat_send` | sync | `session_id`, `user`, `scripted_reply?`, `seed?` | Turn: `index`, `user`, `visible`, `raw`, `mood`, `card`, `stop`, `notice?`, `stats {ctx_used, ctx_cap, prompt_tokens, reused, fed, generated, shifts, gen_tps, seed, turns_in_context, turns_dropped, folded?, …}`, `n64_est? {ttft_s, reply_s}`, `events`, `adapter?` (a turn generated under one) |
| `chat_state` | sync | `session_id`, `include? ["last_prompt", "log", "transcript"]` | ChatState: `user_name`, `user_nick`, `bond {tier, affinity, trust, playfulness, wired_sync}`, `mood`, `boot`, `memory`, `episodes`, `tools`, `specials_emitted`, `transcript_tokens`, `config`, `next_card`, `adapter` (null on the base model), … |
| `chat_edit` | sync | `session_id`, `op`, `args?` | ChatState (and `turn` for `regenerate`) |
| `chat_close` | sync | `session_id` | `closed` |
| `job_status` | sync | `job_id`, `wait_ms?` (0–25000) | `job_id`, `op`, `state`, `progress {done, total, label}`, `elapsed_s`, `queued_s`, `partial?`, `result?`, `error?`, `out_dir?`, `mem_guard?`, `waiting_on?` (`"memory"`, with `waiting_bytes`, `shortfall_bytes`), `resource_refused?` |
| `job_cancel` | sync | `job_id` | as `job_status` |
| `jobs` | sync | none | `jobs [status without result]` |

`chat_edit` ops: `undo`, `regenerate`, `clear_turns`, `new_boot`, `clear_memory`,
`set_name {name}`, `set_nick {nick}`, `adjust_rel {aff?, trust?, play?, wired?}` (deltas),
`set_rel {affinity?, trust?, playfulness?, wired_sync?}` (absolute), `set_mood {mood}`,
`upsert_memory {kind, key?, text, importance?, valence?, pinned?}`, `forget {key}`,
`delete_memory {index}`, `pin {index}`, `set_config {…}`, `set_sampling {temperature?,
top_p?, seed?}`, `set_model {model, variant?}`, `set_adapter {adapter?, adapter_scale?}`
(a path, or `null` for the base model; with only `adapter_scale` the adapter stays). Chat
`config` fields: `ctx_cap`, `kv_mode`,
`history`, `reply_cap`, `stop`, `card`, `episodes`, `heuristics`, `exec_tags`, `sim_tools`,
`auto_episode`, `system`, `prefill`. There is no cap on open sessions: each holds a
memory-governor reservation for its KV cache from `chat_open` to `chat_close`, sized by
its context cap. `chat_edit {op: "set_config", args: {ctx_cap}}` re-sizes it: a raise asks
the governor for the extra bytes like any admission (refused with `resource_refused`, or
let through with `resource_warning`, under the same override scopes: `mem_guard` on the
call, the chat session's own policy, the connection's, the process's, the environment's,
the settings' when the server reads any),
and a refusal leaves the session and its cap as they were; lowering the cap releases the
difference at once.

Every op also takes **`mem_guard`** (`"enforce" | "warn" | "off"`): the memory-guard policy
for that call, or, on a job op, for everything the job starts. See
[Memory guard](#memory-guard-and-concurrency).

### Input schemas

Every tool's `inputSchema` is a full JSON Schema (2020-12), generated from the registry
(`ops::op_schema`), the same object the CLI maps its flags with:

- every property has a type and a description; a closed set is an `enum`; required
  arguments are in `required`; a default is given where there is one;
- the root is a plain object with `additionalProperties: false` (every op refuses an
  unknown argument); a nested object is closed where its reader refuses unknown fields
  (`variant`, chat `config`, a scenario, `RecallSpec`, `BudgetSpec`, `RlSpec`, an RL
  context) and open where the library's serde type ignores them (most specs);
- a wrapped tool's **`spec`** is described field by field, nested objects included. Its
  defaults are not written by hand: they are read off the library's spec type
  (`ops::schema::Obj::of`), so a default in a schema is the value serde fills in;
- a tagged enum (a dataset, a watcher step, a patch metric, an intervention, an RL action,
  a direction term) is an `anyOf` of objects whose tag property is a one-value `enum`;
- "one of these two" (`model` or `models`, `scenario` or `scenario_path`, a `*_text`
  argument or the token IDs in the spec) cannot be said with `required`: the descriptions
  say it, and the op answers a call with neither with a usage error.

Keywords used: `type`, `description`, `properties`, `required`, `additionalProperties`,
`items`, `enum`, `default`, `minimum`, `maximum`, `exclusiveMinimum`, `minItems`,
`maxItems`, `anyOf`. `tests/ops_wave3.rs` validates a known-good argument object of every
op against its schema with a validator for exactly those keywords, checks that a wrong
type and an unknown field are caught, that each `required` set is what the op refuses to
run without, and that every spec schema lists the fields and defaults of its serde type.

### Wrapped library tools

The ops below wrap a library tool. Their argument object is the tool's own serde spec,
passed through unchanged under **`spec`** (its fields are defined in the doc named in the
table and described one by one in each tool's `inputSchema`), plus what only the ops layer
knows: `models` / `model` (IDs or directories,
loaded here through the governor), `datasets` (the eval suite's `DatasetSpec` list;
default: the root's `eval_prompts.json`), `out_dir`. The result carries the library report
unchanged under **`report`**, with `models`, `provenance` and, when `out_dir` is given,
`artifacts {dir, result}` (`<out_dir>/<job_id>/result.json`). Nothing is written without
an explicit path. The interpretability libraries take token IDs; their ops also take text
(`text`, `*_texts`) and tokenize it with a leading `<|bos|>`.

| Op | Kind | Arguments beside `spec` | `spec` / `report` | Doc |
|---|---|---|---|---|
| `suite` | job | `models?`, `parallel_models?` (models loaded and scored at once; the same report), `out_dir?` | `SuiteSpec` / `SuiteReport` | [eval-suite.md](eval-suite.md) |
| `suite_compare` | sync | **`a`**, **`b`** (a path or a report object each) | `CompareSpec` / `CompareReport` | [eval-suite.md](eval-suite.md) |
| `precision_matrix` | job | `models?`, `datasets?`, `out_dir?` | `MatrixSpec` / `MatrixReport` | [precision.md](precision.md) |
| `precision_whatif` | job | `models?`, `datasets?`, `out_dir?` | `WhatIfSpec` / `WhatIfReport` | [precision.md](precision.md) |
| `precision_kv` | job | `models?`, `datasets?`, `out_dir?` | `KvSpec` / `KvReport` | [precision.md](precision.md) |
| `precision_report` | job | `models?`, `datasets?`, `out_dir?` | `PrecisionSpec` / `PrecisionReport` | [precision.md](precision.md) |
| `prompt_matrix` | job | `models?`, `out_dir?` | `bulk::matrix::MatrixSpec` / `MatrixReport` | [bulk.md](bulk.md) |
| `bulk_run` | job | `models?`, **`out_dir`** (the run directory; resumes) | `BulkSpec` / `BulkReport` | [bulk.md](bulk.md) |
| `distill_dump` | job | `models?`, **`out_dir`** | `SoftSpec` / `SoftReport` | [bulk.md](bulk.md) |
| `model_diff` | job | `probe_dataset?`, `out_dir?` (`spec.base` / `spec.others` may be model IDs) | `DiffSpec` / `DiffReport` | [modeldiff.md](modeldiff.md) |
| `watch` | job | `summarize?` (a ledger path: its trends, no model) | `WatchSpec` / `WatchReport` | [watch.md](watch.md) |
| `scenario` | job | `model?`, `variant?`, `scenario` or `scenario_path`, `out_dir?` | `Scenario` / `ScenarioResult` | [chat-lab.md](chat-lab.md) |
| `recall` | job | **`model`**, `out_dir?` | `RecallSpec` / `RecallReport` | [chat-lab.md](chat-lab.md) |
| `gates` | job | `model?` (not needed for given replies), `out_dir?` | `GateSpec` / `GateReport` | [chat-lab.md](chat-lab.md) |
| `budget` | job | **`model`**, `out_dir?` | `BudgetSpec` / `BudgetReport` | [chat-lab.md](chat-lab.md) |
| `chat_save` | sync | **`session_id`**, **`path`**, `note?` | writes a `SessionFile`; `adapter_saved: false` and `adapter_left_out` when the session or a turn ran under an adapter (the file has no field for it) | [chat-lab.md](chat-lab.md) |
| `chat_load` | sync | **`path`**, **`model`**, `variant?`, sampling | a new `session_id` (as `chat_open`) | [chat-lab.md](chat-lab.md) |
| `rl_rollout` | job | **`policies [{model, variant?}]`**, `judges?`, `contexts` or `contexts_path`, `out_dir?` | `RlSpec` / `RlReport` | [rl.md](rl.md) |
| `rl_env_open` | sync | `model?`, `variant?`, `judges?` | `RlSpec`; returns `env_id` | [rl.md](rl.md) |
| `rl_env_reset` | sync | **`env_id`**, `context` or `record` | `observation` | [rl.md](rl.md) |
| `rl_env_step` | sync | **`env_id`**, **`action`** (`{type: "reply", text}` or `{type: "sample", seed?}`) | `step` (reward by component, judges) | [rl.md](rl.md) |
| `rl_env_close` | sync | **`env_id`** | `closed` | [rl.md](rl.md) |
| `corpus_stage` | job | `models?` (for scoring), `out_dir` (required unless `spec.dry_run`) | `StageSpec` / `StageReport` | [corpus.md](corpus.md) |
| `probe_sites` | sync | **`model`** | no `spec`. `model_id`, `layers`; this model's default sites per tool: `lens_sites`, `dla_sites`, `patch_sites`, `hidden_sites`; `quant_plan {present, trained}`, `roles`; the whole site grammar: `site_grammar` (one string) and `grammar [{pattern, alias, vector, extended, capture_only, visited, edits_reference}]` (`edits_reference`: `fp32_and_n64`, `fp32_only`, `never` or `capture_only`); `ext_sites` (the extended sites this model visits); and what each tool accepts on this model: `patchable_sites`, `steer_vector_sites`, `latent_sites` | [engine-probes.md](engine-probes.md) |
| `trace_lens` | sync | **`model`**, `text?` | `LensSpec` / `LensReport` | [trace.md](trace.md) |
| `trace_dla` | sync | **`model`**, `text?` | `DlaSpec` / `DlaReport` | [trace.md](trace.md) |
| `trace_attn` | sync | **`model`**, `text?` | `AttnSpec` / `AttnReport` | [trace.md](trace.md) |
| `trace_patch` | job | **`model`**, `clean_text?`, `corrupt_text?`, **`spec`**, `out_dir?` | `PatchSpec` / `PatchReport` | [trace.md](trace.md) |
| `neuron_find` | job | **`model`**, `docs?` / `texts?` / `datasets?`, `contrast_docs?` / `contrast_texts?`, `out_dir?` | `FindSpec` / `FindReport` | [steer.md](steer.md) |
| `neuron_edit` | job | **`model`**, `doc_texts?`, `prompt_texts?`, `out_dir?` | `EditSpec` / `EditReport` | [steer.md](steer.md) |
| `steer_fit` | sync | **`model`**, `pos_docs` / `pos_texts`, `neg_docs` / `neg_texts`, `out_path?` | `FitSpec` / the `SteerVector` | [steer.md](steer.md) |
| `steer_apply` | sync | **`model`**, `vector` or `vector_path`, `prompt_texts?`, **`spec`** | `ApplySpec` / `ApplyReport` | [steer.md](steer.md) |
| `steer_sweep` | job | **`model`**, `vector` or `vector_path`, `prompt_texts?`, `pos_texts?`, `neg_texts?`, **`spec`**, `out_dir?` | `SweepSpec` / `SweepReport` | [steer.md](steer.md) |
| `moe_router` | job | **`model`**, `docs?` / `texts?` / `datasets?`, `out_dir?` | `RouterSpec` / `RouterReport` | [steer.md](steer.md) |
| `latent_capture` | job | **`model`**, `datasets?`, `texts?`, **`out_dir`** (the store) | `CaptureSpec` / `CaptureReport` | [latent.md](latent.md) |
| `latent_stats` | sync | **`store`** | `StatsSpec` / `StatsReport` | [latent.md](latent.md) |
| `latent_project` | sync | **`store`** | `ProjectSpec` / `ProjectReport` | [latent.md](latent.md) |
| `latent_neighbors` | sync | `model?`, `store?` | `NeighborSpec` / `NeighborReport` | [latent.md](latent.md) |
| `latent_direction` | sync | `model?`, `store?` | `DirectionSpec` / `DirectionReport` | [latent.md](latent.md) |

Steer-vector files (`lain-eval/steer-vector/v1`) come in two shapes, and `steer_apply` /
`steer_sweep` read both, from `vector_path` or as the `vector` object: the one `steer_fit`
writes, whose `source` block carries the fit (documents, positions, mean residual norm,
weights fingerprint), and the one `latent_direction` writes with `spec.write_vector`, whose
`source` is free-form provenance and whose `model_sha256` may be null. A vector of the
second kind has no residual norm, so it takes raw scales only: `spec.norm_matched: true`
with it is a usage error rather than a silent scale of 0, and `same_weights` is reported
false because there is no fingerprint to compare.

### Flag and capture

The ops over `tachibana::flag` ([flag.md](flag.md)): mark something a model produced as
good or bad, with everything training needs to use it, and export a ledger of such flags
to the files the training side reads. Each returns the library object unchanged under
`report`. **`ledger`** (the ledger directory, holding `flags.jsonl`) is required on every
one of them: over MCP nothing is read or written at a default location. The CLI's flag
form fills in `<root>/flags` when `--ledger` is left out, and `<ledger>/export` for
`flags_export --out` (`call <op> '<json>'` fills in nothing). `source` in a record is
`mcp` or `cli`.

| Op | Kind | Arguments | `report` |
|---|---|---|---|
| `chat_flag` | sync | `session_id` (a live chat session of this server; alias `session`) or `session_file` (a file from `chat_save`, with `model?` for the hashes), **`scope`** (`reply` / `window` / `conversation`), `turn?`, **`label`** (`good` / `bad`), `tags?`, `note?`, `rating?`, `corrected_reply?`, **`ledger`** | `FlagReceipt {schema, ledger, records, flag {id, kind, scope, label, tags, corrected, model, adapter?, turns, preview, …}}` |
| `flag_generation` | sync | **`generation`** (a `GenerationRecord`: the `record` of `generate {record: true}`), **`label`**, `tags?`, `note?`, `rating?`, `corrected_reply?`, **`ledger`** | `FlagReceipt` |
| `flag_arena` | sync | **`slots`** (`GenerationRecord`s of one prompt: the `record`s of `generate {models: […], record: true}`), **`winner`** (index), `tags?`, `note?`, **`ledger`** | `FlagReceipt` |
| `flags_list` | sync | **`ledger`**, `kind?`, `label?`, `scope?`, `model?`, `tag?` | `ListReport {ledger, records, skipped_lines, flags […]}` |
| `flags_get` | sync | **`ledger`**, **`id`** (or a unique prefix) | the `FlagRecord` |
| `flags_export` | sync | **`ledger`**, **`out_dir`**, `reward_temperature?` | `ExportReport {pairs, rejected, weighted, sft, sessions, skipped, files}` |

A turn run through `chat_send`, `chat_edit {op: "regenerate"}` or `chat_script` records
what it ran under (model, quant, top-k, sampling) with the weights and tokenizer SHA-256,
so a flag on it, live or from a saved session, pins the exact model. A generation is
handed to `flag_generation` explicitly: the server keeps no "last generation".

### Memory governor

| Op | Kind | Arguments | Result (main fields) |
|---|---|---|---|
| `resources` | sync | none | `status` (the machine probe, `reservations`, `by_kind`, `released_credit_bytes`, `policy`), `effective_policy`, `effective_scope`, `session`, `models_loaded`, `chat_sessions`, `jobs_running`, `jobs_waiting`, `default_threads`, `overrides` |
| `resources_policy` | sync | **`scope`** (`"session"` / `"process"`), `policy` (`enforce` / `warn` / `off` / `clear`), `session_id?` (a chat session) | `set`, `policy`, `effective_policy`, `effective_scope`, `policy_status` |
| `resources_preflight` | sync | **`op`**, `arguments?` | `plan` (the models, sessions, threads and adapter files the arguments name), `verdict` (`ok` / `warn` / `refuse`), `allowed`, `fits_alone`, `assessment`, `note?` (for `watch`); nothing is loaded or reserved |
| `models_loaded` | sync | none | `count`, `resident_bytes`, `models [{model_id, dir, resident_bytes, users}]` |
| `model_unload` | sync | `model` or `all: true` | `unloaded`, `in_use`, `freed_bytes` |

### Cart-LoRA adapters

The ops over `tachibana::lora` ([lora.md](lora.md) has the rules and what is verified). An
adapter is a file: an LNLR v1 image (FP32, INT8 or Q4_0 payload) or a safetensors LoRA
state dict. Its canonical path is its key. An `adapter` argument on `generate`, `score`,
`compare`, `chat_open` or `chat_edit {op: "set_adapter"}` names such a file; one that is
not loaded yet is loaded, and stays loaded until `adapter_unload`, as a model stays in the
model cache.

| Op | Kind | Arguments | Result (main fields) |
|---|---|---|---|
| `adapter_load` | sync | **`path`**, `model?` (refuse it with `adapter_incompatible`, and do not keep it, when it does not fit; the model's `config.json` is read, its weights are not loaded) | `adapter` (below), `already_loaded`, `compatible? {model_id, ok}`, `loaded` |
| `adapters` | sync | `model?` (adds `compatible {model_id, ok, reason?}` to each) | `count`, `resident_bytes`, `scratch_limit_bytes`, `adapters [adapter]` in load order |
| `adapter_unload` | sync | `path` or `all: true` | `unloaded [{path, name, resident_bytes}]`, `in_use [{path, name, users}]`, `freed_bytes`, `loaded`, `not_loaded?` |
| `adapter_route` | sync | **`prompt`**, `affinity?`, `wired_sync?`, `session_id?` (a chat session's bond state for the two when left out), `registry?` (a `lora_registry.json` instead of the loaded adapters), `model?` (a bank that does not fit is not eligible) | `banks [{index, name, path \| id, eligible, score, keyword_hits, bond_gate, wired_gate, …}]`, `routed {index, name, score, …}` or `null`, `base_model`, `rule` |

A loaded **`adapter`** is `slot`, `path`, `name`, `source` (`lnlr` / `safetensors`),
`weight_fmt` (`fp32` / `int8` / `q4_0`), `sha256`, `file_bytes`, `resident_bytes`, `users`
(references held by chat sessions and running ops; 0 when idle),
the routing header (`domain_tag`, `keywords`, `aff_min`, `aff_max`, `wired_min`), the
geometry (`n_layers`, `dim`, `kv_dim`, `hidden_dim`, `rank`, `alpha`, `gain`, `targets`),
`scratch`, `reference_checked`, `reference_note`, and `reservation {kind: "adapter", key,
bytes, resident, holders}`.

- **Memory.** A loaded adapter is a governor reservation of kind `adapter`, keyed by its
  path, at the bytes its dequantized matrices hold; `resources` lists it under
  `status.reservations` and `status.by_kind.adapter`. `adapter_unload` removes it and the
  books are what they were before the load. An adapter that a chat session or a running op
  holds is not unloaded; it is reported under `in_use`. Unloading credits nothing to the
  next admission (adapters are small; the release credit is for models).
- **Scratch limit.** `scratch` is `limit_bytes` (262,144, the cartridge's
  `LAIN_LORA_SCRATCH_MAX`), `payload_bytes {fp32, int8, q4_0}`, `fits {fp32, int8, q4_0}`,
  `as_loaded {weight_fmt, payload_bytes, fits}` and, when the adapter is over the limit as
  loaded, a `note`. It is a report: the engine has no such limit, so nothing is refused
  for it.
- **A result computed under an adapter** carries `adapter {name, path, sha256, source,
  weight_fmt, rank, alpha, targets, scale, scratch {limit_bytes, payload_bytes, fits,
  note?}, reference_checked, reference_note}`: `generate` and `score` results, every
  adapted side of `compare` and of the `models` forms, `chat_open`, `chat_state`, and
  every turn a chat session generates under one (`chat_send`, `chat_edit {op:
  "regenerate"}`, the `transcript` of `chat_state`). A result without an adapter has no
  such field and is what it was before these ops existed.
- **`reference_checked`** is `false`, with the reason in `reference_note`, when the
  adapter's payload is INT8 or Q4_0 (those have no PyTorch reference), and when
  `adapter_scale` is neither 1 nor 0 (the reference has no runtime intensity). It is
  `true` for FP32 matrices at intensity 1, which `tests/lora.rs` holds against the
  reference in FP32 and in full QAT, and at intensity 0, which is the base model bit for
  bit.
- **`adapter_scale`** is the runtime intensity, 0..=2 (default 1). A value outside that
  range is a usage error, not clamped.
- **Sides.** In `compare` and in the `models` form of `generate` / `score`, a side's own
  `adapter` (a path, or `null` for the base model) and `adapter_scale` replace the call's.
  A model against itself with and without an adapter is `compare {a: {model}, b: {model,
  adapter}}`.
- **Errors have names**, at the start of the message: `adapter_incompatible` (the adapter
  is for another geometry: layers, `dim`, `kv_dim`, the hidden width of its W1 / W2 / W3
  target, `w3` on a model without one) and `adapter_invalid` (the file cannot be read as
  an LNLR image or a LoRA state dict: bad magic, version, size, CRC, missing `alpha`, no
  such file). An adapter is checked before the session it is for steps. `compare` checks
  every side before any side generates. The `models` forms of `generate` / `score` run
  each side on its own thread, each checking its own adapter: the call fails as a whole
  when one side is refused, but another side may have run by then, and an adapter loaded
  by a side that fit stays loaded.
- **Chat.** A session's adapter acts on its generated turns (a scripted turn generates
  nothing). Changing the adapter or its intensity empties the session's KV cache, so the
  next turn re-primes and no cached position computed under another adapter is reused;
  the transcript and the agent memory stay. `set_model` to a model the adapter does not
  fit is refused and the session keeps its model. **`chat_save` does not write the
  adapter**: the session-file format is frozen and has no field for it. Its result then
  says `adapter_saved: false` and `adapter_left_out {session_adapter,
  turns_generated_under_an_adapter, note}`; `chat_load` reopens on the base model, and
  all that a file keeps is the turn's log line `#N adapter: <name> (<fmt>, scale s,
  sha256 …)`.
- **Flag records keep the adapter:** `generate {record: true, adapter}` and `chat_flag`
  record it per generation and per turn, and the exports carry it per row (`docs/flag.md`,
  "The adapter").
- **Not there:** `chat_script`, `chat_load`, `eval`, `bench` and
  the wrapped library tools take no adapter. `adapter_route` reports; it attaches
  nothing, and no chat session routes per turn by itself.

### Settings

The ops over the settings ([settings.md](settings.md)): what this run reads, values for
this connection only, and a settings file written at an explicit path.

| Op | Kind | Arguments | Result (main fields) |
|---|---|---|---|
| `settings_get` | sync | none | `mode` (`builtin` / `shared` / `profile`), `profile`, `file`, `sha256`, `write_allowed`, `session`, `profiles`, `problems`, `settings [{key, name, group, type, range, default, scope, tip, value, source, from, read, settable, saved?, env?, flag?, fills?}]`, each with what its `type` adds: `minimum`, `maximum`, `step` (a number), `choices` (a choice), `words`, `only` (a word or a whole number), `default_place` (a directory) |
| `settings_set` | sync | **`values`** (setting key to value; `null` clears), `scope?` (`"session"`) | `scope`, `set`, `cleared`, `session` |
| `settings_write` | sync | **`path`**, `values?`, `profile?`, `extends?` (`builtin` / `shared`), `from?` (`"effective"`) | `path`, `sha256`, `created`, `written`, `removed`, `profile?`, `extends?` |

- `settings_set` takes the settings a headless run reads. It refuses `memory.policy` and
  names `resources_policy`, so the memory guard keeps one path; it refuses
  `memory.headroom_mb`, `memory.safety` and `paths.models_root`, which configure the run
  when it starts; and it refuses a setting only the TUI reads.
- `settings_write` never picks a location: `path` is required. It updates an existing
  settings file and refuses anything else at that path. The settings file the TUI reads is
  refused unless the server was started with `--settings-write`.
- Settings never change `tools/list`: the schemas and their defaults are the registry's.

That is 75 operations: 18 from the first headless pass, 39 wrapped library tools, 6 for
flag and capture, 5 for the governor, 4 for Cart-LoRA adapters and 3 for settings. A new op
is one `OpDef` line in `ops::OPS`, and `tools/list` and the CLI's `--help` follow from it.

`verify` is the `golden_check.json` comparison of `tests/parity.rs` as an operation
(top-8 logit MAE < 1e-4, max error < 1e-3, identical argmax and top-5).

### Every result

- `schema` (`lain-eval/<op>/v1`), `tool {name, version}`, `generated_utc`.
- `provenance` when a model was involved: `tokenizer {sha256, bytes}` and, per model,
  `model_id`, `dir`, `weights_sha256`, `weights_bytes`.
- A seed left out is drawn at random and always returned (`seed`, or `stats.seed` per chat
  turn), so any run can be replayed. Nothing else that affects results reads the clock.
- `settings`, only when the run reads settings (`--settings`, `--profile`, or a
  `settings_set` in this connection) and they changed something for this call:
  `{mode, profile, file, sha256, applied}`, plus `session` (the names) when a value came
  from `settings_set`. `applied` lists the arguments that were filled because the caller
  left them out, under the argument's name and in its shape, and the settings in force
  that are not arguments, by key (`threads.default`, `memory.policy`,
  `memory.headroom_mb`, `memory.safety`, `paths.models_root`). An argument the caller gave
  is not listed. A server started without those flags never adds the block: its results
  are the same on every machine. See [settings.md](settings.md#what-a-result-reports).

### Jobs

Ops of kind *job* (`eval`, `bench`, `chat_script` and the long library tools) run on the
job manager: every job on its own thread, any number at once. There is no lane and no cap;
the only thing a job waits for is memory (see below).

1. `tools/call` on a job op returns a `job_status` object at once (after `wait_ms`, if
   given). The ID is `<op>-<utc stamp>-<4 hex>`; states are `queued`, `running`, `done`,
   `failed`, `cancelled`.
2. Poll `job_status` with `wait_ms` (a long poll: it returns as soon as the job finishes).
   `partial` holds the rows finished so far (eval variants, bench rows, chat turns).
3. `job_cancel` stops it; the status reports `cancelled`. A job whose worker panics
   reports `failed` with `error: "the operation panicked: <message>"`; its reservations
   are released as the thread unwinds, and jobs waiting on memory behind it start.
4. A job that writes takes an explicit `out_dir` and writes
   `<out_dir>/<job_id>/{status.json, result.json, report.md}`, each through a temporary file
   and a rename. Over MCP `eval` has no default `out_dir`. The CLI's `eval` defaults to
   `<root>/reports`.

`bench` sets `contended: true` when any other operation started or was running in the same
process while it measured. Running it beside other work is allowed and marked, not
prevented; `exclusive: true` makes it wait for a quiet process before it starts measuring.
Job results carry `oversubscribed: true` when more worker threads were active than the
machine has cores.

## Memory guard and concurrency

Models, jobs, chat sessions and RL environments are not capped. Before a model is loaded,
a session opened or a job started, the memory governor checks that it fits without
swapping, and reserves it in the same step; a model shared through the cache is counted
once, and models nobody uses are evicted before a load is refused. Bytes the process has
just freed (an unloaded or evicted model, a closed chat session's KV cache) are credited
to the next admission, so `model_unload` followed at once by a load works. The full policy
is in [resources-policy.md](resources-policy.md); in short:

- **A refusal** is a tool error whose `structuredContent` is
  `{error: "resource_refused", message, assessment {needed_bytes, available_bytes,
  shortfall_bytes, headroom_bytes, policy, policy_scope, overrides [...]}}`. The CLI exits
  with code 3 and prints the same object with `--json`.
- **A job** that does not fit now, but would with nothing else pending, stays `queued` with
  `waiting_on: "memory"` and starts in submit order when memory is released. One that could
  never fit is refused at submit.
- **Overrides**, most specific first: `mem_guard` on a call; `mem_guard` on a job op (stored
  on the job, shown by `job_status`); `resources_policy {scope: "session"}` for this
  connection, or `chat_open {mem_guard}` for one chat session; `resources_policy {scope:
  "process"}` until the server exits; `TACHIBANA_MEM_GUARD=warn|off` in the server's `env`
  block; then, for a server started with `--settings` or `--profile`, the profile's
  `memory.policy` and the saved one. `warn` runs and adds `resource_warning` to the result.
- `resources` shows the books; `resources_preflight` asks without doing.
- Beside models and sessions, the books hold what an op keeps while it runs: the traces of
  `trace_lens`, `trace_dla`, `trace_attn` and `trace_patch` and the buffers of
  `latent_capture` (kind `capture`), a what-if weight set (`what_if`), and every loaded
  adapter (`adapter`). A capture that does not fit is refused like a load.

## CLI

```bash
tachibana models --json
tachibana generate --model <id> --prompt "The Wired is" --max-tokens 64 --per-token --fp32
tachibana call score '{"model": "<id>", "text": "…", "per_token": true}' --json
tachibana eval --models <id> --out runs/eval            # human table; artifacts under runs/eval/<job_id>/
tachibana bench --repeats 5 --prompt-tokens 16 --prompt-tokens 256 --json
tachibana verify                                         # exit 1 when a variant misses
```

Flags are the argument names (`--max-tokens`, `--per-token`, `--models A --models B`);
`--fp32`, `--qat`, `--k N` set the variant; objects and arrays may be given as JSON.
`--json` prints the result object and nothing else on stdout; progress goes to stderr.
`list`, `gen` and `chat` keep their earlier flags and human output. Exit codes: 0 success,
1 runtime failure, 2 usage error, 3 refused by the memory guard.

`--mem-guard enforce|warn|off` after a command is that op's `mem_guard`; before the command
it is the policy of the whole run. The settings flags (`--settings shared|FILE`,
`--profile NAME`, `--no-settings`, `--settings-write`) also go before the command; without
them a CLI call reads no settings file ([settings.md](settings.md#the-flags)):

```bash
tachibana --settings shared generate --model <id> --prompt "The Wired is" --json   # the result has a settings block
tachibana --settings project.settings.json --profile agent-eval settings_get --json
```

A wrapped tool takes its spec as JSON:

```bash
tachibana suite --models <id> --spec '{"threads": 4}' --json
tachibana trace_lens --model <id> --text "The Wired is" --spec '{"k": 5}' --json
tachibana --mem-guard warn eval --models <id> --out runs/eval
tachibana call --batch jobs.jsonl          # one {"op", "arguments", "mem_guard"?} per line
tachibana precision_kv --models <id> --datasets '{"kind": "builtin"}'    # a tagged shape is JSON
tachibana chat_flag --session-file s.json --scope reply --label bad --tags loop,flat
tachibana flags_export --out runs/flags-export                           # ledger: <root>/flags
tachibana adapter_load --path bank.lnlr --model <id> --json              # header, scratch fit, reference_checked
tachibana generate --model <id> --prompt "The Wired is" --adapter bank.lnlr --adapter-scale 1.5 --json
```

One CLI call is one process, so an adapter is loaded for that call only; `call --batch`
and the MCP server keep it loaded between calls. The human output of `generate` does not
print the `adapter` block; `--json` has it.

`call --batch FILE` (`-` for stdin) runs the lines in order in one process and prints one
`{"op", "ok", "result" | "error"}` object per line; a `resources_policy {scope: "process"}`
line holds for the lines after it. The exit code is the worst line's.

## Recipes for a pipeline

- **After an export:** `verify` (does the export match the reference logits), then `eval`
  with `out_dir` and a `label` naming the run, then `bench`.
- **During a training run:** export a checkpoint to any directory and pass that directory
  as `model`; nothing needs to be copied under the root.
- **Behaviour checks on an SFT model:** `chat_script` with scripted and generated steps;
  read `state.memory`, `state.bond`, `turns[*].stats.mood_first`, `state.specials_emitted`.
- **After a LoRA stage:** `adapter_load {path, model}` (does the bank fit the model, does
  it fit the scratch buffer in the format it will ship in), then `compare {a: {model}, b:
  {model, adapter}}` on the bank's prompts, and `score {…, adapter}` on its validation
  text beside the same call without it. `adapter_route {prompt, registry}` says which bank
  a turn would reach.

## Hermetic test root

`tests/cli.rs` and `tests/mcp.rs` use only `tests/fixtures/root_tiny/` and temporary
directories (plus, read-only, the adapter files of `tests/fixtures/lora/`: its
`tiny__tiny-l1.*` adapters were made for the model that is `tiny-dense` here, so the
reference's dump for them can be checked through the server). It holds two random-init models copied from `tests/fixtures/tiny/`
(`tiny-l1` as `tiny-dense`, `tiny-smoke-moe` as `tiny-moe`), a 512-token tokenizer, a
manifest and three prompts. It was generated once, from the crate directory, with the
models root's own tokenizer builder:

```bash
python3 "$LAIN_MODELS_ROOT/reference/make-lain-tok.py" build \
  tests/fixtures/root_tiny/tokenizers/lain16k.tok --vocab-size 512 \
  --corpus tests/fixtures/root_tiny/corpus.txt
```

Each model's `config.json` is the fixture's `model_config` plus placeholder metadata, and
its `golden_check.json` is derived from the fixture's `expect.safetensors`: the 48 token IDs
as the prompt, and for `logits_fp32`, `logits_qat` and (MoE) `logits_fp32_k4` at the last
position the full-vocab mean, unbiased standard deviation and the eight largest logits, in
the layout `export_to_safetensors.py` writes.
