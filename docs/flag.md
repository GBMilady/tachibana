# Flag and capture (`tachibana::flag`)

Mark something a model produced as good or bad and have it written down with everything
training needs to use it: the exact prompt, every generated token with its statistics, the
settings and seed, the model and its hashes, the Cart-LoRA adapter it ran under (if any),
the memory card and the agent memory on both sides of the turn. A ledger of such flags
exports to the files the training side reads:
SimPO pairs, rejected replies for teacher rewrite, weighted and plain SFT records, and
session files.

Nothing here prints. The TUI calls the library directly (see "TUI" below); the CLI and
MCP ops are listed under "Ops to register". Tests: `tests/flag.rs` (needs the models root, as
`tests/chat.rs`; skipped without one; writes only under the system temp dir; its three
adapter tests need no model and always run), and for the adapter of a record
`tests/ops_lora.rs` (hermetic, on `tests/fixtures/root_tiny`).

## What a chat turn records (`chat::TurnCapture`)

`chat::Turn` has a `capture` field, filled by the conversation engine as the turn runs.
With the fields `Turn` already had, a turn holds:

| What | Where |
|---|---|
| prompt as fed, after any fold, `<|bos|>` first | `capture.prompt_ids` (text: `tok.decode`) |
| prefill that ended the prompt | `capture.prefill` |
| per generated token: id, piece, logprob, entropy, rank | `capture.tokens` (a stop token is not among them) |
| model id, weights / tokenizer SHA-256, quant, MoE top-k, temperature, top-p, max new tokens | `capture.run` (`RunInfo`), set by the caller with `Conversation::set_run_info`; `chat::headless_turn` sets it without hashes |
| the Cart-LoRA adapter the reply was generated under: name, file SHA-256, source, payload format, intensity | `capture.adapter` (`AdapterRun`), set by the caller with `Conversation::set_run_adapter`; `None` for the base model. In memory only: a session file keeps the turn's log line `#N adapter: …` instead (see "The adapter") |
| seed, prime / generation seconds, reused / fed positions, window rolls, context use and cap | `stats` (`TurnStats`) |
| stop reason | `stop` |
| KV mode, context cap, reply cap, history, stop mode, card mode, switches, system text | `capture.config` (the `ChatConfig` the turn was composed under) |
| turns in context / dropped, fold, card dropped | `turns_in_context`, `turns_dropped`, `folded`, `card_dropped` |
| the memory card as fed | `card` |
| agent memory before the turn (before the user-turn heuristics) and after it; mood before / after | `capture.memory_before`, `capture.memory_after`, `capture.mood_before`, `capture.mood_after` |
| what the heuristics and the tags did | `capture.events` (the turn's lines of `Conversation::log`) |

Session files carry it as `turns[].capture` (`chat::session::CaptureFile`); a file without
it still loads, and its turns then have no prompt. `TurnStatsFile` stores its four
floating-point fields to 9 decimals so a file read back is equal to the one written. The
format is frozen and has no adapter field.

## Flag records

Schema `lain-eval/flag/v1`, one JSON object per line of `<ledger dir>/flags.jsonl`.

```json
{
  "schema": "lain-eval/flag/v1", "id": "9f2c41d07a3be851",
  "tool": "tachibana 0.1.0", "created_utc": "2026-12-07T17:18:42Z", "source": "tui",
  "kind": "chat", "scope": "window",
  "label": "bad", "tags": ["off_voice", "hallucinated_memory"], "note": "…", "rating": 2.0,
  "corrected_reply": "<mood:idle>…",
  "model": { "id": "A10-…", "weights_sha256": "…", "tokenizer_sha256": "…" },
  "adapter": { "name": "wired", "sha256": "…", "source": "lnlr", "weight_fmt": "int8", "scale": 1.0, "reference_checked": false },
  "target": 3,
  "system_turn": "[U:Alex|B:stranger(a+5,t+0,p+0,w0)|M:likes N64|E:…]",
  "turns": [ {
    "index": 7, "user": "…", "raw": "<mood:idle>…", "visible": "…", "mood": "idle",
    "stop": "token:5", "scripted": false, "in_context": true,
    "prompt": "<|sys|>…<|end|>\n<|user|>…<|end|>\n<|lain|>", "prompt_ids": [0, 2, …], "prefill": "",
    "tokens": [ { "id": 20, "piece": "<mood:", "logprob": -0.31, "entropy": 1.2, "rank": 0 } ],
    "run": { "model_id": "A10-…", "weights_sha256": "…", "tokenizer_sha256": "…", "quant": "N64-QAT", "top_k": 2, "temperature": 0.7, "top_p": 0.9, "max_new": 128 },
    "adapter": { "name": "wired", "sha256": "…", "source": "lnlr", "weight_fmt": "int8", "scale": 1.0, "reference_checked": false },
    "history_adapters": [ { "name": "tea", "sha256": "…", "source": "lnlr", "weight_fmt": "fp32", "scale": 1.0, "reference_checked": true } ],
    "stats": { "prompt_tokens": 143, "reused": 0, "fed": 143, "generated": 21, "shifts": 0, "ctx_used": 164, "ctx_cap": 512, "prime_seconds": 0.4, "gen_seconds": 0.2, "sum_logprob": -31.2, "sum_entropy": 40.1, "seed": 12 },
    "card": "[U:Alex|…]", "card_dropped": false, "turns_in_context": 5, "turns_dropped": 2, "folded": null,
    "config": { "kv_mode": "stream", "ctx_cap": 512, "stop": "eos+end", "…": "…" },
    "memory_before": { "…": "…" }, "memory_after": { "…": "…" },
    "events": ["#8 lain: mem like n64 = likes N64"],
    "assessment": { "tag_errors": [], "cartridge": { }, "mood_first": true, "slop": [], "repeat_loop": false, "…": "…" },
    "reward": { "total": 8.5, "components": { "protocol": 1.0, "…": 1.0 }, "failed": [], "critique": [] }
  } ],
  "session": { "schema": "lain-eval/chat-session/v1", "…": "…" }
}
```

- `kind`: `chat`, `generation` or `arena`.
- `scope` (chat):
  - `reply`: one turn, the last answered one or `turn` (an index into the log).
  - `window`: the turns that were in the model's context for the latest prompt (read from
    that turn's `turns_in_context`; under a `stream` fold, only turns whose whole text
    survived the cut), plus `system_turn`, the content of that prompt's system turn as fed
    (absent when a fold cut it).
  - `conversation`: every turn of the log, dropped and refused ones included, plus
    `session`, the whole conversation as a session file.
- `turns[].index` is the turn's index in the log; `in_context` says whether it was in the
  latest prompt. `target` indexes `turns`: the reply the flag is about (the flagged reply
  for `reply`, the latest reply otherwise). `corrected_reply` replaces that reply.
- `label` is `good` or `bad`; `tags` are free-form (`off_voice`, `hallucinated_memory`,
  `tag_error`, `loop`, …; trimmed and de-duplicated); `note` is free text; `rating` is
  1..=5 (clamped). `flag::suggested_tags(&assessment)` proposes tags from the automatic checks.
- `prompt` is `prompt_ids` decoded without the leading `<|bos|>`:
  `tok.encode(prompt, bos=true)` gives `prompt_ids` back (tested; a fold cuts between
  tokens, so for a folded prompt `prompt_ids` is the authority).
- `assessment` is `chat::gates::assess_reply`, `reward` is `rl::reward::score` (default
  `RewardSpec`, the turn's `sim_tools`, the turn's own mean log-probability as `policy`);
  both are absent on a refused turn and on a turn without a prompt.
- `generation` (kind `generation`) and `arena.slots[]` are `GenerationRecord`s: `model`,
  `adapter?`, `quant`, `top_k`, `temperature`, `top_p`, `max_new`, `seed`, `prompt`,
  `prompt_ids`, `output`, `tokens[]`, `stop`, `tok_per_s`, `assessment`, `reward`. `arena`
  adds `winner` and `preferences[] = {chosen, rejected}` (slot indices): the winner against
  each other slot.
- `adapter` and `history_adapters`: see "The adapter" below. In the example the flagged
  reply ran under the `wired` bank and its prompt held a reply generated under `tea`.
- `id` is 16 hex digits of the SHA-256 of the record (creation time included).
- `flag::replay_params(&turn)` gives the `chat::RunParams` of a logged turn: `chat::run_turn`
  with them, the turn's `prompt_ids` and an empty KV session samples the logged tokens again
  (tested in `prefix` and in the default `stream` / `fit` configuration). A reply produced after the KV window rolled in an earlier turn of a `stream`
  session is the one case where an empty KV session is not the state it ran from.

### The adapter (`AdapterRef`)

`model` names the base model. Text generated under a Cart-LoRA adapter (`docs/lora.md`)
is not that model's output, so the record says which adapter, wherever it says which model:

| Where | What it is the adapter of |
|---|---|
| `turns[].adapter` | the reply of that turn. Each turn has its own: a conversation whose adapter (or intensity) changed between turns records every change |
| `turns[].history_adapters[]` | the earlier replies that turn's prompt holds (the last `turns_in_context` answered turns before it; under a fold, those still in the prompt), each distinct adapter once, in order of first use. The turns themselves need not be in the record: a `reply` flag holds one turn and still says what its prompt was made of |
| `generation.adapter`, `arena.slots[].adapter` | that generation's output |
| `adapter` (top level, beside `model`) | the text the flag is about: the `target` turn's, the generation's, the winning slot's |

Every one of them is **absent** when the text ran on the base model alone (and for a
scripted or refused turn, which generated nothing). They are optional on read and left out
on write, so a record without an adapter is written byte for byte as before the field
existed, its `id` (a hash of those bytes) included, and every older ledger loads. Both are
tested against a ledger written by the build before (`tests/fixtures/flag/pre-adapter`).

| Field | |
|---|---|
| `name` | the adapter's name: the LNLR header's, or the file stem of a state dict |
| `sha256` | SHA-256 of the adapter file, 64 hex digits. This, not a path, is what pins it: a record holds no machine path |
| `source` | `lnlr` (an LNLR v1 image) or `safetensors` (a LoRA state dict) |
| `weight_fmt` | how the matrices were stored: `fp32`, `int8` or `q4_0` (an INT8 / Q4_0 payload is dequantized on load) |
| `scale` | the runtime intensity the text was generated at, 0..=2 (`adapter_scale`; 0 is the base model bit for bit and is still recorded) |
| `reference_checked` | whether the PyTorch reference was compared with such a run **when the record was written** (`chat::reference_checked`, the rule every op reports: FP32 matrices at intensity 1 or 0). `false` for an INT8 / Q4_0 payload and for any other intensity: such text was produced by an engine path nothing vouches for. The reason follows from `weight_fmt` and `scale`; the record does not repeat the sentence |
| `from_log` | `true` when the adapter was read back from a log line (below); absent otherwise |

Where it comes from:

- `generate {record: true, adapter}`: the `record` carries `adapter`, per side with
  `models`. `flag_generation` and `flag_arena` keep whatever the records they are given say.
- `chat_flag` on a live session: `TurnCapture::adapter`, set per turn by the chat ops.
- `chat_flag {session_file}`, `flag_session`, and any conversation restored from a session
  file: the session-file format is frozen and has no adapter field, but a turn generated
  under an adapter logs `#N adapter: <name> (<fmt>, scale <s>, sha256 <64 hex>)`
  (`chat::adapter_log_line`), and that line is in the turn's `capture.events`.
  `flag::adapter_from_log` reads it back: `name`, `weight_fmt`, `scale`, `sha256` and a
  `reference_checked` worked out from them, with `from_log: true` and no `source`. A session
  saved before the line carried the whole hash gives its first 12 digits; a session saved
  without capture has no events and so no adapter (as it has no prompt).
- The TUI cannot run under an adapter today: it has no picker (`docs/lora.md`), its chat
  never calls `set_run_adapter`, and it does not load session files. So its playground
  and arena records pass `adapter: None`, and its chat flags, which go through the same
  `flag_chat`, find no adapter on any turn. Nothing else is needed there when a picker
  arrives: a turn that carries `TurnCapture::adapter` is recorded with it.

### Ledger

`Ledger::open(dir)` holds `flags.jsonl` and `manifest.json`
(`lain-eval/flag-ledger/v1`: record count, counts by kind, label and scope).

- `append`: the line and its newline go out in one `write` on a file opened for append,
  then `fsync`. If the file does not end in a newline (an earlier write was interrupted),
  the torn tail is cut off first. The manifest is then rewritten by write-then-rename.
- `load`: reads bytes and parses line by line; a line that is not a record (a torn tail,
  even one cut inside a multi-byte character) is skipped and counted in `Loaded::skipped`.

## Library API

Requests and results are serde types; `verdict` fields are flattened into the request.

| Function | In | Out |
|---|---|---|
| `flag::flag_chat(&conv, &tok, &ChatFlagRequest)` | `{scope, turn?, label, tags?, note?, rating?, corrected_reply?, source, model?}` | `FlagRecord` (nothing written) |
| `flag::flag_chat_to(dir, &conv, &tok, &req)` | the same | `FlagReceipt` |
| `flag::flag_session(&SessionFile, &tok, &req)`, `flag::flag_session_file_to(dir, path, &tok, &req)` | a saved session instead of a live conversation | `FlagRecord` / `FlagReceipt` |
| `flag::generation_record(&tok, &GenerationInput)` | what a generation run produced (prompt ids, `TokenStat`s, settings, `adapter: Option<&AdapterRun>`) | `GenerationRecord` |
| `flag::AdapterRef::of_run(&AdapterRun)`, `flag::adapter_from_log(&events)` | the adapter of a run; the adapter a turn's log lines name | `AdapterRef` / `Option<AdapterRef>` |
| `flag::flag_generation(&GenerationFlagRequest)` / `flag_generation_to(dir, &req)` | `{generation, label, tags?, note?, rating?, corrected_reply?, source}` | `FlagRecord` / `FlagReceipt` |
| `flag::flag_arena(&ArenaFlagRequest)` / `flag_arena_to(dir, &req)` | `{slots[], winner, tags?, note?, source}` | `FlagRecord` / `FlagReceipt` |
| `flag::record_to(dir, &FlagRecord)` | a built record | `FlagReceipt` |
| `flag::list(dir, &ListFilter)` | `{kind?, label?, scope?, model?, tag?}` | `ListReport {schema, ledger, records, skipped_lines, flags[]}` |
| `flag::get(dir, id)` | an id or a unique prefix | `FlagRecord` |
| `flag::export::export(&ExportSpec)` | `{ledger_dir, out_dir, reward_temperature?}` | `ExportReport` |
| `flag::export::derive(&records, reward_temperature)` | records | the rows, unwritten |
| `flag::model_ref(id, model_dir, tokenizer_path)` | | `ModelRef` with both SHA-256 (cached per process) |
| `flag::default_dir(root)` | | `<root>/flags` |

`FlagReceipt` is `{schema: "lain-eval/flag-receipt/v1", ledger, records, flag}` where `flag`
is a `FlagSummary {id, created_utc, source, kind, scope?, label, tags, note?, corrected,
model?, adapter?, turns, preview}` (`adapter` is the name of the record's top-level adapter). `flag_chat` refuses a conversation with an open turn, one without
an answered turn, and a `turn` that does not exist or was refused by the composer.

## Ops (CLI / MCP)

Registered in `src/ops/flag_ops.rs` (see `docs/mcp.md`). Each is one library call; `source`
is the front end the call came through: `"tui"`, `"web"`, `"mcp"` or `"cli"`. Over MCP `ledger` is required, so nothing is written to a default
location; the CLI defaults it to `flag::default_dir(root)` (`<root>/flags`).

| Op | Arguments | Result | Call |
|---|---|---|---|
| `chat_flag` | `session` (a live chat session of the server) or `session_file` (path); `scope` (`reply` \| `window` \| `conversation`), `turn?`, `label` (`good` \| `bad`), `tags?`, `note?`, `rating?`, `corrected_reply?`, `ledger?` | `FlagReceipt` | `flag_chat_to` / `flag_session_file_to`, with `model: Some(flag::model_ref(..))` so the record has the hashes. Each turn records its own adapter |
| `flag_generation` | `generation` (a `GenerationRecord`; the server builds it from its last `generate` result with `generation_record`; under `generate {adapter}` it carries `adapter`), `label`, `tags?`, `note?`, `rating?`, `corrected_reply?`, `ledger?` | `FlagReceipt` | `flag_generation_to` |
| `flag_arena` | `slots[]` (`GenerationRecord`s for one prompt), `winner` (index), `tags?`, `note?`, `ledger?` | `FlagReceipt` | `flag_arena_to` |
| `flags_list` | `ledger?`, `kind?`, `label?`, `scope?`, `model?`, `tag?` | `ListReport` | `list` |
| `flags_get` | `ledger?`, `id` | `FlagRecord` | `get` |
| `flags_export` | `ledger?`, `out_dir`, `reward_temperature?` | `ExportReport` | `export::export` |

For the hashes to be on every turn and not only on the flag, a chat op can also pass
`weights_sha256` / `tokenizer_sha256` in the `RunInfo` it gives `set_run_info`.

## TUI

The ledger is `<root>/flags` unless changed: the setting Paths, "Flag ledger directory"
(`paths.flags`, [settings.md](settings.md)), the `ledger` row of the flag dialog, or
`flag dir` at the end of the Session section of the chat's State panel (`~/` expands).
Every status message that reports a flag names the ledger file. Hashing the weights is left until
the first flag and cached.

| Where | Key | Mouse | What is written |
|---|---|---|---|
| chat | `F5` / `F6` (any focus), `g` / `b` in key mode | `+ good` / `- bad` at the head of a reply's row of figures (any reply, not only the last) | `reply` scope, good / bad |
| chat | `F7` (any focus), `f` in key mode; Flags, "Flag with a note…" | rows of the dialog: a click cycles a choice (right click: back), starts typing in a text row, runs a button; a click outside closes | the dialog's scope (`reply` with a turn, `window`, `conversation`), label, tags, note, rating, corrected reply |
| chat | `F3`, after `Ctrl-Y` replaced a reply | `record pair` under the replaced turn | `reply` scope, bad, with the turn as it was before the replacement and `corrected_reply` = the text typed: original = rejected, replacement = chosen. Nothing is written unless asked, and the offer goes away with the turn |
| playground | `F5` / `F6`, `g` / `b` in key mode | `+ good` / `- bad` at the right of the output's title row (and in the third column from 160 columns) | kind `generation` (tag `live_retune` when `q` / `k` changed the setting mid-stream) |
| arena | `F5`, `w` in key mode: the focused slot wins | `winner` in the foot of a pane; the winner's pane then shows `◆ winner` | kind `arena`: every slot of the last run, the winner, one preference per other slot |
| all views | `F8`; Flags, "Export training files"; the dialog's Export row | | `export::export` into `<ledger>/export` |

In the dialog: `↑ ↓` select, `← →` change, `Enter` types into a text row or runs a button,
`g` / `b` set the label, `r` / `w` / `c` the scope, `Ctrl-S` saves from anywhere, `Esc`
closes. The dialog is a box titled `Flag`: its fields, a rule, then its three actions with
their keys (`Ctrl-S` Save flag, `F8` Export training files, `Esc` Cancel); the choice in
force is marked (`● reply  ○ window  ○ conversation`), and a path too long for its row is
given whole in the row's balloon. A flagged turn shows `flagged good` / `flagged bad` /
`pair recorded` after its marks, and the mark that was set is bold; the State panel shows
the ledger's record count and the good / bad count of the current conversation. Every
action is a row of the action table (`src/ui.rs`), so the Flags menu, the status
row, the balloons and the key reference list it from one source. Flags, "Browse the
ledger…" opens the Lab on `flags_list`. Under `cfg(test)` the
ledger defaults to a directory under the system temp dir.

## Exports (`flag::export`)

`export(&ExportSpec)` reads the ledger and writes into `out_dir`, each file by
write-then-rename. Paths below are under `Lain-Language-Model/tools/train/` (training
repository, not distributed with this crate).

| File | Rows | Reader |
|---|---|---|
| `pairs.simpo.jsonl` | `{prompt, chosen, rejected}` + `context_key, source, chosen_flag, rejected_flag, chosen_policy, rejected_policy, chosen_reward?, rejected_reward?, chosen_adapter?, rejected_adapter?` | `train_lain.py:265-280` `load_simpo_pairs` (`--stage simpo`); reads only the first three keys |
| `rejected.jsonl` | `{prompt, rejected, critique[]}` + `reward, context_key, policy, flag_id, adapter?` | `teachers/generate_dataset.py:174-196` `load_rejected`, used by `run_rewrite_rejected` (`:199-237`, `--mode rewrite --rejected-jsonl`, `:255`), which feeds `teachers/prompts.py:155-173` `build_simpo_rewrite_prompt(context, rejected_reply, critique)` |
| `weighted.sft.jsonl` | `{text, weight}` + `reward?, context_key, policy, label, flag_id, adapter?, history_adapters?` | `train_lain.py:186-238` `build_sft_examples` with `--record-weights` (`:1215`): `weight` read at `:209-214`, loss `weighted_token_ce` `:241` |
| `sft.jsonl` | `{messages}` (or `{text}`) + `flag_id, scope, adapter?, history_adapters?`; windows and conversations only | `train_lain.py:176-183` `render_jsonl_record`, through `build_sft_examples` (`--stage sft` / `qat`) |
| `sessions/<flag id>.json` | a `chat::session::SessionFile` | none on the training side; this tool (`SessionFile::load`, `Conversation::from_session`) |
| `export.json` | the `ExportReport`: counts, `skipped` reasons, file names, `adapter_rows?` (rows that name an adapter, by file) | none |

Shapes against `src/rl.rs`: `Pair` (`src/rl.rs:348-358`), `Rejected` (`:363-370`) and the
weighted rows (`:1076-1091`) have the same reader keys. Differences are in bookkeeping only:
here `chosen_reward` / `rejected_reward` are totals (numbers, not `Reward` objects), there
is no `margin`, and rows carry `source`, flag ids, `label` and the adapter keys.

**Adapter provenance.** `policy` (and `chosen_policy` / `rejected_policy`) is the base
model's id and stays so. A row about text generated under an adapter also carries the
record's `AdapterRef`, as extra top-level keys:

| File | Key | The adapter of |
|---|---|---|
| `pairs.simpo.jsonl` | `chosen_adapter`, `rejected_adapter` | each side, beside its `*_policy`. A `correction` pair has no `chosen_adapter` (the user wrote it); a `regenerate` or `arena` pair can set the base model against an adapter, or two adapters against each other, on one model id |
| `rejected.jsonl` | `adapter` | the rejected reply |
| `weighted.sft.jsonl` | `adapter` | the row's own reply, the text after the last `<\|lain\|>` (absent on a `corrected` row: the user wrote it) |
| | `history_adapters[]` | the earlier replies in the row's prompt (`turns[].history_adapters`) |
| `sft.jsonl` | `adapter` | the row's last reply |
| | `history_adapters[]` | the earlier replies of the row, which the loader trains on as much as the last |
| `sessions/<flag id>.json` | none | the format is frozen; each adapted turn keeps its `#N adapter: …` log line |

- The keys are absent for the base model, so a ledger without adapters exports the bytes
  it always did (tested against the export the build before wrote), and `adapter_rows`
  is absent from its report.
- None of them is a key a loader reads, and none is inside `messages`: a message stays
  `{role, content}`; `tests/flag.rs` holds that. The readers themselves were run once by
  hand on the export stored in `tests/fixtures/flag/adapter/export` (not part of
  `cargo test`): `load_simpo_pairs`, `build_sft_examples` with and without
  `--record-weights`, and `load_rejected` returned the same as for those rows with the
  four keys removed.
- **Where it stops.** `run_rewrite_rejected` copies `prompt`, `rejected` and `context_key`
  into the pairs it writes and nothing else, so a pair a teacher rewrote from
  `rejected.jsonl` no longer says the rejected side ran under an adapter (join on
  `context_key` to get it back). The loaders ignore the keys: nothing on the training side
  filters or labels by adapter yet.
- When two flags give the same row (equal text), the row kept names the union of their
  `history_adapters`; its `adapter` is that of the flag it came from.

Rules:

- **One label for the scope.** A flag's label applies to every reply in its scope: a
  `window` flagged bad rejects each reply in the window. A correction applies to the
  target reply only.
- **Prompt.** For a chat turn, `prompt` is the prompt as fed up to where the reply starts
  (without the prefill; the reply starts with it). `chosen` / `rejected` end in `<|end|>`
  when the reply sits in an open `<|lain|>` turn, as `generate_dataset.py:161-165` writes
  them. The loader encodes `prompt` with `<|bos|>`, which gives the logged `prompt_ids`.
- **Pairs** come from three places (`source`):
  - `correction`: a reply with `corrected_reply`; chosen = the correction, rejected = the
    model's reply.
  - `regenerate`: two flags on the same prompt (same `context_key`, the first 16 hex digits
    of the SHA-256 of the prompt text), one good and one bad; chosen = the good reply.
    Undo / regenerate restore memory first, so the replacement answers the same prompt.
  - `arena`: the picked slot against each other slot.
  An empty rejected side becomes `uh...` (`generate_dataset.py:159-160`).
- **Rejected** rows are bad replies without a usable correction. `critique` is, in order:
  `flagged bad by a reviewer (<scope>): <tags>`, `reviewer note: <note>`, then
  `Reward.critique` (one line per failed reward component).
- **SFT rows** are prompts that were really fed, each followed by its reply:
  - `reply`, `window` and a generation: the target's prompt and reply (a window's prompt
    already holds its history and the card as fed).
  - `conversation`: the target turn, then the newest turn its prompt did not hold, and so
    on back to the start (`export::cover`). Every reply of the log is in exactly one row,
    every row has the card it was fed with, and no row is longer than the context it ran
    in. One row for the whole log would not do: both loaders keep only the first
    `seq_len + 1` tokens (`train_lain.py:219-220`).
  - `build_sft_examples` gives weight to every `<|lain|>…<|end|>` span of a row
    (`:225-235`), so the history replies inside a row are trained on too. That is why
    `sft.jsonl` takes rows only from flags on a `window` or a `conversation` (good, or
    with a correction): there the reviewer judged the history. A flag on one reply or
    one generation gives a `weighted.sft.jsonl` row only (`sft_single_reply`); that file
    also loads without `--record-weights`, as plain `text` records.
  - A row whose reply is not inside a Lain turn (a plain-text playground prompt) would
    get no weight at all and is in neither file (`sft_not_a_lain_turn`).
  - `sft.jsonl` rows are `messages` when the fed prompt splits into whole turns (the row
    then renders back to exactly the fed text, tested against a copy of
    `render_jsonl_record`), `text` otherwise. A folded prompt usually still splits: its
    "system" message is then the sink tokens and whatever the fold left before the first
    `<|end|>`, exactly as the model saw it.
- **Weight** (`weighted.sft.jsonl`, rows `{text: prompt + reply + <|end|>, weight}`):
  - a good reply: `rating / 5` (1 without a rating);
  - with `reward_temperature = T > 0`, times `exp((reward − best) / T)`, `best` being the
    highest reward among the good replies exported;
  - a corrected reply: 1;
  - a bad reply without a correction: no row.
  Weights are relative within a batch (`weighted_token_ce`), and a weight of 0 drops the
  record (`:236-237`).
- **Deterministic and deduplicated.** Records are taken in order of `created_utc`, then
  `id`; a record appended twice counts once; equal rows are written once (pairs by
  `(prompt, chosen, rejected)`, rejected by `(prompt, rejected)`, SFT by rendered text, the
  weighted row keeping the larger weight); rows are sorted. Two exports of the same set of
  records are byte-identical in every file but `export.json`, which holds the time.
- **Skipped**, with counts in `ExportReport.skipped`: `pair_chosen_equals_rejected`,
  `correction_empty`, `pair_duplicate`, `arena_winner_empty`, `arena_prompts_differ`,
  `rejected_already_corrected`, `rejected_duplicate`, `rejected_empty_prompt` (`load_rejected`
  raises on a blank prompt, `generate_dataset.py:187-188`), `sft_bad_without_correction`,
  `sft_empty_reply`, `sft_not_a_lain_turn`, `sft_single_reply`, `sft_duplicate`, `weighted_duplicate`,
  `turn_without_prompt` (a turn restored from a session without capture).
  `ExportReport.skipped_lines` counts ledger lines that could not be read.

Not covered: an arena pick writes pairs only (the winner beat the others; nobody said it
was good), and `load_simpo_pairs` silently drops a pair whose prompt alone fills
`seq_len + 1` tokens.
