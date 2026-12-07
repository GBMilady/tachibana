# Chat lab

Repeatable measurements on top of the chat engine (`src/chat.rs`): what could only be watched
in the TUI becomes a function with a JSON spec and a JSON result. Four modules, declared
from `src/chat.rs`; the engine itself is unchanged.

| Module | What it answers |
|---|---|
| `chat::session` | Save a conversation (settings, agent memory, mood, transcript, counters) and get the same next prompt back. |
| `chat::scenario` | Does a scripted conversation leave the state it should? Plus the G-MEM recall gate. |
| `chat::gates` | Does a model follow the tag protocol, by training's validator and by what the cartridge does? |
| `chat::budget` | What does a turn cost on the N64 under each KV mode and card mode? |

Every `run` takes `cancel: &AtomicBool` and a progress closure; specs and reports are serde
types. The ops over them are `chat_save` and `chat_load` (session files), `scenario`,
`recall`, `gates` and `budget` ([mcp.md](mcp.md)): each takes the module's spec as `spec`
and returns its report as `report`, from the CLI, the MCP server and the TUI's lab view.
Tests: `tests/chat_lab.rs` (needs the models root for a tokenizer, as
`tests/chat.rs` does; writes only under the system temp dir).

## Session files (`chat::session`)

`Conversation::to_session()` / `Conversation::from_session()`, `SessionFile::{save, load}`.
Schema `lain-eval/chat-session/v1`:

```json
{
  "schema": "lain-eval/chat-session/v1",
  "config": { "card": "verbose", "kv_mode": "stream", "ctx_cap": 512, "history": "fit", "stop": "eos+end", "...": "..." },
  "memory": { "user_name": "Kirt", "affinity": 14, "entries": [ { "kind": "fact", "key": "cat", "text": "cat is named Mika", "importance": 7, "valence": 0, "pinned": true, "model": true } ], "episodes": [ { "summary": "Kirt teased Lain, she blushed", "flags": 2 } ], "tools": [ { "key": "outfit", "value": "bear_pajamas" } ] },
  "mood": "smile_closed",
  "turns": [ { "user": "...", "raw": "<mood:smile>...<mem:...>", "visible": "...", "stop": "scripted", "stats": { } } ],
  "specials_emitted": [0, 0, "…32 counters"],
  "log": ["#1 lain: mood smile"]
}
```

- The agent memory is mirrored field for field (`MemoryFile`); `agent.rs` stays the port of
  `chat_memory.c` and has no serde.
- Loading is strict. A memory the SRAM layout cannot hold is refused: text of 68+ bytes,
  keys of 16+, names of 24+, episode summaries of 42+, non-ASCII, more than 128 entries or
  32 episodes, bond axes out of range, unknown kind or mood.
- `ConfigSpec` has every setting optional. A session file writes all of them; scenarios and
  budget runs set only what they need. Unknown keys are an error.
- Not carried: the KV session (the next turn re-primes) and the per-turn undo snapshots
  (undoing a restored turn removes it from the transcript without rolling memory back).
- A conversation with an open turn cannot be saved.

## Scenarios (`chat::scenario`)

A JSON scenario is settings, an optional starting memory, and steps
`{user, scripted_reply?, expect?}`. A step with `scripted_reply` runs no model: the reply is
processed exactly as model output, so tags execute. A step without one is generated
(greedy unless the scenario sets `temperature`). Example:
`tests/fixtures/chat_lab/scenario_memory.json`.

`expect` (all optional; text matches are case-insensitive substrings):

| Field | Asserts |
|---|---|
| `visible_contains`, `visible_not_contains`, `raw_contains` | on the turn's visible / raw reply |
| `card_contains`, `card_not_contains` | on the memory card injected for this turn |
| `mood`, `mood_first` | expression set by the turn; reply began with a valid `<mood:…>` |
| `name`, `nick`, `tier` | identity and bond tier after the step |
| `memory: [{key, kind?, value?, value_contains?, absent?}]` | a memory entry by normalised key |
| `bond_delta: {affinity?, trust?, playfulness?, wired?}` | exact change over the step (heuristics + tags) |
| `tags`, `tags_min` | control tags the parser executed |
| `stop` | `scripted`, `max_tokens`, `context_full`, `cancelled`, `token:<id>` (`token:5` = `<|end|>`) |
| `role_tokens_max`, `tools`, `episode_contains` | role tokens in the reply, recorded tool state, newest episode |

`scenario::run(&scenario, &tok, model, &variant, &cancel, &mut progress)` returns per-step
results with one line per failed assertion, `passed`, and `failed_step`. A model is needed
only for generated steps.

### G-MEM (`scenario::recall`)

`eval_lain.py` names a G-MEM gate (grounded recall on `[M:…]` / `[E:…]` prompts versus
empty-card hallucination) in its docstring and never computes it. `recall` does: each case
is a memory holding a fact, a question, and the strings that count as the answer. The
question is asked twice in fresh conversations, once with that memory and once with an empty
one. Reported: recall % with the fact in the card, the same answer % with an empty card,
and how many cards did not actually carry the fact (retrieval or the 384-byte cap dropped
it). Thresholds (`recall_min_pct`, `empty_card_max_pct`) are optional: none are documented
upstream.

## Gates (`chat::gates`)

Port of the rollout half of `tools/train/eval_lain.py` (`evaluate`, lines 102-146). For each
JSONL record (`text`, or `messages` rendered as training does) cut at its last `<|lain|>`,
generate a reply (greedy, 64 tokens by default), then measure. Tag correctness is reported
twice, because the two numbers answer different questions:

- **Validator view: training's G-TAG.** `eval_lain.py` takes tag-syntax % from the dataset
  validator. `gates::scan_turn_tags` is a port of `scan_turn_tags` / `validate_control_tag`
  (`validate_lain_dataset.py`) with their codes: `unclosed_tag`, `unknown_tag`,
  `tag_too_long`, `tag_wrong_role`, `mem_missing_eq`, `mem_pipe_syntax`, `mem_empty_key`,
  `mem_empty_value`, `mem_key_len`, `mem_value_len`, `mem_missing_kind`, `mem_bad_kind`,
  `rel_empty`, `rel_syntax`, `rel_bad_axis`, `rel_bad_delta`, `rel_delta_range`,
  `mood_unknown`, `ep_empty`, `ep_too_long`, `tool_syntax` (warnings: `mem_case`,
  `mood_case`, `rel_large_delta`, `rel_dup_axis`, `trailing_lt`). A reply is valid when it
  has no error. Gate: >= 99.5 % (the docstring's threshold).
- **Cartridge view.** The reply run through `agent::Memory::process_model_output`. The C
  parser does not classify bad tags: it prints an unrecognised `<...>` verbatim and reports
  a refused upsert with a negative index. Reported: tags executed, upserts refused, and
  replies with tag-like text left on screen.

Also: mood-first rate (`reply.lstrip().startswith("<mood:")`), assistant-slop phrases
(`ASSISTANT_SLOP_RE`, matched by hand), 4-gram repetition loops, role tokens inside replies,
replies that hit the token cap. Only the tag-syntax gate is judged by default; the others
take optional thresholds (`mood_first_min_pct`, `slop_max`, `loops_max`, `leaked_max`).

`GateSource::Replies` assesses given texts with no model, which is how the gates themselves
are tested.

### Where the two views disagree

| Reply contains | Validator | Cartridge |
|---|---|---|
| `<think>…</think>`, `<b>` | `unknown_tag` | printed verbatim |
| `<mood:happy>` (not one of the 26) | `mood_unknown` | printed verbatim; still counts as mood-first for `eval_lain.py` |
| `<tool:outfit=cyberia>` | valid | printed verbatim (`apply_tag` has no `<tool:` case) unless `sim_tools` |
| `<mem:fact:k=` + 68-char value | `mem_value_len` | accepted, value truncated to 67 |
| `<ep:` + 42+ chars | `ep_too_long` | accepted, cut to at most 41 |
| `<mem:cat=Mika>` (no kind) | `mem_missing_kind` | accepted as a `note` |
| `<mem:fact:=v>` / `<mem:note:!!!=v>` | `mem_empty_key` | accepted under the key `note` |
| `<rel:love=+3>`, `<rel:aff=lots>`, `<rel:>` | `rel_bad_axis` / `rel_bad_delta` / `rel_empty` | `<rel:love=+3>` and `<rel:aff=lots>` are consumed with no effect; `<rel:>` is printed |
| `<rel:aff=+500>` | `rel_delta_range` | accepted, clamped to +100 |
| `<MOOD:BLUSH>` | warning only | accepted (case-insensitive) |
| prose `if a<b then` | `unclosed_tag` | plain text |
| `<|user|>` inside a reply | `unknown_tag` | nothing shown (control token) |

### Differences from the reference rollout

- The reference re-runs the model on the last `seq_len` tokens every step. This engine keeps
  a KV cache, so a prompt that would not leave room for the reply keeps its most recent
  `seq_len - max_new_tokens` tokens (`truncated_prompts` counts them).
- `ASSISTANT_SLOP_RE` ends in `\b`. `certainly!` ends in a non-word character, so it matches
  only when a word character follows the `!` directly (`Certainly!here` matches,
  `Certainly! Here` does not). Kept as written, so the count agrees with training.
- `\d` is ASCII digits, `\b` uses Unicode alphanumerics and `_`.

### Fixtures

`tools/gen_gate_fixtures.py <training-tools dir>` imports `validate_lain_dataset` (and
`eval_lain.ASSISTANT_SLOP_RE` when torch is there) from the directory it is given, runs the
82 hand-written replies of `tests/fixtures/chat_lab/replies.jsonl` through `scan_turn_tags`,
and writes `validator_expected.json`. The Rust port must return the same error codes,
warning codes and turn flags for every reply, and agree with the regex on slop. The script
re-implements nothing, writes no bytecode into the training tree, and records no path. The
expected file tracks the validator as it is in the working tree at generation time; rerun
the script when `validate_lain_dataset.py` changes.

## Turn-latency budget (`chat::budget`)

Plays a fixed list of user messages for N turns (replies are generated, so the transcript
grows) under each KV mode x card mode combination and reports per turn: prompt tokens,
positions reused from the previous session, positions that had to be computed (`fed`),
tokens generated, turns in context / dropped, and the N64 estimates

- time to first token = `fed / n64_tps`
- reply time = `generated / n64_tps`
- INT8 KV bytes at the turn's context fill (`chat::n64_kv_bytes`)

`n64_tps` is the model's own metadata, passed in the spec. A prefill position is counted as
a full token, which is an upper bound (prefill skips the classifier). Counts are
deterministic for a fixed seed; Mac wall-clock time is left out on purpose so reports can be
compared byte for byte.

Print a table for a real model:

```bash
LAIN_BUDGET_MODEL=A10-R2F-BF8-ScaleFree LAIN_BUDGET_TURNS=20 cargo test --test chat_lab -- --ignored --nocapture budget_sample
```
