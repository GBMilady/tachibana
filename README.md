# tachibana

A model lab for the Lain64 N64 language models: a native Rust engine matched against the
PyTorch reference, behind a ratatui TUI, a headless CLI and an MCP server. It is for feeling,
comparing, evaluating and probing small transformer architectures that have to run on a
Nintendo 64: quantisation, speed and memory on the console are first-class numbers here.

The models it works on ship in [`library/`](library/), the models root: `manifest.json`,
`models/<id>/{config.json,model.safetensors,golden_check.json}`, `tokenizers/lain16k.tok`,
`eval_prompts.json`, and `reference/lain_model.py`, the ground truth this engine ports.
`library/tools/export_to_safetensors.py` writes that layout from `.pt` checkpoints in
`library/checkpoints/`, which are not part of the repository.

```bash
cargo build --release
./target/release/tachibana              # TUI
./target/release/tachibana list
./target/release/tachibana bench        # tok/s: median and spread, FP32 and N64-QAT
./target/release/tachibana eval --file my.jsonl
./target/release/tachibana gen --model <id> --qat --prompt "..."
./target/release/tachibana chat --model <id> --script turns.txt   # headless multi-turn chat
./target/release/tachibana verify       # every model against its golden_check.json
./target/release/tachibana mcp          # MCP server on stdio, for agent harnesses
cargo test                                  # parity against the PyTorch reference and the C runtime
```

The models root is `--root`, else `$LAIN_MODELS_ROOT`, else the crate's `library/` (found from
the working directory or from the binary's own location).

`make test` runs the whole suite and passes when nothing fails outside
`tests/known-failures.txt` (one test, with the reason, is listed there); a plain
`cargo test --no-fail-fast` shows that test red.

Testing: a test that needs the real models root and finds no root, tokenizer or model prints
`SKIP(models-root): <file>::<test>: <what is missing>` and passes; with
`TACHIBANA_REQUIRE_ROOT=1` it fails instead, naming what is missing. Count a run's skips with
`cargo test --no-fail-fast -- --nocapture | grep -c 'SKIP('` (other classes never fail).

## Headless: operations, JSON and MCP

Every operation lives once, in `tachibana::ops`, as a function from a JSON argument object
to a JSON result object. The CLI and the MCP server are both shells over that registry, so
a harness can run everything unattended and get the same objects either way. Full reference:
[docs/mcp.md](docs/mcp.md).

```bash
tachibana <op> [flags] [--json]           # any of the 72 operations (tachibana --help lists them)
tachibana call <op> '<json arguments>'    # the same, with arguments as JSON
tachibana call --batch FILE               # one {"op", "arguments", "mem_guard"?} per line, in one process
tachibana mcp [--root DIR]                # every op as an MCP tool
```

The 72 operations (one `OpDef` each in `ops::OPS`; `tools/list` and `--help` are generated
from it, and each has a full JSON Schema: types, closed sets, required fields, defaults):

| Group | Operations |
|---|---|
| Models, text | `models`, `model_info`, `tokenize`, `generate`, `compare`, `score`, `verify` |
| Eval, bench | `eval`, `bench`, `suite`, `suite_compare` |
| Precision | `precision_matrix`, `precision_whatif`, `precision_kv`, `precision_report` |
| Bulk | `prompt_matrix`, `bulk_run`, `distill_dump` |
| Exports | `model_diff`, `watch` |
| Chat | `chat_script`, `chat_open`, `chat_send`, `chat_state`, `chat_edit`, `chat_close`, `chat_save`, `chat_load`, `scenario`, `recall`, `gates`, `budget` |
| RL, corpus | `rl_rollout`, `rl_env_open`, `rl_env_reset`, `rl_env_step`, `rl_env_close`, `corpus_stage` |
| Tracing | `probe_sites`, `trace_lens`, `trace_dla`, `trace_attn`, `trace_patch` |
| Steering | `neuron_find`, `neuron_edit`, `steer_fit`, `steer_apply`, `steer_sweep`, `moe_router` |
| Latent space | `latent_capture`, `latent_stats`, `latent_project`, `latent_neighbors`, `latent_direction` |
| Flag and capture | `chat_flag`, `flag_generation`, `flag_arena`, `flags_list`, `flags_get`, `flags_export` |
| Jobs | `job_status`, `job_cancel`, `jobs` |
| Memory governor | `resources`, `resources_policy`, `resources_preflight`, `models_loaded`, `model_unload` |
| Cart-LoRA adapters | `adapter_load`, `adapters`, `adapter_unload`, `adapter_route` |

`generate`, `compare`, `score`, `eval`, `suite` and `bench` take any number of models and
variants. Nothing caps how many models are loaded or how many jobs and chat sessions run
at once: the only brake is the memory guard, which refuses an action that would not fit
without swapping and says how to override it (`--mem-guard warn|off` on a call or a job,
before the command for the whole run, `resources_policy` until exit, or
`TACHIBANA_MEM_GUARD=off`). See [docs/resources-policy.md](docs/resources-policy.md).
The TUI is under the same governor: every view loads its models through it and has its
KV caches on its books (see [The memory guard in the TUI](#the-memory-guard-in-the-tui)).

- `suite {parallel_models: N}` loads and scores N models at once; the report is the serial
  one, in the same order.
- Unloading or evicting a model credits its bytes to the next admission at once, so
  `model_unload` followed by a load does not wait for the OS number to catch up. A chat
  session's reservation follows its context cap: raising `ctx_cap` with `chat_edit` is
  admitted like any reservation, lowering it releases.
- The flag ops mark a chat reply, window or conversation, a generation
  (`generate {record: true}`) or an arena pick as good or bad and export a ledger of flags
  to the files training reads ([docs/flag.md](docs/flag.md)). Every flag op takes its
  ledger directory explicitly; only the CLI's flag form defaults it, to `<root>/flags`.
- A steer-vector file written by `latent_direction` is read by `steer_apply` and
  `steer_sweep` (raw scales; it carries no residual norm for `norm_matched`).
- `generate`, `score`, `compare` and `chat_open` take `adapter` (a Cart-LoRA adapter file:
  an LNLR image or a LoRA state dict) and `adapter_scale`; `chat_edit {op: "set_adapter"}`
  changes a session's. An adapter is loaded on first use, reserved with the memory guard
  under its path, and stays loaded until `adapter_unload`. A result computed under one
  carries `adapter`, with `reference_checked: false` when the PyTorch reference never
  checked such a run (an INT8 or Q4_0 payload, an intensity other than 1 or 0).
  `adapter_route` says which loaded adapter the cartridge's AUTO routing would pick for a
  turn ([docs/lora.md](docs/lora.md)).
- The tracing ops and `latent_capture` reserve the activations they keep while they run
  (kind `capture` in `resources`), beside the model and its sessions.

- `--json` prints the result object and nothing else on stdout. Exit codes: 0 success,
  1 runtime failure, 2 usage error, 3 refused by the memory guard. `verify` exits 1 when a
  variant misses its golden.
- A model argument is an ID or a directory with `config.json` and `model.safetensors`, so a
  training run's export can be evaluated where it lies.
- Every result carries `schema`, `tool`, `generated_utc` and, when a model was involved, the
  SHA-256 of its weights and of the tokenizer. A seed left out is drawn and returned.
- `eval`, `bench`, `chat_script` and the long library tools are jobs, each on its own thread,
  any number at once. Over MCP they return a job status at once and
  are polled with `job_status` (`wait_ms` long poll), cancelled with `job_cancel`. `eval`
  writes `<out_dir>/<job_id>/{status.json, result.json, report.md}`; the MCP server has no
  default `out_dir`, the CLI defaults to `<root>/reports`.
- The MCP server speaks protocol revision 2026-07-28 (per-request metadata,
  `server/discover`) and still answers the `initialize` handshake of 2025-11-25 and earlier.

Example `.mcp.json` entry. `command` is the built binary, `target/release/tachibana`
under the crate directory after `cargo build --release`; give its absolute path, since an
MCP client does not start the server from the crate directory:

```json
{
  "mcpServers": {
    "tachibana": {
      "command": "<crate directory>/target/release/tachibana",
      "args": ["mcp"]
    }
  }
}
```

## Keys

`↑ ↓` model · `Enter` run · `i` edit prompt · `[ ]` built-in prompts · `t T` temperature ·
`p P` top-p · `m M` max tokens · `s S` seed (pins it) · `z` random seed every run ·
`q` FP32 ↔ N64-QAT · `k` MoE top-k (native → 2 → 4) · `n` N64 speed simulation ·
`h` logprob heat · `Tab` A/B arena (`a` / `b` assign slots) · `c` chat ·
`e` eval suite (`f` add file, `x` clear) · `r` rescan models · `Esc` stop · `?` help ·
`1`–`5` the five views (playground, arena, chat, eval suite, lab) · `F1` menu of the
current view · `F2` mouse on / off · `Ctrl-C` quit.

`q` and `k` work mid-stream in the playground: the KV cache is re-primed from what is on
screen under the new setting and generation continues. The arena runs both sides on the same
prompt and seed in lockstep; the same model in both slots becomes k=2 vs k=4 for a MoE and
FP32 vs N64-QAT otherwise.

Chat (`c`): the message box is focused. `Enter` send · `Ctrl-Y` send the text as Lain's
reply (scripted, replaces the last reply) · `Ctrl-R` regenerate · `Ctrl-Z` undo the turn ·
`Ctrl-T` token palette (the 32 specials and 26 moods) · `Tab` STATE sidebar · `Esc` stop /
normal mode, where `[ ]` switch model, `v` raw reply, `x` context view, `m M` reply cap,
`Ctrl-L` new conversation. In the sidebar: `↑ ↓` select, `← →` adjust (`- +` by 10 on bond),
`Enter` edit / toggle / run, `a` add memory (`kind:key=value`), `d` delete, `p` pin, `1`–`9`
jump to a section. The seed is random every turn in chat by default (shown on each reply's
stats line); playground and arena default to a fixed seed.

### The LAB view

`5` opens the lab: one generic front end for every operation of the registry. The op
browser lists the 72 ops in groups (typing filters them), the form is generated from the
op's JSON Schema, `Ctrl-R` runs it (job ops go to the JOBS panel, any number at once), and
the result is drawn by a renderer chosen from its schema: heatmaps, bars, tables, a
scatter, token strips, a JSON tree. An op added to `ops::OPS` appears there without a
change to the view. A form is saved and loaded as a JSON file, and a result file or a
job directory is reopened by path; nothing is written unless a path is given. Full
description: [docs/tui-lab.md](docs/tui-lab.md).

### The memory guard in the TUI

Every view loads its models through the memory governor, and its KV caches are on the
governor's books: one session per pane of a playground or arena run while the run lasts,
the chat's session at its context cap from its first turn until the chat view is left or
another model is selected, and whatever a lab op reserves. The eval view's loads are checked too; it reserves no session for the variant
it scores. The status line shows `MEM <policy> · <reserved> / <available>`.

- A load, session or job that would not fit is not started. A dialog shows the numbers
  and asks: `1` run anyway (this run) · `2` this session (this view) · `3` until exit ·
  `Esc` cancel.
- `Ctrl-G` in the lab, or a click on `MEM`, walks the until-exit policy: default → off →
  enforce → default.
- Under policy `warn` (`TACHIBANA_MEM_GUARD=warn`, or `mem_guard: "warn"` in a lab form) a
  run that does not fit goes ahead and the warning is shown on the status line.
- `TACHIBANA_MEM_LIMIT_MB=<MiB>` adds an ask-first budget to the arena, apart from the
  governor: an arena run that would load more than that (twice the size of
  `model.safetensors` for each model not yet loaded) raises the same dialog before the
  governor is asked. Unset, only the governor decides. It applies to the TUI's arena
  only: not to the CLI, the MCP server or the other views.

## Chat and the Lain token protocol

The chat view (`c`) and `tachibana chat` run a multi-turn Lain-at-NAVI conversation the
way the cartridge would, with the whole 32-token special set live:

| IDs | Tokens | What happens here |
|---|---|---|
| 0–5 | `<|bos|> <|eos|> <|sys|> <|user|> <|lain|> <|end|>` | turn template `<|sys|>…<|end|>\n<|user|>…<|end|>\n<|lain|>…<|end|>`; control tokens the model emits render as nothing |
| 6–9, 23 | `[U:` `|B:` `|M:` `]` `|E:` | the memory card `[U:name|B:tier(a,t,p,w)|M:facts|E:episodes]` built from agent memory and placed in the system turn each turn |
| 10–18 | `<mem:fact:` … `<mem:note:` `<mem:name=` `<mem:nick=` `<mem:forget=` | executed on model output: upsert / rename / forget in the 128-entry memory |
| 19, 20, 24 | `<rel:` `<mood:` `<ep:` | bond deltas, portrait expression (26 moods), abstractive episode into the 32-slot ring |
| 21 | `<tool:` | recorded as tool state. `chat_memory.c` does not execute it yet; the N64 prints it verbatim (switch "tool sim" off to see that) |
| 22 | `>` | closes every tag |
| 25–31 | `<|rsv2|>` … `<|rsv8|>` | reserved; counted if the model ever emits one |

`src/agent.rs` is a port of the game's `src/chat/chat_memory.c` (memory, heuristic extraction
from user turns, tag parser and streaming tag filter, retrieval, card formatter, episode ring,
slur guard), checked line for line against the real C by `tests/agent.rs`
(`tools/gen_agent_fixture.sh <SeriaLLM-Experiments-LaiN64/src/chat>` regenerates the
expected output). `src/chat.rs` holds the conversation engine:

- **KV modes**, as `chat_engine.c`: `reset`, `prefix` (reuse the longest common prefix of the
  previous session) and `stream` (StreamingLLM: an over-long prompt is folded to its first 4
  tokens + the newest tail, and generation rolls the KV window by 8 positions at the cap).
  The roll reproduces `lain_arch_shift_kv`: cached K keeps the RoPE rotation of the position
  it was written at, so after the first roll new keys reuse positions `ctx-8 .. ctx-1`
  every 8 tokens.
- **Prompt composition** is this tool's design; the shipped C composer is the plain-text
  TinyStories path. Every mode keeps the card and drops the oldest whole turns until the
  reply budget (`<= ctx / 2`, `>= 32`) fits. `history: all` in `stream` instead sends every
  turn and lets the fold cut it, which removes the card (the turn says so).
- **Context cap** can be set above the model's `seq_len` (up to 16384). The engine matches
  the reference at 4096 tokens on the 512-token models, but the N64 runtime clamps to
  `seq_len`, so a larger cap is a what-if.
- **Stop mode**: `<|eos|>`+`<|end|>` (reference `generate()`), `<|eos|>` only (what
  `chat_engine.c` does today), or also on role tokens.
- **Scripted Lain replies** (`Ctrl-Y`, or `<` lines in a `chat --script` file) go through
  the same path as model output, so the tag protocol can be tested with a model that does
  not emit it yet. Undo / regenerate restore memory to before the turn.
- With the card on, the head of the prompt changes every turn (each turn adds an episode to
  `|E:`), so prefix reuse breaks near the front and the whole prompt is re-primed. The
  per-turn stats show reused / fed positions and an N64 time estimate from the model's
  `n64_tps`.

Not simulated: the `chat_mood.c` keyword valence (episodes get valence 0, no valence-driven
bond drift) and per-turn Cart-LoRA routing. A chat session runs on the base model, or under
the one adapter it is given (`chat_open {adapter}`, `chat_edit {op: "set_adapter"}`; the
TUI's chat view has no adapter picker); the `adapter_route` op reports which bank the
cartridge's AUTO routing would pick for a turn, and attaches nothing.

## Layout

| | |
|---|---|
| `src/tok.rs` | LNKT v1 tokenizer (port of `make-lain-tok.py`, heap merge of `fast_tok.py`) |
| `src/quant.rs` | fake-quant: Q4-g32/g64, Pareto4, Ternary3 (group / row / col / head), BF8-g32, INT8 KV |
| `src/model.rs` | loader + the forward pass as one incremental KV-cache step (`Session::step`) |
| `src/gen.rs`, `src/sample.rs` | lockstep streaming generation, temperature / nucleus sampling |
| `src/agent.rs` | port of the game's `chat_memory.c`: agent memory, tag protocol, memory card |
| `src/chat.rs` | multi-turn chat: prompt composer, KV reset / prefix / stream, token protocol |
| `src/eval.rs` | CE / PPL, ReLU² sparsity, MoE expert load, Markdown + JSON report |
| `src/registry.rs` | model discovery and support checks |
| `src/lora.rs` | Cart-LoRA adapters: the LNLR v1 image, LoRA state dicts, the cartridge's routing rule ([docs/lora.md](docs/lora.md)) |
| `src/resources.rs` | the memory governor: machine probe, size estimates, reservations, policy scopes |
| `src/eval/`, `src/precision/`, `src/bulk/`, `src/modeldiff.rs`, `src/watch.rs`, `src/chat/`, `src/rl/`, `src/corpus/`, `src/trace/`, `src/steer/`, `src/latent/`, `src/flag.rs` | the library tools behind the wrapped ops, one doc each under `docs/` |
| `src/ops/` | every operation as JSON in, JSON out: the registry the CLI and MCP share; job manager |
| `src/mcp/` | MCP server on stdio (2026-07-28, plus the legacy handshake) |
| `src/main.rs` | argument parsing and human rendering of the ops' results |
| `src/tui/` | the ratatui app |
| `tools/gen_fixtures.py` | regenerates `tests/fixtures/` from the reference (needs torch) |

Everything runs through `Session::step`, one token at a time, including the parity tests.
Playground and arena stop at the trained context (`seq_len`); a longer prompt keeps its most
recent `seq_len - 1` tokens. Eval cuts longer documents into `seq_len` windows. Chat has its
own context cap and KV modes (above).

## Parity notes

- FP32 matches the reference to ~2e-6 on logits at every tested position.
- N64-QAT weights are bit-identical to torch's fake-quant (checked by SHA-256 per tensor).
  That needs torch's exact f32 summation order for the ternary absmean scale
  (`quant.rs`, `multi_row_sum`): a 1-ulp difference in a scale flips the weights sitting on
  a rounding boundary.
- INT8 KV and BF8 activation fake-quant round to a grid. The reference computes a sequence
  in batched BLAS calls and this engine steps token by token, so pre-rounding values differ
  at the ulp level and an occasional level flips; a flip persists in the KV cache. QAT
  logits therefore match the reference exactly (~1e-6) up to the first flip and only
  approximately after it: on a 281-token prompt the worst position has logit MAE 2e-3 to
  4e-2 (max 0.15) and the sequence CE agrees within 8e-4 nats.
- A model with BF8 activations (`act_bf8_qat`) has ~24k rounding sites per token and flips
  within a few tokens, so its 13-token `qat_sim` golden cannot be met at 1e-4:
  `golden_qat_sim_every_model` fails for it (A10-R2F-BF8-ScaleFree: top-8 MAE 7.8e-3) and is
  left failing rather than loosened. The reference shows the same sensitivity to a 1e-7
  perturbation of its own input. 8 of the 9 `p2-*` profiles in the reference set
  `act_bf8_qat`, so expect the same for most Phase 2 exports.
- A model whose tensors do not match the reference inventory for its config (LoRA tensors
  inside `model.safetensors`, parameters this build does not know) is marked unsupported
  and not run. A Cart-LoRA adapter kept as a file of its own runs on its base model through
  the `adapter` argument.
