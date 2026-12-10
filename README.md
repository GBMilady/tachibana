# tachibana

A model lab, networked cluster daemon, 3D interpretability observatory, and autonomous
agent harness for the Lain64 N64 language models: a native Rust engine matched against the
PyTorch reference, behind a ratatui TUI, an authenticated web UI, a headless CLI, a
Visual DAG Workflow Compositor, a Jupyter-style TachibanaScript notebook kernel, and
dual-transport MCP servers (stdio and Streamable HTTP `/mcp`), all over one bus and one
registry of 128 operations. It is for feeling, comparing, evaluating and probing small
transformer architectures that have to run on a Nintendo 64: quantisation, speed and
memory on the console are first-class numbers here.

The models it works on ship in [`library/`](library/), the models root: `manifest.json`,
`models/<id>/{config.json,model.safetensors,golden_check.json}`, `tokenizers/lain16k.tok`,
`eval_prompts.json`, and `reference/lain_model.py`, the ground truth this engine ports.
`library/tools/export_to_safetensors.py` writes that layout from `.pt` checkpoints in
`library/checkpoints/`, which are not part of the repository.

```bash
cargo build --release
./target/release/tachibana              # TUI (or add --connect URL --token TOK for remote daemon)
./target/release/tachibana web          # local browser app (127.0.0.1 only, single-use code)
./target/release/tachibana serve --bind 0.0.0.0:7164   # production async daemon (auth, RBAC, TLS, /mcp, cluster)
./target/release/tachibana auth init    # initialize Argon2id admin & scoped Bearer API keys
./target/release/tachibana list
./target/release/tachibana bench        # tok/s: median and spread, FP32 and N64-QAT
./target/release/tachibana eval --file my.jsonl
./target/release/tachibana gen --model <id> --qat --prompt "..."
./target/release/tachibana chat --model <id> --script turns.txt   # headless multi-turn chat
./target/release/tachibana verify       # every model against its golden_check.json
./target/release/tachibana mcp          # MCP server on stdio (or --connect URL for remote bridge)
cargo test                                  # parity against the PyTorch reference and the C runtime
```

## Documentation Index

| Topic | Guide |
|---|---|
| System architecture & bus | [docs/architecture.md](docs/architecture.md) |
| Production security, Argon2id auth, RBAC, path sandbox & audit | [docs/security.md](docs/security.md) |
| Deploying `tachibana serve`, TLS, reverse proxies & `--connect` clients | [docs/deployment.md](docs/deployment.md) |
| Multi-node Cluster Mesh federation, dispatch & broadcast | [docs/cluster.md](docs/cluster.md) |
| Lab Visual DAG Compositor, TachibanaScript Notebooks & Scheduler | [docs/workflows.md](docs/workflows.md) |
| Autonomous Agent Harness, Streamable HTTP `/mcp`, budgets & artifacts | [docs/agent-harness.md](docs/agent-harness.md) |
| 3D Interpretability Observatory, Holo Lattice & `trace_flow` | [docs/observatory.md](docs/observatory.md) |
| Full 128-operation registry & MCP protocol | [docs/mcp.md](docs/mcp.md) |
| Terminal UI & Lab | [docs/tui.md](docs/tui.md), [docs/tui-lab.md](docs/tui-lab.md), [docs/settings.md](docs/settings.md) |
| Web UI, security & self-test | [docs/web.md](docs/web.md) |
| Contributing, security policy & changelog | [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), [CHANGELOG.md](CHANGELOG.md) |

The models root is `--root`, else `$LAIN_MODELS_ROOT`, else the setting "Models root" for a
run that reads settings, else the crate's `library/` (found from the working directory or
from the binary's own location).

The TUI keeps its settings (sampling defaults, chat defaults, paths, the memory guard, the
theme) in one file in the user's configuration directory and saves to it from its Settings
tab. A headless run reads that file only when its command line says so, so a pipeline is
never changed by what somebody saved: [docs/settings.md](docs/settings.md).

The web UI is the TUI's app in a browser: the same views, menus, keys and themes, served
by `tachibana web` on the loopback address only, behind a single-use code. Its page is a
React and TypeScript app in `web/`; `make build` builds the page and the release binary
with the page in it, while `cargo build` alone needs no Node and gives a binary whose web
command says how to build the page. How to use it, how it is secured and how the page is
built: [docs/web.md](docs/web.md).

`make test` runs the whole suite and passes when nothing fails outside
`tests/known-failures.txt` (one test, with the reason, is listed there); a plain
`cargo test --no-fail-fast` shows that test red.

`make check-docs` checks this file and `docs/` against the code (setting keys, flags,
labels, counts, links), and `make docs` rewrites the blocks of the docs that are generated
from it: the settings tables and the list of themes (`tools/gen_docs.py`,
`tools/check_docs.py`).

Testing: a test that needs the real models root and finds no root, tokenizer or model prints
`SKIP(models-root): <file>::<test>: <what is missing>` and passes; with
`TACHIBANA_REQUIRE_ROOT=1` it fails instead, naming what is missing. Count a run's skips with
`cargo test --no-fail-fast -- --nocapture | grep -c 'SKIP('` (other classes never fail).

## Headless: operations, JSON and MCP

Every operation lives once, in `tachibana::ops`, as a function from a JSON argument object
to a JSON result object. The CLI and the MCP server are both shells over that registry, so
a harness can run everything unattended and get the same objects either way. The TUI and
the web UI are clients of the same registry through one bus (`src/bus.rs`: one path for a
call, one stream of events), so what a person does in a view and what a harness does with a
tool are the same operations. Full reference: [docs/mcp.md](docs/mcp.md).

```bash
tachibana <op> [flags] [--json]           # any of the 128 operations (tachibana --help lists them)
tachibana call <op> '<json arguments>'    # the same, with arguments as JSON
tachibana call --batch FILE               # one {"op", "arguments", "mem_guard"?} per line, in one process
tachibana mcp [--root DIR]                # every op as an MCP tool

# settings flags, before the command (for mcp also after it); without them a headless run reads none
tachibana --settings shared <op> ...      # fill arguments left out from the user's saved settings
tachibana --settings FILE --profile NAME <op> ...   # from a settings file and one of its profiles
tachibana --no-settings                   # the TUI on built-in defaults: nothing read, nothing saved
tachibana mcp --settings-write            # this server may write the settings file the TUI reads
```

The 128 operations (one `OpDef` each in `ops::OPS`; `tools/list` and `--help` are generated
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
| Tracing | `probe_sites`, `trace_lens`, `trace_dla`, `trace_attn`, `trace_patch`, `trace_flow` |
| Steering | `neuron_find`, `neuron_edit`, `steer_fit`, `steer_apply`, `steer_sweep`, `moe_router` |
| Latent space | `latent_capture`, `latent_stats`, `latent_project`, `latent_neighbors`, `latent_direction` |
| Flag and capture | `chat_flag`, `flag_generation`, `flag_arena`, `flags_list`, `flags_get`, `flags_export` |
| Jobs | `job_status`, `job_cancel`, `jobs` |
| Memory governor | `resources`, `resources_policy`, `resources_preflight`, `models_loaded`, `model_unload` |
| Cart-LoRA adapters | `adapter_load`, `adapters`, `adapter_unload`, `adapter_route` |
| Settings | `settings_get`, `settings_set`, `settings_write`, `settings_profile` |
| Runs | `prompts`, `run_plan`, `run_start`, `run_retune`, `run_stop`, `run_state`, `run_flag`, `run_close` |
| Front end | `events`, `describe`, `result_view`, `form_save`, `form_load`, `fs_list` |
| Security & RBAC | `auth_whoami`, `auth_users`, `auth_user_upsert`, `auth_user_delete`, `auth_keys`, `auth_key_create`, `auth_key_revoke`, `audit_log` |
| Cluster mesh | `cluster_nodes`, `cluster_node_add`, `cluster_node_remove`, `cluster_dispatch`, `cluster_broadcast` |
| Agent harness & artifacts | `harness_run`, `harness_status`, `harness_list`, `harness_control`, `artifacts_list`, `artifact_read` |
| Lab DAG workflows & dataflow | `workflow_validate`, `workflow_run`, `workflow_status`, `workflow_save`, `workflow_load`, `workflow_list`, `workflow_delete`, `data_transform`, `prompt_template`, `batch_fanout` |
| Scripting, notebooks & scheduler | `script_run`, `script_compile`, `notebook_list`, `notebook_save`, `notebook_load`, `schedule_create`, `schedule_list`, `schedule_control` |

`generate`, `compare`, `score`, `eval`, `suite` and `bench` take any number of models and
variants. Nothing caps how many models are loaded or how many jobs and chat sessions run
at once: the only brake is the memory guard, which refuses an action that would not fit
without swapping and says how to override it (`--mem-guard warn|off` on a call or a job,
before the command for the whole run, `resources_policy` until exit,
`TACHIBANA_MEM_GUARD=off`, or the setting Memory guard, Policy). See [docs/resources-policy.md](docs/resources-policy.md).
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
  SHA-256 of its weights and of the tokenizer. A seed left out is drawn and returned. A
  run started with `--settings` or `--profile` adds a `settings` block to every result the
  settings touched: the file, its SHA-256 and what was applied
  ([docs/settings.md](docs/settings.md)).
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

## The TUI

`tachibana` with no command opens the TUI. Full description, with frames at three sizes,
every menu and every key: [docs/tui.md](docs/tui.md).

```
 ● NAVI tachibana   Model  Sampling  View  Playground  Flags  Tools  Help   ▸ Run
  1 Playground  2 Arena       3 Chat        4 Eval        5 Lab         6 Settings
```

- **The menu bar** (`F1`, `F10`, or a click) lists everything the app can do, with each
  entry's current value and key: Model, Sampling, View, a menu named after the view in
  front, Flags, Tools, Help. The run button after the menus is the one filled control:
  Run, Run both, Send, Run eval, Run op, and Stop while something runs (`Enter` and `Esc`).
- **Six tabs**, `1` to `6`: Playground (one model, one prompt), Arena (two or more models
  on the same prompt and seed, with a token-by-token comparison), Chat (multi-turn, with
  the agent memory and the token protocol), Eval (the eval suite), Lab (every operation
  behind a generated form) and Settings. A line under each tab reports its view (slots,
  turns, eval progress, running jobs), and the memory guard's readout is at their right.
- **The strip** above the status row holds the view's adjustable values (temperature,
  top-p, max tokens, seed, precision, MoE top-k, pace, log-prob colours) and its
  file-level actions. Click, right click and the wheel change a value.
- **The status row** has the last message at the left and the keys of the focused pane at
  the right; it always ends with `F1 menus` and `? explain`.
- **`?` explains.** With anything focused, `?` opens a balloon that says what it is, its
  value, its range and its keys (`F9` does the same while typing); resting the pointer on
  a thing does too. `?` again opens the key reference.
- **`Tab`** moves between the panes of a view; the focused pane shows a caret before its
  title.
- **Themes.** Eighteen, among them Copland (the default), Night, Silver (light), Classic
  (the earlier look) and community palettes; View, Theme previews them. Colours are
  roles, and no state is shown by colour alone: `NO_COLOR` draws with attributes and
  words.
- **The Settings tab** (`6`) lists every setting with where its value comes from. A change
  there is applied and saved at once; a key or a control in a view changes the session
  only ([docs/settings.md](docs/settings.md)).

The keys that carry most of the work: `↑ ↓` model · `Enter` run · `Esc` stop · `i` edit
the prompt · `[ ]` built-in prompts · `t T` temperature · `p P` top-p · `m M` max tokens ·
`s S` seed (pins it) · `z` random seed every run · `q` FP32 / N64-QAT · `k` MoE top-k
(native, 2, 4) · `n` pace the output at N64 speed · `h` colour tokens by log-prob ·
`Space` model actions · `r` rescan models · `F5` / `F6` flag good / bad · `F8` export
training files · `F2` mouse on / off · `Ctrl-G` memory guard until exit · `Ctrl-C` quit.

`q` and `k` work mid-stream in the playground: the KV cache is re-primed from what is on
screen under the new setting and generation continues. The arena runs every slot on the
same prompt and seed in lockstep; the same model in both slots becomes k=2 vs k=4 for a
MoE and FP32 vs N64-QAT otherwise.

Chat (`3`, or `c`): the message box is focused. `Enter` send · `Ctrl-Y` send the text as
Lain's reply (scripted, replaces the last reply) · `Ctrl-R` regenerate · `Ctrl-Z` undo the
turn · `Ctrl-T` token palette (the 32 specials and 26 moods) · `Tab` towards the State
panel · `Esc` stop / key mode, where `[ ]` switch model, `v` raw replies, `x` context
view, `m M` reply cap, `Ctrl-L` new conversation. In the State panel: `↑ ↓` select, `← →`
adjust, `Enter` edit / toggle / fold, `a` add memory (`kind:key=value`), `d` delete, `p`
pin, `1`–`9` jump to a section. The seed is random every turn in chat by default (shown
with each reply); playground and arena default to a fixed seed.

### The Lab view

`5` opens the lab: one generic front end for every operation of the registry. The
operations list has the 128 ops in 22 groups (typing filters them), the form is generated
from the op's JSON Schema, `Ctrl-R` runs it (job ops go to the Jobs pane, any number at
once), and the result opens on a summary and is then drawn by a renderer chosen from its
schema: heatmaps, bars, tables, a scatter, token strips, a JSON tree. An op added to
`ops::OPS` appears there without a change to the view. A form is saved and loaded as a
JSON file, and a result file or a job directory is reopened by path; nothing is written
unless a path is given. Full description: [docs/tui-lab.md](docs/tui-lab.md).

### The memory guard in the TUI

Every view loads its models through the memory governor, and its KV caches are on the
governor's books: one session per pane of a playground or arena run while the run lasts,
the chat's session at its context cap from its first turn until the chat view is left or
another model is selected, and whatever a lab op reserves. The eval view's loads are checked too; it reserves no session for the variant
it scores. The readout at the right of the tabs shows `<policy>  <reserved> / <available>`.

- A load, session or job that would not fit is not started. A dialog (`Memory guard`)
  shows the numbers and asks: `1` run anyway (this run) · `2` this session (this view) ·
  `3` until exit · `Esc` cancel. None of the three is saved.
- `Ctrl-G` in any view, a click on the readout, or Tools, "Memory guard until exit" walks
  the until-exit policy: default, off, enforce, default.
- The saved policy is Settings, Memory guard, Policy; `TACHIBANA_MEM_GUARD` outranks it.
  Under policy `warn` (either of the two, or `mem_guard: "warn"` in a lab form) a run that
  does not fit goes ahead and the warning is shown on the status row.
- Settings, Arena, "Ask before loading more than" (or `TACHIBANA_MEM_LIMIT_MB=<MiB>`) adds
  an ask-first budget to the arena, apart from the governor: an arena run that would load more than that (twice the size of
  `model.safetensors` for each model not yet loaded) raises the same dialog before the
  governor is asked. Off, only the governor decides. It applies to the TUI's arena
  only: not to the CLI, the MCP server or the other views.

## Chat and the Lain token protocol

The chat view (`3`) and `tachibana chat` run a multi-turn Lain-at-NAVI conversation the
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
- **Context cap** can be set above the model's `seq_len` (`chat_open` takes up to 65536; the
  chat view's presets stop at 16384). The engine matches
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
| `src/ops/` | every operation as JSON in, JSON out: the registry every front end shares; job manager |
| `src/bus.rs` | the bus: one path for a call (who calls, through which door), one stream of events, cancellation, pacing |
| `src/runs.rs` | a run of the playground or the arena as a session behind operations: the token stream, pacing, retune, comparison |
| `src/ui.rs`, `src/themes.rs` | the tables every front end draws from: actions, menus, keys, views, panes, dialogs, columns; the themes |
| `src/web/`, `build.rs` | the web server (`tachibana web`: HTTP on the standard library, loopback only) and the script that embeds the built page ([docs/web.md](docs/web.md)) |
| `web/` | the page of the web UI: React and TypeScript, built into `web/dist` by `make web` |
| `src/mcp/` | MCP server on stdio (2026-07-28, plus the legacy handshake) |
| `src/settings.rs` | the settings: one table of every setting, the settings file, profiles, and the one place a setting fills an operation's argument ([docs/settings.md](docs/settings.md)) |
| `src/main.rs` | argument parsing and human rendering of the ops' results |
| `src/tui/` | the ratatui app, a client of the bus: the frame, the menus drawn from the action table, one file per view ([docs/tui.md](docs/tui.md)) |
| `tools/themes.json`, `tools/gen_themes.py` | the themes' colour values, and the script that writes the table of `src/themes.rs` from them |
| `tools/gen_docs.py`, `tools/check_docs.py` | the generated blocks of the docs (from `settings_get --json` and `tools/themes.json`), and the check of the docs against the code |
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
