# tachibana

A model lab, networked cluster daemon, 3D interpretability observatory, and autonomous
agent harness for small transformer architectures: a native Rust engine behind a ratatui
TUI, an authenticated web UI, a headless CLI, a Visual DAG Workflow Compositor, a
stateful scripting notebook, and dual-transport MCP servers (stdio and Streamable HTTP
`/mcp`), all over one bus and one registry of 141 operations. It is for feeling,
comparing, evaluating and probing small transformer architectures: quantization, speed
and memory are first-class numbers here.

## Manuals

| Manual | What it covers |
|---|---|
| [End-User Manual](docs/user-manual.md) | Installation, the models root, every view, agents and MCP, troubleshooting |
| [Developer Guide](docs/developer-guide.md) | Repository layout, build and test gates, adding an operation, extending the web page |
| [Technical Reference](docs/technical-reference.md) | Architecture, bus, governor, settings, inference, security, workflows, scripting, HTTP API |

## Quick start

```bash
cargo build --release
./target/release/tachibana              # TUI (or add --connect URL --token TOK for a remote daemon)
./target/release/tachibana web          # local browser app (127.0.0.1 only, single-use code)
./target/release/tachibana serve --bind 0.0.0.0:7164   # production async daemon (auth, RBAC, TLS, /mcp, cluster)
./target/release/tachibana auth init    # initialize the admin and scoped Bearer API keys
./target/release/tachibana list
./target/release/tachibana bench        # tok/s: median and spread, FP32 and N64-QAT
./target/release/tachibana eval --file my.jsonl
./target/release/tachibana gen --model <id> --qat --prompt "..."
./target/release/tachibana chat --model <id> --script turns.txt   # headless multi-turn chat
./target/release/tachibana verify       # every model against its golden_check.json
./target/release/tachibana mcp          # MCP server on stdio (or --connect URL for a remote bridge)
cargo test                             # the whole suite
```

## The models root

Tachibana reads a *models root*: a directory with `manifest.json`, `models/<id>/`
directories holding `config.json` and `model.safetensors` (plus an optional
`golden_check.json`), `tokenizers/*.tok`, `eval_prompts.json`, and an optional
`reference/` implementation. The models root is `--root`, else a configured models
root, else `library/` beside the binary.

The TUI keeps its settings (sampling defaults, chat defaults, paths, the memory guard,
the theme) in one file in the user's configuration directory and saves to it from its
Settings tab. A headless run reads that file only when its command line says so, so a
pipeline is never changed by what somebody saved.

The web UI is the TUI's app in a browser: the same views, menus, keys and themes,
served by `tachibana web` on the loopback address only, behind a single-use code. Its
page is a React and TypeScript app in `web/`; `make build` builds the page and the
release binary with the page in it, while `cargo build` alone needs no Node and gives a
binary whose web command says how to build the page.

`make test` runs the whole suite and passes when nothing fails outside
`tests/known-failures.txt`. `make check-docs` checks this file and `docs/` against the
code (setting keys, flags, labels, counts, links), and `make docs` rewrites the blocks
of the docs that are generated from it.

Testing: a test that needs the real models root and finds no root, tokenizer or model
prints `SKIP(models-root): <file>::<test>: <what is missing>` and passes; with
`TACHIBANA_REQUIRE_ROOT=1` it fails instead, naming what is missing. Count a run's skips
with `cargo test --no-fail-fast -- --nocapture | grep -c 'SKIP('`.

## Headless: operations, JSON and MCP

Every operation lives once, in `tachibana::ops`, as a function from a JSON argument
object to a JSON result object. The CLI and the MCP server are both shells over that
registry, so a harness can run everything unattended and get the same objects either
way. The TUI and the web UI are clients of the same registry through one bus
(`src/bus.rs`: one path for a call, one stream of events), so what a person does in a
view and what a harness does with a tool are the same operations.

```bash
tachibana <op> [flags] [--json]           # any of the 141 operations (tachibana --help lists them)
tachibana call <op> '<json arguments>'    # the same, with arguments as JSON
tachibana call --batch FILE               # one {"op", "arguments", "mem_guard"?} per line, in one process
tachibana mcp [--root DIR]                # every op as an MCP tool

# settings flags, before the command (for mcp also after it); without them a headless run reads none
tachibana --settings shared <op> ...      # fill arguments left out from the user's saved settings
tachibana --settings FILE --profile NAME <op> ...   # from a settings file and one of its profiles
tachibana --no-settings                   # the TUI on built-in defaults: nothing read, nothing saved
tachibana mcp --settings-write            # this server may write the settings file the TUI reads
```

The 141 operations (one `OpDef` each in `ops::OPS`; `tools/list` and `--help` are generated
from it, and each has a full JSON Schema; see [docs/mcp.md](docs/mcp.md)):

| Group | Operations |
|---|---|
| Models, text | `models`, `model_info`, `tokenize`, `generate`, `compare`, `score`, `verify` |
| Eval, bench | `eval`, `bench`, `suite`, `suite_compare`, `prefix_splice_eval` |
| Precision | `precision_matrix`, `precision_whatif`, `precision_kv`, `precision_report` |
| Bulk | `prompt_matrix`, `bulk_run`, `distill_dump` |
| Exports | `model_diff`, `watch` |
| Chat | `chat_script`, `chat_open`, `chat_send`, `chat_state`, `chat_edit`, `chat_close`, `chat_save`, `chat_load`, `scenario`, `recall`, `gates`, `budget` |
| RL, corpus | `rl_rollout`, `rl_env_open`, `rl_env_reset`, `rl_env_step`, `rl_env_close`, `corpus_stage` |
| Tracing | `probe_sites`, `trace_lens`, `trace_dla`, `trace_attn`, `trace_patch`, `trace_flow`, `tuned_lens`, `flight_recorder`, `hybrid_anatomy` |
| Steering | `neuron_find`, `neuron_edit`, `steer_fit`, `steer_apply`, `steer_sweep`, `moe_router`, `static_xray`, `steer_controls`, `steer_guard`, `interocept` |
| Latent space | `latent_capture`, `latent_stats`, `latent_project`, `latent_neighbors`, `latent_direction` |
| Flag and capture | `chat_flag`, `flag_generation`, `flag_arena`, `flags_list`, `flags_get`, `flags_export` |
| Jobs | `job_status`, `job_cancel`, `jobs` |
| Memory governor | `resources`, `resources_policy`, `resources_preflight`, `models_loaded`, `model_unload`, `gpu_guard_status` |
| LoRA adapters | `adapter_load`, `adapters`, `adapter_unload`, `adapter_route` |
| Settings | `settings_get`, `settings_set`, `settings_write`, `settings_profile` |
| Runs | `prompts`, `run_plan`, `run_start`, `run_retune`, `run_stop`, `run_state`, `run_flag`, `run_close` |
| Front end | `events`, `describe`, `result_view`, `form_save`, `form_load`, `fs_list` |
| Security & RBAC | `auth_whoami`, `auth_users`, `auth_user_upsert`, `auth_user_delete`, `auth_keys`, `auth_key_create`, `auth_key_revoke`, `audit_log` |
| Cluster & providers | `cluster_nodes`, `cluster_node_add`, `cluster_node_remove`, `cluster_dispatch`, `cluster_broadcast`, `providers`, `provider_add`, `provider_remove` |
| Agent harness & artifacts | `harness_run`, `harness_status`, `harness_list`, `harness_control`, `artifacts_list`, `artifact_read` |
| Lab DAG workflows & dataflow | `workflow_validate`, `workflow_run`, `workflow_status`, `workflow_cancel`, `workflow_save`, `workflow_load`, `workflow_list`, `workflow_delete`, `data_transform`, `prompt_template`, `batch_fanout` |
| Scripting, notebooks & scheduler | `script_run`, `script_compile`, `notebook_list`, `notebook_save`, `notebook_load`, `schedule_create`, `schedule_list`, `schedule_control` |

`generate`, `compare`, `score`, `eval`, `suite` and `bench` take any number of models
and variants. Nothing caps how many models are loaded or how many jobs and chat
sessions run at once: the only brake is the memory guard, which refuses an action
that would not fit without swapping and says how to override it (`--mem-guard
warn|off` on a call or a job, before the command for the whole run,
`resources_policy` until exit, `TACHIBANA_MEM_GUARD=off`, or the Memory guard
setting). The TUI is under the same governor: every view loads its models through it
and has its KV caches on its books.

- `--json` prints the result object and nothing else on stdout. Exit codes: 0 success,
  1 runtime failure, 2 usage error, 3 refused by the memory guard.
- A model argument is an ID or a directory with `config.json` and `model.safetensors`,
  so a training run's export can be evaluated where it lies.
- Every result carries `schema`, `tool`, `generated_utc` and, when a model was
  involved, the SHA-256 of its weights and of the tokenizer. A seed left out is drawn
  and returned.

Example `.mcp.json` entry. `command` is the built binary,
`target/release/tachibana` under the crate directory after `cargo build --release`;
give its absolute path, since an MCP client does not start the server from the crate
directory:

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

`tachibana` with no command opens the TUI. The [End-User Manual](docs/user-manual.md)
walks every view; `docs/tui.md` has the frames at three sizes, every menu and every key.

```
 ● tachibana   Model  Sampling  View  Playground  Flags  Tools  Help   ▸ Run
 1 Playground  2 Arena       3 Chat        4 Eval        5 Lab         6 Settings
```

- **The menu bar** (`F1`, `F10`, or a click) lists everything the app can do, with each
  entry's current value and key.
- **Six tabs**, `1` to `6`: Playground, Arena, Chat, Eval, Lab and Settings.
- **The strip** above the status row holds the view's adjustable values and its
  file-level actions.
- **`?` explains** whatever is focused: what it is, its value, its range and its keys.
- **`Tab`** moves between the panes of a view.
- **Themes.** Eighteen, among them Copland (the default), Night, Silver (light), Classic
  and community palettes. No state is shown by colour alone: `NO_COLOR` draws with
  attributes and words.

The keys that carry most of the work: `↑ ↓` model · `Enter` run · `Esc` stop · `i` edit
the prompt · `[ ]` built-in prompts · `t T` temperature · `p P` top-p · `m M` max tokens ·
`s S` seed (pins it) · `z` random seed every run · `q` FP32 / N64-QAT · `k` MoE top-k ·
`n` pace the output · `h` colour tokens by log-prob · `Space` model actions · `r` rescan
models · `F5` / `F6` flag good / bad · `F8` export training files · `F2` mouse on / off ·
`Ctrl-G` memory guard until exit · `Ctrl-C` quit.

Chat (`3`, or `c`): `Enter` send · `Ctrl-Y` send the text as a scripted reply ·
`Ctrl-R` regenerate · `Ctrl-Z` undo the turn · `Ctrl-T` token palette · `Tab` towards
the State panel · `Esc` stop / key mode, where `[ ]` switch model, `v` raw replies,
`x` context view, `m M` reply cap, `Ctrl-L` new conversation. In the State panel:
`↑ ↓` select, `← →` adjust, `Enter` edit / toggle / fold, `a` add memory, `d` delete,
`p` pin, `1`–`9` jump to a section.

### The Lab view

`5` opens the lab: one generic front end for every operation of the registry. The
operations list has the 141 ops in 22 groups (typing filters them), the form is
generated from the op's JSON Schema, `Ctrl-R` runs it (job ops go to the Jobs pane, any
number at once), and the result opens on a summary and is then drawn by a renderer
chosen from its schema: heatmaps, bars, tables, a scatter, token strips, a JSON tree. An
op added to `ops::OPS` appears there without a change to the view. A form is saved and
loaded as a JSON file, and a result file or a job directory is reopened by path;
nothing is written unless a path is given. In the browser the Lab also has the Visual
DAG Compositor, the TachibanaScript Notebook and Schedules & Timers.

### The memory guard in the TUI

Every view loads its models through the memory governor, and its KV caches are on the
governor's books. The readout at the right of the tabs shows
`<policy>  <reserved> / <available>`.

- A load, session or job that would not fit is not started. A dialog shows the numbers
  and asks: `1` run anyway (this run) · `2` this session (this view) · `3` until exit ·
  `Esc` cancel. None of the three is saved.
- `Ctrl-G` in any view walks the until-exit policy: default, off, enforce, default.
- The saved policy is in Settings; `TACHIBANA_MEM_GUARD` outranks it. Under policy
  `warn` a run that does not fit goes ahead and the warning is shown on the status row.

## Chat

The chat view (`3`) and `tachibana chat` run a multi-turn conversation through a
stateful agent with a memory card, a tag protocol and a persistent KV cache. The engine
supports three KV modes (`reset`, `prefix` reuse of the longest common prefix, and
`stream` folding of an over-long prompt), an adjustable context cap, and several stop
modes. Every turn keeps the memory card and drops the oldest whole turns until the reply
budget fits. Scripted replies go through the same path as model output, so the tag
protocol can be tested with a model that does not emit it yet. A chat can be saved and
reopened on another model.

## Web, daemon and cluster

`tachibana web` is the local browser app; `tachibana serve` is the production daemon. The
daemon adds authentication (Argon2id passwords, scoped Bearer API keys, browser sessions
with CSRF tokens), four built-in RBAC tiers, a recursive filesystem sandbox, tenant
isolation, SSE event streaming, Streamable HTTP `/mcp`, and a multi-node cluster mesh.
`tachibana --connect URL --token TOK` points the TUI, the CLI or the MCP bridge at a
remote daemon. Deployment, TLS, reverse proxies and cluster setup are in the
[End-User Manual](docs/user-manual.md) and the [Technical Reference](docs/technical-reference.md).

## Documentation index

| Topic | Guide |
|---|---|
| End-user manual | [docs/user-manual.md](docs/user-manual.md) |
| Developer guide | [docs/developer-guide.md](docs/developer-guide.md) |
| Technical reference | [docs/technical-reference.md](docs/technical-reference.md) |
| System architecture & bus | [docs/architecture.md](docs/architecture.md) |
| Production security, auth, RBAC, sandbox & audit | [docs/security.md](docs/security.md) |
| Deploying the daemon, TLS, reverse proxies & remote clients | [docs/deployment.md](docs/deployment.md) |
| Multi-node cluster federation, dispatch & broadcast | [docs/cluster.md](docs/cluster.md) |
| Lab DAG Compositor, scripting notebooks & scheduler | [docs/workflows.md](docs/workflows.md) |
| Agent harness, Streamable HTTP `/mcp`, budgets & artifacts | [docs/agent-harness.md](docs/agent-harness.md) |
| 3D Observatory & `trace_flow` | [docs/observatory.md](docs/observatory.md) |
| Full operation registry & MCP protocol | [docs/mcp.md](docs/mcp.md) |
| Terminal UI & Lab | [docs/tui.md](docs/tui.md), [docs/tui-lab.md](docs/tui-lab.md), [docs/settings.md](docs/settings.md) |
| Web UI, security & self-test | [docs/web.md](docs/web.md) |
| Contributing, security policy & changelog | [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), [CHANGELOG.md](CHANGELOG.md) |

## Layout

| | |
|---|---|
| `src/tok.rs` | The tokenizer format and its lookup |
| `src/quant.rs` | Fake-quantization: weight groups, block floating activations, INT8 KV |
| `src/model.rs`, `src/model/probe.rs` | Checkpoint loader, the incremental forward step, probe sites |
| `src/gen.rs`, `src/sample.rs` | Lockstep streaming generation, temperature / nucleus sampling |
| `src/agent.rs` | Agent memory, the tag protocol and the memory card |
| `src/chat.rs`, `src/chat/` | Multi-turn chat: prompt composer, KV modes, chat-lab operations |
| `src/eval.rs`, `src/eval/` | CE / PPL, activation sparsity, MoE expert load, reports |
| `src/registry.rs` | Model discovery and support checks |
| `src/lora.rs` | LoRA adapters: the adapter image, state dicts, routing |
| `src/resources.rs` | The memory governor: probe, estimates, reservations, policy scopes |
| `src/eval/`, `src/precision/`, `src/bulk/`, `src/modeldiff.rs`, `src/watch.rs`, `src/chat/`, `src/rl/`, `src/corpus/`, `src/trace/`, `src/steer/`, `src/latent/`, `src/flag.rs` | The library tools behind the wrapped ops, one doc each under `docs/` |
| `src/ops/` | Every operation as JSON in, JSON out: the registry every front end shares; job manager |
| `src/bus.rs` | The bus: one path for a call, one stream of events, cancellation, pacing |
| `src/runs.rs` | A playground or arena run as a session behind operations |
| `src/ui.rs`, `src/themes.rs` | The tables every front end draws from, and the themes |
| `src/web/`, `build.rs` | The local web server and the script that embeds the built page |
| `web/` | The page of the web UI: React and TypeScript, built into `web/dist` by `make web` |
| `src/mcp/` | MCP server on stdio, with the current protocol revision and the legacy handshake |
| `src/settings.rs` | The settings: one table, the file, profiles, and argument filling |
| `src/main.rs` | Argument parsing and human rendering of the ops' results |
| `src/tui/` | The ratatui app, a client of the bus: one file per view |
| `tools/themes.json`, `tools/gen_themes.py` | The themes' colour values and the script that writes the theme table |
| `tools/gen_docs.py`, `tools/check_docs.py` | The generated doc blocks, and the check of the docs against the code |
| `tools/gen_fixtures.py` | Regenerates test fixtures from a reference implementation |

## License

Tachibana is licensed under the [Mozilla Public License 2.0](LICENSE) (`MPL-2.0`). Modifications to Tachibana's source files must be shared under `MPL-2.0` when distributed, while allowing private/internal lab use and integration with larger projects.
