# tachibana

**Pure-Rust mechanistic interpretability workbench, networked cluster daemon, 3D residual-stream observatory, and autonomous agent lab** — spanning native in-process transformers (`tachibana-core`) and live glass-box external inference engines (`llama_hyperopt` / `llama-server`, vLLM, SGLang, Ollama, Sidecar) up to 35B+ hybrid MoE models.

One unified event bus (`src/bus.rs`), one fail-closed authorization door, and one registry of **154 operations** drive every surface identically: a strict-CSP browser studio (embedded gzipped inside a single ~22 MiB binary), a `ratatui` TUI, a headless CLI, a Visual DAG Workflow Compositor, a stateful TachibanaScript notebook, a cron/timer scheduler, and dual-transport MCP servers (`stdio` and Streamable HTTP `/mcp`).

![Tachibana 3D Interpretability Observatory — Holo Lattice, molten-gold residual trajectory, logit lens ladder, and top neurons](docs/assets/observatory-3d.png)

## Visual tour

| 40-Layer Hybrid Anatomy (`7 Hybrid`) | Visual DAG Compositor (`Dagre LR/TB`) |
|---|---|
| ![40-layer GDN/SSM, SparseAttn, PLE, multi-stream Hyper-Connections, and MoE 3D observatory](docs/assets/observatory-hybrid.png) | ![Drag-and-drop node graph compositor with live wave execution and typed port inspector](docs/assets/lab-dag-compositor.png) |
| **TachibanaScript Notebook (`CodeMirror 6`)** | **Eval Suite & Scientific Plots (`ECharts 6`)** |
| ![Stateful interpretability notebook with live kernel scope and artifact URIs](docs/assets/lab-notebook.png) | ![FP32 vs N64-QAT evaluation matrix with interactive ECharts comparison bars and ReLU2 layer sparsity](docs/assets/eval-dashboard.png) |

## What it does

- **Mechanistic interpretability & scientific controls ([docs/mechinterp.md](docs/mechinterp.md), [docs/observatory.md](docs/observatory.md)):**
  Run 0-GPU local-seek whole-brain weight X-Rays (`static_xray`) across SafeTensors and all 12 native GGML tensor types with calibrated unembedding nulls (`n_null_axes = 32`); verify logit-lens basis alignment and fit validation-KL-selected mid-generation Tuned Lenses (`tuned_lens`); validate steering directions with scenario-disjoint LODO splits, cluster-aware refitted `B=1000` permutation nulls, dose–coherence safe windows, and GGUF v3 control-vector pair export (`steer_controls`); enforce sparse `layer_mask` consent leases, hard dose caps (`0.01`–`0.15` step, `0.50` cumulative), a 4-tier relief valve, a cross-process `flock`-locked SHA-256 hash-chained audit log, and an always-work emergency kill switch across every activation-editing operation (`steer_guard`, `interocept`); splice warm prefixes with O(1) Copy-on-Write KV sharing and raw-page SHA-256 isolation (`prefix_splice_eval`); and inspect traces in the 7-mode obsidian-black 3D Observatory with multi-track Flight Recorder replay (`trace_flow`, `hybrid_anatomy`, `flight_recorder`).
- **Glass-box external engines & GPU citizenship ([docs/glassbox-providers.md](docs/glassbox-providers.md)):**
  Attach live local or remote servers via `llama_hyperopt`, OpenAI HTTP+SSE, or Sidecar (`provider_add` / `--provider`). `llama_hyperopt` keeps `/health` and `/v1/models` strictly passive (never waking sleeping proxies), streams `/telemetry` (including DFlash2 speculative decoding metrics), applies epoch-checked `/steering-vector` updates (`X-Steering-Token`, `409` conflict detection), subscribes to `/shadow/stream` SSE (`X-Shadow-Token`), hot-swaps `/draft-lora-adapters`, saves/restores slot `.state` checkpoints, and enforces `16 MiB` streamed response caps, `4 MiB` SSE line caps, and prefill-aware streaming timeouts. `gpu_guard_status` protects unified-memory GPUs with `O_NOFOLLOW | O_CLOEXEC` `flock` locks, kernel-zombie (`?E`/`Z`) detection, post-lock TOCTOU re-scans, and passive sleep/wake lifecycle tracking.
- **Studio web workbench, composable automation & cluster daemon ([docs/web.md](docs/web.md), [docs/workflows.md](docs/workflows.md), [docs/security.md](docs/security.md)):**
  Ships a single static binary with compile-time `flate2` gzipped SPA assets, strict CSP (`font-src 'self'`, zero inline script), self-hosted Geist / Geist Mono typography, sharp zero-radius architectural styling, 18 live themes (`tokyo-night` default), Apache ECharts 6 plots (Lin/Log Y, 2x PNG export), KaTeX + GFM Markdown, CodeMirror 6 Merge/Lint/Markdown, React Flow + Dagre LR/TB DAGs compiling bidirectionally with TachibanaScript notebooks, cron/interval/one-shot schedules, and a production Axum/Rustls daemon (`tachibana serve`) with Argon2id timing-equalized auth, attenuated Bearer API keys, four RBAC tiers, recursive path sandboxing, approval-gated agent harnesses, and multi-node cluster federation (`--connect URL --token TOK`).

```mermaid
flowchart LR
    UI["Web Studio / TUI / CLI / MCP (stdio + HTTP)"] --> BUS["Unified Bus + Auth/RBAC + Memory Governor"]
    BUS --> OPS["154 Typed Operations (ops::OPS)"]
    OPS --> CORE["tachibana-core (Native Engine, CoW KV, Quant, Probes)"]
    OPS --> MI["MechInterp (X-Ray, Tuned Lens, Controls, Guard, Replay)"]
    OPS --> AUTO["Automation (Visual DAG, TachibanaScript, Harness, Cron)"]
    OPS --> EXT["Providers & Cluster (llama_hyperopt, GPU Guard, Peers)"]
```

## Manuals & key guides

| Guide | What it covers |
|---|---|
| [End-User Manual](docs/user-manual.md) | Installation, the models root, every view, agents and MCP, troubleshooting |
| [Developer Guide](docs/developer-guide.md) | Workspace layout, build/test gates, adding an operation, extending the web UI |
| [Technical Reference](docs/technical-reference.md) | Architecture, bus, memory governor, settings, inference, security, workflows, HTTP API |
| [Mechanistic Interpretability](docs/mechinterp.md) | `static_xray`, `tuned_lens`, `steer_controls`, `steer_guard`, `interocept`, `flight_recorder`, `hybrid_anatomy`, `prefix_splice_eval` |
| [Glass-Box Providers & GPU Guard](docs/glassbox-providers.md) | `llama_hyperopt`, OpenAI/Sidecar bridges, passive probes, token auth, `gpu_guard_status` |
| [3D Observatory](docs/observatory.md) | All seven 3D modes (including `Hybrid`), Flight Recorder DAW, honest live telemetry, neuron surgery |

## Quick start

```bash
make build                              # build web/dist + fat-LTO release binary (~22 MiB, gzipped assets)
./target/release/tachibana              # TUI (or add --connect URL --token TOK for a remote daemon)
./target/release/tachibana web          # local browser studio on 127.0.0.1 behind a single-use URL code
./target/release/tachibana serve --bind 0.0.0.0:7164   # production async daemon (auth, RBAC, TLS, /mcp, cluster)
./target/release/tachibana auth init    # initialize the admin account and scoped Bearer API keys
./target/release/tachibana list
./target/release/tachibana bench        # tok/s: median and spread, FP32 and N64-QAT
./target/release/tachibana eval --file my.jsonl
./target/release/tachibana gen --model <id> --qat --prompt "..."
./target/release/tachibana chat --model <id> --script turns.txt   # headless multi-turn chat
./target/release/tachibana verify       # every model against its golden_check.json
./target/release/tachibana mcp          # MCP server on stdio (or --connect URL for a remote bridge)
cargo test                              # Rust suite (use `make test-web` for TypeScript/Vitest)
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

The web UI is the TUI's app in a browser plus the 3D Observatory, Visual DAG Compositor,
TachibanaScript Notebook, and Cluster/Security/Harness views, served by `tachibana web`
on the loopback address only behind a single-use code (or authenticated over TLS by
`tachibana serve`). Its page is a React and TypeScript app in `web/`; `make build`
builds the page and embeds its assets gzip-compressed inside the release binary, while
`cargo build` alone needs no Node and gives a binary whose web command says how to build
the page.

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
tachibana <op> [flags] [--json]           # any of the 154 operations (tachibana --help lists them)
tachibana call <op> '<json arguments>'    # the same, with arguments as JSON
tachibana call --batch FILE               # one {"op", "arguments", "mem_guard"?} per line, in one process
tachibana mcp [--root DIR]                # every op as an MCP tool

# settings flags, before the command (for mcp also after it); without them a headless run reads none
tachibana --settings shared <op> ...      # fill arguments left out from the user's saved settings
tachibana --settings FILE --profile NAME <op> ...   # from a settings file and one of its profiles
tachibana --no-settings                   # the TUI on built-in defaults: nothing read, nothing saved
tachibana mcp --settings-write            # this server may write the settings file the TUI reads
```

The 154 operations (one `OpDef` each in `ops::OPS`; `tools/list` and `--help` are generated
from it, and each has a full JSON Schema; see [docs/mcp.md](docs/mcp.md)):

| Group | Operations |
|---|---|
| Models, text | `models`, `model_info`, `tokenize`, `generate`, `compare`, `score`, `verify` |
| Eval, bench | `eval`, `bench`, `suite`, `suite_compare`, `prefix_splice_eval`, `eval_receipt`, `evidence_bundle` |
| Precision | `precision_matrix`, `precision_whatif`, `precision_kv`, `precision_report`, `quant_policy` |
| Bulk | `prompt_matrix`, `bulk_run`, `distill_dump` |
| Exports | `model_diff`, `watch`, `weight_merge`, `xray_probe`, `xray_diff` |
| Chat | `chat_script`, `chat_open`, `chat_send`, `chat_state`, `chat_edit`, `chat_close`, `chat_save`, `chat_load`, `scenario`, `recall`, `gates`, `budget` |
| RL, corpus | `rl_rollout`, `rl_env_open`, `rl_env_reset`, `rl_env_step`, `rl_env_close`, `corpus_stage` |
| Tracing | `probe_sites`, `trace_lens`, `trace_dla`, `trace_attn`, `trace_patch`, `trace_flow`, `trace_diverge`, `tuned_lens`, `flight_recorder`, `hybrid_anatomy` |
| Steering | `neuron_find`, `neuron_edit`, `steer_fit`, `steer_apply`, `steer_sweep`, `moe_router`, `static_xray`, `steer_controls`, `causal_sweep`, `steer_guard`, `interocept`, `neuron_carve` |
| Latent space | `latent_capture`, `latent_stats`, `latent_project`, `latent_neighbors`, `latent_direction`, `bookmark_manage`, `bookmark_search` |
| Flag and capture | `chat_flag`, `flag_generation`, `flag_arena`, `flags_list`, `flags_get`, `flags_export` |
| Jobs | `job_status`, `job_cancel`, `jobs` |
| Memory governor | `resources`, `resources_policy`, `resources_preflight`, `models_loaded`, `model_unload`, `gpu_guard_status`, `compute_canary` |
| LoRA adapters | `adapter_load`, `adapters`, `adapter_unload`, `adapter_route`, `xray_lora` |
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
- **Themes.** Eighteen, among them Tokyo Night (the default), Copland, Night, Silver
  (light), Classic and community palettes. No state is shown by colour alone: `NO_COLOR`
  draws with attributes and words.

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
operations list has the 154 ops in 22 groups (typing filters them), the form is
generated from the op's JSON Schema, `Ctrl-R` runs it (job ops go to the Jobs pane, any
number at once), and the result opens on a summary and is then drawn by a renderer
chosen from its schema: heatmaps, bars, tables, a scatter, token strips, a JSON tree. An
op added to `ops::OPS` appears there without a change to the view. A form is saved and
loaded as a JSON file, and a result file or a job directory is reopened by path;
nothing is written unless a path is given. In the browser the Lab also has the Visual
DAG Compositor (with Dagre LR/TB auto-layout), the TachibanaScript Notebook (with
CodeMirror 6 Markdown/lint and KaTeX rendering), and Schedules & Timers.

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
isolation, SSE event streaming, Streamable HTTP `/mcp`, external glass-box inference
providers (`llama_hyperopt` / OpenAI HTTP+SSE / Sidecar), and a multi-node cluster mesh.
`tachibana --connect URL --token TOK` points the TUI, the CLI or the MCP bridge at a
remote daemon. Deployment, TLS, reverse proxies and cluster setup are in the
[End-User Manual](docs/user-manual.md) and the [Technical Reference](docs/technical-reference.md).

## Documentation index

| Topic | Guide |
|---|---|
| End-user manual | [docs/user-manual.md](docs/user-manual.md) |
| Developer guide | [docs/developer-guide.md](docs/developer-guide.md) |
| Technical reference | [docs/technical-reference.md](docs/technical-reference.md) |
| Mechanistic interpretability & steering safety | [docs/mechinterp.md](docs/mechinterp.md), [docs/trace.md](docs/trace.md), [docs/steer.md](docs/steer.md) |
| Glass-box external providers & GPU exclusivity | [docs/glassbox-providers.md](docs/glassbox-providers.md) |
| System architecture & bus | [docs/architecture.md](docs/architecture.md) |
| Production security, auth, RBAC, sandbox & audit | [docs/security.md](docs/security.md) |
| Deploying the daemon, TLS, reverse proxies & remote clients | [docs/deployment.md](docs/deployment.md) |
| Multi-node cluster federation, dispatch & broadcast | [docs/cluster.md](docs/cluster.md) |
| Lab DAG Compositor, scripting notebooks & scheduler | [docs/workflows.md](docs/workflows.md) |
| Agent harness, Streamable HTTP `/mcp`, budgets & artifacts | [docs/agent-harness.md](docs/agent-harness.md) |
| 3D Observatory & `trace_flow` | [docs/observatory.md](docs/observatory.md) |
| Full operation registry & MCP protocol | [docs/mcp.md](docs/mcp.md) |
| Terminal UI & Lab | [docs/tui.md](docs/tui.md), [docs/tui-lab.md](docs/tui-lab.md), [docs/settings.md](docs/settings.md) |
| Web UI, asset pipeline & self-test | [docs/web.md](docs/web.md) |
| Evaluation, precision, LoRA, bulk, RL & corpus | [docs/eval-suite.md](docs/eval-suite.md), [docs/precision.md](docs/precision.md), [docs/lora.md](docs/lora.md), [docs/bulk.md](docs/bulk.md), [docs/rl.md](docs/rl.md), [docs/corpus.md](docs/corpus.md) |
| Contributing, security policy & changelog | [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), [CHANGELOG.md](CHANGELOG.md) |

## Layout

| | |
|---|---|
| `crates/tachibana-core/` | Portable pure-Rust inference core: GGUF & SafeTensors loaders, fused quant kernels (`quant_kernels.rs`), paged CoW KV/recurrent state (`state.rs`), probes, sampling, LoRA, and optional GPU backends |
| `src/eval/`, `src/precision/`, `src/bulk/`, `src/modeldiff.rs`, `src/watch.rs`, `src/chat/`, `src/rl/`, `src/corpus/`, `src/latent/`, `src/flag.rs` | Evaluation (including warm-prefix CoW splicing in `eval/prefix_splice.rs`), precision ablations, bulk generation, chat lab, RL rollouts, corpus staging, latent stores, and flag ledgers |
| `src/trace/` | Residual tracing: site grammar, logit lens, mid-gen Tuned Lens & depth projection (`tuned_lens.rs`), DLA, attention, patching, 3D flow, multi-track Flight Recorder (`flight_recorder.rs`), and hybrid GDN/QSA/PLE/HC anatomy (`hybrid.rs`) |
| `src/steer/` | Steering & neuron tools: dynamic selectivity (`find.rs`), edits, vectors, MoE router analytics, 0-GPU static whole-brain X-Ray (`xray.rs`), skeptical controls & GGUF v3 export (`controls.rs`), and lease-bounded 4-Tier Relief Valve guard + hash-chained audit (`guard.rs`) |
| `src/providers/` | Native + external provider ecosystem: `llama_hyperopt.rs` glass-box bridge, OpenAI HTTP+SSE, Sidecar, optional FFI, and fail-closed GPU exclusivity guard (`gpu_guard.rs`) |
| `src/ops/` | Single-source registry of all 154 operations (`mod.rs`, `mechinterp_ops.rs`, `axon_ops.rs`, `xray_ops.rs`, `interp_ops.rs`, `provider_ops.rs`, etc.), JSON schemas, uniform envelopes, and result-view adapters (`view.rs`) |
| `src/bus.rs`, `src/runs.rs`, `src/resources.rs` | Unified event bus, lockstep runs, and memory governor (probe, estimates, reservations, policy scopes) |
| `src/server.rs`, `src/auth.rs`, `src/cluster.rs`, `src/harness.rs`, `src/workflow.rs`, `src/script.rs`, `src/scheduler.rs` | Production async Axum/TLS daemon, Argon2id/RBAC/sandbox, multi-node cluster mesh, agent harness, Visual DAG engine, TachibanaScript/notebooks, and cron/timer scheduler |
| `src/web/`, `build.rs`, `web/` | Local web server, compile-time `flate2` gzip asset embedding (`build.rs`), and React/TypeScript SPA (`web/`, Geist typography, ECharts 6, KaTeX, CodeMirror 6, React Flow + Dagre, Radix UI, Three.js 3D Observatory) |
| `src/mcp/`, `src/tui/`, `src/ui.rs`, `src/themes.rs`, `src/settings.rs`, `src/main.rs` | Stdio MCP server, `ratatui` TUI, shared action/theme tables, settings profiles, and CLI |
| `tools/` | Theme/doc/web-contract generators (`gen_themes.py`, `gen_docs.py`, `check_docs.py`, `gen_web.sh`) |

## License

Tachibana is licensed under the [Mozilla Public License 2.0](LICENSE) (`MPL-2.0`). Modifications to Tachibana's source files must be shared under `MPL-2.0` when distributed, while allowing private/internal lab use and integration with larger projects.
