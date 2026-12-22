# User Manual

Tachibana is a model lab and workbench: it loads small transformer checkpoints,
runs them, compares them, evaluates them, traces and steers them, and exposes all
of that through a terminal UI, a browser UI, a command line, an MCP server and a
networked daemon. This manual is for the person using it. The
[Developer Guide](developer-guide.md) covers building and extending it, and the
[Technical Reference](technical-reference.md) covers the internals.

## 1. Concepts

- **Models root.** A directory holding the checkpoints and their supporting files.
  Everything that reads or writes models resolves paths against it.
- **Model.** One checkpoint directory with a `config.json` and a
  `model.safetensors`. A model is referenced by its ID or by the directory itself.
- **Variant.** A model run in one precision mode and, for Mixture-of-Experts
  models, one top-k. "FP32" is full precision; "N64-QAT" is the quantized mode.
- **Operation.** One capability in the registry: `generate`, `eval`, `trace_flow`,
  `workflow_run`, `auth_key_create` and so on. There are 154 of them. The CLI, the
  TUI, the web UI and MCP all call the same operations.
- **Job.** A long operation (`eval`, `bench`, tracing, bulk runs) that runs in the
  background and is polled or cancelled.
- **Session.** A live state held by the daemon: a chat conversation, a playground
  or arena run, an RL environment, a script kernel.
- **Artifact.** A structured result indexed as `tachibana://artifact/<id>`.
- **Principals and tiers.** A user is a principal with one of four built-in RBAC
  tiers: `viewer`, `researcher`, `operator` or `admin`.

## 2. Installation

### 2.1 From Source

Requirements: a Rust toolchain (stable), and Node.js only if you want the browser UI
built into the binary.

```bash
git clone <repository>
cd tachibana
cargo build --release            # binary at target/release/tachibana, no Node needed
```

For the full binary with the browser page embedded:

```bash
make build                      # builds web/dist, then the release binary with it
```

A binary built without the page still works: the API, MCP, CLI and TUI are all
there, and `tachibana web` serves a notice explaining how to build the page.

### 2.2 First Run

```bash
./target/release/tachibana --help
./target/release/tachibana --root ./models      # TUI on a models root
```

## 3. The Models Root

Tachibana looks for the models root in this order: the `--root` flag, then a
configured models root (an environment override, or the models root setting for a run
that reads settings), then the `library/` directory beside the binary.

```
<root>/
  manifest.json              optional: orders and labels the models
  models/
    <id>/
      config.json            required: architecture and geometry
      model.safetensors      required: the weights
      golden_check.json      optional: reference logits for `verify`
  tokenizers/
    <name>.tok               tokenizer files
  eval_prompts.json          optional: built-in eval prompts
  reference/                 optional: a reference implementation for parity work
```

Discovery is a scan of `models/*/`, so a checkpoint exported after the manifest was
written still appears on the next rescan. A model whose tensors do not match its
configuration is listed as unsupported and is not run.

Useful operations:

```bash
tachibana models                         # every model, with support status
tachibana model_info --model <id>         # one model in full, with weight hashes
tachibana verify                         # every model against its golden check
```

## 4. Quick Start

### 4.1 Terminal UI

```bash
tachibana                        # opens the TUI
tachibana --root ./models        # on a specific models root
tachibana --settings shared      # with the shared settings file
tachibana --no-settings          # built-in defaults, nothing read or saved
```

### 4.2 Local Browser App

```bash
tachibana web                    # prints a single-use URL, then serves
tachibana web --port 0           # on a free port
tachibana web --open             # also opens the system browser
```

`tachibana web` binds to `127.0.0.1` only. Open the printed address; its code works
once and is then spent. Press Enter in the terminal for a fresh address, or `q` to
stop.

### 4.3 Production Daemon

```bash
# 1. Create the admin and mint a scoped key (offline)
tachibana auth init --admin-user admin --admin-password 'change-me-strong'
tachibana auth key create --label lab-tui --role operator
tachibana auth key create --label agent --role researcher --max-calls 500

# 2. Start the daemon
tachibana serve --bind 0.0.0.0:7164 \
  --node-name lab-1 \
  --data-dir /srv/tachibana/work \
  --tls-cert /etc/tachibana/cert.pem \
  --tls-key /etc/tachibana/key.pem
```

Without an auth store, the first start bootstraps an admin from `--admin-user` and
`--admin-password`, or prints a generated password. The daemon serves the browser
app, the API, `/mcp` and the cluster endpoints on one port.

Behind a reverse proxy:

```bash
tachibana serve --bind 127.0.0.1:7164 --trust-proxy --node-name homelab-1
```

`--trust-proxy` makes the daemon read `X-Forwarded-For` (for the login rate limiter)
and `X-Forwarded-Proto` (for `Secure` cookies). Only the rightmost proxy-appended
address is used, so clients cannot spoof their way past the limiter. Give CORS an
extra origin with `--allow-origin` when a separate front end needs it.

### 4.4 Remote Client

Any client can drive a remote daemon:

```bash
tachibana --connect https://lab.example:7164 --token tch_...          # TUI
tachibana --connect https://lab.example:7164 --token tch_... models   # CLI
tachibana mcp --connect https://lab.example:7164 --token tch_...      # MCP bridge
tachibana --connect ... --node auto call generate '{"model":"tiny-dense","prompt":"hello"}'
```

Use `--insecure` for a self-signed certificate. `--node` pins work to a cluster
node or lets `auto` choose one.

## 5. The Interface

Tachibana has the same six core views in the terminal and the browser, plus extra
browser and daemon views.

### 5.0 Browser Workbench Layouts & Command Palette

The Web UI ships with two switchable layout modes persisted per browser:

- **Studio (default):** A modern research workbench with a collapsible left App Rail
  grouped into **Core**, **Research**, and **Platform**, a slim top Studio Bar showing
  the active model and its detected precision scheme badge, a cluster target switcher, an
  Activity & Approvals center, a compact Memory Guard meter, an 18-theme picker dropdown
  (default `tokyo-night`, with `copland` and all other palettes available), a 1-click Copy
  Link button for shareable URLs, and a `Studio | Classic` layout switcher.
- **Classic:** The original five-band terminal-mirror layout (MenuBar, Tabs, Body,
  Strip, StatusLine) with quick `⌘K` and `Studio` toggles on the right of the bar.

Press **`⌘K`** (macOS) or **`Ctrl+K`** (Linux/Windows) in either layout to open the
global **Command Palette** and fuzzy-jump to any view, any of the 154 Lab operations,
any loaded model, any 3D Observatory mode, layout mode, or theme. In the 3D
Observatory and Lab DAG Compositor, drag vertical dividers to resize side docks,
double-click a divider to reset width, or use the top-right dock buttons to collapse
side panels and focus the canvas.

### 5.1 Models

The models view lists everything found under the models root: ID, display name,
architecture tag (Dense, MoE, Sparse), parameter count, geometry, speed and RAM
metadata, detected precision capability (`FP32`, `N64-QAT`, or scale-free QAT such as
`T3-SF + BF8 + KV8`), optional full-precision counterpart (`fp_counterpart`), and
whether the model can run. Selecting one makes it the model of the other views.
Rescan after adding a checkpoint.

### 5.2 Playground

One model, one prompt, one streaming completion. Edit the prompt with `i`, cycle built-in
presets with `[` / `]`, run with `Enter`, and adjust sampling, precision (`q`), or MoE
top-k (`k`) from the strip or Studio quick bar. Changing precision or top-k mid-stream
re-primes the KV cache from what is already on screen and continues generation. See
[tui.md](tui.md) for the complete Playground key and menu tables.

### 5.3 Arena

Two or more models (or variants) on the same prompt and seed, generated in
lockstep. The panes show each side's text; the token table compares them token by
token, with pairwise agreement and the first divergence. Running the same model in
both slots compares k=2 against k=4 for a MoE model, or FP32 against N64-QAT when
the checkpoint supports full precision. QAT-only checkpoints (trained with STE or
scale-free ternary quantization) never fabricate invalid same-model FP32 twins; to
compare quantization cost on a QAT model, pair it against a genuine full-precision
counterpart model.

### 5.4 Chat

A multi-turn conversation with a stateful agent: a transcript, an editable State
panel, and a memory that persists across turns. The chat engine supports reset,
prefix-reuse, and streaming KV modes, an adjustable context cap, scripted assistant
replies (`Ctrl-Y`), token-palette insertion (`Ctrl-T`), and per-turn random seeds by
default (shown with each reply). Conversations can be saved to disk and reopened on
another model. See [tui.md](tui.md) for the full Chat and State panel keybindings, and
[chat-lab.md](chat-lab.md) for scripted evaluation runs.

### 5.5 Eval

The eval suite: every selected model in each valid variant over the built-in prompts
and/or your own files, reporting cross-entropy, perplexity, activation sparsity and
MoE expert load, along with an interactive cross-entropy comparison bar chart in the
browser. QAT-only checkpoints are scored in their native quantized variant (and MoE
top-k variants) without bogus same-model FP32 runs. Add files with the strip's file
action; results are written under the output directory as `<job_id>/status.json`,
`result.json` and `report.md`.

### 5.6 Lab

The Lab is one generic front end for every operation, in four modes:

- **Form.** A form generated from the operation's JSON Schema. Choose an
  operation, fill fields, run with `Ctrl-R`. Job operations go to the Jobs pane and
  can run in any number at once. Results open as a summary plus rendered sections
  (heatmaps, bars, tables, scatter plots, token strips, JSON trees) chosen from the
  result's schema. Forms can be saved and loaded as files.
- **Compositor.** A React Flow visual DAG editor inside resizable, collapsible side
  docks with a MiniMap, zoom/fit controls, toggleable 16px snap-to-grid, box-select
  (`Shift+drag`), keyboard deletion, and Undo/Redo (`Cmd+Z` / `Cmd+Shift+Z`). Drop
  nodes (Input, any of the 154 operations, Transform, Fanout, Script, Branch, Output),
  wire typed output sockets to typed input sockets, configure each wire's source path
  and destination argument, then validate and run. Independent nodes execute in parallel
  waves. Workflows can be saved, loaded, exported and imported as JSON.
- **Notebook.** A Jupyter-style multi-cell editor for TachibanaScript powered by
  CodeMirror 6 (line numbers, bracket matching, code folding, `Mod+F` search, live `@op`
  autocomplete across all 154 operations, `Shift+Enter` / `Mod+Enter` execution) and a
  persistent kernel: variables survive between cells. Notebooks can be compiled to a DAG
  and a DAG decompiled back to script.
- **Schedules.** Create cron, interval or one-shot timers that run a saved workflow,
  script, notebook, harness playbook or single operation. Each schedule shows its
  next run, run count and recent history, and can be enabled, disabled, run now or
  deleted.

### 5.7 Settings

Every setting with its value and where that value comes from. A change here is
applied and saved at once; a key or control elsewhere changes only the session.
Settings are scoped: some belong to the app, some are shared with headless runs,
some only apply through a profile.

### 5.8 3D Observatory (browser)

A Three.js workspace over `trace_flow`, `hybrid_anatomy`, `flight_recorder`, and
`tuned_lens` inside resizable, collapsible docks ([observatory.md](observatory.md)). Seven
modes: Holo Lattice (the default horizontal layer-by-layer view with the golden residual
stream and 3rd-person chase camera), Cathedral, Stream, Neurons, Cascade (attention and
MoE routes), Galaxy (PCA point cloud), and Hybrid (GDN/SSM, SparseAttn/QSA, DenseAttn,
PLE, Hyper-Connection streams, and Shared+Routed MoE). Precision controls automatically
match the active checkpoint's capabilities (disabling `FP32` on QAT-only models). You can
queue neuron surgery (`ablate`, `boost`, `clamp`, `force_experts`, `ban_experts`), dose
steering vectors with an interactive Scale vs KL curve, inspect Flight Recorder DAW
replays and honest `basis_state`-driven Telemetry Streams, keep captures in a 12-slot
experiment bank (`S01`–`S12`), and A/B compare two slots with interactive KL and layer
residual-drift charts, entropy, router overlap, and top-neuron shift tables.

### 5.9 Cluster (browser)

The peer mesh: the local node and every registered peer with health, latency,
runnable and loaded models, and aggregate RAM and CPU. Register or remove peers,
route a call to a node (`local`, `auto` or a name), or broadcast an operation across
the mesh. Dispatch is subject to RBAC and to the inner operation's own checks.

### 5.10 Harness (browser)

Autonomous research playbooks. Launch a built-in recipe or a custom step DAG with
`$steps` references, budgets and approval gates. When a run pauses for approval, an
`operator` or `admin` reviews the step and approves, rejects, pauses, resumes or
cancels it. Completed steps are indexed as artifacts and can be inspected here.

### 5.11 Security (browser)

The login gate when served by `tachibana serve`, user management, scoped API keys
(with their prefixes, roles, scopes, budgets and revocation state) and the live
audit log. Raw secrets are shown once at creation and never again.

### 5.12 Mechanistic interpretability & safety controls

Tachibana exposes a full mechanistic interpretability workflow across the CLI, Lab, MCP,
and 3D Observatory (see [mechinterp.md](mechinterp.md), [trace.md](trace.md),
[steer.md](steer.md), and [mcp.md](mcp.md)):

- **Inspect & trace:** Enumerate valid hook sites (`probe_sites`), inspect architecture
  anatomy (`hybrid_anatomy`, `static_xray`), run logit lens (`trace_lens`), direct logit
  attribution (`trace_dla`), attention maps (`trace_attn`), activation patching
  (`trace_patch`), tuned-lens basis diagnostics (`tuned_lens`), and full 3D captures
  (`trace_flow`).
- **Steer & guard:** Fit and dose contrastive steering vectors (`steer_fit`,
  `steer_apply`, `steer_sweep`), edit individual units or MoE experts (`neuron_find`,
  `neuron_edit`, `moe_router`), and attach runtime steering controls, safety guards, and
  interoception hooks (`steer_controls`, `steer_guard`, `interocept`).
- **Replay & evaluate:** Replay archived neural telemetry in the Flight Recorder DAW bar
  (`flight_recorder`) and run prefix-splice evaluations (`prefix_splice_eval`).

### 5.13 External glass-box engines

In addition to local checkpoints under the models root, Tachibana can register and query
external glass-box inference providers (`providers`, `provider_add`, `provider_remove`)
and route operations across them from the Cluster view, CLI, or MCP. See
[glassbox-providers.md](glassbox-providers.md) for supported provider protocols, activation
hook capabilities, and configuration.

## 6. Agents and MCP

Every operation is an MCP tool. There are two transports.

### 6.1 stdio

```bash
tachibana mcp                     # local server on stdio
tachibana mcp --root ./models
tachibana mcp --connect https://lab.example:7164 --token tch_...   # bridge to a daemon
```

Example client entry:

```json
{
  "mcpServers": {
    "tachibana": {
      "command": "/absolute/path/to/tachibana",
      "args": ["mcp", "--root", "/absolute/path/to/models"]
    }
  }
}
```

### 6.2 Streamable HTTP

The daemon serves MCP at `/mcp`:

- `POST /mcp` carries JSON-RPC calls.
- `GET /mcp` opens an authenticated SSE stream for server notifications.
- Authenticate with `Authorization: Bearer tch_<secret>`.

```json
{
  "mcpServers": {
    "tachibana": {
      "type": "http",
      "url": "https://lab.example:7164/mcp",
      "headers": { "Authorization": "Bearer tch_YOUR_KEY" }
    }
  }
}
```

The server speaks the current protocol revision and still answers older
`initialize` handshakes. Tools carry safety annotations derived from their RBAC
tier. Structured outputs are exposed as MCP resources (`tachibana://artifact/<id>`,
listed by `resources/list` and read by `resources/read`).

## 7. Headless CLI

```bash
tachibana <op> [flags] [--json]          # any operation
tachibana call <op> '<json arguments>'   # arguments as JSON
tachibana call --batch FILE              # one call per line, one process
tachibana --help                        # every operation and flag
```

`--json` prints the result object and nothing else. Exit codes: `0` success, `1`
runtime failure, `2` usage error, `3` refused by the memory guard.

Examples:

```bash
tachibana generate --model tiny-dense --prompt "Explain a residual stream." --max-tokens 64
tachibana compare --models tiny-dense --models tiny-moe --prompt "Same prompt, same seed."
tachibana score --model tiny-dense --text "A sentence to score."
tachibana eval --file prompts.jsonl --out ./reports
tachibana call trace_lens '{"model":"tiny-dense","text":"hello","layers":[0,1,2]}'
```

A seed left out is drawn and returned. Every model-involving result carries the
SHA-256 of the weights and tokenizer that produced it.

## 8. Settings and Profiles

The TUI and web UI read and write `settings.json` in the configuration directory
(`~/.config/tachibana/` unless `$XDG_CONFIG_HOME` says otherwise). A headless run
reads no settings file unless its own command line says so:

```bash
tachibana --settings shared <op>               # fill arguments from saved values
tachibana --settings FILE --profile NAME <op>  # from a file and one of its profiles
tachibana --no-settings <op>                   # built-in defaults only
tachibana mcp --settings-write                # let this server write the settings file
```

Settings have scopes (this app, shared, profile) and a fixed precedence: call
argument, session value, environment, selected profile, saved value, built-in
default. See the [Technical Reference](technical-reference.md) for the exact chain.

## 9. Memory Guard

Nothing caps how many models load or how many jobs run at once. The memory
governor refuses a plan that would not fit without swapping, and says how to
override it.

- The refusal is exit code `3` in the CLI and a tool error over MCP, with the
  numbers in the `assessment`.
- Override for one call with `--mem-guard warn` or `--mem-guard off` after the
  command; before the command it applies to the whole run.
- `resources_policy` sets it until exit, `TACHIBANA_MEM_GUARD` sets it for the
  process, and the Settings, Memory guard entries set the saved default.
- `resources` shows the policy in force and the reservations on the books;
  `resources_preflight` asks what would happen to a planned call.

Policies: `enforce` (refuse), `warn` (go ahead and warn) and `off` (do not check).

## 10. Troubleshooting and Recipes

**"No models found."**
Pass `--root` pointing at a directory with `models/`, or put checkpoints under the
default models directory. `tachibana models` tells you what was scanned.

**The browser page says it was not built.**
The binary has no embedded page. Run `make web` (or `make build`), or serve a built
directory with `tachibana web --assets web/dist`.

**Port already in use.**
Use `--port 0` to pick a free port, or another number.

**The memory guard refuses a run.**
Read the numbers in `resources` and the refusal, close unused models with
`model_unload`, or override for that call with `--mem-guard warn`.

**A remote client cannot connect.**
Check the URL, the key and the certificate. A self-signed certificate needs
`--insecure` on the client. A `401` means no valid credential; a `403` means the
principal lacks the tier, the op scope or the budget.

**Login says the account is locked out.**
Ten failed logins from one IP in five minutes are blocked for the window. Wait, or
fix the credential. Check `audit_log` on the daemon.

**The event stream reconnects and misses events.**
Reconnect with `after=<last sequence>`; the server replays from the ring, and a
subscriber that fell too far behind gets a `gap` event telling it to re-read state.

**A scheduled job did not run.**
`schedule_list` shows the next run, the last status and the last error. A disabled
schedule, an exhausted budget, or a creator whose RBAC changed can stop it.

**A chat response is slow or the context is full.**
Check the context cap and KV mode. Streaming mode folds an over-long prompt; a
smaller cap or a new conversation frees the cache.

**I need to reset credentials.**
Stop the daemon and use `tachibana auth user add`, `auth key revoke` and
`auth key create` against the same `--auth-file`. Delete the store only if you
mean to start over.

## 11. Getting Help

- `tachibana --help` lists every command, flag and operation.
- `tachibana describe --what about` reports the version, the models root and the
  operation count.
- The [Developer Guide](developer-guide.md) explains the build and test gates.
- The [Technical Reference](technical-reference.md) explains the protocols and the
  limits.
