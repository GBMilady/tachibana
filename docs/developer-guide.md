# Developer Guide

How Tachibana is built, tested and extended. Read the
[Technical Reference](technical-reference.md) first for the subsystem model, and the
[User Manual](user-manual.md) for what the product does.

## 1. Repository Layout

```
tachibana/
  Cargo.toml                 workspace root (root `tachibana` crate + `crates/tachibana-core`)
  build.rs                   compile-time gzips `web/dist/assets/*` and embeds the SPA in the binary
  Makefile                   one entry point per task
  crates/tachibana-core/     standalone zero-server-dependency pure-Rust inference core
  src/                       the lab/platform Rust library and `tachibana` binary
  web/                       the React + TypeScript SPA
  tests/                     integration tests and hermetic fixtures
  tools/                     generators and checks (docs, web contracts, fixtures)
  docs/                      the manuals
```

### 1.1 Workspace Crates (`crates/tachibana-core/` and `src/`)

| Area | Location & Files |
|---|---|
| Inference core (`crates/tachibana-core/src/`) | `config.rs`, `tok.rs`, `tokenizer.rs`, `chat_template.rs`, `quant.rs`, `quant_kernels.rs`, `tensor.rs`, `gguf.rs`, `model.rs`, `model/probe.rs`, `arch.rs`, `transformer.rs`, `state.rs`, `gen.rs`, `sample.rs`, `batch.rs`, `blas.rs`, `backend.rs`, `gpu.rs`, `pool.rs`, `workspace.rs`, `capabilities.rs`, `lora.rs`, `peft.rs` (all publicly re-exported by `src/lib.rs`) |
| Discovery & hashing (`src/`) | `registry.rs`, `hash.rs` |
| Platform (`src/`) | `bus.rs`, `auth.rs`, `resources.rs`, `settings.rs`, `server.rs`, `client.rs`, `cluster.rs`, `providers/` (`native.rs`, `openai.rs`, `sidecar.rs`, `llama_hyperopt.rs`, `gpu_guard.rs`, `ffi.rs`) |
| Lab & interpretability (`src/`) | `ops/` (including `mechinterp_ops.rs`, `provider_ops.rs`), `runs.rs`, `chat.rs`, `chat/`, `agent.rs`, `eval.rs`, `eval/` (`prefix_splice.rs`), `precision.rs`, `precision/`, `bulk.rs`, `bulk/`, `modeldiff.rs`, `watch.rs`, `flag.rs`, `flag/`, `rl.rs`, `rl/`, `corpus.rs`, `corpus/`, `trace.rs`, `trace/` (`tuned_lens.rs`, `flight_recorder.rs`, `hybrid.rs`), `steer.rs`, `steer/` (`xray.rs`, `controls.rs`, `guard.rs`), `latent.rs`, `latent/` |
| Orchestration (`src/`) | `workflow.rs`, `script.rs`, `scheduler.rs`, `harness.rs` |
| Front ends (`src/`) | `main.rs`, `tui/`, `web/`, `mcp/`, `ui.rs`, `themes.rs`, `ops/view.rs` |

The operation registry is the spine: `src/ops/mod.rs` declares `OPS`, and each
domain module under `src/ops/` supplies an `OpDef` with its schema and run function.

### 1.2 `web/src/`

| Directory | Contents |
|---|---|
| `views/` | One component per top-level view: Playground, Arena, Chat, Eval, Lab, Settings, Cluster, Harness, Security |
| `lab/` | Form, Visual DAG Compositor, Notebook, Schedules, result rendering |
| `explore/` | The lazy-loaded Three.js 3D Observatory: scenes, shaders, viewport, surgery dock, timeline, telemetry inspector |
| `panels/`, `controls/`, `shell/`, `dialogs/` | Reusable UI |
| `bus/`, `store/` | The API client and state store |
| `gen/` | Generated contracts (`ids.ts`, `ops.ts`) — never edit by hand |
| `fixtures/` | Real, scrubbed operation answers and event streams |
| `styles/` | Stylesheet sources that name theme role variables, never raw colours |

### 1.3 `tests/`

| File | What it holds |
|---|---|
| `bus.rs`, `parity.rs`, `settings_bus.rs`, `chat_bus.rs` | Cross-door parity and bus behaviour |
| `production_platform.rs` | End-to-end daemon: auth, RBAC, sandbox, `/mcp`, remote client, cluster, harness, workflows |
| `web.rs`, `web_page.rs` | The local web server's security rules and the page contract |
| `ops_*.rs`, `eval_suite.rs`, `precision.rs`, `trace.rs`, `steer.rs`, `latent.rs`, `lora.rs`, `flag.rs`, `chat*.rs`, `rl.rs`, `corpus.rs`, `resources.rs`, `settings.rs`, `mcp.rs`, `workflow`-covering `front.rs` | Per-domain behaviour |
| `cli.rs`, `agent.rs`, `probe.rs`, `bulk.rs`, `modeldiff.rs`, `watch.rs`, `runs.rs` | Front end and tool behaviour |
| `common/` | Shared doors, rows and fixture helpers |
| `fixtures/` | Hermetic models (`root_tiny`), corpora and golden data |
| `known-failures.txt` | The one accepted failure, with its reason |

## 2. Build, Test and Verification

### 2.1 Commands

```bash
cargo build                 # debug binary, no Node needed
cargo build --release       # release binary
make web                    # build the page (web/dist) with npm
make build                  # the page, then the release binary with it embedded
make test                   # the whole Rust suite via tools/run-tests.sh
make test-strict            # the same, failing instead of skipping when the models root is absent
make test-web               # typecheck, lint, Vitest, build, advisory asset size telemetry
make check-docs             # docs against the binary and the code
make clean-debug            # prune stale debug incremental/hash bloat (keeps target/release)
make clean-debug-all        # wipe target/debug and target/tmp completely (keeps target/release)
make docs                   # regenerate the generated doc blocks
make verify                 # every model against its golden check
make bench                  # generation speed
```

`make test` runs `tools/run-tests.sh`: `cargo test --no-fail-fast`, passing when
nothing fails outside `tests/known-failures.txt`. A plain `cargo test` shows the
accepted failure red.

### 2.2 Skips and Strict Mode

A test that needs the real models root and cannot find one prints
`SKIP(models-root): <file>::<test>: <what is missing>` and passes. Set
`TACHIBANA_REQUIRE_ROOT=1` (or run `make test-strict`) to turn a skip into a
failure that names what is missing. Count skips with:

```bash
cargo test --no-fail-fast -- --nocapture | grep -c 'SKIP('
```

### 2.3 The Hermetic Fixture Root

`tests/fixtures/root_tiny` is a small, self-contained models root: two models
(`tiny-dense`, `tiny-moe`), a tokenizer, eval prompts, a manifest and a corpus.
Tests that touch the platform use it with built-in settings and a temporary `HOME`,
so they neither read nor write the developer's real configuration. Fixture
generators under `tools/` rebuild the golden data from a reference implementation
when the engine or the fixtures change.

### 2.4 Web Checks

`make test-web` runs, in `web/`:

1. `npm run typecheck` — TypeScript, including the generated operation types
   against every fixture.
2. `npm run lint` — the ESLint rules, including the no-raw-colour and no-HTML-sink
   rules.
3. `npm test` — Vitest component and store tests.
4. `npm run build` — the Vite production build.
5. Advisory asset size telemetry (printed by the Makefile): uncompressed byte
   sizes for the core app script, all JavaScript chunks, and the stylesheet
   (informational only — no hard byte cap). At Rust compile time, `build.rs`
   gzip-compresses `web/dist/assets/*` (`Compression::best()`) into the binary.

The Rust side of the page's rules is `cargo test --test web_page`, part of
`make test`: it regenerates the contract in memory and fails on drift, checks the
page source for sinks, and checks the built page for inline script, style or
handlers.

### 2.5 Documentation Checks

`make check-docs` builds the binary and runs `tools/check_docs.py`, which compares
`README.md` and every page under `docs/` with the code:

- generated blocks are current (`tools/gen_docs.py`);
- every named setting key exists, and `docs/settings.md` lists them all;
- every command-line flag named exists in the binary's help or an operation's schema;
- quoted TUI labels and keys exist in the action table;
- operation, theme, setting, group and role counts match;
- no stale UI wording, no machine paths, no broken links or anchors;
- JSON examples parse and load.

It prints `0 findings` and exits 0 when the docs are clean. CI runs it on every
push and pull request.

### 2.6 Continuous Integration

`.github/workflows/ci.yml` has three jobs:

| Job | Runs |
|---|---|
| Rust & Production Platform Tests | `make test`, then `cargo test --test production_platform` |
| Web UI Typecheck, Lint, Tests & Build | `make test-web` |
| Machine-Checked Documentation | `make check-docs` |

All three must be green before a change lands.

## 3. Adding a New Operation

An operation is one entry in the registry plus everything that derives from it.
The compiler and the tests enforce the derived parts.

### Step 1: Write the schema and the run function

Add a module (or extend an existing one) under `src/ops/`, for example
`src/ops/model_ops.rs`. Provide:

```rust
pub fn my_op_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "model": {"type": "string", "description": "Model ID or directory"},
            "max_tokens": {"type": "integer", "minimum": 1, "default": 16}
        },
        "required": ["model"],
        "additionalProperties": false
    })
}

pub fn my_op(ctx: &Ctx, args: Value, ctl: &JobCtl) -> Result<Value> {
    // parse args with the shared helpers, do the work, return an object
}
```

Rules:

- Parse with the shared argument helpers so errors are `BadArgs` (CLI exit 2).
- Return a JSON object. Add operation fields to the common envelope the ops layer
  adds around you.
- Honour `ctl` for long work: check cancellation between units.
- Never print to stdout; the MCP transport owns it.
- Never write outside an argument that names the destination; the guard checks it.

### Step 2: Register it in `OPS`

In `src/ops/mod.rs`:

```rust
OpDef {
    name: "my_op",
    summary: "One sentence an agent and a person both read.",
    kind: OpKind::Sync,          // or OpKind::Job for long work
    schema: model_ops::my_op_schema,
    run: model_ops::my_op,
},
```

Order matters: `--help`, `tools/list` and the docs tables follow it. Counts in the
docs are checked, so update any page that states the operation total.

### Step 3: Classify it in RBAC (fail closed)

`src/auth.rs` `required_role` matches every op by name. An op that is not listed
returns `None` and is denied. Add yours to the right tier:

- `viewer` for read-only inspection and pure transforms;
- `researcher` for inference, evals, tracing, steering, runs, workflows, scripts;
- `operator` for policy, cache, cluster membership, keys, audit, destructive
  deletes;
- `admin` for user management and arbitrary settings writes.

### Step 4: Cover its paths for the sandbox

If an argument names a place to read or write, add it to the read-key set
(`READ_PATH_KEYS`), to the write table (`guard::OUTPUTS`), or to the audited
non-filesystem exemptions in the test. The test
`every_schema_path_argument_is_covered_by_sandbox` in `src/auth.rs` walks every
schema and fails when a path-like property is uncovered. Run it:

```bash
cargo test every_schema_path_argument_is_covered_by_sandbox
```

### Step 5: Describe its output ports

`src/workflow.rs` `op_output_ports` maps an operation to the typed sockets the
Visual DAG Compositor draws. Add an arm for yours. If you omit it, the op still
appears in the catalog, but with a generic root output only.

### Step 6: Put it in a Lab group

`src/ui.rs` `GROUPS` names the Lab groups in order. Every op belongs to one group
(the group table is what the TUI and the web Lab list). Add the op to the right
group's list and keep the group count consistent.

### Step 7: Give it a result view

`src/ops/view.rs` chooses a renderer from the result's `schema` string in the
`ADAPTERS` table. Add an adapter to `ADAPTERS` when the default (a table per array of
objects) is not enough: a heatmap for matrices, bars for rankings, a scatter for
projections, a token strip for sequences. Adapters only read the result; they contain
no tool logic.

### Step 8: Regenerate the web contracts and docs

```bash
tools/gen_web.sh
make test-web
make docs
```

`tools/gen_web.sh` rewrites `web/src/gen/ops.ts`, `web/src/gen/ids.ts`, and the
fixture files (including `web/src/fixtures/forms.json`) straight from the registry.
Never edit `web/src/gen/` by hand; `cargo test --test web_page`
(`the_web_contract_is_current`) fails on drift, and `web/src/lab/draft.test.ts` (run
by `make test-web`) exercises the generated form tree for every operation. Run
`make docs` to refresh generated documentation blocks before verification.

### Step 9: Test it

- A unit test beside the implementation for the pure parts.
- An integration test under `tests/` that calls the op through the bus, with the
  hermetic root.
- If it has a door-specific behaviour, add it to the cross-door parity tests so
  the TUI, MCP and web doors return the same object.
- If it is a job, test cancellation and `job_status` polling.

Then run the gates:

```bash
make test
make test-web
make check-docs
```

## 4. Extending the Web SPA

The page is a client of the bus with no model logic of its own.

### 4.1 Rules

- **Strict content policy.** No inline script, style or event handler. The page is
  served with a policy that allows only same-origin scripts and styles and no
  framing.
- **No sinks.** Never turn a string into markup or code (`dangerouslySetInnerHTML`,
  `eval`, `new Function`, `innerHTML`). Render data as text. The test
  `the_page_source_has_no_sinks` enforces this.
- **No raw CSS colours.** Styles name theme role variables, never literals such as
  `#ff0000` or `rgb(...)`. The lint rules and the same Rust test enforce it.
- **Generated constants.** Operation names, argument types, action ids, setting
  keys and view ids come from `web/src/gen/`. Import them; do not retype them.
- **Network only in `bus/`.** Components call the bus, never `fetch` directly.
- **Accessible by default.** Keyboard navigation, focus, labels and status text,
  not colour alone.

### 4.2 Dual Layout Shells, Stack & Shared Workbench Primitives

- **Core SPA stack (`web/package.json`):** React 19, Vite 8, TypeScript, and Zustand,
  styled with `0px` architectural corner radii, 1px hairline dividers, Lucide icons
  (`lucide-react`), and self-hosted Geist / Geist Mono variable fonts
  (`@fontsource-variable/geist` and `@fontsource-variable/geist-mono`, served under
  `font-src 'self'`).
- **Dual layout (`web/src/store/layout.ts`):** Persisted Zustand store switching
  between `StudioShell` (`web/src/shell/StudioShell.tsx`, modern workbench with
  collapsible left App Rail, slim top bar, Radix Theme Picker, and 1-click deep-link
  copy) and the classic five-band chrome (`MenuBar`, `Tabs`, `Strip`, `StatusLine`).
  Both shells share `CommandPalette` (`⌘K` / `Ctrl+K`) and full keyboard accessibility.
- **Data, routing, layout & accessibility stack:**
  - **TanStack Query (`web/src/bus/query.ts`):** Shared `QueryClient` with SSE topic
    invalidation (`followQueryCache`) backing Cluster, Harness, Security, and Schedules.
  - **TanStack Table v9 + Virtual (`web/src/components/ui/DataTable.tsx`):** Tree-shakeable
    sortable, searchable, virtualized high-density tables using CSS custom properties.
  - **TanStack Router hash deep-links (`web/src/shell/router.ts`):** Hash history helpers
    supporting `#/lab?tab=compositor&op=...`, `#/explore?model=...&mode=...`, and
    `#/security?denied=1`.
  - **Radix UI (`@radix-ui/react-dialog`, `dropdown-menu`, `popover`, `select`, `slider`, `switch`, `tabs`, `tooltip`):**
    Accessible interactive primitives styled purely with Tachibana's 18-theme CSS
    variables.
  - **Resizable panes (`react-resizable-panels` & `ResizableSplit.tsx`):** Pointer-drag
    and keyboard-resizable multi-pane workbench layouts.
  - **Rich Markdown & Math (`react-markdown`, `remark-gfm`, `remark-math`, `rehype-katex`, `katex`):**
    Safe text/AST rendering of model output, GFM tables, and LaTeX math with zero raw
    HTML sinks.
- **Superlab Extension SDK (`web/src/sdk/index.ts`):**
  - `registerWorkbenchView(entry)`: registers a runtime workspace view (with optional
    React `component`) that automatically joins the Studio App Rail, Classic tabs,
    `⌘K` Command Palette, and `#/<id>` deep-link router under pane `ErrorBoundary`.
  - `registerResultRenderer(entry)`: registers custom Lab result or section renderers
    matched by `sectionKind`, `schema` prefix, or `op` name.
  - `registerObservatoryScene(entry)`: registers custom Three.js 3D Observatory scene
    builders that automatically appear in the Observatory HUD mode selector.
  - `targetProfileOf(model)` / `activeModelId()`: hardware-agnostic helpers backed by
    each model's `target_profile` (`target_label`, `host_label`, `memory_unit`,
    `est_tok_s`, `memory_mb`, `quant_scheme`) emitted by `models` and `model_info`.
- **Lazy workbench & visualization engines:**
  - `CodeEditor.tsx` / `CodeMirrorEditor.tsx` — lazy-loaded CodeMirror 6 IDE editor
    (`@codemirror/view`, `state`, `language`, `autocomplete`, `commands`, `search`,
    `lang-json`, `lang-markdown`, `@codemirror/lint`, `@codemirror/merge`) using
    per-request CSP style nonces (`web/src/bus/csp.ts`), custom TachibanaScript
    highlighting, JSON/Markdown/diff modes, and live `@op` autocomplete for all 147
    registry operations.
  - `FlowCanvas.tsx` — lazy-loaded React Flow (`@xyflow/react`) + Dagre
    (`@dagrejs/dagre`) visual DAG canvas with typed port handles, auto-layout, MiniMap,
    Controls, snap-to-grid, box-select, and undo/redo.
  - **ECharts 6 (`echarts`) & `MetricChart.tsx`:** High-density interactive charts and
    pure-SVG `LineChart` / `HorizontalBarChart` plots themed from CSS role variables.
  - **Three.js (`three`):** Lazy-loaded 3D Observatory scenes under `web/src/explore/`.
- **Architecture record & roadmap:** See
  [docs/webui-overhaul-pass2-notes.md](webui-overhaul-pass2-notes.md) for the Pass-1
  and Pass-2 CSP, chunking, and library design record, and
  [docs/superlab-roadmap.md](superlab-roadmap.md) for the locked four-phase Superlab
  Platform UI/UX roadmap.

### 4.3 Adding a View

1. Add the view id to the Rust view table so `ids.ts` carries it.
2. Create `web/src/views/MyView.tsx` and route it in the shell (`App.tsx`, `StudioShell.tsx`, `Tabs.tsx`).
3. Style it with role variables from `web/src/styles/`.
4. Add a Vitest test beside it.
5. Run `tools/gen_web.sh`, then `make test-web` and `cargo test --test web_page`.

### 4.4 The 3D Observatory

The Observatory is lazy-loaded so its Three.js chunks stay out of the core bundle.
Scene builders are split per mode under `web/src/explore/scenes/` (`shared.ts`,
`lattice.ts`, `cathedral.ts`, `stream.ts`, `neurons.ts`, `cascade.ts`, `galaxy.ts`,
`index.ts`). Keep new scenes and shaders under `web/src/explore/` and dispose of
geometry and materials on unmount. `Makefile` prints advisory uncompressed asset sizes
only (no hard byte cap), and `build.rs` compile-time gzips `web/dist/assets/*` into
the binary, so keeping Three.js lazy keeps initial page loads lean.

## 5. Testing Philosophy

- **Hermetic by default.** Tests open `tests/fixtures/root_tiny` with built-in
  settings and a temporary `HOME`. They write only under their own temporary
  directory. Nothing reads or writes the developer's real configuration or models.
- **One door is not enough.** `tests/bus.rs` runs every operation through the
  in-process door, the MCP door and the web door, scrubs the parts that legitimately
  differ (timestamps, generated ids, machine paths) and compares the rest. A
  front-end-only bug shows up as a parity failure.
- **Adversarial where it matters.** `tests/production_platform.rs` and
  `tests/web.rs` are the security suites: they attack the real binary over real
  sockets, with a test per rule (bad host, bad origin, missing CSRF, spoofed
  forwarding header, sandbox escape, role escalation, key attenuation, tenant
  cross-talk, SSE limits, TLS).
- **Deterministic.** Seeds are explicit, outputs are byte-stable, and capture at any
  thread count is identical. Golden files are regenerated only by their `tools/`
  script.
- **Honest failures.** A known failure is listed with a reason in
  `tests/known-failures.txt`, never silently ignored.

## 6. Code Conventions

- Rust 2021, `anyhow` errors at the binary edge, typed errors (`BadArgs`,
  `Cancelled`, `ResourceRefused`) where the exit code or the client needs the kind.
- No printing from library code.
- No hard-coded machine paths; use relative paths, the models root, or settings.
- Preserve binary formats (tokenizer, adapter images, session files, save files)
  unless a versioned migration is part of the change.
- Keep comments about *why*; the code says what.
- Update the manuals and the schemas together. `make check-docs` and
  `make test-web` are part of "done".
