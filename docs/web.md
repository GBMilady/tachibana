# The web UI

`tachibana web` serves the same app as the terminal UI in a browser: the same six views
(playground, arena, chat, eval, lab, settings), the same menus, keys, strips and themes,
over the same operations. It is a fourth front end beside the TUI, the CLI and the MCP
server, and it has no logic of its own: the page shows what the operations answer, and
every action it takes is an operation call. What the terminal does and what the page does
are the same thing by construction, not by imitation ([One bus](#one-bus)).

```bash
tachibana web                 # prints the address that opens a session, then serves
tachibana web --port 0        # on a free port
tachibana web --open          # also hands the address to the system's browser
```

The server prints one line and nothing else:

```
tachibana web: http://127.0.0.1:7164/?k=<code>
```

Open that address. The code in it works once: it opens a session in the browser that
follows it and is then spent, so the address is worthless afterwards. For a second browser,
press Enter in the terminal the server runs in: any line that is not `q` prints a fresh
address. `q` stops the server, as does Quit in the page's Help menu (it asks first).
Closing the last window does not stop it, so a reload loses nothing.

From the terminal UI the same server is one menu entry away: Tools, "Open in a browser"
starts it inside the running app, on a free port, hands the address to the system's
browser and shows it on the status line. The page is then a second window of that app,
not a second app: a run started in the page is in the terminal's books, and a setting
saved in one is in force in the other. Choosing the entry again gives a fresh address
for one more browser, and leaving the terminal UI stops the server.

## Starting it

| | |
|---|---|
| `--port N` | the port on `127.0.0.1` (default 7164; `0` picks a free one) |
| `--open` | hand the first address to the system's opener |
| `--assets DIR` | serve a built page from `DIR` instead of the one in the binary (for work on the page) |
| `--selftest` | also serve the page's self-test (below) |
| `--client-grace SECONDS` | how long a window that went quiet keeps its runs (default 60) |

The settings are the TUI's: the web UI is the user's own front end, so it reads the
settings file the TUI reads and saves to it from its Settings view, under the same flags
(`--settings FILE`, `--profile NAME`, `--no-settings` for the built-in defaults and nothing
saved). A settings file that cannot be read does not stop the server: it starts on the
built-in defaults, says why in the page, and saves nothing until the file is fixed or
moved. See [settings.md](settings.md).

The address is loopback and nothing else. There is no flag that makes the server listen on
another address, and nothing listens at all unless this command was run or the terminal
UI's "Open in a browser" was chosen.

## The page

The page is a React and TypeScript app in `web/`, built into `web/dist` and embedded in the
binary. It needs Node to build and nothing to run:

```bash
make web        # builds web/dist (packages from the lock file, from the public registry)
make build      # the page, then the release binary with the page in it
make test-web   # the page's own checks: types, lint, component and store tests, advisory asset sizes
```

`cargo build` alone never needs Node. A binary built without `web/dist` still serves: every
route and the whole API work, and the page it answers with says that the page was not built
and how to build it. `web/dist` is not part of the repository.

For work on the page, `npm run dev` in `web/` rebuilds `web/dist` on every change, and
`tachibana web --assets web/dist` serves that directory as it is at each request. There is
no development server in front of the API and no proxy, so the rules below have no relaxed
variant anywhere.

What the page knows of the core is generated from the core, not typed in: the argument
types of every operation, the names of operations, actions, settings and views, and one
real answer per operation the page reads (`tools/gen_web.sh`, `web/src/gen/`,
`web/src/fixtures/`). A test on the Rust side (`tests/web_page.rs`) regenerates them in
memory and fails when the committed files differ, so the registry and the page cannot
drift apart without a red test.

## One bus

Every front end drives the same bus (`src/bus.rs`): one path for a call
(`Ctx::call`: an operation, its arguments, who is calling) and one stream of events (tokens
of a run, a chat reply, a job's progress, a changed setting). The terminal UI is a client
of it, the MCP server is a client of it, and the web server is a transport around it:

| The page does | The bus sees |
|---|---|
| `POST /api/call` with `{op, arguments, call_id, scope?}` | `Ctx::call` as the web caller of that window |
| `POST /api/cancel` with `{call_id}` | the call's cancel |
| `GET /api/events?after=<seq>&topics=<prefixes>` | one subscription, as server-sent events |
| `POST /api/quit` | the stop every front end shares |

A call answers `{"ok": true, "result": ..}` or `{"ok": false, "error": {kind, message,
assessment?}}`, and `result` is the object the same operation returns over MCP and to the
CLI's `--json`: `tests/bus.rs` runs every operation through the terminal's door, the MCP
door and the web door and compares the answers. The behaviour tests of runs, chats, tables
and settings run through all three doors too.

So a run started in one window can be watched in another, a setting saved in the page is in
force in a terminal UI that shares the process, and an agent on MCP sees the same models,
jobs and memory figures as the page.

A window is a client: it has its own runs, its own chat and its own memory-guard answers
("for this session" in one window is not in force in another). Settings, models, jobs and
the memory governor are the app's and are shared by every window. A window that has had no
open event stream and no call in flight for the grace time is gone: its runs are closed and
its chat's cache is released; the conversation itself stays.

## Security

The server can run operations that read and write any path the user can, so the page that
talks to it must be the server's own page and nothing else. The design assumes a hostile
web page open in the same browser, a hostile host name that resolves to loopback, and a
carelessly pasted address. It does not defend against another process of the same user,
which can already do everything the user can.

- **Loopback only.** It binds `127.0.0.1`. No option changes that.
- **A secret on every request.** No route answers without the session's cookie, except the
  one that spends a valid code. The cookie's secret, the request token and every code are
  256 bits from the operating system; when the system gives none, the server does not
  start, and it never falls back to a time or a process id.
- **The code is not the secret.** The printed address carries a single-use code. Spending
  it sets an `HttpOnly`, `SameSite=Strict` cookie and answers a page that only moves the
  browser on to `/`, so the session's secret is never in an address, in history or in a
  referrer.
- **The request's own name is checked.** `Host` must be exactly `127.0.0.1:<port>` or
  `localhost:<port>`, which is what stops a foreign name pointing at loopback. `Origin`,
  when sent, must be that same origin, and must be sent on every `POST`. `Sec-Fetch-Site`,
  when the browser sends it, must say the request came from the page itself.
- **A header a form cannot send.** Every request to the API carries the session's request
  token, which only a page from this origin can read, a name for its window, and a JSON
  content type. A plain cross-site request can send none of them.
- **No cross-origin sharing.** No `Access-Control-` header is sent on any response, and a
  preflight is refused.
- **A strict content policy** on every response: `script-src 'self'` (zero inline
  scripts anywhere), `font-src 'self'` (self-hosted fonts only), `connect-src 'self'`,
  `img-src 'self' data: blob:`, no framing, no sniffing, no referrer, and no caching. Each
  `GET /` document mints a fresh 128-bit cryptographic hex nonce (`<meta
  name="tachibana-csp-nonce">`) emitted in `style-src-elem 'self' 'nonce-<nonce>'` for
  CodeMirror 6's `style-mod` engine, alongside `style-src-attr 'unsafe-inline'` for layout
  transforms in React Flow, Radix, and TanStack Virtual. The built `web/dist/index.html`
  itself contains zero inline `<script>`, `<style>`, `style=`, or event handlers.
- **A parser with limits.** A request line of 4 KiB, 16 KiB and 64 lines of headers, a body
  of 8 MiB and only with a stated length, deadlines for the head and the body, 32
  connections. Past a limit the connection gets a status and one fixed sentence.
- **Routes are a fixed table.** Nothing in a request is ever joined to a directory. Files
  of the page are looked up by exact name in the embedded table or the given directory's
  own listing.
- **Strings are text.** The page never builds markup from data: a model name, a prompt or
  a token with a tag in it is shown as those characters.

`tests/web.rs` attacks the real binary with a client that sends exactly the bytes each test
names: one test per rule above, plus the transport (answers, the event stream and its
resume, a reader that fell behind, two windows, a window that goes away, the standard
input and output, the stop).

## Keys

Keys come from the action table the terminal uses, so a key does in the page what it does
in the terminal. A browser keeps some chords for itself; where the terminal's key is one of
those, the action table names the page's key, and the key reference (`?` twice) lists what
applies. `Alt-A` opens the web-only **Artifacts** view from any screen in both Studio and
Classic layouts (outside text inputs). `Tab` moves between controls as in any page.

## The self-test

`tachibana web --selftest` also serves a chunk of the page that drives the real page
against the server it came from: `/?selftest=1` runs it and writes
`selftest: N passed, M failed` into the page's title, with every step and what each failure
said listed at the foot of the page. One step writes a file (the eval suite's report):
`/?selftest=1&reports=DIR` names a scratch directory for it, as the reports directory of
that session only; without it that step refuses to start. It is a check for people working
on the page, run on the hermetic test root with `--no-settings`; it is not served unless
the server was started for it.

## Embedded asset pipeline

`build.rs` embeds `web/dist` directly into the `tachibana` binary at compile time so the
finished executable requires zero Node.js at runtime:

- `web/dist/index.html` is embedded uncompressed in `FILES` because the server injects the
  per-session `<meta name="tachibana-token">`, the per-request `<meta
  name="tachibana-csp-nonce">`, and the active `data-theme` attribute on `<html>` before
  sending it.
- Every file under `web/dist/assets/` is compressed at build time with `flate2`
  (`Compression::best()`) and embedded into `FILES_GZ` whenever gzip is smaller.
- At request time (`src/web/assets.rs`), clients advertising `Accept-Encoding: gzip`
  receive the pre-compressed bytes directly with `Content-Encoding: gzip` and zero runtime
  compression cost; clients without gzip receive on-the-fly decompressed bytes.
- Self-hosted font files are mapped explicitly (`.woff2` as `font/woff2`, `.woff` as
  `font/woff`, `.ttf` as `font/ttf`) and served under `font-src 'self'` with no external
  CDN requests.
- When `cargo build` runs without `web/dist`, both asset tables are empty and the server
  answers with a built-in notice page explaining how to run `make web` or pass `--assets
  DIR`, while the API, CLI, TUI, and MCP server stay completely functional.

## Design system & layout modes

The browser workbench ships two persisted layout modes (`localStorage["tachibana.layout.v1"]`)
and shares all 18 themes with the terminal UI via the server-generated `/themes.css`:

- **Studio (default):** A collapsible left App Rail grouped into **Core**, **Research**,
  and **Platform** with a compact Memory Guard meter and auth pill, paired with a slim top
  Studio Bar holding the active model and precision scheme badge, cluster target switcher,
  Activity & Approvals popover, `⌘K` Command Palette trigger, 18-theme picker, Copy Link
  deep-link button, and `Studio | Classic` layout switcher.
- **Classic:** The original five-band terminal-mirror layout (MenuBar, Tabs, Body, Strip,
  StatusLine) with quick `⌘K` and `Studio` switcher pills.
- **Architectural styling & typography:** Default theme is `tokyo-night` (all 18 themes
  including `copland` remain available). Self-hosted **Geist Variable** and **Geist Mono
  Variable** (`@fontsource-variable/geist`, `@fontsource-variable/geist-mono`) render UI
  chrome and tabular-numeric telemetry, paired with sharp `0px` architectural corners
  (`ctl-r` and `card-r` radius tokens in `web/src/styles/app.css`), quiet tonal hairlines
  and surfaces (`hairline`, `surface-1`, and `surface-2` CSS custom properties), zero raw
  CSS colors outside `/themes.css`, and resizable docked splits (`react-resizable-panels`).

## Scientific plotting & rich notebooks

Heavy research modules are code-split by `web/vite.config.ts` into lazy chunks (`three`,
`echarts`, `markdown`, `dagre`, `codemirror`, `xyflow`, `tanstack`, `radix`) so the core
shell loads quickly:

- **Apache ECharts 6 (`echarts`):** Interactive canvas plots in Eval, Lab result renderers,
  and the Observatory with drag-zoom/pan, linear/log Y-axis switching (`Lin` / `Log`), zoom
  reset, and 2× DPR PNG snapshot export, degrading cleanly to pure SVG when Canvas is
  unavailable.
- **Rich Markdown & KaTeX (`markdown`):** `react-markdown` with `remark-gfm`,
  `remark-math`, `rehype-katex`, and self-hosted `katex` fonts for equations, tables, and
  structured technical notes in Chat, Notebooks, and Artifact previews.
- **CodeMirror 6 IDE & diffing (`codemirror`):** Theme-synced editors with JSON, Markdown,
  and custom TachibanaScript modes, live `@codemirror/lint` diagnostics, `@op` autocomplete
  across all 154 operations, search (`Mod+F`), and side-by-side `@codemirror/merge` diffs.
- **Visual DAG Compositor (`xyflow` + `dagre`):** React Flow multi-socket graph editor
  with `@dagrejs/dagre` hierarchical `LR`/`TB` auto-layout, MiniMap, 16px snap-to-grid,
  wave-by-wave SSE execution highlighting, and 40-step Undo/Redo.

## Printing

`web/src/styles/views-print.css` provides a dedicated `@media print` stylesheet built
exclusively on theme custom properties: it hides interactive chrome, rails, toolbars,
resize sashes, and overlays; unsticks table headers so they repeat across printed pages
(`thead { display: table-header-group; }`); prevents page breaks inside KPI cards, charts,
and rows; and expands scrolled `<pre>` and JSON outputs for clean PDF export.

## Credits

The themes are shared with the terminal UI ([tui.md](tui.md#themes)). Eight are
tachibana's own. Ten take their colours from seven community palettes, used under their
licences:

| Theme | Palette | Licence |
|---|---|---|
| Dracula | Dracula Theme | MIT |
| Catppuccin Mocha, Catppuccin Latte | Catppuccin | MIT |
| Solarized Dark, Solarized Light | Solarized (Ethan Schoonover) | MIT |
| Nord | Nord (Sven Greb) | MIT |
| Gruvbox Dark, Gruvbox Light | Gruvbox (morhetz) | MIT/X11 |
| Tokyo Night | Tokyo Night (Enkia) | MIT |
| Rose Pine | Rose Pine | MIT |

The page includes a lazy-loaded Three.js **3D Observatory** (`7 3D` / `#/explore`,
[observatory.md](observatory.md)) with seven 3D exploration modes (including `7 Hybrid`
for GDN/SSM, SparseAttn/QSA, PLE, Hyper-Connection streams, and Shared+Routed MoE), live
and recorded Flight Recorder DAW replay, honest `basis_state`-driven Telemetry Streams,
12-slot experiment banks, A/B comparison, and interactive neuron surgery and steering over
`trace_flow`.

In addition to the six TUI-parity views (`1`–`6`), the web UI includes:
- **Lab 4-Mode Studio** (`5 Lab`, [workflows.md](workflows.md)): `Form`, `Compositor`
  (click-and-drag visual DAG wires with Dagre LR/TB auto-layout), `Notebook`
  (Jupyter-style TachibanaScript with bi-directional DAG compilation), and `Schedules`
  (cron & interval timers).
- **Cluster Mesh** (`8 Cluster`, `#/cluster`, [cluster.md](cluster.md)): multi-node
  topology, peer registration, UI target-node routing, and parallel cluster broadcasts.
- **Agent Harness** (`9 Harness`, `#/harness`, [agent-harness.md](agent-harness.md)):
  autonomous research playbooks, approval gates, structured artifact inspector, and
  copy-ready remote MCP configs.
- **Security & RBAC** (`0 Security`, `#/security`, [security.md](security.md)): Login Gate
  when served by `tachibana serve`, user management, scoped `tch_...` API keys, and the
  live audit log.
- **Artifacts Hub** (`Alt-A`, `#/artifacts`): unified experiment lineage browser with
  structured A/B diffing and one-click `Fork in DAG` replay.

At runtime the bundled frontend uses React 19 (`react`, `react-dom`), Three.js (`three`),
Apache ECharts 6 (`echarts`), KaTeX and rich Markdown (`katex`, `react-markdown`,
`remark-gfm`, `remark-math`, `rehype-katex`), CodeMirror 6 (`@codemirror/*`, including
`@codemirror/merge`, `@codemirror/lint`, and `@codemirror/lang-markdown`), React Flow
(`@xyflow/react`) and Dagre (`@dagrejs/dagre`), Radix UI (`@radix-ui/react-*`),
`react-resizable-panels`, TanStack (`@tanstack/react-query`, `@tanstack/react-router`,
`@tanstack/react-table`, `@tanstack/react-virtual`), Zustand (`zustand`), `lucide-react`,
and self-hosted variable fonts (`@fontsource-variable/geist`,
`@fontsource-variable/geist-mono`).
