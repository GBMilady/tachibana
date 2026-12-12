# Tachibana Web UI Overhaul — Pass-2 Library & Design Decisions

This document records the architecture, library, and UX decisions made during Pass 1 of the Web UI overhaul, along with the deliberate trade-offs deferred for Pass 2 review.

---

## 1. What Shipped in Pass 1

1. **Honest Model Precision & Architecture Detection**
   - Added `PrecisionCapabilities` in `src/config.rs`, `src/registry.rs`, `src/ops/model_ops.rs`, `src/eval.rs`, `src/ops/run_ops.rs`, and `src/runs.rs`.
   - QAT-only checkpoints (including scale-free ternary `T3-SF + BF8 + KV8` models) default to native `N64-QAT`, refuse invalid `FP32` execution, and never fabricate bogus same-model `FP32` vs `N64-QAT` quantization deltas.
   - Added optional `fp_counterpart` metadata so quantization comparisons pair a QAT model against a genuine full-precision checkpoint.
   - Guarded `Observatory`, `Eval`, `Arena`, `Playground`, and `ModelsPanel` in the Web UI with scheme badges and disabled `FP32` controls on QAT-only checkpoints.

2. **Dual Switchable Layout Modes (`Studio` + `Classic`)**
   - **`Studio` (default)**: Collapsible left App Rail grouped into Core / Research / Platform (`lucide-react` icons, live busy indicators, compact Memory Guard meter, auth pill), slim top Studio Bar (breadcrumb, active model + precision scheme badge, `⌘K` search button, `Studio | Classic` layout switcher, `Menu ▾` popover, primary `Run` button).
   - **`Classic`**: Preserves the original 5-band TUI-mirror chrome (`MenuBar`, `Tabs`, `Body`, `Strip`, `StatusLine`), enhanced with quick `⌘K` and `Studio` switcher pills.
   - Persisted via Zustand (`web/src/store/layout.ts`) in `localStorage["tachibana.layout.v1"]`.

3. **Global `⌘K` / `Ctrl+K` Command Palette & Resizable Docks**
   - `web/src/components/ui/CommandPalette.tsx`: Fuzzy-searches views, all 128 Lab operations, loaded models (with precision scheme badges), all 6 3D Observatory modes, layout toggles, and all 18 themes.
   - `web/src/components/ui/ResizableSplit.tsx`: Strict-CSP pointer-drag and keyboard-accessible 2/3-pane dock container using CSS custom properties via `vars(...)` with per-dock width persistence, side-dock collapse, and one-click Focus Canvas mode. Wired into both 3D Observatory and Lab DAG Compositor.

4. **Workbench Tooling & Modularity**
   - `web/src/components/ui/CodeEditor.tsx`: Strict-CSP syntax-highlighted code editor for TachibanaScript and JSON (line numbers, Tab indent, `Shift+Enter` run shortcut, pure-React token spans styled with theme CSS variables).
   - `web/src/components/ui/MetricChart.tsx`: Pure-SVG interactive `LineChart` (hover crosshair & readout) and `HorizontalBarChart`, wired into Observatory Dose Sweep, Observatory Compare A/B (per-step KL and per-layer residual drift), and Eval CE comparison.
   - Split monolithic `web/src/explore/scenes.ts` (2,086 LOC) into focused per-mode modules under `web/src/explore/scenes/`.

---

## 2. Security Constraint Driving Pass-1 Library Choices

Tachibana enforces a zero-inline Content Security Policy in `src/server.rs`, `src/web/http.rs`, `web/eslint.config.js`, and `tests/web_page.rs`:

- HTTP header: `default-src 'none'; script-src 'self'; style-src 'self'; ...` (no `'unsafe-inline'`).
- Source audit (`the_page_source_has_no_sinks`):
  - No raw inline `style={{ ... }}` — only CSS custom properties via `vars(...)`.
  - No raw hex/rgb/named colors in `web/src/**/*.css` — only `var(--*)` and `color-mix(...)`.
  - No `innerHTML`, `eval`, or `fetch` outside `web/src/bus/`.
- Bundle size budget (`web/scripts/size.mjs` / `make test-web`): core JS ≤ 786 KiB, total JS ≤ 1.83 MiB, stylesheet ≤ 98 KiB.

Because of strict `style-src 'self'`, Pass 1 selected libraries that emit **zero** runtime `<style>` tags and **zero** inline `style="..."` attributes (`lucide-react`, `zustand`) plus bespoke CSP-clean components (`ResizableSplit`, `CodeEditor`, `MetricChart`, `CommandPalette`).

---

## 3. Pass-2 Library & Architecture Decisions to Review

| Decision Area | Pass-1 Implementation | Pass-2 Candidate | Trade-off / Question for Review |
| :--- | :--- | :--- | :--- |
| **CSP vs Rich Third-Party Editors** | Custom pure-React `CodeEditor` (zero inline styles, ~200 LOC, TachibanaScript + JSON tokens) | **CodeMirror 6** (autocomplete, folding, diagnostics, multi-cursor) | CodeMirror 6 uses `style-mod` to inject `<style>` tags at runtime. Adopting it requires adding per-request CSP nonces (`style-src 'self' 'nonce-...'`) in `src/server.rs` and `src/web/http.rs` and passing the nonce to CM6's `EditorView.cspNonce`. Worth adding CSP nonces? |
| **DAG Canvas Engine** | Enhanced custom SVG + HTML `Compositor` inside `ResizableSplit` | **`@xyflow/react` (React Flow)** | React Flow adds minimap, snap-to-grid, box-select, undo/redo, and edge routing out of the box, but positions nodes via inline `style="transform: translate(...)"`, which requires relaxing `style-src-attr 'unsafe-inline'` (leaving `style-src-elem 'self'` strict). Acceptable for homelab/lab deployment, or keep custom canvas and add box-select + minimap + undo/redo? |
| **Primitives & Accessibility Overlays** | Custom `Dialog`, `Menu`, `Balloon`, `CommandPalette` | **Radix UI / Base UI / Floating UI** | Floating positioning libraries normally write inline `transform: translate(...)` on portals. Same `style-src-attr` trade-off unless configured to write CSS custom properties. |
| **Styling System** | Theme-token hand-authored CSS (`app.css`, `views-*.css`) | **Tailwind CSS v4** mapped to `themes.css` roles | Tailwind v4 compiles to static CSS (100% `style-src 'self'` compliant!) and eliminates repetitive layout boilerplate, but requires adapting `tests/web_page.rs::css_findings` to permit Tailwind utility colors/preflight or binding `@theme` strictly to Tachibana's 18 role variables. |
| **Data Fetching & Server State** | Custom `bus/client.ts` + lightweight `createStore` + Zustand for layout | **TanStack Query + Zustand** | TanStack Query adds request deduplication, stale-while-revalidate caching, optimistic mutations, and background polling for Cluster/Harness/Security/Models while keeping SSE push updates via `queryClient.setQueryData`. |
| **Virtualized Tables** | Standard DOM `<table>` in `Eval`, `Lab Result`, `Security` audit log | **`@tanstack/react-table` + `@tanstack/react-virtual`** | Zero inline color issues (needs CSS custom-property positioning for virtual rows) and unlocks 10k+ row audit logs and large eval sweeps without DOM jank. |
| **Routing & Deep Links** | Hash routing (`#/playground`, `#/explore`, `#/lab`) | **TanStack Router** (hash history) | Enables deep links with typed search params (e.g., `#/lab?mode=dag&wf=eval-sweep`, `#/explore?model=P2-03&mode=lattice&slotA=0&slotB=1`) for shareable lab URLs. |
| **Responsive & Narrow Viewports** | Desktop-first workbench with `@media` collapse below 960px | Dedicated tablet/mobile drawer rail + bottom dock sheet | Useful if monitoring cluster jobs or reviewing eval sweeps from a phone/tablet on Tailscale. |

---

## 4. Recommended Pass-2 Sequence

1. **Decide CSP policy for `style-src-attr` / nonces**:
   - Keeping `script-src 'self'` strict (never `'unsafe-inline'` for scripts) while adding per-request CSP nonces for `style-src-elem` (or allowing `style-src-attr 'unsafe-inline'`) unlocks CodeMirror 6 and React Flow without compromising XSS script protection.
   - Alternatively, staying 100% zero-inline keeps the current single-file static audit and can still gain undo/redo, box-select, minimap, and `@tanstack/react-table` natively.
2. **Adopt `@tanstack/react-table`** for sortable, filterable, column-toggleable tables in `Eval`, `ModelsPanel`, `SecurityView` (audit log), and `Lab` results.
3. **Adopt typed URL deep-linking** so Observatory slots, Lab workflows, and Notebook documents are directly linkable and bookmarkable.
4. **Consolidate remaining custom stores** onto Zustand (or TanStack Query for async RPC reads) and split `views-table.css` / `views-compositor.css` cleanly by feature.
5. **Visual Polish Pass**: Inspect all 18 themes (especially light themes) across Studio Rail, CodeEditor syntax tokens, MetricCharts, and DAG socket colors for WCAG AA contrast.
