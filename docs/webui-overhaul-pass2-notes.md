# Tachibana Web UI Overhaul — Pass-1 & Pass-2 Architecture Record

This document records the architecture, security policy, and library decisions implemented
across Pass 1 and Pass 2 of the Tachibana Web UI overhaul (and the asset-pipeline updates
that followed).

---

## 1. What Shipped in Pass 1

1. **Precision & Architecture Detection**
   - Added `PrecisionCapabilities` in `crates/tachibana-core/src/config.rs`, `src/registry.rs`,
     `src/ops/model_ops.rs`, `src/eval.rs`, `src/ops/run_ops.rs`, and `src/runs.rs`.
   - QAT-only checkpoints (including scale-free ternary `T3-SF + BF8 + KV8` models) default
     to native `N64-QAT`, reject invalid `FP32` execution, and never fabricate same-model
     `FP32` vs `N64-QAT` quantization deltas.
   - Added optional `fp_counterpart` metadata so quantization comparisons pair a QAT model
     against a full-precision checkpoint.
   - Guarded `Observatory`, `Eval`, `Arena`, `Playground`, and `ModelsPanel` in the Web UI
     with scheme badges and disabled `FP32` controls on QAT-only checkpoints.

2. **Switchable Layout Modes (`Studio` + `Classic`)**
   - **`Studio` (default):** Collapsible left App Rail grouped into Core / Research /
     Platform (`lucide-react` icons, live busy indicators, compact Memory Guard meter, auth
     pill) and a slim top Studio Bar (breadcrumb, active model + precision scheme badge,
     cluster target pill, Activity & Approvals popover, `⌘K` search button, `Studio |
     Classic` layout switcher, Radix Theme Picker, Copy deep-link button, `Menu ▾` popover,
     primary `Run` button).
   - **`Classic`:** Preserves the original 5-band TUI-mirror chrome (`MenuBar`, `Tabs`,
     `Body`, `Strip`, `StatusLine`), with quick `⌘K` and `Studio` switcher pills and
     horizontal `ScrollCue` affordances.
   - Persisted via Zustand (`web/src/store/layout.ts`) in `localStorage["tachibana.layout.v1"]`.

3. **Workbench Tooling & Modularity**
   - Split monolithic `web/src/explore/scenes.ts` into per-mode modules under
     `web/src/explore/scenes/` (now seven modes including `hybrid.ts`).
   - Added `ResizableSplit.tsx`, `MetricChart.tsx` (later upgraded to ECharts 6 with SVG
     fallback), `ScrollCue.tsx`, sharp `0px` architectural control/card radii (`ctl-r` and
     `card-r` CSS tokens), quiet tonal hairlines (`hairline` and `surface-1` CSS custom
     properties in `web/src/styles/app.css`), self-hosted Geist Variable & Geist Mono
     Variable fonts, and narrow-viewport responsiveness across both layouts.

---

## 2. What Shipped in Pass 2 (Frontend Stack Upgrade)

| Area | Pass-2 Implementation | Key Files |
| :--- | :--- | :--- |
| **Split CSP with Per-Request Style Nonces** | Keeps `script-src 'self'` and `font-src 'self'` strictly zero-inline across `tachibana serve` and `tachibana web`. Generates a fresh 128-bit cryptographic hex nonce per `GET /` request, injects `<meta name="tachibana-csp-nonce">`, and emits `style-src-elem 'self' 'nonce-<nonce>'` alongside `style-src-attr 'unsafe-inline'` for third-party transform/positioning attributes. | `src/web/assets.rs`, `src/web/http.rs`, `src/web/mod.rs`, `src/server.rs`, `web/src/bus/csp.ts`, `tests/web.rs` |
| **Lazy CodeMirror 6 Editor & Diff Viewer** | Code-split into its own `codemirror` chunk loaded on demand behind `<Suspense>`. Uses `EditorView.cspNonce.of(cspNonce())`, 18-theme CSS-variable styling, custom TachibanaScript `StreamLanguage`, live `@op` autocomplete across all 141 registry ops, JSON and Markdown modes, `@codemirror/lint` diagnostics, `@codemirror/merge` side-by-side diffs, bracket matching, code folding, search (`Mod-f`), and `Shift+Enter` / `Mod+Enter` execution. | `web/src/components/ui/CodeMirrorEditor.tsx`, `web/src/components/ui/CodeEditor.tsx`, `web/src/components/ui/CodeDiffView.tsx`, `web/src/styles/views-workbench.css` |
| **Lazy React Flow Visual DAG Canvas & Dagre Layout** | Code-split into dedicated `xyflow` (`@xyflow/react` v13) and `dagre` (`@dagrejs/dagre`) chunks. Renders typed multi-socket Tachibana nodes, animated execution wires, hierarchical `LR`/`TB` auto-layout, `MiniMap`, `Controls`, toggleable 16px snap-to-grid, box-select (`Shift+drag`), keyboard Delete, Fit-to-view, and a 40-step Undo/Redo history stack (`Cmd+Z` / `Cmd+Shift+Z`). | `web/src/lab/FlowCanvas.tsx`, `web/src/lab/dagLayout.ts`, `web/src/lab/Compositor.tsx`, `web/src/styles/views-compositor.css` |
| **TanStack Query + SSE Cache Invalidation** | Shared `QueryClient` with typed `QKEY` namespaces powering `ClusterView`, `HarnessView`, `SecurityView`, and `SchedulesPanel`, subscribed to live SSE topics (`job:`, `models`, `resources`, `settings`, and `gap`) via `followQueryCache()`. | `web/src/bus/query.ts`, `web/src/views/ClusterView.tsx`, `web/src/views/HarnessView.tsx`, `web/src/views/SecurityView.tsx`, `web/src/lab/SchedulesPanel.tsx` |
| **TanStack Table v9 + TanStack Virtual** | Reusable `<DataTable>` using tree-shakeable TanStack Table v9 `tableFeatures` (`useTable`, `createSortedRowModel`, `createFilteredRowModel`) + `@tanstack/react-virtual` row windowing via CSS custom properties. Wired into Security Audit Log, Users, API Keys, Eval, Arena, and Harness Artifacts. | `web/src/components/ui/DataTable.tsx`, `web/src/views/SecurityView.tsx`, `web/src/views/HarnessView.tsx` |
| **TanStack Router Hash Deep-Links** | `createHashHistory`-backed deep-link parser/formatter (`parseDeepLink`, `formatDeepLink`, `replaceDeepLink`, `buildShareableUrl`) preserving `#/<view>` routes while supporting query parameters (`#/lab?tab=compositor&op=trace_flow`, `#/explore?model=...&mode=...`, `#/security?denied=1`) and a 1-click Copy Link button in the Studio Bar. | `web/src/shell/router.ts`, `web/src/shell/App.tsx`, `web/src/shell/StudioShell.tsx`, `web/src/views/Lab.tsx` |
| **Radix UI Accessible Primitives** | Upgraded `CommandPalette` to `@radix-ui/react-dialog` (portal, focus trap, overlay, Escape/ARIA), added an 18-theme `@radix-ui/react-dropdown-menu` Theme Picker in the Studio Bar, and wrapped Studio Bar utility actions in `@radix-ui/react-tooltip`, styled exclusively with Tachibana's 18-theme CSS variables. | `web/src/components/ui/CommandPalette.tsx`, `web/src/components/ui/ThemeDropdown.tsx`, `web/src/styles/views-studio.css` |

---

## 3. Code-Splitting, Compile-Time Gzip & Security Gates

Hard uncompressed byte caps were retired in favor of lazy route/feature chunks, compile-time
compression, and advisory size reporting in `make test-web`:

- **Manual chunk splits (`web/vite.config.ts`):** Heavy libraries isolate into dedicated
  chunks (`echarts`, `markdown`, `dagre`, `codemirror`, `three`, `xyflow`, `tanstack`,
  `radix`) so only the core shell loads on initial paint.
- **Compile-time gzip embedding (`build.rs` + `src/web/assets.rs`):** `web/dist/index.html`
  is embedded uncompressed (for per-session meta-tag and theme injection), while every
  asset under `web/dist/assets/` is compressed at compile time with `flate2`
  (`Compression::best()`) into `FILES_GZ` whenever gzip shrinks it. Browsers sending
  `Accept-Encoding: gzip` receive the pre-compressed bytes directly with `Content-Encoding:
  gzip` and zero runtime compression overhead; self-hosted `.woff2`/`.woff`/`.ttf` fonts
  are served under `font-src 'self'`.
- **Source & built-page security gates (`tests/web_page.rs`):** `web/dist/index.html`
  retains zero inline `<script>`, zero inline `<style>`, zero `style=` attributes, and zero
  inline event handlers; `web/src/**/*.{ts,tsx,css}` retains zero raw CSS colors and zero
  DOM injection sinks.
