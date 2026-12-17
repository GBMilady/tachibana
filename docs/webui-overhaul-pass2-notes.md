# Tachibana Web UI Overhaul — Pass-1 & Pass-2 Architecture Record

This document records the architecture, security policy, and library decisions implemented across Pass 1 and Pass 2 of the Tachibana Web UI overhaul.

---

## 1. What Shipped in Pass 1

1. **Honest Model Precision & Architecture Detection**
   - Added `PrecisionCapabilities` in `src/config.rs`, `src/registry.rs`, `src/ops/model_ops.rs`, `src/eval.rs`, `src/ops/run_ops.rs`, and `src/runs.rs`.
   - QAT-only checkpoints (including scale-free ternary `T3-SF + BF8 + KV8` models) default to native `N64-QAT`, refuse invalid `FP32` execution, and never fabricate same-model `FP32` vs `N64-QAT` quantization deltas.
   - Added optional `fp_counterpart` metadata so quantization comparisons pair a QAT model against a genuine full-precision checkpoint.
   - Guarded `Observatory`, `Eval`, `Arena`, `Playground`, and `ModelsPanel` in the Web UI with scheme badges and disabled `FP32` controls on QAT-only checkpoints.

2. **Dual Switchable Layout Modes (`Studio` + `Classic`)**
   - **`Studio` (default):** Collapsible left App Rail grouped into Core / Research / Platform (`lucide-react` icons, live busy indicators, compact Memory Guard meter, auth pill), slim top Studio Bar (breadcrumb, active model + precision scheme badge, `⌘K` search button, `Studio | Classic` layout switcher, Radix Theme Picker, Copy deep-link button, `Menu ▾` popover, primary `Run` button).
   - **`Classic`:** Preserves the original 5-band TUI-mirror chrome (`MenuBar`, `Tabs`, `Body`, `Strip`, `StatusLine`), enhanced with quick `⌘K` and `Studio` switcher pills and horizontal `ScrollCue` affordances.
   - Persisted via Zustand (`web/src/store/layout.ts`) in `localStorage["tachibana.layout.v1"]`.

3. **Workbench Tooling, Modularity & UX Polish**
   - Split monolithic `web/src/explore/scenes.ts` (2,086 LOC) into focused per-mode modules under `web/src/explore/scenes/`.
   - Added `ResizableSplit.tsx`, pure-SVG `MetricChart.tsx`, `ScrollCue.tsx`, unified control height/radius tokens, narrow-viewport responsiveness across both layouts, and subtle interaction affordances.

---

## 2. What Shipped in Pass 2 (Production Stack Upgrade)

| Area | Pass-2 Implementation | Key Files |
| :--- | :--- | :--- |
| **Split CSP with Per-Request Style Nonces** | Keeps `script-src 'self'` strictly zero-inline across both `tachibana serve` and `tachibana web`. Generates a fresh 128-bit cryptographic hex nonce per `GET /` request, injects `<meta name="tachibana-csp-nonce">`, and emits `style-src-elem 'self' 'nonce-<nonce>'` alongside `style-src-attr 'unsafe-inline'` for third-party transform/positioning attributes. | `src/web/assets.rs`, `src/web/http.rs`, `src/web/mod.rs`, `src/server.rs`, `web/src/bus/csp.ts`, `tests/web.rs` |
| **Lazy CodeMirror 6 IDE Editor** | Code-split into its own `codemirror` chunk (~401 KiB uncompressed, ~130 KiB gzip) loaded on demand behind `<Suspense>`. Uses `EditorView.cspNonce.of(cspNonce())`, full 18-theme CSS-variable styling, custom TachibanaScript `StreamLanguage`, live `@op` autocomplete backed by all 128 registry ops, JSON mode, bracket matching, code folding, search (`Mod-f`), and `Shift+Enter` / `Mod+Enter` execution. | `web/src/components/ui/CodeMirrorEditor.tsx`, `web/src/components/ui/CodeEditor.tsx`, `web/src/styles/views-workbench.css` |
| **Lazy React Flow Visual DAG Canvas** | Code-split into its own `xyflow` chunk (~250 KiB uncompressed, ~86 KiB gzip) via `@xyflow/react` v13. Renders typed multi-socket Tachibana nodes, animated execution wires, `MiniMap`, `Controls`, toggleable 16px snap-to-grid, box-select (`Shift+drag`), keyboard Delete, Fit-to-view, and a 40-step Undo/Redo history stack (`Cmd+Z` / `Cmd+Shift+Z`). | `web/src/lab/FlowCanvas.tsx`, `web/src/lab/Compositor.tsx`, `web/src/styles/views-compositor.css` |
| **TanStack Query + SSE Cache Invalidation** | Shared `QueryClient` with typed `QKEY` namespaces powering `ClusterView`, `HarnessView`, `SecurityView`, and `SchedulesPanel`, subscribed to live SSE topics (`job:`, `models`, `resources`, `settings`, and `gap`) via `followQueryCache()`. | `web/src/bus/query.ts`, `web/src/views/ClusterView.tsx`, `web/src/views/HarnessView.tsx`, `web/src/views/SecurityView.tsx`, `web/src/lab/SchedulesPanel.tsx` |
| **TanStack Table v9 + TanStack Virtual** | Reusable `<DataTable>` using tree-shakeable TanStack Table v9 `tableFeatures` (`useTable`, `createSortedRowModel`, `createFilteredRowModel`) + `@tanstack/react-virtual` row windowing via CSS custom properties. Wired into Security Audit Log, Users, API Keys, and Harness Artifacts. | `web/src/components/ui/DataTable.tsx`, `web/src/views/SecurityView.tsx`, `web/src/views/HarnessView.tsx` |
| **TanStack Router Hash Deep-Links** | `createHashHistory`-backed deep-link parser/formatter (`parseDeepLink`, `formatDeepLink`, `replaceDeepLink`, `buildShareableUrl`) preserving `#/<view>` routes while supporting query parameters (`#/lab?tab=compositor&op=trace_flow`, `#/explore?model=...&mode=...`, `#/security?denied=1`) and a 1-click Copy Link button in the Studio Bar. | `web/src/shell/router.ts`, `web/src/shell/App.tsx`, `web/src/shell/StudioShell.tsx`, `web/src/views/Lab.tsx` |
| **Radix UI Accessible Primitives** | Upgraded `CommandPalette` to `@radix-ui/react-dialog` (portal, focus trap, overlay, Escape/ARIA), added an 18-theme `@radix-ui/react-dropdown-menu` Theme Picker in the Studio Bar, and wrapped Studio Bar utility actions in `@radix-ui/react-tooltip`, styled exclusively with Tachibana's 18-theme CSS variables. | `web/src/components/ui/CommandPalette.tsx`, `web/src/components/ui/ThemeDropdown.tsx`, `web/src/styles/views-studio.css` |

---

## 3. Code-Splitting & Asset Size Telemetry

`web/vite.config.ts` splits heavy dependencies into dedicated Rollup/Rolldown chunks (`three`, `codemirror`, `xyflow`, `tanstack`, `radix`) so initial core load stays fast. Hard uncompressed byte caps were retired in favor of advisory size printouts in `make test-web`:

- **Core app chunk (`app-*.js`):** ~614 KiB uncompressed (~187 KiB gzip).
- **Total JS across all chunks (including lazy Three.js, CodeMirror 6, React Flow, TanStack, Radix):** ~2.18 MiB uncompressed (~656 KiB gzip).
- **Combined stylesheet (`app-*.css`):** ~128 KiB uncompressed (~22 KiB gzip).
- **Source & built-page security gates (`tests/web_page.rs`):** `web/dist/index.html` retains zero inline `<script>`, zero inline `<style>`, zero `style=` attributes, and zero inline event handlers; `web/src/**/*.{ts,tsx,css}` retains zero raw CSS colors and zero DOM injection sinks.
