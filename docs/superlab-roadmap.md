# Tachibana Superlab Platform — UI/UX & Extensibility Roadmap

This document locks the four-phase architectural and UX roadmap for evolving Tachibana's
browser workbench (`web/`) into a long-term, extensible, hardware-agnostic AI Superlab
platform while preserving full parity with the terminal UI and strict script-isolation
security (`script-src 'self'`, zero inline scripts, zero raw colors).

---

## Status Overview

| Phase | Name | Status | Scope |
| :--- | :--- | :--- | :--- |
| **Phase A** | Shell & Reliability Foundation | **Shipped** | Unified `WorkbenchViewRegistry`, deep-link hydration, pane `ErrorBoundary` + WebGL context-loss recovery, Global Activity & Approval Center, Toast Stack, Studio Bar Cluster Target switcher |
| **Phase B** | Unified Design Kit & Studio Ergonomics | **Shipped** | Unified themed primitive kit (`primitives.tsx`), Radix-backed `Dialog`, Studio inline quick bars on Playground & Eval (with live filtering & CSV export), decomposed `Compositor` (`compositor/*`), `explore/store` (`slotsStorage.ts`), and `Chat` (`TranscriptPane.tsx`) |
| **Phase C** | Superlab Workflows & Persistence | **Shipped** | IndexedDB/localStorage auto-saved drafts (`store/idb.ts`, `store/drafts.ts`) + dirty badges + `beforeunload` protection + multi-document `DocTabBar` for DAGs, Notebooks & IndexedDB-cached Observatory Slots; live wave-by-wave SSE streaming (`workflow:<run_id>`) & ownership-checked `workflow_cancel` mid-flight stop in React Flow DAGs & Notebook slices; Unified Artifact & Experiment Lineage Hub (`ArtifactsView.tsx`) with A/B diffing & 1-click Observatory / Fork in DAG / Training Export actions |
| **Phase D** | Hardware-Agnostic & Pluggable Platform | **Shipped** | Backend-driven Deployment Target Profiles (`target_profile` in `registry.rs` / `model_ops.rs` + `targetProfileOf` across ModelsPanel, Inspector, Balloon, Playground, Arena, Chat, Eval); dynamic active-model resolution (`activeModelId()`) everywhere; pluggable Superlab Extension SDK (`web/src/sdk/index.ts`) for Views (`registerWorkbenchView`), Lab Result Renderers (`registerResultRenderer`), 3D Observatory Scenes (`registerObservatoryScene`), and dynamic Harness Playbooks (`workflow_id` / `notebook_id` in `harness_run` & `HarnessView`) |

---

## Phase A — Shell & Reliability Foundation

**Goal:** Eliminate the split-brain between legacy views and web-only workspaces, make the
workbench crash-isolated, and surface live background activity and agent approval gates
globally across every view.

### Deliverables
1. **Unified `WorkbenchViewRegistry` (`web/src/shell/viewRegistry.ts`)**
   - Single declarative manifest for all built-in views (`playground`, `arena`, `chat`,
     `eval`, `lab`, `settings`, `explore`, `cluster`, `harness`, `security`) plus a runtime
     `registerWorkbenchView(...)` extension point.
   - Replaces scattered `webTab ?? view` / `exploreOpen` conditionals across `App.tsx`,
     `StudioShell.tsx`, `Tabs.tsx`, `RunButton.tsx`, and `StatusLine.tsx` with unified
     registry lookups.
   - Accurate per-view footer hints on every platform view (`explore`, `cluster`,
     `harness`, `security`) so core-view TUI hints never leak onto platform pages.
   - Full Observatory deep-link hydration (`#/explore?model=...&mode=...&step=...`) and
     hash sync on mode switch.
2. **Pane-Level `ErrorBoundary` & WebGL Context-Loss Recovery**
   - Resettable, theme-styled `ErrorBoundary` (`web/src/components/ui/ErrorBoundary.tsx`)
     isolating the active view outlet, the Three.js `Viewport3D` stage, and the React Flow
     DAG canvas independently so one pane exception never takes down the shell.
   - Explicit `webglcontextlost` / `webglcontextrestored` handling in `Viewport3D.tsx`
     with a non-crashing recovery overlay and one-click WebGL reload.
3. **Global Activity, Approval Gate & Toast Center**
   - Bounded notification history + live auto-dismissing Toast Stack
     (`web/src/store/notifications.ts`, `web/src/components/ui/ToastStack.tsx`) fed by
     `status(...)`.
   - Studio Bar **Activity & Approvals** popover (`web/src/components/ui/ActivityCenter.tsx`,
     Radix `DropdownMenu` with `modal={false}` for zero CSP violations) showing a live
     badge count of running jobs + pending Agent Harness approvals, with 1-click **Approve**
     / **Reject** right from any view, active job cancel, and recent notification history.
4. **Studio Bar Cluster Target Switcher**
   - Active cluster route pill (`local`, `auto`, or any registered peer node) next to the
     active model pill in `StudioShell.tsx` so operators always see and can switch which
     cluster node executes the next call.

---

## Phase B — Unified Design Kit & Studio Ergonomics

**Goal:** Collapse the three competing CSS/component dialects (`controls/*`, `plat-*`,
`studio-*`) into one clean, documented, 18-theme component kit and split monolithic views.

### Deliverables
1. **Unified Component Kit (`web/src/components/ui/`)**
   - Standardize `Button`, `Input`, `Select`, `Badge`, `Card`, `EmptyState`, `SplitPane`,
     and migrate remaining custom overlays (`shell/Dialog.tsx`, `shell/Menu.tsx`) onto
     accessible Radix primitives (`modal={false}` where needed for strict CSP).
   - Adopt TanStack Table v9 `DataTable` in **Eval** and **Arena** token comparison tables.
2. **Studio-Native Ergonomics (Preserving Classic Parity)**
   - Give Playground, Arena, Chat, Eval, and Settings clean inline parameter controls in
     Studio layout while keeping the Classic five-band TUI-mirror layout untouched.
3. **Monolith Decomposition**
   - Split `Chat.tsx` (1.1k LOC), `Compositor.tsx` (1.1k LOC), `explore/store.ts` (1k LOC),
     `Arena.tsx` (878 LOC), and `Settings.tsx` (800 LOC) into focused sub-modules.

---

## Phase C — Superlab Workflows & Persistence

**Goal:** Eliminate unsaved work loss, stream DAG/Notebook execution in real time, and
connect all six experiment silos through unified artifact lineage.

### Deliverables
1. **Draft Persistence & Multi-Document Workbench**
   - Auto-save unsaved DAG graphs, Notebook cells, and full Observatory slot reports in
     IndexedDB/localStorage with dirty indicators, `beforeunload` protection, and multi-tab
     switching.
2. **Live Streaming DAG & Notebook Execution**
   - Replace blocking `workflow_run(wait: true)` calls with SSE-streamed wave execution:
     nodes pulse live as each wave starts/finishes, show live logs, and support mid-run
     cancellation.
3. **Unified Artifact & Experiment Lineage Hub**
   - Single queryable view over `tachibana://artifact/*`, eval reports, Observatory traces,
     steering vectors, and training exports with 1-click actions ("Open in Observatory",
     "Compare A/B", "Fork in DAG", "Export for Training").

---

## Phase D — Hardware-Agnostic & Pluggable Platform

**Goal:** Make Tachibana a genuinely general-purpose AI research superlab across any
model family, quantization scheme, or hardware backend.

### Deliverables
1. **Pluggable Deployment Target Profiles**
   - Replace hardcoded target-hardware strings across `ModelsPanel`, `Inspector`,
     `Playground`, `Eval`, `Chat`, `Arena`, `SurgeryDock`, and `Balloon` with structured
     target telemetry fields emitted by the backend (`target_label`, `memory_unit`,
     `est_tok_s`, `quant_scheme`).
   - Replace every hardcoded default model identifier with dynamic resolution from the
     active selected model.
2. **Pluggable Extension Registries**
   - Expose clean registration hooks for Views (`registerWorkbenchView`), Lab Result
     Renderers (`registerResultRenderer`), 3D Observatory Scenes (`registerObservatoryScene`),
     and dynamic Harness Playbooks (launch any saved DAG or Notebook under approval gates
     and call budgets).
