# Tachibana Superlab Platform — Shipped Architecture Record

This document records the completed four-phase architecture of Tachibana's browser
workbench (`web/`): a hardware-agnostic AI research workbench that maintains full parity
with the terminal UI while preserving strict script-isolation security (`script-src 'self'`,
`font-src 'self'`, zero inline scripts, zero raw colors). All four phases have shipped.

---

## Status Overview

| Phase | Name | Status | Shipped Scope |
| :--- | :--- | :--- | :--- |
| **Phase A** | Shell & Reliability Foundation | **Shipped** | Unified `WorkbenchViewRegistry`, deep-link hydration, pane `ErrorBoundary` + WebGL context-loss recovery, Global Activity & Approval Center, Toast Stack, Studio Bar Cluster Target switcher |
| **Phase B** | Unified Design Kit & Studio Ergonomics | **Shipped** | Unified themed primitive kit (`primitives.tsx`), Radix-backed `Dialog`, Studio inline quick bars on Playground & Eval (with live filtering & CSV export), TanStack Table v9 `DataTable`, decomposed `Compositor` (`compositor/*`), `explore/store` (`slotsStorage.ts`), and `Chat` (`TranscriptPane.tsx`) |
| **Phase C** | Superlab Workflows & Persistence | **Shipped** | IndexedDB/localStorage auto-saved drafts (`store/idb.ts`, `store/drafts.ts`) + dirty badges + `beforeunload` protection + multi-document `DocTabBar` for DAGs, Notebooks & IndexedDB-cached Observatory Slots; live wave-by-wave SSE streaming (`workflow:<run_id>`) & ownership-checked `workflow_cancel` mid-flight stop in React Flow DAGs & Notebook slices; Unified Artifact & Experiment Lineage Hub (`ArtifactsView.tsx`) with A/B diffing & 1-click Observatory / Fork in DAG / Training Export actions |
| **Phase D** | Hardware-Agnostic & Pluggable Platform | **Shipped** | Backend-driven Deployment Target Profiles (`target_profile` in `registry.rs` / `model_ops.rs` + `targetProfileOf` across ModelsPanel, Inspector, Balloon, Playground, Arena, Chat, Eval); dynamic active-model resolution (`activeModelId()`) everywhere; pluggable Superlab Extension SDK (`web/src/sdk/index.ts`) for Views (`registerWorkbenchView`), Lab Result Renderers (`registerResultRenderer`), 3D Observatory Scenes (`registerObservatoryScene`), and dynamic Harness Playbooks (`workflow_id` / `notebook_id` in `harness_run` & `HarnessView`) |

Subsequent passes layered self-hosted Geist Variable and Geist Mono Variable typography
(`@fontsource-variable/geist`, `@fontsource-variable/geist-mono`), `tokyo-night` as the
default theme, sharp `0px` architectural corners with quiet tonal hairlines (`hairline`
and `surface-1` CSS custom properties in `web/src/styles/app.css`), `build.rs`
compile-time gzip asset embedding, Apache ECharts 6 / KaTeX / Dagre / CodeMirror 6 Merge &
Lint tooling, and the seventh 3D Observatory mode (`7 Hybrid`,
[observatory.md](observatory.md)).

---

## Phase A — Shell & Reliability Foundation

Eliminated split-brain routing between core views and web-only workspaces, isolated pane
crashes, and surfaced live background activity and agent approval gates across every view.

### Shipped Components
1. **Unified `WorkbenchViewRegistry` (`web/src/shell/viewRegistry.ts`)**
   - Single declarative manifest for all built-in views (`playground`, `arena`, `chat`,
     `eval`, `lab`, `settings`, `explore`, `cluster`, `harness`, `security`) plus the
     runtime `registerWorkbenchView(...)` extension point.
   - Replaced scattered `webTab ?? view` and `exploreOpen` conditionals across `App.tsx`,
     `StudioShell.tsx`, `Tabs.tsx`, `RunButton.tsx`, and `StatusLine.tsx` with unified
     registry lookups.
   - Per-view footer hints on every platform view (`explore`, `cluster`, `harness`,
     `security`) so core-view TUI hints do not leak onto platform pages.
   - Full Observatory deep-link hydration (`#/explore?model=...&mode=...&step=...`) and
     hash sync on mode switches.
2. **Pane-Level `ErrorBoundary` & WebGL Context-Loss Recovery**
   - Resettable, theme-styled `ErrorBoundary` (`web/src/components/ui/ErrorBoundary.tsx`)
     isolating the active view outlet, the Three.js `Viewport3D` stage, and the React Flow
     DAG canvas independently so one pane failure never crashes the shell.
   - Explicit `webglcontextlost` / `webglcontextrestored` handling in `Viewport3D.tsx`
     with a recovery overlay and one-click WebGL reload.
3. **Global Activity, Approval Gate & Toast Center**
   - Bounded notification history and auto-dismissing Toast Stack
     (`web/src/store/notifications.ts`, `web/src/components/ui/ToastStack.tsx`) fed by
     `status(...)`.
   - Studio Bar **Activity & Approvals** popover (`web/src/components/ui/ActivityCenter.tsx`,
     Radix `DropdownMenu` with `modal={false}`) showing a live badge count of running jobs
     and pending Agent Harness approvals, with 1-click **Approve** / **Reject** from any
     view, active job cancel, and recent notification history.
4. **Studio Bar Cluster Target Switcher**
   - Active cluster route pill (`local`, `auto`, or any registered peer node) beside the
     active model pill in `StudioShell.tsx` so operators can see and switch the target node
     for subsequent calls.

---

## Phase B — Unified Design Kit & Studio Ergonomics

Consolidated competing CSS/component dialects into one 18-theme component kit and split
monolithic view modules into focused components.

### Shipped Components
1. **Unified Component Kit (`web/src/components/ui/`)**
   - Standardized `Button`, `Input`, `Select`, `Badge`, `Card`, `EmptyState`, and
     `SplitPane` primitives (`primitives.tsx`), and migrated overlays (`shell/Dialog.tsx`)
     onto accessible Radix primitives (`modal={false}` where required by strict CSP).
   - Adopted TanStack Table v9 `DataTable` across Eval, Arena, Security, and Harness tables.
2. **Studio-Native Ergonomics (Preserving Classic Parity)**
   - Added Studio inline quick bars on Playground and Eval (with live filtering and CSV
     export) while preserving the Classic five-band TUI-mirror layout untouched.
3. **Monolith Decomposition**
   - Decomposed `Compositor` (`web/src/lab/compositor/*`), `explore/store`
     (`slotsStorage.ts`), and `Chat` (`TranscriptPane.tsx`) into focused sub-modules.

---

## Phase C — Superlab Workflows & Persistence

Eliminated unsaved draft loss, streamed DAG and Notebook execution wave by wave, and
unified artifact lineage across workbench views.

### Shipped Components
1. **Draft Persistence & Multi-Document Workbench**
   - IndexedDB/localStorage auto-saved drafts (`web/src/store/idb.ts`,
     `web/src/store/drafts.ts`) with dirty indicators, `beforeunload` guards, and
     multi-document `DocTabBar` switching for DAG graphs, Notebooks, and IndexedDB-cached
     Observatory slots.
2. **Live Streaming DAG & Notebook Execution**
   - Replaced blocking `workflow_run(wait: true)` calls with SSE-streamed wave execution
     (`workflow:<run_id>`): nodes update live as waves start and finish, surface live logs,
     and support ownership-checked mid-flight cancellation via `workflow_cancel`.
3. **Unified Artifact & Experiment Lineage Hub (`ArtifactsView.tsx`)**
   - Single queryable view over `tachibana://artifact/*`, eval reports, Observatory traces,
     steering vectors, and training exports with A/B diffing and 1-click actions ("Open in
     Observatory", "Compare A/B", "Fork in DAG", "Export for Training").

---

## Phase D — Hardware-Agnostic & Pluggable Platform

Removed target-hardware assumptions from the frontend and opened extension hooks across
views, result renderers, 3D scenes, and playbooks.

### Shipped Components
1. **Backend-Driven Deployment Target Profiles**
   - Structured `target_profile` telemetry (`target_label`, `memory_unit`, `est_tok_s`,
     `quant_scheme`) emitted by `registry.rs` / `model_ops.rs` and consumed via
     `targetProfileOf` across `ModelsPanel`, `Inspector`, `Balloon`, `Playground`, `Arena`,
     `Chat`, and `Eval`.
   - Dynamic active-model resolution (`activeModelId()`) replacing hardcoded default model
     identifiers.
2. **Superlab Extension SDK (`web/src/sdk/index.ts`)**
   - Registration hooks for Views (`registerWorkbenchView`), Lab Result Renderers
     (`registerResultRenderer`), 3D Observatory Scenes (`registerObservatoryScene`), and
     dynamic Harness Playbooks (`workflow_id` / `notebook_id` in `harness_run` and
     `HarnessView`).
