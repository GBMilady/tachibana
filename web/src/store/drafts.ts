// Auto-saved multi-document draft store for Lab DAG Workflows and TachibanaScript Notebooks.
// Persists open document tabs to localStorage + IndexedDB with dirty tracking and
// `beforeunload` protection so unsaved work survives reloads and accidental tab closures.

import { OP } from "../gen/ids";
import type { WorkflowGraph } from "../lab/catalog";
import type { NotebookDoc } from "../lab/Notebook";
import { idbGet, idbPut } from "./idb";
import { activeModelId, models } from "./models";
import { createStore } from "./store";

const STORAGE_KEY = "tachibana.workbench.drafts.v1";
const IDB_KEY = "workbench:drafts:v1";

export interface DocTab<T> {
  tabId: string;
  doc: T;
  /** Serialized snapshot of the last explicitly saved/loaded state (used to compute `dirty`). */
  savedHash: string;
  dirty: boolean;
  updatedAt: number;
}

export interface DraftsState {
  dags: DocTab<WorkflowGraph>[];
  activeDagTabId: string;
  notebooks: DocTab<NotebookDoc>[];
  activeNotebookTabId: string;
  lastSavedAt: number | null;
}

export function buildDefaultDag(modelId = activeModelId()): WorkflowGraph {
  return {
    id: "custom-lab-dag",
    name: "Interpretability Pipeline",
    description: "Wire typed node sockets to pass model parameters, telemetry and artifacts between parallel waves.",
    nodes: [
      { id: "in_1", label: "Model & Prompt", kind: "input", arguments: { model: modelId, prompt: "Explain residual streams concisely:" }, position: { x: 40, y: 110 } },
      { id: "tok_1", label: "tokenize", kind: "op", op: OP.tokenize, node: "local", arguments: { bos: true }, position: { x: 350, y: 30 } },
      { id: "gen_1", label: "generate", kind: "op", op: OP.generate, node: "local", arguments: { max_tokens: 16, seed: 42 }, position: { x: 350, y: 220 } },
      { id: "out_1", label: "Lab Artifact", kind: "output", arguments: { name: "lab_bundle" }, position: { x: 680, y: 120 } },
    ],
    edges: [
      { id: "e1", from_node: "in_1", from_path: "prompt", to_node: "tok_1", to_arg: "text" },
      { id: "e2", from_node: "in_1", from_path: "model", to_node: "gen_1", to_arg: "model" },
      { id: "e3", from_node: "in_1", from_path: "prompt", to_node: "gen_1", to_arg: "prompt" },
      { id: "e4", from_node: "gen_1", from_path: "text", to_node: "out_1", to_arg: "text" },
      { id: "e5", from_node: "tok_1", from_path: "ids", to_node: "out_1", to_arg: "ids" },
    ],
  };
}

export const DEFAULT_DAG: WorkflowGraph = buildDefaultDag("");

export function buildDefaultNotebook(modelId = activeModelId()): NotebookDoc {
  const modelExpr = modelId ? JSON.stringify(modelId) : "(@models()).models[0].id";
  return {
    id: "lab-notebook",
    name: "Interpretability Notebook",
    cells: [
      {
        id: "c0",
        kind: "markdown",
        source: "# Tachibana Lab Notebook\nRun TachibanaScript cells with Ctrl/Cmd+Enter, inspect kernel variables, or compile to a DAG.",
      },
      {
        id: "c1",
        kind: "code",
        source: `let model = ${modelExpr}\nlet prompt = "Explain residual streams concisely:"\nlet tok = @tokenize(text: prompt, bos: true)\nemit("Tokens: \${len(tok.ids)}")`,
      },
      {
        id: "c2",
        kind: "code",
        source: 'let gen = @generate(model: model, prompt: prompt, max_tokens: 16, seed: 42)\nemit(gen.text)\nartifact("notebook_gen", {model: model, text: gen.text})',
      },
    ],
  };
}

export const DEFAULT_NOTEBOOK: NotebookDoc = buildDefaultNotebook("");

function snapshotHash(doc: unknown): string {
  try {
    return JSON.stringify(doc);
  } catch {
    return "";
  }
}

let tabSeq = 1;
function nextTabId(prefix: "dag" | "nb"): string {
  tabSeq += 1;
  return `${prefix}-${Date.now().toString(36)}-${tabSeq}`;
}

function makeTab<T>(prefix: "dag" | "nb", doc: T, markClean: boolean): DocTab<T> {
  const hash = snapshotHash(doc);
  return {
    tabId: nextTabId(prefix),
    doc,
    savedHash: markClean ? hash : "",
    dirty: !markClean,
    updatedAt: Date.now(),
  };
}

function fillStarterDagModel(tab: DocTab<WorkflowGraph>, modelId: string): DocTab<WorkflowGraph> {
  if (!modelId || tab.dirty || tab.doc.id !== "custom-lab-dag") return tab;
  let changed = false;
  const nodes = tab.doc.nodes.map((node) => {
    if (node.kind !== "input") return node;
    const args = node.arguments ?? {};
    if (!("model" in args) || (typeof args.model === "string" && args.model.trim() !== "")) return node;
    changed = true;
    return { ...node, arguments: { ...args, model: modelId } };
  });
  if (!changed) return tab;
  const doc: WorkflowGraph = { ...tab.doc, nodes };
  return { ...tab, doc, savedHash: snapshotHash(doc), dirty: false };
}

function hydrateStarterDagModelInState(state: DraftsState, modelId: string): DraftsState {
  if (!modelId) return state;
  let changed = false;
  const dags = state.dags.map((tab) => {
    const next = fillStarterDagModel(tab, modelId);
    if (next !== tab) changed = true;
    return next;
  });
  return changed ? { ...state, dags } : state;
}

function initialState(): DraftsState {
  const dagTab = makeTab("dag", buildDefaultDag(activeModelId()), true);
  const nbTab = makeTab("nb", buildDefaultNotebook(activeModelId()), true);
  return {
    dags: [dagTab],
    activeDagTabId: dagTab.tabId,
    notebooks: [nbTab],
    activeNotebookTabId: nbTab.tabId,
    lastSavedAt: null,
  };
}

function isValidDraftsState(x: unknown): x is DraftsState {
  if (!x || typeof x !== "object") return false;
  const s = x as Partial<DraftsState>;
  return (
    Array.isArray(s.dags) &&
    s.dags.length > 0 &&
    typeof s.activeDagTabId === "string" &&
    Array.isArray(s.notebooks) &&
    s.notebooks.length > 0 &&
    typeof s.activeNotebookTabId === "string"
  );
}

function loadSyncDrafts(): DraftsState {
  try {
    const raw = typeof localStorage !== "undefined" ? localStorage.getItem(STORAGE_KEY) : null;
    if (raw) {
      const parsed = JSON.parse(raw) as unknown;
      if (isValidDraftsState(parsed)) return hydrateStarterDagModelInState(parsed, activeModelId());
    }
  } catch {
    // ignore storage errors
  }
  return initialState();
}

export const drafts = createStore<DraftsState>(loadSyncDrafts());

models.subscribe(() => {
  const id = activeModelId();
  if (!id) return;
  drafts.set((prev) => hydrateStarterDagModelInState(prev, id));
});

let saveTimer: ReturnType<typeof setTimeout> | null = null;
function schedulePersist(state: DraftsState): void {
  if (saveTimer) clearTimeout(saveTimer);
  saveTimer = setTimeout(() => {
    saveTimer = null;
    const stamped = { ...state, lastSavedAt: Date.now() };
    try {
      if (typeof localStorage !== "undefined") {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(stamped));
      }
    } catch {
      // fall through to IndexedDB
    }
    void idbPut(IDB_KEY, stamped);
  }, 220);
}

export function flushDraftsNow(): void {
  const stamped: DraftsState = { ...drafts.get(), lastSavedAt: Date.now() };
  try {
    if (typeof localStorage !== "undefined") {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(stamped));
    }
  } catch {
    // ignore quota errors
  }
  void idbPut(IDB_KEY, stamped);
}

/** Hydrate drafts from IndexedDB if localStorage was empty or evicted. */
export async function hydrateDraftsFromIdb(): Promise<void> {
  try {
    const localRaw = typeof localStorage !== "undefined" ? localStorage.getItem(STORAGE_KEY) : null;
    if (localRaw) return;
    const stored = await idbGet<DraftsState>(IDB_KEY);
    if (isValidDraftsState(stored)) {
      drafts.set(hydrateStarterDagModelInState(stored, activeModelId()));
    }
  } catch {
    // ignore
  }
}

function setAndPersist(updater: (prev: DraftsState) => DraftsState): void {
  let nextState: DraftsState | null = null;
  drafts.set((prev) => {
    nextState = updater(prev);
    return nextState;
  });
  if (nextState) schedulePersist(nextState);
}

// ---- Selectors -----------------------------------------------------------------------------

export function activeDagTab(s: DraftsState = drafts.get()): DocTab<WorkflowGraph> {
  return s.dags.find((t) => t.tabId === s.activeDagTabId) ?? s.dags[0]!;
}

export function activeNotebookTab(s: DraftsState = drafts.get()): DocTab<NotebookDoc> {
  return s.notebooks.find((t) => t.tabId === s.activeNotebookTabId) ?? s.notebooks[0]!;
}

export function hasDirtyDrafts(s: DraftsState = drafts.get()): boolean {
  return s.dags.some((t) => t.dirty) || s.notebooks.some((t) => t.dirty);
}

// ---- DAG tab mutations ---------------------------------------------------------------------

export function updateActiveDag(next: WorkflowGraph): void {
  const hash = snapshotHash(next);
  setAndPersist((s) => ({
    ...s,
    lastSavedAt: Date.now(),
    dags: s.dags.map((t) =>
      t.tabId === s.activeDagTabId
        ? { ...t, doc: next, dirty: hash !== t.savedHash, updatedAt: Date.now() }
        : t,
    ),
  }));
}

export function markActiveDagSaved(saved: WorkflowGraph): void {
  const hash = snapshotHash(saved);
  setAndPersist((s) => ({
    ...s,
    lastSavedAt: Date.now(),
    dags: s.dags.map((t) =>
      t.tabId === s.activeDagTabId
        ? { ...t, doc: saved, savedHash: hash, dirty: false, updatedAt: Date.now() }
        : t,
    ),
  }));
}

export function openDagInTab(graph: WorkflowGraph, markClean = false): void {
  setAndPersist((s) => {
    const existing = s.dags.find((t) => t.doc.id === graph.id && !t.dirty);
    if (existing) {
      const hash = snapshotHash(graph);
      return {
        ...s,
        activeDagTabId: existing.tabId,
        dags: s.dags.map((t) =>
          t.tabId === existing.tabId
            ? { ...t, doc: graph, savedHash: markClean ? hash : t.savedHash, dirty: !markClean, updatedAt: Date.now() }
            : t,
        ),
      };
    }
    const created = makeTab("dag", graph, markClean);
    return {
      ...s,
      dags: [...s.dags, created],
      activeDagTabId: created.tabId,
    };
  });
}

export function createNewDagTab(modelId?: string): void {
  const n = drafts.get().dags.length + 1;
  const fresh: WorkflowGraph = {
    id: `dag-${Date.now().toString(36)}`,
    name: `Untitled DAG ${n}`,
    description: "Custom multi-wave Lab workflow.",
    nodes: [
      {
        id: "in_1",
        label: "Inputs",
        kind: "input",
        arguments: { model: modelId || activeModelId(), prompt: "Analyze layer activations:" },
        position: { x: 48, y: 120 },
      },
      {
        id: "out_1",
        label: "Artifact Output",
        kind: "output",
        arguments: { name: "dag_result" },
        position: { x: 420, y: 120 },
      },
    ],
    edges: [{ id: "e_init", from_node: "in_1", from_path: "prompt", to_node: "out_1", to_arg: "prompt" }],
  };
  openDagInTab(fresh, false);
}

export function selectDagTab(tabId: string): void {
  setAndPersist((s) => (s.dags.some((t) => t.tabId === tabId) ? { ...s, activeDagTabId: tabId } : s));
}

export function closeDagTab(tabId: string): void {
  setAndPersist((s) => {
    if (s.dags.length <= 1) return s;
    const idx = s.dags.findIndex((t) => t.tabId === tabId);
    if (idx < 0) return s;
    const remaining = s.dags.filter((t) => t.tabId !== tabId);
    const nextActive =
      s.activeDagTabId === tabId
        ? remaining[Math.max(0, idx - 1)]!.tabId
        : s.activeDagTabId;
    return { ...s, dags: remaining, activeDagTabId: nextActive };
  });
}

// ---- Notebook tab mutations ----------------------------------------------------------------

export function updateActiveNotebook(next: NotebookDoc): void {
  const hash = snapshotHash(next);
  setAndPersist((s) => ({
    ...s,
    lastSavedAt: Date.now(),
    notebooks: s.notebooks.map((t) =>
      t.tabId === s.activeNotebookTabId
        ? { ...t, doc: next, dirty: hash !== t.savedHash, updatedAt: Date.now() }
        : t,
    ),
  }));
}

export function markActiveNotebookSaved(saved: NotebookDoc): void {
  const hash = snapshotHash(saved);
  setAndPersist((s) => ({
    ...s,
    lastSavedAt: Date.now(),
    notebooks: s.notebooks.map((t) =>
      t.tabId === s.activeNotebookTabId
        ? { ...t, doc: saved, savedHash: hash, dirty: false, updatedAt: Date.now() }
        : t,
    ),
  }));
}

export function openNotebookInTab(doc: NotebookDoc, markClean = false): void {
  setAndPersist((s) => {
    const existing = s.notebooks.find((t) => t.doc.id === doc.id && !t.dirty);
    if (existing) {
      const hash = snapshotHash(doc);
      return {
        ...s,
        activeNotebookTabId: existing.tabId,
        notebooks: s.notebooks.map((t) =>
          t.tabId === existing.tabId
            ? { ...t, doc, savedHash: markClean ? hash : t.savedHash, dirty: !markClean, updatedAt: Date.now() }
            : t,
        ),
      };
    }
    const created = makeTab("nb", doc, markClean);
    return {
      ...s,
      notebooks: [...s.notebooks, created],
      activeNotebookTabId: created.tabId,
    };
  });
}

export function createNewNotebookTab(): void {
  const n = drafts.get().notebooks.length + 1;
  const fresh: NotebookDoc = {
    id: `nb-${Date.now().toString(36)}`,
    name: `Untitled Notebook ${n}`,
    cells: [
      { id: `c_${Date.now().toString(36)}_1`, kind: "markdown", source: `# Experiment ${n}\n` },
      { id: `c_${Date.now().toString(36)}_2`, kind: "code", source: "# Run @op(...) calls here\nlet m = @models()\nemit(m.count)" },
    ],
  };
  openNotebookInTab(fresh, false);
}

export function selectNotebookTab(tabId: string): void {
  setAndPersist((s) => (s.notebooks.some((t) => t.tabId === tabId) ? { ...s, activeNotebookTabId: tabId } : s));
}

export function closeNotebookTab(tabId: string): void {
  setAndPersist((s) => {
    if (s.notebooks.length <= 1) return s;
    const idx = s.notebooks.findIndex((t) => t.tabId === tabId);
    if (idx < 0) return s;
    const remaining = s.notebooks.filter((t) => t.tabId !== tabId);
    const nextActive =
      s.activeNotebookTabId === tabId
        ? remaining[Math.max(0, idx - 1)]!.tabId
        : s.activeNotebookTabId;
    return { ...s, notebooks: remaining, activeNotebookTabId: nextActive };
  });
}

/** Register `beforeunload` warning when any open DAG or Notebook tab has unsaved edits. */
export function installBeforeUnloadGuard(): () => void {
  if (typeof window === "undefined") return () => undefined;
  const handler = (e: BeforeUnloadEvent) => {
    flushDraftsNow();
    if (!hasDirtyDrafts()) return;
    e.preventDefault();
    e.returnValue = "";
  };
  window.addEventListener("beforeunload", handler);
  return () => window.removeEventListener("beforeunload", handler);
}

/** Reset draft store to clean defaults (used by tests). */
export function resetDraftsForTest(): void {
  if (saveTimer) {
    clearTimeout(saveTimer);
    saveTimer = null;
  }
  try {
    if (typeof localStorage !== "undefined") localStorage.removeItem(STORAGE_KEY);
  } catch {
    // ignore
  }
  drafts.set(initialState());
}
