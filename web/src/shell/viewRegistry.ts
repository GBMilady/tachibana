// Unified WorkbenchViewRegistry: single declarative source of truth for all built-in
// core and platform workspaces, plus runtime `registerWorkbenchView(...)` extensibility
// for future Superlab plugins without editing shell switch chains.

import { useSyncExternalStore } from "react";
import type { ComponentType } from "react";
import { VIEW } from "../gen/ids";
import type { Ui, WebTab } from "../store/store";

export type WorkbenchGroup = "core" | "research" | "platform";

export interface WorkbenchViewEntry {
  id: string;
  title: string;
  shortName: string;
  key: string;
  group: WorkbenchGroup;
  kind: "core" | "web";
  tipTitle: string;
  tipBody: string;
  defaultInfo: string;
  hints?: [string, string][];
  /** Optional React view component for runtime-registered plugin workspaces. */
  component?: ComponentType;
}

const BUILTIN_VIEWS: WorkbenchViewEntry[] = [
  {
    id: VIEW.playground,
    title: "Playground",
    shortName: "Playground",
    key: "1",
    group: "core",
    kind: "core",
    tipTitle: "Playground",
    tipBody: "Single-model interactive generation and log-prob inspection (1).",
    defaultInfo: "",
  },
  {
    id: VIEW.arena,
    title: "Arena",
    shortName: "Arena",
    key: "2",
    group: "core",
    kind: "core",
    tipTitle: "Arena",
    tipBody: "Lockstep multi-model and variant comparison (2).",
    defaultInfo: "",
  },
  {
    id: VIEW.chat,
    title: "Chat",
    shortName: "Chat",
    key: "3",
    group: "core",
    kind: "core",
    tipTitle: "Chat",
    tipBody: "Stateful multi-turn conversation and memory editor (3).",
    defaultInfo: "",
  },
  {
    id: VIEW.eval,
    title: "Eval",
    shortName: "Eval",
    key: "4",
    group: "core",
    kind: "core",
    tipTitle: "Eval",
    tipBody: "Cross-entropy, perplexity and variant evaluation suite (4).",
    defaultInfo: "",
  },
  {
    id: VIEW.lab,
    title: "Lab",
    shortName: "Lab",
    key: "5",
    group: "research",
    kind: "core",
    tipTitle: "Lab",
    tipBody: "129 typed operations, React Flow DAG compositor, CodeMirror 6 notebook and timers (5).",
    defaultInfo: "",
  },
  {
    id: "explore",
    title: "Observatory",
    shortName: "3D",
    key: "7",
    group: "research",
    kind: "web",
    tipTitle: "Observatory",
    tipBody: "3D explorer of a trace: layers, neurons and steering, with a save-slot bank and A/B compare (7).",
    defaultInfo: "3D latent & surgery",
    hints: [
      ["R", "trace"],
      ["Space", "play"],
      ["C", "3rd-person"],
      ["1-6", "3D mode"],
      ["←/→", "token"],
      ["↑/↓", "depth"],
      ["G", "ghost"],
      ["O", "orbit"],
      ["0", "reset cam"],
    ],
  },
  {
    id: "artifacts",
    title: "Artifacts & Lineage",
    shortName: "Artifacts",
    key: "A",
    group: "research",
    kind: "web",
    tipTitle: "Artifacts & Lineage",
    tipBody: "Unified experiment lineage hub over tachibana://artifact/*, Harness playbooks, workflows, and Observatory save slots.",
    defaultInfo: "lineage & diff",
    hints: [
      ["⌘K", "jump"],
      ["5", "lab"],
      ["7", "observatory"],
      ["9", "harness"],
      ["F1", "menus"],
    ],
  },
  {
    id: "cluster",
    title: "Cluster",
    shortName: "Cluster",
    key: "8",
    group: "platform",
    kind: "web",
    tipTitle: "Cluster",
    tipBody: "Cluster nodes, call routing and parallel broadcast (8).",
    defaultInfo: "local",
    hints: [
      ["⌘K", "jump"],
      ["7", "observatory"],
      ["9", "harness"],
      ["0", "security"],
      ["F1", "menus"],
    ],
  },
  {
    id: "harness",
    title: "Agent Harness",
    shortName: "Harness",
    key: "9",
    group: "platform",
    kind: "web",
    tipTitle: "Agent Harness",
    tipBody: "Research playbooks with approval gates, their artifacts, and MCP setup (9).",
    defaultInfo: "agents & gates",
    hints: [
      ["⌘K", "jump"],
      ["8", "cluster"],
      ["0", "security"],
      ["F1", "menus"],
    ],
  },
  {
    id: "security",
    title: "Security",
    shortName: "Security",
    key: "0",
    group: "platform",
    kind: "web",
    tipTitle: "Security & Access",
    tipBody: "Users, scoped API keys, budgets and the audit log (0).",
    defaultInfo: "local",
    hints: [
      ["⌘K", "jump"],
      ["8", "cluster"],
      ["9", "harness"],
      ["F1", "menus"],
    ],
  },
  {
    id: VIEW.settings,
    title: "Settings",
    shortName: "Settings",
    key: "6",
    group: "platform",
    kind: "core",
    tipTitle: "Settings",
    tipBody: "Persistent configuration, themes and profiles (6).",
    defaultInfo: "",
  },
];

const BUILTIN_IDS = new Set(BUILTIN_VIEWS.map((v) => v.id));
const registry = new Map<string, WorkbenchViewEntry>(BUILTIN_VIEWS.map((v) => [v.id, v]));
const viewListeners = new Set<() => void>();
let viewSnapshot: WorkbenchViewEntry[] = [...registry.values()];

function emitViews(): void {
  viewSnapshot = [...registry.values()];
  for (const fn of viewListeners) fn();
}

/** Register a custom workbench view at runtime; returns an unregister callback. */
export function registerWorkbenchView(entry: WorkbenchViewEntry): () => void {
  registry.set(entry.id, entry);
  emitViews();
  return () => {
    registry.delete(entry.id);
    emitViews();
  };
}

export function getWorkbenchView(id: string): WorkbenchViewEntry | undefined {
  return registry.get(id);
}

export function listWorkbenchViews(): WorkbenchViewEntry[] {
  return viewSnapshot;
}

export function listWebViews(group?: WorkbenchGroup): WorkbenchViewEntry[] {
  const all = viewSnapshot.filter((v) => v.kind === "web");
  return group ? all.filter((v) => v.group === group) : all;
}

export function listCustomWebViews(): WorkbenchViewEntry[] {
  return viewSnapshot.filter((v) => v.kind === "web" && !BUILTIN_IDS.has(v.id));
}

function subscribeViews(listener: () => void): () => void {
  viewListeners.add(listener);
  return () => void viewListeners.delete(listener);
}

export function useWorkbenchViews(): WorkbenchViewEntry[] {
  return useSyncExternalStore(subscribeViews, listWorkbenchViews, listWorkbenchViews);
}

export function isWebRoute(route: string): route is WebTab {
  const entry = registry.get(route);
  return entry?.kind === "web";
}

/** Single canonical helper replacing scattered `u.webTab ?? (u.exploreOpen ? "explore" : null)` checks. */
export function activeWebTabOf(u: Pick<Ui, "webTab" | "exploreOpen">): WebTab | null {
  return u.webTab ?? (u.exploreOpen ? "explore" : null);
}

/** Active route identifier (either the active web workspace or the active core view). */
export function activeRouteOf(u: Pick<Ui, "view" | "webTab" | "exploreOpen">): string {
  return activeWebTabOf(u) ?? u.view;
}

/** Contextual footer hints for a web workspace view. */
export function hintsForWebView(id: string): [string, string][] {
  return registry.get(id)?.hints ?? [["⌘K", "jump"], ["F1", "menus"]];
}
