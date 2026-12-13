// The store: what the server said, kept in plain modules and read through
// `useSyncExternalStore`. No library. A slice (`tables`, `settings`, `models`, `resources`,
// `jobs`, and a view's own) is a `Store` of one immutable value: a change replaces the
// value, and a component re-renders when what it selected is another value.
//
// This file also holds the two slices that are the page's own and not the server's: the
// shell's presentation state (`ui`: the view in front, the status line, what floats) and
// what each view tells the shell about itself (`views`).

import { useSyncExternalStore } from "react";
import type { ReactNode } from "react";
import { VIEW } from "../gen/ids";
import type { ActionId, LocalName, PaneId, ValueName, ViewId } from "../gen/ids";
import type { OpName } from "../gen/ops";

export interface Store<T> {
  get(): T;
  /** Replaces the value (or derives the next from the last) and tells the subscribers. */
  set(next: T | ((last: T) => T)): void;
  subscribe(listener: () => void): () => void;
}

export function createStore<T>(initial: T): Store<T> {
  let value = initial;
  const listeners = new Set<() => void>();
  return {
    get: () => value,
    set(next) {
      const made = typeof next === "function" ? (next as (last: T) => T)(value) : next;
      if (Object.is(made, value)) return;
      value = made;
      for (const listener of [...listeners]) listener();
    },
    subscribe(listener) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
  };
}

/** A part of a store's value. `select` must return the same value for the same state (a
    field, a primitive, a memoised result): a new object on every call re-renders forever. */
export function useStore<T, R = T>(store: Store<T>, select?: (state: T) => R): R {
  const read = () => (select ? select(store.get()) : (store.get() as unknown as R));
  return useSyncExternalStore(store.subscribe, read, read);
}

/** Changes some fields of a store that holds an object. */
export function patch<T extends object>(store: Store<T>, part: Partial<T>): void {
  store.set((last) => ({ ...last, ...part }));
}

// ---- the shell's own state -----------------------------------------------------------------

export type MessageKind = "" | "warn" | "error";

/** A dialog: one component for every kind (section 12.4). */
export interface DialogSpec {
  title: string;
  meta?: string;
  lead?: string;
  /** The lead says something did not happen. */
  leadError?: boolean;
  text?: string;
  body?: ReactNode;
  wide?: boolean;
  choices?: DialogChoice[];
  /** The label of the last choice, which Esc takes. */
  cancel?: string;
  onCancel?: () => void;
}
export interface DialogChoice {
  key: string;
  label: string;
  run: () => void;
}

/** A dialog the shell draws itself, by name: the key reference, About, the actions on the
    highlighted model, its config, the question before the server is stopped. */
export type BuiltinDialog = { builtin: "keys" } | { builtin: "about" } | { builtin: "model_actions" } | { builtin: "quit" } | { builtin: "config"; info: unknown };

/** Which list an open menu shows: a menu of the bar, the choices of a setting (the
    themes), the groups of operations, or the folded bar's seven names. */
export type MenuList = { kind: "menu" } | { kind: "choices"; action: ActionId } | { kind: "fold" };

export interface OpenMenu {
  /** Index into the view's `menus`. */
  index: number;
  active: number;
  list: MenuList;
}

/** What the Lab is asked to open on (an action of kind `lab`, a group of the Tools menu). */
export interface LabRequest {
  op?: OpName;
  group?: number;
  /** Fields filled in: `model`, `ledger`. */
  fill: Record<string, string>;
  /** Grows with every request, so that the same request twice is seen twice. */
  n: number;
}

export type BuiltinWebTab = "explore" | "artifacts" | "cluster" | "harness" | "security";
export type WebTab = BuiltinWebTab | (string & {});

export interface WebTabRunner {
  running: boolean;
  label: string;
  stopLabel: string;
  run: () => void;
  stop: () => void;
}

export const webTabRunner = createStore<WebTabRunner | null>(null);

export interface Ui {
  /** False until the tables, the settings and the models have arrived. */
  ready: boolean;
  /** Why the page could not start, when it could not. */
  failed: string;
  view: ViewId;
  message: string;
  messageKind: MessageKind;
  /** The pane that has the keyboard, by its id of the view's pane list. */
  pane: PaneId | null;
  menu: OpenMenu | null;
  balloon: { tip: string; at: DOMRect } | null;
  dialog: DialogSpec | BuiltinDialog | null;
  lab: LabRequest | null;
  /** Web-only 3D Observatory workspace (`#/explore`, key `7`). */
  exploreOpen?: boolean;
  /** Active web-only workspace tab (`explore` | `cluster` | `harness` | `security` | null). */
  webTab?: WebTab | null;
}

export const ui = createStore<Ui>({ ready: false, failed: "", view: VIEW.playground, message: "", messageKind: "", pane: null, menu: null, balloon: null, dialog: null, lab: null, exploreOpen: false, webTab: null });

type StatusSink = (message: string, kind: MessageKind) => void;
let statusSink: StatusSink | null = null;

/** Register a global notification listener invoked by every `status(...)` call. */
export function setStatusSink(sink: StatusSink | null): void {
  statusSink = sink;
}

/** The status line: one message, where every message goes. */
export function status(message: string, kind: MessageKind = ""): void {
  patch(ui, { message, messageKind: kind });
  statusSink?.(message, kind);
}

// ---- what a view tells the shell ---------------------------------------------------------

/** What the bands outside the body show of a view. A view keeps it current with
    `setViewShell`; it stays when the view is not in front (a tab reports a view that runs). */
export interface ViewShell {
  /** Something runs: the button reads Stop, the lamp is lit, the tab has its dot. */
  running: boolean;
  /** The tab's second line: `k4-MoE`, `2 slots`, `1 turn`, `no jobs`, `1 changed`. */
  info: string;
  /** The live readout after the run button: `968 tok/s`, `39 tokens`. */
  readout: string;
  /** Whether the run button can be pressed now (true unless the view says otherwise). */
  canRun: boolean;
  /** The view has a third column from 1440 px: the strip's values move into it. */
  inspect: boolean;
  /** The run button reads the view's `run_label_two` ("Run both"). */
  two: boolean;
  /** What the view's own readouts show (`arena.zoom`, `chat.raw`, ..), by name. */
  values: Partial<Record<ValueName, string>>;
  /** Whether a MoE model is in play: the strip shows MoE top-k only then. */
  moe: boolean;
  /** Words at the right end of the strip (the eval report's path), in place of the view's fixed ones. */
  note: string;
}

const QUIET: ViewShell = { running: false, info: "", readout: "", canRun: true, inspect: false, two: false, values: {}, moe: false, note: "" };

export const viewShells = createStore<Record<ViewId, ViewShell>>({
  [VIEW.playground]: QUIET,
  [VIEW.arena]: QUIET,
  [VIEW.chat]: QUIET,
  [VIEW.eval]: QUIET,
  [VIEW.lab]: QUIET,
  [VIEW.settings]: QUIET,
});

export function setViewShell(view: ViewId, part: Partial<ViewShell>): void {
  viewShells.set((last) => ({ ...last, [view]: { ...last[view], ...part } }));
}

/** What a view gives the shell to act through. Registered once, by the view's module,
    with `registerView`; everything is optional but the component. */
export interface ViewModule {
  /** Run: the button, Enter, the view's menu. */
  run?: () => void;
  /** Stop what runs: the button while it runs, Esc. */
  stop?: () => void;
  /** The view's own local effects, by name (`LOCAL`): `arena.zoom`, `chat.palette`, .. */
  locals?: Partial<Record<LocalName, (dir: 1 | -1) => void>>;
  /** What fills the placeholders of an effect's arguments: the run and session in front,
      the focused side, the unsent text. A value left out leaves the action unavailable. */
  fill?: () => { run?: string; session?: string; side?: number; text?: string };
  /** After a setting was stepped from this view (the chat sends it to the conversation). */
  onSetting?: (key: string, value: unknown) => void;
  /** After an operation of the action table answered (the view re-reads what it shows). */
  onResult?: (op: OpName, result: unknown) => void;
  /** A key of the view's own panes, in the table's notation (`Left`, `Enter`, `a`), asked
      before the action table is: true when the view used it, and the table is then not
      asked. Not called for what types into a text box. */
  onKey?: (key: string, event: KeyboardEvent) => boolean;
  /** The view comes to the front, or leaves it. */
  onEnter?: () => void;
  onLeave?: () => void;
}

/** The modules of the views that have registered. A store, so that the shell draws again
    when a view arrives (the run button is unavailable until its view can run). */
export const viewModules = createStore<Partial<Record<ViewId, ViewModule>>>({});

/** Registers a view's module; returns the way to take it back (an effect's cleanup). */
export function registerView(view: ViewId, module: ViewModule): () => void {
  viewModules.set((last) => ({ ...last, [view]: module }));
  return () => {
    viewModules.set((last) => {
      if (last[view] !== module) return last;
      const next = { ...last };
      delete next[view];
      return next;
    });
  };
}

const NONE: ViewModule = {};

export function viewModule(view: ViewId): ViewModule {
  return viewModules.get()[view] ?? NONE;
}
