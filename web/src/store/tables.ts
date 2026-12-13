// The tables of `describe`: the action table, the views and their panes, the operations
// and their groups, the themes, the dialogs' answers. Read once at load (they are fixed for
// the life of the server). Everything the shell lists is one of the selections below: the
// page has no table of its own.

import { call } from "../bus/client";
import { MENU, OP } from "../gen/ids";
import type { ActionId, MenuName, PaneId, ViewId } from "../gen/ids";
import type { Action, Describe, ViewDef } from "../types/common";
import { createStore } from "./store";

export const tables = createStore<Describe | null>(null);

export async function loadTables(): Promise<Describe> {
  const d = await call(OP.describe, { what: ["actions", "views", "ops", "groups", "themes", "tokens", "columns", "dialogs", "about"] });
  tables.set(d);
  return d;
}

/** Whether a row applies to a view: `views` empty means every view. */
export function appliesTo(action: Action, view: ViewId): boolean {
  return action.views.length === 0 || action.views.includes(view);
}

export function viewDef(d: Describe, view: ViewId): ViewDef {
  const found = d.views.find((v) => v.id === view);
  if (!found) throw new Error(`describe has no view ${view}`);
  return found;
}

/** The row of an action for a view: rows that share an id are one action, and the row of
    the view in front is the one meant (`Max new tokens` is `Reply cap` in chat). */
export function actionOf(d: Describe, id: ActionId, view: ViewId): Action | undefined {
  let any: Action | undefined;
  for (const a of d.actions) {
    if (a.id !== id) continue;
    if (appliesTo(a, view)) return a;
    any ??= a;
  }
  return any;
}

export interface MenuEntry {
  action: Action;
  /** False: the entry stays in its place, unavailable, and its foot says where it applies. */
  here: boolean;
}

/** The entries of a menu of the bar for a view, in table order. The view's own menu lists
    only its own rows; in the others an action is one entry wherever it applies. */
export function menuEntries(d: Describe, menu: MenuName, view: ViewId): MenuEntry[] {
  const out: MenuEntry[] = [];
  const at = new Map<string, number>();
  for (const a of d.actions) {
    if (a.menu !== menu) continue;
    const here = appliesTo(a, view);
    if (menu === MENU.Own) {
      if (here) out.push({ action: a, here: true });
      continue;
    }
    const first = at.get(a.id);
    if (first === undefined) {
      at.set(a.id, out.length);
      out.push({ action: a, here });
    } else if (here && !out[first]?.here) {
      out[first] = { action: a, here };
    }
  }
  return out;
}

/** "the playground, the arena and the chat": where an entry that is unavailable here applies. */
export function whereItApplies(d: Describe, action: Action): string {
  const names = d.views.filter((v) => action.views.includes(v.id)).map((v) => `the ${v.name.toLowerCase()}`);
  if (names.length < 2) return names[0] ?? "another view";
  return `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}`;
}

/** The controls of a view's strip: its steppers and toggles in table order, then its
    buttons, those marked `strip_first` before the others. */
export function stripControls(d: Describe, view: ViewId): Action[] {
  const seen = new Set<string>();
  const rows = d.actions.filter((a) => {
    if (!a.strip || !appliesTo(a, view) || seen.has(a.id)) return false;
    seen.add(a.id);
    return true;
  });
  const isButton = (a: Action) => a.ctl === "button";
  return [...rows.filter((a) => !isButton(a)), ...rows.filter((a) => isButton(a) && a.strip_first), ...rows.filter((a) => isButton(a) && !a.strip_first)];
}

/** The keys of the status row for a pane of a view: the rows with a hint, the lower rank
    first, table order within a rank. */
export function hintsFor(d: Describe, view: ViewId, pane: PaneId): Action[] {
  const seen = new Set<string>();
  return d.actions
    .filter((a) => a.hint && a.shown && appliesTo(a, view) && a.panes.includes(pane))
    .filter((a) => {
      const key = `${a.shown} ${a.hint}`;
      if (seen.has(key)) return false;
      seen.add(key);
      return true;
    })
    .map((a, i) => ({ a, i }))
    .sort((x, y) => x.a.rank - y.a.rank || x.i - y.i)
    .map((x) => x.a);
}

export interface KeyLines {
  /** The view's name; empty for the lines that hold everywhere. */
  title: string;
  lines: Action[];
}

/** The key reference: the lines of the view in front, then those of every view, then the
    other views', each in table order. A line is a row with `help`. */
export function keyReference(d: Describe, view: ViewId): KeyLines[] {
  const withHelp = d.actions.filter((a) => a.help);
  const own = (v: ViewId) => withHelp.filter((a) => a.views.length > 0 && a.views.includes(v));
  const out: KeyLines[] = [{ title: viewDef(d, view).name, lines: own(view) }, { title: "", lines: withHelp.filter((a) => a.views.length === 0) }];
  const seen = new Set<Action>(out.flatMap((group) => group.lines));
  for (const v of d.views) {
    if (v.id === view) continue;
    // (a line that several views share stands once, under the first of them)
    const lines = own(v.id).filter((a) => !seen.has(a));
    lines.forEach((a) => seen.add(a));
    if (lines.length) out.push({ title: v.name, lines });
  }
  return out.filter((group) => group.lines.length > 0);
}
