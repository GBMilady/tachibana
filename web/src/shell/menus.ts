// The menus of the bar as lists of entries. An entry is a row of the action table (its
// label, its value now, its keys, its foot); two rows stand for a list of something else
// (the groups of operations under Tools, the choices of a setting such as the themes).
// Nothing is listed here that the tables do not hold.

import { closeFloats, context, perform, resolve, setView } from "../actions/effects";
import { platform, shownKeys } from "../actions/keys";
import { call } from "../bus/client";
import { errorText } from "../bus/errors";
import { LOCAL, MENU, OP, SETTING, VIEW } from "../gen/ids";
import type { MenuName, ViewId } from "../gen/ids";
import { loadSettings, rowOf, savedText, showTheme, shownValue, themeInForce } from "../store/settings";
import { patch, status, ui } from "../store/store";
import type { OpenMenu } from "../store/store";
import { actionOf, menuEntries, viewDef, whereItApplies } from "../store/tables";
import type { Action, SettingRow } from "../types/common";
import { isRun, notOnTheWeb, tipText, valueText } from "./readout";
import type { Sources } from "./readout";

export interface Entry {
  id: string;
  label: string;
  value: string;
  keys: string;
  /** The foot when this entry is highlighted. */
  foot: string;
  /** A rule above it. */
  sep: boolean;
  disabled: boolean;
  /** The menu stays open after it (a value that steps, a list that previews). */
  keep: boolean;
  /** A choice of a list: whether it is the one in force. */
  checked?: boolean;
  run: (dir: 1 | -1) => void;
  /** Shown while the entry is highlighted (a theme is tried on). */
  preview?: () => void;
}

/** The table's name of a menu of the bar by its place: the fourth is the view's own. */
export function menuName(index: number): MenuName | undefined {
  return Object.values(MENU)[index];
}

/** A setting whose entry opens the list of its choices: it has choices and no control. */
function listsChoices(action: Action, row: SettingRow | undefined): boolean {
  return action.effect.kind === "setting" && action.ctl === "none" && !!row?.choices?.length;
}

function openChoices(action: Action): void {
  const menu = ui.get().menu;
  if (!menu || !action.id) return;
  const s = action.setting;
  const row = s ? rowOf(context()?.settings ?? null, s) : undefined;
  const at = Math.max(0, row?.choices?.indexOf(String(s === SETTING.display_theme ? themeInForce(context()?.settings ?? null) : row.value)) ?? 0);
  patch(ui, { menu: { ...menu, active: at, list: { kind: "choices", action: action.id } } });
}

function choiceEntries(action: Action, s: Sources): Entry[] {
  const key = action.setting;
  const row = key ? rowOf(s.settings, key) : undefined;
  const effect = action.effect;
  if (!key || !row || effect.kind !== "setting") return [];
  const isTheme = key === SETTING.display_theme;
  const now = isTheme ? themeInForce(s.settings) : row.value;
  return (row.choices ?? []).map((choice) => {
    const theme = isTheme ? s.describe.themes.themes.find((t) => t.name === choice) : undefined;
    return {
      id: choice,
      label: theme?.label ?? shownValue(row, choice),
      value: theme?.kind === "light" ? "light" : "",
      keys: "",
      foot: theme?.description ?? row.tip,
      sep: false,
      disabled: false,
      keep: true,
      checked: choice === now,
      preview: isTheme ? () => showTheme(choice) : undefined,
      run: () => {
        call(OP.settings_set, { values: { [key]: choice }, scope: effect.scope })
          .then(async (answer) => {
            const got = await loadSettings();
            const kept = rowOf(got, key);
            const where = savedText(answer);
            status(`${row.name} = ${kept ? (theme?.label ?? shownValue(kept)) : choice}${where ? `   (${where})` : ""}`);
          })
          .catch((e: unknown) => status(`${row.name}: ${errorText(e)}`, "error"));
      },
    };
  });
}

function actionEntry(action: Action, here: boolean, s: Sources): Entry {
  const row = action.setting ? rowOf(s.settings, action.setting) : undefined;
  const web = notOnTheWeb(action);
  const ctx = context();
  const resolved = here && !web && ctx ? resolve(action, 1, ctx) : null;
  const unavailable = resolved?.kind === "unavailable" ? `${resolved.why}.` : "";
  const why = web || (!here ? `This applies to ${whereItApplies(s.describe, action)}.` : unavailable ? `Not now: ${unavailable}` : "");
  const tip = tipText(action, s);
  const lists = listsChoices(action, row);
  const stops = isRun(action) && s.shell.running;
  return {
    id: action.id,
    label: stops ? viewDef(s.describe, s.view).stop_label : action.label,
    value: lists && action.setting === SETTING.display_theme ? (s.describe.themes.themes.find((t) => t.name === themeInForce(s.settings))?.label ?? "") : valueText(action, s),
    keys: shownKeys(action, platform()),
    foot: why ? (web ? `${tip} ${why}` : why) : tip,
    sep: action.sep,
    disabled: !!why,
    keep: lists || ((action.ctl === "stepper" || action.ctl === "toggle") && action.effect.kind !== "local") || action.effect.kind === "cycle",
    run: (dir) => (lists ? openChoices(action) : void perform(action, dir)),
  };
}

function groupEntries(action: Action, s: Sources): Entry[] {
  return s.describe.groups.map((group, i) => ({
    id: `group:${i}`,
    label: group,
    value: "",
    keys: "",
    foot: `${action.tip} ${group}: ${s.describe.ops.filter((o) => o.group === i).length} operations.`.trim(),
    sep: i === 0 && action.sep,
    disabled: false,
    keep: false,
    run: () => {
      patch(ui, { lab: { group: i, fill: {}, n: (ui.get().lab?.n ?? 0) + 1 } });
      setView(VIEW.lab);
    },
  }));
}

/** The entries of the open menu. */
export function entriesOf(menu: OpenMenu, s: Sources): Entry[] {
  const def = viewDef(s.describe, s.view);
  if (menu.list.kind === "fold") {
    return def.menus.map((name, i) => ({ id: `menu:${i}`, label: name, value: "", keys: "", foot: `Opens the ${name} menu.`, sep: false, disabled: false, keep: true, run: () => openMenu(i) }));
  }
  if (menu.list.kind === "choices") {
    const action = actionOf(s.describe, menu.list.action, s.view);
    return action ? choiceEntries(action, s) : [];
  }
  const name = menuName(menu.index);
  if (!name) return [];
  const out: Entry[] = [];
  for (const { action, here } of menuEntries(s.describe, name, s.view)) {
    if (action.effect.kind === "local" && action.effect.name === LOCAL.tools_groups) out.push(...groupEntries(action, s));
    else out.push(actionEntry(action, here, s));
  }
  return out;
}

/** The first entry that can be chosen, from `from` on, going `by`. */
export function nextEnabled(entries: Entry[], from: number, by: 1 | -1): number {
  const n = entries.length;
  for (let step = 0; step < n; step++) {
    const at = (((from + by * step) % n) + n) % n;
    if (!entries[at]?.disabled) return at;
  }
  return Math.max(0, Math.min(n - 1, from));
}

export function openMenu(index: number): void {
  closeFloats();
  patch(ui, { menu: { index, active: 0, list: { kind: "menu" } } });
}

/** Below 700 px the seven names fold into one button: it lists them, then opens the one chosen. */
export function openMenuList(): void {
  closeFloats();
  patch(ui, { menu: { index: 3, active: 3, list: { kind: "fold" } } });
}

export function setActive(active: number, entries: Entry[]): void {
  const menu = ui.get().menu;
  if (!menu || menu.active === active) return;
  patch(ui, { menu: { ...menu, active } });
  entries[active]?.preview?.();
}

export function choose(i: number, dir: 1 | -1, entries: Entry[]): void {
  const entry = entries[i];
  if (!entry || entry.disabled) return;
  if (!entry.keep) closeFloats();
  entry.run(dir);
}

/** A key while a menu is open. True when the menu took it. */
export function menuKey(key: string, entries: Entry[], menus: number): boolean {
  const menu = ui.get().menu;
  if (!menu) return false;
  const n = entries.length;
  const move = (by: 1 | -1) => setActive((menu.active + by + n) % n, entries);
  switch (key) {
    case "Esc":
      // out of a list of choices: back to the menu it was opened from
      if (menu.list.kind === "choices") {
        closeFloats();
        openMenu(menu.index);
      } else closeFloats();
      return true;
    case "Down":
      if (n) move(1);
      return true;
    case "Up":
      if (n) move(-1);
      return true;
    case "Right":
    case "Left":
      if (menu.list.kind === "menu") openMenu((menu.index + (key === "Right" ? 1 : menus - 1)) % menus);
      return true;
    case "Enter":
    case "Space":
      choose(menu.active, 1, entries);
      return true;
    case "+":
    case "=":
      if (entries[menu.active]?.keep) choose(menu.active, 1, entries);
      return true;
    case "-":
      if (entries[menu.active]?.keep) choose(menu.active, -1, entries);
      return true;
    default:
      if (key.length === 1) {
        // a letter goes to the next entry that starts with it and can be chosen
        for (let j = 1; j <= n; j++) {
          const at = (menu.active + j) % n;
          if (!entries[at]?.disabled && entries[at]?.label.toLowerCase().startsWith(key.toLowerCase())) {
            setActive(at, entries);
            break;
          }
        }
        return true;
      }
      return false;
  }
}

export type { ViewId };
