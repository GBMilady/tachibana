// What a row of the action table reads now: the value after a menu entry, on a strip
// control, in a balloon's "now". The table says where it is read from (`value`); the
// settings, the memory guard and the view in front hold it.

import { ACTION, LOCAL, VALUE } from "../gen/ids";
import type { ViewId } from "../gen/ids";
import { rowOf, shownValue } from "../store/settings";
import type { ViewShell } from "../store/store";
import { actionOf } from "../store/tables";
import type { Action, Describe, Resources, SettingsGet } from "../types/common";

export interface Sources {
  describe: Describe;
  settings: SettingsGet | null;
  resources: Resources | null;
  view: ViewId;
  shell: ViewShell;
}

/** The text of an action's value, or "" for one that shows none. */
export function valueText(action: Action, s: Sources): string {
  const row = action.setting ? rowOf(s.settings, action.setting) : undefined;
  switch (action.value) {
    case undefined:
      return "";
    case VALUE.setting:
    case VALUE.top_k:
      return row ? shownValue(row) : "";
    case VALUE.seed: {
      // a seed drawn for every run is not the number on the dial
      const random = actionOf(s.describe, ACTION.sampling_seed_random, s.view);
      const drawn = random?.setting ? rowOf(s.settings, random.setting)?.value : false;
      return drawn === true ? "random" : row ? shownValue(row) : "";
    }
    case VALUE.memory_guard:
      return s.resources?.effective_policy ?? "";
    default:
      return s.shell.values[action.value] ?? "";
  }
}

/** Whether an action is the view's Run (its entry and its button read Stop while it runs). */
export function isRun(action: Action): boolean {
  return action.effect.kind === "local" && action.effect.name === LOCAL.run;
}

/** Why an action cannot be done from a browser at all, or "" when it can. */
export function notOnTheWeb(action: Action): string {
  if (action.effect.kind === "local" && action.effect.name === LOCAL.view_mouse) return "A browser always has the pointer and text selection. This switch is the terminal's.";
  if (action.effect.kind === "local" && action.effect.name === LOCAL.tools_browser) return "This page is the app in a browser already. This entry is the terminal's.";
  return "";
}

/** What an action's foot and balloon say: a row that stands for a setting starts with the
    setting's own text, one that opens the Lab ends with the operation's summary. */
export function tipText(action: Action, s: Sources): string {
  const row = action.setting ? rowOf(s.settings, action.setting) : undefined;
  const effect = action.effect;
  const op = effect.kind === "lab" ? s.describe.ops.find((o) => o.name === effect.op)?.summary : undefined;
  return [row?.tip, action.tip, op].filter((t): t is string => !!t).join(" ");
}
