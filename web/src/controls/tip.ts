// What an element says of itself in a balloon: the value of its `data-tip`. The balloon
// (`shell/Balloon.tsx`) reads the text from the tables, so a tip is a reference, not text:
// only `text` carries its own words (a pane, a figure with no row in any table).

import type { ActionId, SettingKey, ViewId } from "../gen/ids";
import type { OpName } from "../gen/ops";

export const tip = {
  action: (id: ActionId) => `action:${id}`,
  setting: (key: SettingKey) => `setting:${key}`,
  view: (id: ViewId) => `view:${id}`,
  model: (id: string) => `model:${id}`,
  op: (name: OpName) => `op:${name}`,
  text: (title: string, text: string) => `text:${title}|${text}`,
};

/** A tip taken apart: its kind and what it names. */
export function parseTip(spec: string): { kind: string; id: string } {
  const at = spec.indexOf(":");
  return at < 0 ? { kind: "", id: spec } : { kind: spec.slice(0, at), id: spec.slice(at + 1) };
}
