// Balloon help: what a thing is, its value now, its range or choices, its key, how the
// pointer changes it, where its default is kept. The words come from the tables: the
// action table, the settings' definitions, the views, the registry, the models.

import { Fragment, useLayoutEffect, useRef, useState } from "react";
import { platform, shownKeys } from "../actions/keys";
import { parseTip } from "../controls/tip";
import { px, vars } from "../controls/vars";
import type { ActionId } from "../gen/ids";
import { models, targetProfileOf } from "../store/models";
import { rowOf, shownValue } from "../store/settings";
import { ui, useStore } from "../store/store";
import { actionOf, viewDef } from "../store/tables";
import type { Model } from "../types/common";
import { isRun, tipText, valueText } from "./readout";
import type { Sources } from "./readout";

export interface TipContent {
  title: string;
  text: string;
  rows: [string, string][];
}

const TIP_KINDS = new Set(["action", "setting", "view", "model", "op", "text"]);

/** What a tip says, or null when it names nothing the tables know. */
export function tipContent(spec: string, s: Sources, list: Model[]): TipContent | null {
  const { kind, id } = parseTip(spec);
  const rows: [string, string][] = [];
  const on = platform();
  if (kind === "action") {
    const a = actionOf(s.describe, id as ActionId, s.view);
    if (!a) return null;
    const row = a.setting ? rowOf(s.settings, a.setting) : undefined;
    const now = valueText(a, s);
    if (now) rows.push(["now", now]);
    if (row?.choices?.length) rows.push(["choices", row.choices.map((c) => shownValue(row, c)).join(", ")]);
    else if (row) rows.push(["range", row.range]);
    const keys = shownKeys(a, on);
    if (keys) rows.push(["key", a.back?.length ? `${keys}   (more, less)` : keys]);
    if (a.ctl === "stepper") rows.push(["mouse", "click or wheel up: more. right click or wheel down: less"]);
    if (a.ctl === "toggle") rows.push(["mouse", "click to change"]);
    if (row) rows.push(["default", `Settings, ${row.group}, ${row.name}`]);
    const def = viewDef(s.describe, s.view);
    return { title: isRun(a) ? (s.shell.running ? def.stop_label : def.run_label) : a.label, text: tipText(a, s), rows };
  }
  if (kind === "setting") {
    const row = rowOf(s.settings, id);
    if (!row) return null;
    rows.push(["now", shownValue(row)], ["range", row.range], ["applies to", row.scope === "app" ? "this app" : row.scope], ["comes from", row.from]);
    return { title: row.name, text: row.tip, rows };
  }
  if (kind === "view") {
    const v = s.describe.views.find((x) => x.id === id);
    return v ? { title: v.name, text: v.tip, rows: [["key", v.key]] } : null;
  }
  if (kind === "model") {
    const m = list.find((x) => x.id === id);
    if (!m) return null;
    rows.push(["id", m.id]);
    const tp = targetProfileOf(m);
    if (tp.estTokS !== null && tp.memoryMb !== null) {
      rows.push([tp.targetLabel, `${tp.estTokS.toFixed(1)} tok/s, ${tp.memoryMb.toFixed(2)} ${tp.memoryUnit}`]);
    }
    if (m.support.status !== "ok") rows.push(["cannot run", m.support.reason ?? m.support.status]);
    return { title: m.display_name, text: m.notes, rows };
  }
  if (kind === "op") {
    const op = s.describe.ops.find((x) => x.name === id);
    return op ? { title: op.name, text: op.summary, rows: [["runs", op.kind === "job" ? "as a job, beside the others" : "and returns at once"]] } : null;
  }
  if (kind === "text") {
    const at = id.indexOf("|");
    return at < 0 ? { title: id, text: "", rows } : { title: id.slice(0, at), text: id.slice(at + 1), rows };
  }
  // words given as they are (`tip="Previous token (←)"`): a tip of no kind is its own title
  return TIP_KINDS.has(kind) || !spec ? null : { title: spec, text: "", rows };
}

export function Balloon({ sources }: { sources: Sources }) {
  const balloon = useStore(ui, (u) => u.balloon);
  const list = useStore(models, (m) => m.list);
  const ref = useRef<HTMLDivElement>(null);
  const [place, setPlace] = useState({ x: 8, y: 8, below: true, tail: 18 });
  const content = balloon ? tipContent(balloon.tip, sources, list) : null;

  useLayoutEffect(() => {
    const el = ref.current;
    if (!el || !balloon) return;
    const at = balloon.at;
    const below = at.bottom + el.offsetHeight + 12 < window.innerHeight;
    const x = Math.max(8, Math.min(at.left, window.innerWidth - el.offsetWidth - 8));
    const tail = Math.max(10, Math.min(el.offsetWidth - 20, at.left - x + Math.min(at.width / 2, 24)));
    setPlace({ x, y: below ? at.bottom + 8 : at.top - el.offsetHeight - 8, below, tail });
  }, [balloon, content?.title]);

  if (!balloon || !content) return null;
  return (
    <div ref={ref} className="balloon float" role="tooltip" data-side={place.below ? "below" : "above"} style={vars({ "--x": px(place.x), "--y": px(place.y), "--tail": px(place.tail) })}>
      <h3>{content.title}</h3>
      {content.text ? <p>{content.text}</p> : null}
      {content.rows.length > 0 ? (
        <dl>
          {content.rows.map(([label, value]) => (
            <Fragment key={label}>
              <dt>{label}</dt>
              <dd>{value}</dd>
            </Fragment>
          ))}
        </dl>
      ) : null}
    </div>
  );
}
