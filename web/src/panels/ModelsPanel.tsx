// The pick column of the playground and the arena: the models under the models root and,
// under a titled rule, the detail of the highlighted one. Two panes. Up and Down move the
// highlight; Enter, a double click and Space are keys of the action table (Run, the model
// actions), so they are not handled here.

import type { KeyboardEvent } from "react";
import { openDialog, perform } from "../actions/effects";
import { Item, List } from "../controls/List";
import { Pane } from "../controls/Pane";
import { Row, Rows, WideRow } from "../controls/Rows";
import { Ruled } from "../controls/Ruled";
import { tip } from "../controls/tip";
import { Title } from "../controls/Title";
import { ACTION, PANE } from "../gen/ids";
import { currentModel, highlight, models, moveHighlight, runnable, targetProfileOf } from "../store/models";
import { ui, useStore } from "../store/store";
import { actionOf, tables } from "../store/tables";
import type { Model } from "../types/common";

export interface ModelsPanelProps {
  /** The pane the keyboard starts in when the view opens. */
  first?: boolean;
  /** A short text before a model's badge: the arena's slot letters. */
  marks?: (model: Model) => string;
  /** A double click on a model; left out: the Model menu's "Run here". */
  onRun?: (model: Model) => void;
}

/** A count as the list shows it: `180.8K`, `16.8M`. */
export function count(n: number): string {
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
  return String(n);
}

function figure(n: number | null, digits: number, unit: string): string {
  return n === null ? `? ${unit}` : `${n.toFixed(digits)} ${unit}`;
}

function runHere(): void {
  const d = tables.get();
  const action = d ? actionOf(d, ACTION.model_run, ui.get().view) : undefined;
  if (action) void perform(action, 1);
}

export function ModelsPanel({ first, marks, onRun }: ModelsPanelProps) {
  const state = useStore(models);
  const current = currentModel(state);

  const key = (e: KeyboardEvent<HTMLElement>) => {
    if (e.target !== e.currentTarget || (e.key !== "ArrowDown" && e.key !== "ArrowUp")) return;
    e.preventDefault();
    e.stopPropagation();
    moveHighlight(e.key === "ArrowDown" ? 1 : -1);
  };

  return (
    <div className="col pick">
      <Pane id={PANE.normal} first={first} grow label="Models" tip={tip.text("Models", "The models under the models root. ↑↓ move, Enter runs, Space opens actions.")} onKeyDown={key}>
        <Title name="Models" meta={String(state.list.length)} />
        {state.list.length === 0 ? <p className="empty">No models under {state.root || "the models root"}.</p> : null}
        <List label="Models">
          {state.list.map((m) => {
            const mark = marks?.(m) ?? "";
            return (
              <Item
                key={m.id}
                selected={m.id === state.current}
                disabled={!runnable(m)}
                tip={tip.model(m.id)}
                onSelect={() => highlight(m.id)}
                onOpen={() => {
                  highlight(m.id);
                  if (onRun) onRun(m);
                  else runHere();
                }}
                onMenu={() => {
                  highlight(m.id);
                  openDialog({ builtin: "model_actions" });
                }}
              >
                <span className="cut">{m.display_name}</span>
                <span>
                  {mark ? <span className="mono muted">{mark}  </span> : null}
                  <span className={m.is_moe ? "badge moe" : "badge dense"}>{runnable(m) ? m.tag : `× ${m.tag}`}</span>
                </span>
                <span className="line2">
                  <span className="n64">{figure(targetProfileOf(m).estTokS, 1, "tok/s")}</span>
                  <span>{figure(targetProfileOf(m).memoryMb, 2, targetProfileOf(m).memoryUnit)}</span>
                  <span>CE {m.val_ce === null ? "?" : m.val_ce.toFixed(3)}</span>
                  <span>{count(m.params)} params</span>
                </span>
              </Item>
            );
          })}
        </List>
      </Pane>
      <Pane id={PANE.detail} className="detail-pane" label="Detail">
        <Ruled name="Detail" />
        <div className="scroll">
          {current ? (
            <Rows>
              <WideRow>
                <b>{current.display_name}</b>
              </WideRow>
              <Row label="id" mono>
                {current.id}
              </Row>
              <Row label="family">{current.family}</Row>
              <Row label="stage" mono>
                {current.stage}
              </Row>
              <Row label="shape">{current.geometry}</Row>
              {current.quant_line ? <Row label="quant">{current.quant_line}</Row> : null}
              {current.precision ? (
                <Row label="precision" mono className={current.precision.supports_fp32 ? "fp32" : "n64"}>
                  {current.precision.quant_scheme} ({current.precision.supported_precisions.join(" / ").toUpperCase()})
                </Row>
              ) : null}
              {current.precision?.fp_counterpart ? (
                <Row label="FP32 pair" mono>
                  {current.precision.fp_counterpart}
                </Row>
              ) : null}
              <Row label={targetProfileOf(current).targetLabel} className="n64">
                {figure(targetProfileOf(current).estTokS, 1, "tok/s")}, {figure(targetProfileOf(current).memoryMb, 2, targetProfileOf(current).memoryUnit)}
              </Row>
              {runnable(current) ? null : (
                <Row label="cannot run" className="error">
                  {current.support.reason ?? current.support.status}
                </Row>
              )}
              <Row label="notes">{current.notes}</Row>
            </Rows>
          ) : null}
        </div>
      </Pane>
    </div>
  );
}
