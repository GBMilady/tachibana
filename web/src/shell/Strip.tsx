// The strip: the view's adjustable values and its file-level actions, drawn from the
// action table (`strip`, `ctl`). The last tab stop of every view; inside it Left and
// Right pick a control, Up and Down change it. From 1440 px a view with an inspector shows
// its values there as labelled rows, and the strip keeps the buttons.

import type { KeyboardEvent } from "react";
import { perform } from "../actions/effects";
import { isShown } from "../actions/focus";
import { ScrollCue } from "../components/ui/ScrollCue";
import { Stepper } from "../controls/Stepper";
import { TextButton } from "../controls/TextButton";
import { tip } from "../controls/tip";
import { Toggle } from "../controls/Toggle";
import { PANE, VALUE, VIEW } from "../gen/ids";
import { lab } from "../store/lab";
import { currentModel, models } from "../store/models";
import { rowOf, sameValue, shownValue, stepped } from "../store/settings";
import { useStore } from "../store/store";
import { stripControls, viewDef } from "../store/tables";
import type { Action } from "../types/common";
import { valueText } from "./readout";
import type { Sources } from "./readout";

export interface ActionControlProps {
  action: Action;
  sources: Sources;
  className?: string;
  /** A labelled row of the inspector: the action's full name, the value at the right. */
  row?: boolean;
}

/** A control of the action table as a stepper, a toggle or a text button. */
export function ActionControl({ action, sources, className, row }: ActionControlProps) {
  const setting = action.setting ? rowOf(sources.settings, action.setting) : undefined;
  const name = row ? action.label : (action.strip ?? action.label);
  const value = valueText(action, sources);
  const cls = [className ?? "", row ? "wide-row" : ""].filter(Boolean).join(" ") || undefined;
  const step = (dir: 1 | -1) => void perform(action, dir);
  const at = action.id ? tip.action(action.id) : undefined;
  if (action.ctl === "button") {
    return (
      <TextButton takesFocus tip={at} className={cls} onPress={() => step(1)}>
        {name}
      </TextButton>
    );
  }
  if (action.ctl === "toggle") {
    return <Toggle name={name} value={value} label={action.label} checked={setting?.type === "boolean" ? setting.value === true : undefined} tip={at} className={cls} onToggle={step} />;
  }
  const atEnd = (dir: 1 | -1) => !!setting && action.value !== VALUE.seed && sameValue(stepped(setting, dir), setting.value);
  return <Stepper name={name} value={value || (setting ? shownValue(setting) : "")} label={action.label} tip={at} className={cls} atMin={atEnd(-1)} atMax={atEnd(1)} onStep={step} />;
}

export function Strip({ sources }: { sources: Sources }) {
  const model = useStore(models, currentModel);
  const labMode = useStore(lab, (s) => s.mode);
  const { describe, view, shell } = sources;
  const def = viewDef(describe, view);
  const subLab = view === VIEW.lab && labMode !== "form";
  // MoE top-k is a control only where a MoE model is in play; Lab non-form submodes manage their own toolbars
  const controls = subLab ? [] : stripControls(describe, view).filter((a) => a.value !== VALUE.top_k || shell.moe || model?.is_moe === true);
  const lead = subLab || !def.strip_lead ? undefined : rowOf(sources.settings, def.strip_lead.setting);
  // (the table's own note says where the values went; with the inspector open they are in sight)
  const note = shell.note || (subLab || shell.inspect ? "" : def.strip_note) || "";

  const key = (e: KeyboardEvent<HTMLElement>) => {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    const all = Array.from(e.currentTarget.querySelectorAll<HTMLElement>(".ctl[tabindex], .btn")).filter(isShown);
    const at = all.indexOf(document.activeElement as HTMLElement);
    if (at < 0) return;
    e.preventDefault();
    e.stopPropagation();
    all[(at + (e.key === "ArrowRight" ? 1 : all.length - 1)) % all.length]?.focus();
  };

  if (controls.length === 0 && !lead && !note) return null;

  return (
    <ScrollCue
      className="strip-cue"
      trackClassName="strip"
      surface="raised"
      role="toolbar"
      ariaLabel="Controls of this view"
      dataPane={PANE.strip}
      onKeyDown={key}
    >
      {def.strip_lead && lead ? (
        <span className="ctl lead" data-tip={tip.setting(def.strip_lead.setting)}>
          <span className="k">{def.strip_lead.name}</span>
          <span className="v">{shownValue(lead)}</span>
        </span>
      ) : null}
      {controls.map((a) => (
        <ActionControl key={a.id} action={a} sources={sources} className={shell.inspect && a.ctl !== "button" ? "when-narrow" : undefined} />
      ))}
      {note ? <span className="note">{note}</span> : null}
    </ScrollCue>
  );
}
