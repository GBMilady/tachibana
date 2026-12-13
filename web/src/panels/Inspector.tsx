// The inspector: the third column of a run view from 1440 px. The strip's sampling values
// stand here as labelled rows (the same rows of the action table, drawn as rows), and under
// them what the last run was, the key to the log-prob colours, and the flag of the output.

import type { ReactNode } from "react";
import { HeatLegend } from "../controls/Tokens";
import { Row, Rows, WideRow } from "../controls/Rows";
import { Ruled } from "../controls/Ruled";
import { TextButton } from "../controls/TextButton";
import { tip } from "../controls/tip";
import { Title } from "../controls/Title";
import { ACTION, MENU, SETTING, VALUE, VIEW } from "../gen/ids";
import type { ViewId } from "../gen/ids";
import type { Sources } from "../shell/readout";
import { ActionControl } from "../shell/Strip";
import { useSources } from "../shell/useSources";
import { currentModel, models, targetProfileOf } from "../store/models";
import { isLive } from "../store/runs";
import type { RunMirror } from "../store/runs";
import { rowOf } from "../store/settings";
import { useStore } from "../store/store";
import { appliesTo } from "../store/tables";
import type { Action } from "../types/common";

/** The sampling controls of a view: the rows of the Sampling menu that stand for a value.
    MoE top-k only where a MoE model is in play, as on the strip. */
export function samplingControls(sources: Sources, view: ViewId, moe: boolean): Action[] {
  const seen = new Set<string>();
  return sources.describe.actions.filter((a) => {
    if (a.menu !== MENU.Sampling || !a.setting || a.ctl === "none" || !appliesTo(a, view) || seen.has(a.id)) return false;
    if (a.value === VALUE.top_k && !moe) return false;
    seen.add(a.id);
    return true;
  });
}

/** "Run settings": the strip's values as labelled rows. `ruled`: under a rule (it stands
    below something else in its column) rather than at the top of the column. */
export function RunSettings({ view, ruled, className }: { view: ViewId; ruled?: boolean; className?: string }) {
  const sources = useSources();
  const model = useStore(models, currentModel);
  if (!sources) return null;
  const controls = samplingControls(sources, view, sources.shell.moe || model?.is_moe === true);
  return (
    <section className={className ? `pane run-settings ${className}` : "pane run-settings"} aria-label="Run settings">
      {ruled ? <Ruled name="Run settings" sub /> : <Title name="Run settings" />}
      <div className="inspect-rows">
        {controls.map((a) => (
          <ActionControl key={a.id} action={a} sources={sources} row />
        ))}
      </div>
    </section>
  );
}

function figure(n: number | null | undefined, digits: number): string {
  return typeof n === "number" ? n.toFixed(digits) : "?";
}

/** `9 tokens in 9 ms`: what priming the prompt took. */
export function primeText(prime: { prompt_tokens: number; ms?: number } | null): string {
  if (!prime) return "";
  return prime.ms === undefined ? `${prime.prompt_tokens} tokens` : `${prime.prompt_tokens} tokens in ${Math.round(prime.ms)} ms`;
}

export interface PlaygroundInspectorProps {
  run: RunMirror;
  /** The two flag buttons and what was flagged. */
  flags: ReactNode;
}

/** The playground's third column. */
export function PlaygroundInspector({ run, flags }: PlaygroundInspectorProps) {
  const sources = useSources();
  const side = run.sides[0];
  const tp = targetProfileOf(useStore(models, (ms) => ms.list.find((x) => x.id === side?.modelId) ?? currentModel(ms)));
  const heatOn = rowOf(sources?.settings ?? null, SETTING.tui_heat)?.value === true;
  const steps = sources?.describe.tokens.heat ?? [];
  return (
    <div className="col inspect scroll">
      <RunSettings view={VIEW.playground} />
      <section className="pane" aria-label="This run">
        <Ruled name="This run" sub />
        <Rows>
          {!side ? (
            <WideRow className="muted">Nothing has run yet.</WideRow>
          ) : (
            <>
              <Row label="Model">{side.name}</Row>
              <Row label="Variant" className={side.variant?.quant === "fp32" ? "fp32" : "n64"}>
                {side.variant?.label ?? ""}
              </Row>
              <Row label="Prompt">{primeText(side.prime) || "-"}</Row>
              <Row label="Generated">{isLive(run) && run.maxTokens !== null ? `${side.generated} of ${run.maxTokens} tokens` : `${side.generated} tokens`}</Row>
              <Row label={`Speed (${tp.hostLabel})`}>{side.macTps === null ? "-" : `${figure(side.macTps, 0)} tok/s ${tp.hostLabel}`}</Row>
              <Row label={`Speed (${tp.targetLabel})`} className="n64">
                {side.n64Tps === null ? "-" : `${figure(side.n64Tps, 1)} tok/s`}
              </Row>
              <Row label="Stopped at">{side.done || (isLive(run) ? "running" : "-")}</Row>
              <Row label="Seed" mono>
                {run.seed === null ? "-" : String(run.seed)}
              </Row>
            </>
          )}
        </Rows>
      </section>
      <section className="pane" aria-label="Log-prob colours" data-tip={tip.action(ACTION.sampling_heat)}>
        <Ruled name="Log-prob colours" sub tail={heatOn ? "on" : "off"} />
        <div className="pad">
          <HeatLegend heat={steps} long />
        </div>
      </section>
      <section className="pane" aria-label="Flag this output">
        <Ruled name="Flag this output" sub />
        <div className="pad flag-row">{flags}</div>
      </section>
    </div>
  );
}

/** `+ good` and `- bad`: the two flags of an output or a reply, and which one it has. */
export function FlagButtons({ flagged, small, onFlag }: { flagged: string; small?: boolean; onFlag: (label: "good" | "bad") => void }) {
  const cls = small ? "small" : undefined;
  return (
    <>
      <TextButton className={cls} on={flagged === "good"} tip={tip.action(ACTION.flags_good)} onPress={() => onFlag("good")}>
        {flagged === "good" ? "+ flagged good" : "+ good"}
      </TextButton>
      <TextButton className={flagged === "bad" ? [cls, "is-bad"].filter(Boolean).join(" ") : cls} tip={tip.action(ACTION.flags_bad)} onPress={() => onFlag("bad")}>
        {flagged === "bad" ? "- flagged bad" : "- bad"}
      </TextButton>
    </>
  );
}
