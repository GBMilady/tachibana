// Playground: pick (models, detail) / work (output, prompt) / inspect (from 1440 px). One
// model and one prompt: `run_plan` resolves what the model runs as, `run_start` starts
// it, and the pane then draws the events of the run. Pacing at N64 speed and the re-prime
// after a precision change happen in the core: the view sends `run_retune` and shows the
// mark the core sends back.

import { useEffect } from "react";
import { openExplore, perform, runStop, setView } from "../actions/effects";
import { focusPane } from "../actions/focus";
import { call } from "../bus/client";
import { errorText, isBusError } from "../bus/errors";
import { UiButton } from "../components/ui/primitives";
import { Field } from "../controls/Field";
import { Pane } from "../controls/Pane";
import { Ruled } from "../controls/Ruled";
import { TextButton } from "../controls/TextButton";
import { tip } from "../controls/tip";
import { Title } from "../controls/Title";
import { HeatLegend, mediaMatches, Output, scrollByKey, useMedia } from "../controls/Tokens";
import { askMemoryGuard, refusalItems, refusalOf } from "../dialogs/MemoryGuard";
import { ACTION, GUARD_DIALOG, LOCAL, OP, PANE, SETTING, VIEW } from "../gen/ids";
import type { ActionId } from "../gen/ids";
import type { OpName } from "../gen/ops";
import { FlagButtons, PlaygroundInspector } from "../panels/Inspector";
import { ModelsPanel } from "../panels/ModelsPanel";
import { useLayoutStore } from "../store/layout";
import { currentModel, models, modelSupportsFp32, targetProfileOf } from "../store/models";
import { createRunSlice, firstPrompt, isLive, modelName, planDefaults, presets, prompt, samplingOf, setPrompt } from "../store/runs";
import type { RunMirror } from "../store/runs";
import { rowOf, settings } from "../store/settings";
import { createStore, patch, registerView, setViewShell, status, ui, useStore } from "../store/store";
import { actionOf, tables } from "../store/tables";
import type { RunFlagResult, RunPlan, Variant } from "../types/run";
import "../styles/views-run.css";

// ---- the view's own state: a mirror of the run, the prompt being written ----------------------

export const playgroundRun = createRunSlice(VIEW.playground, modelName);

interface Local {
  /** What the highlighted model would run as (`run_plan`), for the title before a run. */
  planned: { model: string; variant: Variant } | null;
}

const local = createStore<Local>({ planned: null });

function act(id: ActionId, dir: 1 | -1 = 1): void {
  const d = tables.get();
  const action = d ? actionOf(d, id, VIEW.playground) : undefined;
  if (action) void perform(action, dir);
}

/** The scrolling part of the output pane, for the keys that scroll it. */
function outputBox(): HTMLElement | null {
  return document.querySelector<HTMLElement>(`[data-pane="${PANE.output}"] .scroll`);
}

// ---- running ---------------------------------------------------------------------------------------

async function plan(): Promise<RunPlan | null> {
  const model = currentModel();
  if (!model) return null;
  // one slot, left on auto: the core resolves it as it resolves the arena's
  return call(OP.run_plan, { slots: [{ model: model.id }], defaults: planDefaults(settings.get()) });
}

let planning = 0;

/** Asks what the highlighted model would run as, for the title of an output not yet run. */
function readPlanned(): void {
  const model = currentModel();
  if (!model) return;
  const at = ++planning;
  plan()
    .then((p) => {
      const side = p?.sides?.[0];
      if (at === planning && side) patch(local, { planned: { model: side.model_id, variant: side.variant } });
    })
    .catch(() => undefined);
}

async function startRun(force = false): Promise<void> {
  if (!currentModel()) return status("Pick a model first.");
  let planned: RunPlan | null;
  try {
    planned = await plan();
  } catch (e) {
    return status(`failed: ${errorText(e)}`, "error");
  }
  const why = planned?.problems?.[0]?.message;
  if (why) return status(why, "warn");
  if (!planned?.sides?.length || !planned.run_sides?.length) return status("failed: the plan names no side to run", "error");
  status("generating");
  try {
    await playgroundRun.start({ sides: planned.run_sides, plan: planned.sides, prompt: prompt.get(), ...samplingOf(settings.get()), force });
  } catch (e) {
    const refusal = refusalOf(e);
    if (refusal) {
      // nothing was started: the dialog, with the governor's numbers
      status("not started: refused by the memory guard", "warn");
      askMemoryGuard({
        kind: GUARD_DIALOG.rerun,
        lead: "This run was not started.",
        text: refusal.message ?? "The memory guard refused this run.",
        items: refusalItems(refusal, "this run"),
        retry: (again) => void startRun(again),
        cancelled: "run cancelled: nothing was loaded",
        place: "for the playground, chat and eval views",
      });
    } else if (!(isBusError(e) && e.kind === "cancelled")) status(`failed: ${errorText(e)}`, "error");
  }
}

function stop(): void {
  playgroundRun.stop().catch((e: unknown) => status(`failed: ${errorText(e)}`, "error"));
}

/** Precision, top-k or the pace changed while the run goes on: the run goes on from what
    is on screen under the new setting. Only what changed is sent; the core makes the mark
    from the difference. */
function retune(key: string, value: unknown): void {
  const run = playgroundRun.store.get();
  if (!isLive(run)) return;
  if (key === SETTING.sampling_precision && value === "fp32" && !modelSupportsFp32(currentModel())) {
    status("QAT-only checkpoint: runs natively in N64-QAT (FP32 not supported on STE shadow weights).", "warn");
    return;
  }
  const variant = key === SETTING.sampling_precision ? { quant: value === "fp32" ? ("fp32" as const) : ("n64" as const) } : key === SETTING.sampling_top_k ? { top_k: typeof value === "number" ? value : (currentModel()?.native_top_k ?? undefined) } : null;
  if (!variant && key !== SETTING.tui_pace) return;
  if (run.phase === "starting") {
    // the run has not started yet: it starts under the new setting
    if (variant) void startRun();
    return;
  }
  const args = variant ? { run_id: run.id, variant } : { run_id: run.id, pace: value === true };
  call(OP.run_retune, args).catch((e: unknown) => status(`failed: ${errorText(e)}`, "error"));
}

function stepPreset(by: 1 | -1): void {
  const list = presets.get();
  if (!list.length) return status("No built-in prompt was found.");
  const at = list.findIndex((p) => p.text === prompt.get());
  const next = at < 0 ? (by > 0 ? 0 : list.length - 1) : (at + by + list.length) % list.length;
  const preset = list[next];
  if (!preset) return;
  setPrompt(preset.text);
  status(`prompt preset ${next + 1}/${list.length}: ${preset.id} [${preset.category}]`);
}

// ---- what the shell is told, and what it acts through ------------------------------------------

let lastPhase = "idle";

function report(): void {
  const run = playgroundRun.store.get();
  const side = run.sides[0];
  const live = isLive(run);
  const model = currentModel();
  const speed = side?.macTps === null || side?.macTps === undefined ? "" : `${side.macTps.toFixed(0)} tok/s   `;
  setViewShell(VIEW.playground, {
    running: live,
    inspect: true,
    info: live ? `${side?.generated ?? 0} tokens` : (model?.display_name.split(" ")[0] ?? ""),
    readout: live && side ? `${speed}${side.generated}${run.maxTokens === null ? "" : ` of ${run.maxTokens}`}${run.pace ? "   target-paced" : ""}` : "",
  });
  if (run.progress && run.phase === "starting") status(run.progress);
  if (run.phase !== lastPhase) {
    const before = lastPhase;
    lastPhase = run.phase;
    if (run.phase === "running" && before === "starting") status("generating");
    if (run.phase === "finished") status(`finished: ${side?.done || "done"}`);
    if (run.phase === "stopped") status(`stopped: ${side?.generated ?? 0} tokens kept`);
    if (run.phase === "failed") status(`failed: ${run.error || "the run failed"}`, "error");
  }
}

function onResult(op: OpName, result: unknown): void {
  if (op === OP.run_close) {
    playgroundRun.closed();
    setTimeout(() => status("output cleared"), 0);
  }
  if (op === OP.run_flag) {
    void playgroundRun.sync();
    const receipt = (result as RunFlagResult).report;
    if (receipt?.flag) setTimeout(() => status(`flagged ${receipt.flag.label} → ${receipt.ledger} (${receipt.records} flag${receipt.records === 1 ? "" : "s"})`), 0);
  }
  // "Back to my defaults" may have changed the pace under a run that is going
  if (op === OP.settings_set) retune(SETTING.tui_pace, rowOf(settings.get(), SETTING.tui_pace)?.value);
}

function onKey(key: string): boolean {
  const pane = ui.get().pane;
  // old keys of the terminal, kept
  if (key === "c") return (setView(VIEW.chat), true);
  if (key === "e") return (setView(VIEW.eval), true);
  // below 700 px the models are a panel: Esc gives the keyboard back to the output
  if (key === "Esc" && !isLive(playgroundRun.store.get()) && document.activeElement?.closest(".col.pick") && mediaMatches("(max-width: 699px)")) return focusPane(PANE.output);
  // the output scrolls from any pane that is not a text box; line by line from its own
  if (["PgUp", "PgDn", "Home", "End"].includes(key) || (pane === PANE.output && (key === "Up" || key === "Down"))) return scrollByKey(outputBox(), key);
  return false;
}

let entered = false;

/** What the view does once, whichever way it is first reached: it finds its run again
    (a reloaded page) and reads the built-in prompts. */
function enter(): void {
  if (entered) return;
  entered = true;
  void playgroundRun.restore();
  firstPrompt();
}

/** Back to a view that has shown nothing (tests). */
export function resetPlayground(): void {
  entered = false;
  lastPhase = "idle";
  planning += 1;
  playgroundRun.reset();
  local.set({ planned: null });
}

playgroundRun.follow();
playgroundRun.store.subscribe(report);
models.subscribe(() => {
  report();
  if (entered && ui.get().view === VIEW.playground) readPlanned();
});
settings.subscribe(() => {
  if (entered && ui.get().view === VIEW.playground) readPlanned();
});
registerView(VIEW.playground, {
  run: () => void startRun(),
  stop,
  fill: () => ({ run: playgroundRun.store.get().id || undefined, side: 0, text: prompt.get() }),
  locals: {
    [LOCAL.prompt_previous]: () => stepPreset(-1),
    [LOCAL.prompt_next]: () => stepPreset(1),
  },
  onSetting: retune,
  onResult,
  onKey,
  onEnter: enter,
});

// ---- the panes ---------------------------------------------------------------------------------------

function variantOf(run: RunMirror, planned: Local["planned"], model: string | undefined): Variant | null {
  const side = run.sides[0];
  if (side?.variant) return side.variant;
  return planned && planned.model === model ? planned.variant : null;
}

function StatsRow({ run, heatOn, steps }: { run: RunMirror; heatOn: boolean; steps: readonly number[] }) {
  const side = run.sides[0];
  const tp = targetProfileOf(useStore(models, (ms) => ms.list.find((x) => x.id === side?.modelId) ?? currentModel(ms)));
  if (!side || (run.phase === "idle" && side.count === 0)) return <div className="statsrow" />;
  const live = isLive(run);
  return (
    <div className="statsrow">
      {side.macTps === null ? null : (
        <span>
          <b>{side.macTps.toFixed(0)}</b> tok/s {tp.hostLabel}
        </span>
      )}
      {side.n64Tps === null ? null : (
        <span className="n64">
          <b>{side.n64Tps.toFixed(1)}</b> tok/s {tp.targetLabel}
        </span>
      )}
      <span>
        <b>{side.generated}</b>
        {live && run.maxTokens !== null ? ` of ${run.maxTokens} tokens` : " tokens"}
      </span>
      {side.pending > 0 ? (
        <span>
          <b>{side.pending}</b> queued
        </span>
      ) : null}
      {side.done ? <span>{side.done}</span> : null}
      {side.prime ? (
        <span>
          prompt <b>{side.prime.prompt_tokens}</b> tok{side.prime.ms === undefined ? "" : <> in <b>{Math.round(side.prime.ms)}</b> ms</>}
        </span>
      ) : null}
      {side.prime && side.prime.dropped > 0 ? (
        <span className="warn">
          <b>{side.prime.dropped}</b> dropped: the prompt was longer than the context
        </span>
      ) : null}
      {heatOn ? <HeatLegend heat={steps} /> : null}
    </div>
  );
}

export function Playground() {
  const run = useStore(playgroundRun.store);
  const text = useStore(prompt);
  const planned = useStore(local, (l) => l.planned);
  const model = useStore(models, currentModel);
  const list = useStore(presets);
  const got = useStore(settings);
  const describe = useStore(tables);
  const layoutMode = useLayoutStore((s) => s.mode);
  const tiny = useMedia("(max-width: 699px)");
  // the third column stands from 1440 px: below that its controls are the strip's
  const wide = useMedia("(min-width: 1440px)");

  useEffect(() => {
    enter();
    report();
    readPlanned();
  }, []);

  const side = run.sides[0];
  const live = isLive(run);
  const steps = describe?.tokens.heat ?? [];
  const heatOn = rowOf(got, SETTING.tui_heat)?.value === true;
  const variant = variantOf(run, planned, model?.id);
  const preset = list.find((p) => p.text === text);
  const flags = <FlagButtons flagged={side?.flagged ?? ""} onFlag={(label) => act(label === "good" ? ACTION.flags_good : ACTION.flags_bad)} />;
  const empty = !side || (run.phase === "idle" && side.count === 0);
  const tempVal = Number(rowOf(got, SETTING.sampling_temperature)?.value ?? 0.7);
  const maxTokVal = Number(rowOf(got, SETTING.sampling_max_tokens)?.value ?? 128);

  const setSamplingQuick = (key: typeof SETTING.sampling_temperature | typeof SETTING.sampling_max_tokens, value: number) => {
    if (!Number.isFinite(value)) return;
    void call(OP.settings_set, { values: { [key]: value }, scope: "session" });
  };

  const copyOutput = () => {
    if (!side || side.items.length === 0) return;
    const out = side.items.map((it) => ("text" in it ? it.text : "")).join("");
    void navigator.clipboard?.writeText(out).catch(() => undefined);
    status("Copied generation output.");
  };

  return (
    <>
      <ModelsPanel first={!tiny} onRun={() => void startRun()} />
      <div className="col work">
        <Pane id={PANE.output} first={tiny} grow label="Output" tip={tip.action(ACTION.playground_output)}>
          <Title
            name="Output"
            meta={
              <>
                <span className="cut">{side?.name ?? model?.display_name ?? ""}</span>
                {variant ? <span className={variant.quant === "fp32" ? "fp32 variant" : "n64 variant"}>{variant.label}</span> : null}
              </>
            }
            actions={
              <>
                <TextButton className="when-fold" tip={tip.text("Models", "The models under the models root: pick the one to run.")} onPress={() => focusPane(PANE.normal)}>
                  models
                </TextButton>
                {flags}
              </>
            }
          />
          {layoutMode === "studio" ? (
            <div className="studio-quickbar" aria-label="Quick generation controls">
              {list.length > 0 ? (
                <label className="studio-quick-group">
                  <span className="studio-quick-lbl">Preset</span>
                  <select
                    className="studio-quick-select"
                    aria-label="Prompt preset"
                    value={preset?.id ?? ""}
                    onChange={(e) => {
                      const found = list.find((p) => p.id === e.target.value);
                      if (found) setPrompt(found.text);
                    }}
                  >
                    <option value="">custom</option>
                    {list.map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.id}
                      </option>
                    ))}
                  </select>
                </label>
              ) : null}
              {!wide ? (
                <>
                  <label className="studio-quick-group">
                    <span className="studio-quick-lbl">Temp</span>
                    <input
                      type="number"
                      className="studio-quick-num"
                      aria-label="Temperature"
                      min={0}
                      max={2}
                      step={0.1}
                      value={Number.isFinite(tempVal) ? tempVal : 0.7}
                      onChange={(e) => setSamplingQuick(SETTING.sampling_temperature, Number(e.target.value))}
                    />
                  </label>
                  <label className="studio-quick-group">
                    <span className="studio-quick-lbl">Max tok</span>
                    <input
                      type="number"
                      className="studio-quick-num"
                      aria-label="Max tokens"
                      min={1}
                      max={2048}
                      step={16}
                      value={Number.isFinite(maxTokVal) ? maxTokVal : 128}
                      onChange={(e) => setSamplingQuick(SETTING.sampling_max_tokens, Math.max(1, Math.round(Number(e.target.value))))}
                    />
                  </label>
                </>
              ) : null}
              <span className="spacer" />
              <UiButton size="sm" disabled={empty} onClick={copyOutput}>
                Copy output
              </UiButton>
              <UiButton size="sm" onClick={openExplore}>
                3D Observatory →
              </UiButton>
            </div>
          ) : null}
          <Output prefix={side?.prefix ?? []} prompt={run.prompt} items={side?.items ?? []} count={side?.count ?? 0} heat={steps} streaming={live && !side?.done} empty={empty} placeholder="Pick a model and press Run." />
          <StatsRow run={run} heatOn={heatOn} steps={steps} />
        </Pane>
        <section className="pane" tabIndex={-1} data-pane={PANE.prompt} aria-label="Prompt" data-tip={tip.action(ACTION.prompt_edit)}>
          <Ruled name="Prompt" meta="raw completion" tail={preset ? `preset ${preset.id}` : "no preset"} />
          <div className="pad">
            <Field
              value={text}
              onChange={setPrompt}
              onCommit={() => {
                focusPane(PANE.output);
                runStop();
              }}
              label="Prompt"
              placeholder="Type a prompt"
              rows={3}
            />
          </div>
        </section>
      </div>
      {wide ? (
        <PlaygroundInspector
          run={run}
          flags={
            <>
              {flags}
              {side?.flagged ? null : <span className="muted">nothing flagged yet</span>}
            </>
          }
        />
      ) : (
        <div className="col inspect" />
      )}
    </>
  );
}
