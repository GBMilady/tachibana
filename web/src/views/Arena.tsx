// Arena: pick (models, detail; below 900 px a panel that opens beside the panes, below 700 px
// over them) / work (one pane per slot, the token
// table, the prompt). From 1440 px the token table stands beside the panes, with the run
// settings under it.
//
// The slots are the page's draft: which model stands where, and a slot's own precision or
// top-k. What each slot would run is the core's answer (`run_plan`, asked on every edit),
// and so are the ask-first question, the comparison of the sides (`run_state {compare}`)
// and the winner. Every side runs in lockstep from one seed in the core; a pane draws the
// events of its side.

import { useEffect, useLayoutEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import { perform, runStop, setView } from "../actions/effects";
import { focusPane } from "../actions/focus";
import { call } from "../bus/client";
import { errorText, isBusError } from "../bus/errors";
import { Field } from "../controls/Field";
import { Pane } from "../controls/Pane";
import { Ruled } from "../controls/Ruled";
import { Table } from "../controls/Table";
import type { TableColumn, TableRow } from "../controls/Table";
import { TextButton } from "../controls/TextButton";
import { tip } from "../controls/tip";
import { Title } from "../controls/Title";
import { heatClass, mediaMatches, Output, pieceMarks, scrollByKey, useMedia } from "../controls/Tokens";
import { askMemoryGuard, gib, refusalItems, refusalOf } from "../dialogs/MemoryGuard";
import type { Lasts } from "../dialogs/MemoryGuard";
import { ACTION, GUARD_DIALOG, LOCAL, OP, PANE, SETTING, VALUE, VIEW } from "../gen/ids";
import type { ActionId } from "../gen/ids";
import type { OpName } from "../gen/ops";
import { RunSettings } from "../panels/Inspector";
import { ModelsPanel } from "../panels/ModelsPanel";
import { currentModel, models, modelSupportsFp32, runnable } from "../store/models";
import { createRunSlice, firstPrompt, isLive, letter, modelName, planDefaults, presets, prompt, samplingOf, setPrompt } from "../store/runs";
import type { RunMirror, Side } from "../store/runs";
import { rowOf, settings } from "../store/settings";
import { createStore, patch, registerView, setViewShell, status, ui, useStore } from "../store/store";
import { actionOf, tables } from "../store/tables";
import type { Column, Describe, Model } from "../types/common";
import type { Assessment, Compare, PlanSide, RunFlagResult, RunPlan, Slot } from "../types/run";
import "../styles/views-run.css";

// ---- the view's own state: the slots, what they resolve to, where the keyboard is ---------------

export const arenaRun = createRunSlice(VIEW.arena, modelName);

const SLOTS_KEY = "tachibana.arena.slots";

/** Where the model list is folded away, and opens as a panel (views-run.css). */
const FOLDED = "(max-width: 899px)";

interface Local {
  /** The draft: empty until the default slots have been asked for. */
  slots: Slot[];
  /** What the slots resolve to (`run_plan`); null while it is asked, or when it failed. */
  plan: RunPlan | null;
  /** The slot the slot keys act on; the slot the token table compares with. */
  focus: number;
  reference: number;
  zoom: boolean;
  /** The table the `y` key chose; null: the setting's. */
  table: "pair" | "all" | null;
  /** How far "Run anyway" was given: for the session of the arena, or until exit. */
  guard: Lasts | null;
}

function keptSlots(): Slot[] {
  try {
    const kept = JSON.parse(sessionStorage.getItem(SLOTS_KEY) ?? "[]") as unknown;
    if (!Array.isArray(kept)) return [];
    return kept.filter((s): s is Slot => !!s && typeof s === "object" && typeof (s as Slot).model === "string").map((s) => ({ model: s.model, quant: s.quant ?? null, top_k: s.top_k ?? null }));
  } catch {
    return [];
  }
}

export const arena = createStore<Local>({ slots: keptSlots(), plan: null, focus: 0, reference: 0, zoom: false, table: null, guard: null });

/** The scope the arena's calls are made in: the one its memory dialog names. */
function scope(): string | undefined {
  return tables.get()?.dialogs.memory_guard[GUARD_DIALOG.arena]?.find((c) => c.scope)?.scope;
}

function inScope(): { scope?: string } {
  const s = scope();
  return s ? { scope: s } : {};
}

function act(id: ActionId, dir: 1 | -1 = 1): void {
  const d = tables.get();
  const action = d ? actionOf(d, id, VIEW.arena) : undefined;
  if (action) void perform(action, dir);
}

function plural(n: number, word: string): string {
  return `${n} ${word}${n === 1 ? "" : "s"}`;
}

// ---- the plan: what each slot would run -----------------------------------------------------------

let planning = false;
let planAgain = false;
let asked = "";

/** Asks the core what the slots resolve to, when the slots, the strip's defaults or the
    models changed since it was last asked. One call at a time, and once more after. */
function replan(): void {
  // (the scope the plan is asked in is the tables' own word for it)
  if (!tables.get()) return;
  const { slots } = arena.get();
  const defaults = planDefaults(settings.get());
  const key = JSON.stringify([slots, defaults, models.get().list.map((m) => m.id)]);
  if (key === asked) return;
  if (planning) {
    planAgain = true;
    return;
  }
  planning = true;
  asked = key;
  // (no slots yet: the core gives the default ones, by the setting "Slots when the arena opens")
  const start = rowOf(settings.get(), SETTING.arena_start_slots)?.value === "last-used" ? ("last-used" as const) : ("first-two" as const);
  call(OP.run_plan, slots.length ? { slots, defaults } : { start, defaults }, inScope())
    .then((plan) => {
      if (!Array.isArray(plan.sides)) return;
      const now = arena.get();
      const resolved = now.slots.length === 0 && Array.isArray(plan.slots) ? plan.slots.map((s) => ({ model: s.model, quant: s.quant ?? null, top_k: s.top_k ?? null })) : now.slots;
      if (now.slots.length === 0 && resolved.length) keepSlots(resolved, false);
      patch(arena, { plan, slots: resolved });
    })
    .catch((e: unknown) => {
      patch(arena, { plan: null });
      status(`failed: ${errorText(e)}`, "error");
    })
    .finally(() => {
      planning = false;
      if (planAgain) {
        planAgain = false;
        replan();
      }
    });
}

function keepSlots(slots: Slot[], remember = true): void {
  try {
    sessionStorage.setItem(SLOTS_KEY, JSON.stringify(slots));
  } catch {
    // a browser without storage starts on the default slots after a reload
  }
  // what the app remembers between runs; written only when the setting asks for it
  if (remember) call(OP.settings_set, { state: { arena_slots: slots.map((s) => s.model) } }).catch(() => undefined);
}

/** A slot edit: what the panes show is of other slots now, so a run is closed and its
    panes are blanked, as in the terminal. Then the plan is asked again. */
function edit(slots: Slot[], more: Partial<Local> = {}): void {
  const now = arena.get();
  const n = Math.max(1, slots.length);
  if (arenaRun.store.get().id || isLive(arenaRun.store.get())) void arenaRun.close();
  patch(arena, { slots, focus: Math.min(more.focus ?? now.focus, n - 1), reference: Math.min(more.reference ?? now.reference, n - 1), ...(more.zoom === undefined ? {} : { zoom: more.zoom }) });
  keepSlots(slots);
  replan();
}

/** The status line after an edit whose result only the plan knows (a slot's variant). */
function sayPlanned(slot: number, say: (side: PlanSide) => string): void {
  let stop: () => void = () => undefined;
  const look = () => {
    const side = arena.get().plan?.sides?.[slot];
    if (planning || planAgain || !side) return;
    stop();
    status(say(side));
  };
  stop = arena.subscribe(look);
  look();
}

function highlighted(): Model | undefined {
  const model = currentModel();
  if (!model) status("Pick a model first.");
  else if (!runnable(model)) status(`${model.id} is unsupported`);
  else return model;
  return undefined;
}

function add(model: Model | undefined = highlighted()): void {
  if (!model) return;
  const slots = [...arena.get().slots, { model: model.id, quant: null, top_k: null }];
  edit(slots, { focus: slots.length - 1 });
  status(`arena slot ${letter(slots.length - 1)} = ${model.id} (${plural(slots.length, "slot")})`);
  focusSlotPane(slots.length - 1);
}

function put(at: number): void {
  const model = highlighted();
  if (!model) return;
  const slots = [...arena.get().slots];
  if (at >= slots.length) return add(model);
  slots[at] = { model: model.id, quant: null, top_k: null };
  edit(slots);
  leavePick("(max-width: 699px)");
  status(`arena ${letter(at)} = ${model.id}`);
}

function remove(at: number): void {
  const { slots, focus, reference } = arena.get();
  const gone = slots[at];
  if (slots.length <= 1 || !gone) return status("the arena keeps at least one slot");
  const left = slots.filter((_, i) => i !== at);
  const back = (i: number) => (i > at || i >= left.length ? Math.max(0, i - 1) : i);
  edit(left, { focus: back(focus), reference: back(reference) });
  status(`removed slot ${letter(at)} (${gone.model}); ${left.length} left`);
}

function move(at: number, by: 1 | -1): void {
  const { slots, reference } = arena.get();
  const to = at + by;
  const a = slots[at];
  const b = slots[to];
  if (!a || !b) return;
  const next = [...slots];
  next[at] = b;
  next[to] = a;
  edit(next, { focus: to, reference: reference === at ? to : reference === to ? at : reference });
  status(`slot moved to ${letter(to)}`);
}

/** `Q`: the focused slot's own precision: auto, or any precision supported by that model. */
function cyclePrecision(by: 1 | -1): void {
  const { slots, focus } = arena.get();
  const slot = slots[focus];
  if (!slot) return;
  const model = models.get().list.find((m) => m.id === slot.model);
  const fp32Ok = modelSupportsFp32(model);
  const all: Slot["quant"][] = fp32Ok ? [null, "fp32", "n64"] : [null, "n64"];
  const quant = all[(all.indexOf(slot.quant) + by + all.length) % all.length] ?? null;
  edit(slots.map((s, i) => (i === focus ? { ...s, quant } : s)));
  if (!fp32Ok) {
    sayPlanned(focus, (side) => `slot ${letter(focus)} quant: ${side.variant.label} (QAT-only checkpoint — pair with an FP32 model to compare)`);
  } else {
    sayPlanned(focus, (side) => `slot ${letter(focus)} quant: ${quant === null ? "auto (follows q)" : side.variant.label}`);
  }
}

/** `K`: the focused slot's own MoE top-k: auto, then 1 to the model's number of experts. */
function cycleTopK(by: 1 | -1): void {
  const { slots, focus } = arena.get();
  const slot = slots[focus];
  if (!slot) return;
  const model = models.get().list.find((m) => m.id === slot.model);
  if (!model?.is_moe) return status(`slot ${letter(focus)}: not a MoE, no top-k`);
  const all: (number | null)[] = [null, ...Array.from({ length: model.n_experts }, (_, i) => i + 1)];
  const top_k = all[(Math.max(0, all.indexOf(slot.top_k)) + by + all.length) % all.length] ?? null;
  edit(slots.map((s, i) => (i === focus ? { ...s, top_k } : s)));
  status(`slot ${letter(focus)} top-k: ${top_k === null ? "auto (follows k)" : top_k}`);
}

function slotPane(i: number): HTMLElement | null {
  return document.querySelector<HTMLElement>(`.slot[data-slot="${i}"]`);
}

function focusSlotPane(i: number): void {
  // (after the panes were drawn again for the new slots)
  setTimeout(() => slotPane(i)?.focus(), 0);
}

/** Gives the keyboard back to the panes when it is in the model list and the window is as
    narrow as `query`: the list is open only while the keyboard is in it. */
function leavePick(query: string): boolean {
  if (!document.activeElement?.closest(".col.pick") || !mediaMatches(query)) return false;
  focusSlotPane(arena.get().focus);
  return true;
}

/** `← →`, `,` `.`: the slot the slot keys act on, round the slots. */
function focusBy(by: 1 | -1): void {
  const { slots, focus } = arena.get();
  const n = Math.max(1, slots.length);
  const to = (focus + by + n) % n;
  const inPanes = !!document.activeElement?.closest(".slot, .slotbar");
  patch(arena, { focus: to });
  // the keyboard follows the slot when it is among the panes (zoomed, the pane that had
  // it is no longer drawn)
  if (inPanes) focusSlotPane(to);
}

// ---- the token table --------------------------------------------------------------------------------

/** Whether the table shows a row per slot rather than one pair, token by token. */
function showsAll(l: Local, n: number): boolean {
  if (n < 2) return true;
  if (l.table) return l.table === "all";
  const set = rowOf(settings.get(), SETTING.arena_table)?.value;
  return set === "all" || (set !== "pair" && n > 2);
}

/** The pair the table compares: the reference, and the focused slot or its neighbour. */
function pairOf(l: Local, n: number): [number, number] {
  const count = Math.max(1, n);
  const a = Math.min(l.reference, count - 1);
  return [a, l.focus !== a ? Math.min(l.focus, count - 1) : (a + 1) % count];
}

function readCompare(): void {
  const run = arenaRun.store.get();
  if (!run.id || run.sides.length === 0 || !run.sides.some((s) => s.items.length > 0)) return;
  const [a, b] = pairOf(arena.get(), run.sides.length);
  arenaRun.readCompare(a, b);
}

// ---- running ---------------------------------------------------------------------------------------

const NEEDS = "every slot needs a runnable model (+ adds, - removes)";

function sidesOf(plan: RunPlan | null): PlanSide[] | null {
  if (!plan || !Array.isArray(plan.sides) || plan.sides.length === 0 || (plan.problems?.length ?? 0) > 0) return null;
  return plan.sides;
}

async function startRun(): Promise<void> {
  const { slots, guard } = arena.get();
  let plan: RunPlan;
  try {
    // asked now, not taken from the last edit: what the memory guard and the ask-first
    // budget say changes with what is loaded
    plan = await call(OP.run_plan, { slots, defaults: planDefaults(settings.get()) }, inScope());
  } catch (e) {
    return status(`failed: ${errorText(e)}`, "error");
  }
  if (slots.length === 0 || !sidesOf(plan)) return status(plan.problems?.[0]?.message ?? NEEDS, "warn");
  patch(arena, { plan });
  if (!guard) {
    const ask = plan.ask_first;
    if (ask?.exceeded) {
      status(`not started: these slots would load about ${gib(ask.estimate_bytes)} and the limit is ${gib(ask.limit_bytes)}`, "warn");
      return guardDialog(
        plan,
        `These slots would load about ${gib(ask.estimate_bytes)} of weights: twice model.safetensors for each model not yet loaded, the FP32 copy plus the dequantized N64 copy. The limit is ${gib(ask.limit_bytes)}. Loading past what the machine has free pushes it into swap.`,
        ask.models.map((m) => ({ name: m.model_id, bytes: m.bytes })),
      );
    }
    // the governor, asked before anything is loaded
    if (plan.preflight?.verdict === "refuse") return refused(plan, plan.preflight.assessment);
  }
  await launch(plan, false);
}

function refused(plan: RunPlan, assessment: Assessment): void {
  status("not started: refused by the memory guard", "warn");
  guardDialog(plan, assessment.message ?? "The memory guard refused this run.", refusalItems(assessment, "this run"));
}

function guardDialog(plan: RunPlan, text: string, items: { name: string; bytes: number }[]): void {
  askMemoryGuard({
    kind: GUARD_DIALOG.arena,
    lead: "This run was not started.",
    text,
    items,
    retry: (force, lasts) => {
      if (lasts !== "run") patch(arena, { guard: lasts });
      void launch(plan, force);
    },
    cancelled: "run cancelled: nothing was loaded",
    place: "until you leave the arena",
  });
}

async function launch(plan: RunPlan, force: boolean): Promise<void> {
  const sides = sidesOf(plan);
  if (!sides || !Array.isArray(plan.run_sides)) return status(NEEDS, "warn");
  // (what the run writes is what there is to look at: the panes have the room)
  leavePick(FOLDED);
  try {
    // (as the loads of the view always were: past the check after "this session" and "until exit")
    await arenaRun.start({ sides: plan.run_sides, plan: sides, prompt: prompt.get(), ...samplingOf(settings.get()), force: force || arena.get().guard !== null, ...inScope() });
  } catch (e) {
    const refusal = refusalOf(e);
    if (refusal) refused(plan, refusal);
    else if (!(isBusError(e) && e.kind === "cancelled")) status(`failed: ${errorText(e)}`, "error");
  }
}

function stop(): void {
  arenaRun.stop().catch((e: unknown) => status(`failed: ${errorText(e)}`, "error"));
}

/** Leaving the arena ends a "this session" memory override of the scope its calls are made in. */
function leave(): void {
  if (arena.get().guard !== "session") return;
  patch(arena, { guard: null });
  call(OP.resources_policy, { scope: "session", policy: "clear" }, inScope()).catch(() => undefined);
}

// ---- what the shell is told, and what it acts through ------------------------------------------

let lastPhase = "idle";

function report(): void {
  const run = arenaRun.store.get();
  const l = arena.get();
  const live = isLive(run);
  const shown = run.sides.reduce((n, s) => n + s.generated, 0);
  const n = l.slots.length;
  const all = showsAll(l, n);
  const [a, b] = pairOf(l, n);
  setViewShell(VIEW.arena, {
    running: live,
    inspect: true,
    two: n === 2,
    canRun: n > 0,
    moe: l.slots.some((s) => models.get().list.find((m) => m.id === s.model)?.is_moe === true),
    info: live ? "running" : plural(n, "slot"),
    readout: live ? `${shown} tokens in ${plural(run.sides.length, "slot")}${run.pace ? "   target-paced" : ""}` : "",
    values: { [VALUE.arena_zoom]: l.zoom ? "on" : "off", [VALUE.arena_table]: all ? "all slots" : `pair ${letter(a)}/${letter(b)}` },
  });
  if (run.progress && run.phase === "starting") status(run.progress);
  if (run.phase !== lastPhase) {
    const before = lastPhase;
    lastPhase = run.phase;
    if (run.phase === "starting") status(`running ${plural(run.sides.length, "slot")}`);
    if (run.phase === "running" && before === "starting") status(`generating${run.seed === null ? "" : ` on seed ${run.seed}`}`);
    if (run.phase === "finished") status("arena run finished");
    if (run.phase === "stopped") status("stopped: what was generated is kept");
    if (run.phase === "failed") status(`failed: ${run.error || "the run failed"}`, "error");
  }
  readCompare();
}

function onResult(op: OpName, result: unknown): void {
  if (op === OP.run_close) {
    arenaRun.closed();
    setTimeout(() => status("output cleared"), 0);
  }
  if (op === OP.run_flag) {
    void arenaRun.sync();
    const receipt = (result as RunFlagResult).report;
    const winner = letter(arena.get().focus);
    if (receipt?.ledger) setTimeout(() => status(`winner ${winner} → ${receipt.ledger} (${receipt.records} flag${receipt.records === 1 ? "" : "s"})`), 0);
  }
  if (op === OP.settings_set && isLive(arenaRun.store.get())) retune(SETTING.tui_pace, rowOf(settings.get(), SETTING.tui_pace)?.value);
}

/** The pace changed under a run that is going: what follows is shown at the new rate. (A
    change of precision is of the next run: only a run of one side is re-primed.) */
function retune(key: string, value: unknown): void {
  const run = arenaRun.store.get();
  if (key !== SETTING.tui_pace || run.phase !== "running" || !run.id) return;
  call(OP.run_retune, { run_id: run.id, pace: value === true }).catch((e: unknown) => status(`failed: ${errorText(e)}`, "error"));
}

function tableBox(): HTMLElement | null {
  return document.querySelector<HTMLElement>(".cmp-scroll");
}

function onKey(key: string): boolean {
  const pane = ui.get().pane;
  const l = arena.get();
  switch (key) {
    case "c":
      return (setView(VIEW.chat), true);
    case "e":
      return (setView(VIEW.eval), true);
    case "=":
      return (add(), true);
    case "Del":
    case "Backspace":
      return (remove(l.focus), true);
    case ",":
    case "Left":
      return (focusBy(-1), true);
    case ".":
    case "Right":
      return (focusBy(1), true);
    case "Esc":
      // below 900 px the models are a panel: Esc gives the keyboard back to the panes
      return !isLive(arenaRun.store.get()) && leavePick(FOLDED);
    default:
      break;
  }
  if (pane === PANE.table && ["Up", "Down", "PgUp", "PgDn", "Home", "End"].includes(key)) return scrollByKey(tableBox(), key);
  if (["PgUp", "PgDn", "Home", "End"].includes(key) || (pane === PANE.output && (key === "Up" || key === "Down"))) return scrollByKey(slotPane(l.focus)?.querySelector<HTMLElement>(".scroll") ?? null, key);
  return false;
}

let entered = false;

function enter(): void {
  replan();
  if (entered) return;
  entered = true;
  void arenaRun.restore();
  firstPrompt();
}

/** Back to a view that has shown nothing (tests). */
export function resetArena(): void {
  entered = false;
  lastPhase = "idle";
  asked = "";
  planAgain = false;
  arenaRun.reset();
  try {
    sessionStorage.removeItem(SLOTS_KEY);
  } catch {
    // nothing was kept
  }
  arena.set({ slots: [], plan: null, focus: 0, reference: 0, zoom: false, table: null, guard: null });
}

arenaRun.follow();
arenaRun.store.subscribe(report);
arena.subscribe(report);
models.subscribe(() => {
  report();
  if (entered) replan();
});
settings.subscribe(() => {
  report();
  if (entered) replan();
});
registerView(VIEW.arena, {
  run: () => void startRun(),
  stop,
  fill: () => ({ run: arenaRun.store.get().id || undefined, side: arena.get().focus, text: prompt.get() }),
  locals: {
    [LOCAL.arena_slot_a]: () => put(0),
    [LOCAL.arena_slot_b]: () => put(1),
    [LOCAL.arena_slot_add]: () => add(),
    [LOCAL.model_arena]: () => add(),
    [LOCAL.arena_slot_remove]: () => remove(arena.get().focus),
    [LOCAL.arena_slot_left]: () => move(arena.get().focus, -1),
    [LOCAL.arena_slot_right]: () => move(arena.get().focus, 1),
    [LOCAL.arena_slot_precision]: (dir) => cyclePrecision(dir),
    [LOCAL.arena_slot_top_k]: (dir) => cycleTopK(dir),
    [LOCAL.arena_slot_reference]: () => {
      const { focus } = arena.get();
      patch(arena, { reference: focus });
      status(`token compare reference: slot ${letter(focus)}`);
    },
    [LOCAL.arena_zoom]: () => {
      const l = arena.get();
      const inPanes = !!document.activeElement?.closest(".slot, .slotbar");
      patch(arena, { zoom: !l.zoom });
      if (inPanes) focusSlotPane(l.focus);
      status(l.zoom ? "every slot again" : `slot ${letter(l.focus)} fills the grid: Z again shows every slot`);
    },
    [LOCAL.arena_table]: () => {
      const l = arena.get();
      const n = l.slots.length;
      if (n < 2) return status("One slot has no pair: the table shows all slots.");
      const all = !showsAll(l, n);
      patch(arena, { table: all ? "all" : "pair" });
      const [a, b] = pairOf(l, n);
      status(all ? "token table: one row of figures per slot" : `token table: the pair ${letter(a)}/${letter(b)}, token by token`);
    },
  },
  onSetting: retune,
  onResult,
  onKey,
  onEnter: enter,
  onLeave: leave,
});

// ---- the panes ---------------------------------------------------------------------------------------

function variantClass(quant: string | undefined): string {
  return quant === "fp32" ? "fp32" : "n64";
}

interface SlotPaneProps {
  index: number;
  count: number;
  /** What the slot would run (the plan), and what it ran or runs (the run's side). */
  planned: PlanSide | undefined;
  side: Side | undefined;
  run: RunMirror;
  current: boolean;
  reference: boolean;
  first: boolean;
  heat: readonly number[];
}

function SlotPane({ index, count, planned, side, run, current, reference, first, heat }: SlotPaneProps) {
  const L = letter(index);
  const live = isLive(run);
  // the chip says what the slot would run; once it has run, what it ran
  const variant = side?.variant ?? planned?.variant;
  const name = side?.name ?? planned?.display_name ?? "";
  const label = variant?.label ?? "";
  const empty = !side || (run.phase === "idle" && side.count === 0);
  return (
    <section
      className="pane slot"
      tabIndex={0}
      data-pane={PANE.output}
      data-slot={index}
      data-current={String(current)}
      data-first={first ? "" : undefined}
      aria-label={`Slot ${L}`}
      data-tip={tip.text(`Slot ${L}`, "What this slot's model wrote after the prompt. Left and Right go to the other slots; the slot keys act on the one that has the keyboard.")}
      onFocus={() => {
        if (arena.get().focus !== index) patch(arena, { focus: index });
      }}
      onDoubleClick={() => act(ACTION.arena_zoom)}
    >
      <Title
        name={L}
        meta={
          <>
            <span className="cut">{name}</span>
            {planned?.own && !side ? <b className={`${variantClass(variant?.quant)} variant`}>{label}</b> : <span className={`${variantClass(variant?.quant)} variant`}>{label}</span>}
            {reference && count > 1 ? <span className="faint">reference</span> : null}
          </>
        }
      />
      <Output prefix={side?.prefix ?? []} prompt={run.prompt} items={side?.items ?? []} count={side?.count ?? 0} heat={heat} streaming={live && !!side && !side.done} empty={empty} placeholder={name ? `${name} at ${label} runs here.` : "No model in this slot."} />
      <div className="slot-foot">
        {side && side.generated > 0 && side.macTps !== null ? (
          <span>
            <b>{side.macTps.toFixed(0)}</b> tok/s<span className="long"> Host</span>
          </span>
        ) : null}
        {side && side.generated > 0 ? (
          <span>
            <b>{side.pending > 0 ? `${side.generated}/${side.generated + side.pending}` : side.generated}</b>
            <span className={side.pending > 0 ? "long" : undefined}> tok</span>
          </span>
        ) : null}
        <TextButton
          className="small"
          on={side?.flagged === "winner"}
          tip={tip.action(ACTION.flags_good)}
          onPress={() => {
            patch(arena, { focus: index });
            act(ACTION.flags_good);
          }}
        >
          {side?.flagged === "winner" ? "✓ winner" : "winner"}
        </TextButton>
        <span className="spacer" />
        <TextButton className="small mono" label={`Move slot ${L} left`} tip={tip.action(ACTION.arena_slot_left)} disabled={index === 0} onPress={() => move(index, -1)}>
          ◂
        </TextButton>
        <TextButton className="small mono" label={`Move slot ${L} right`} tip={tip.action(ACTION.arena_slot_right)} disabled={index === count - 1} onPress={() => move(index, 1)}>
          ▸
        </TextButton>
        <TextButton className="small mono" label={`Remove slot ${L}`} tip={tip.action(ACTION.arena_slot_remove)} disabled={count < 2} onPress={() => remove(index)}>
          ×
        </TextButton>
      </div>
    </section>
  );
}

function fixed(n: number | null | undefined, digits: number | undefined, sign = false): string {
  if (typeof n !== "number") return "-";
  const text = n.toFixed(digits ?? 0);
  return sign && n >= 0 ? `+${text}` : text;
}

function columnOf(columns: Column[], id: string): Column | undefined {
  return columns.find((c) => c.id === id);
}

/** One pair, token by token: `#`, then token, log-p and H for each side, then the difference. */
function pairTable(d: Describe, cmp: Compare): { columns: TableColumn[]; rows: TableRow[] } {
  const defs = d.columns.arena_pair;
  const head = (id: string) => columnOf(defs, id)?.label ?? id;
  const digits = (id: string) => columnOf(defs, id)?.digits;
  const { a, b } = cmp.pair;
  const columns: TableColumn[] = [
    { key: "index", label: head("index"), num: true },
    { key: "a", label: `${letter(a)} ${head("token")}` },
    { key: "a-logprob", label: head("logprob"), num: true },
    { key: "a-entropy", label: head("entropy"), num: true },
    { key: "b", label: `${letter(b)} ${head("token")}`, edge: true },
    { key: "b-logprob", label: head("logprob"), num: true },
    { key: "b-entropy", label: head("entropy"), num: true },
    { key: "delta", label: `${letter(b)} - ${letter(a)}`, num: true, edge: true },
  ];
  const side = (t: Compare["pair"]["rows"][number]["a"]) =>
    t
      ? [
          <span key="t" className={t.special ? "mono tok special" : "mono tok"}>
            {pieceMarks(t.piece, d.tokens)}
          </span>,
          <span key="l" className={heatClass(t.logprob, d.tokens.heat) || undefined}>
            {fixed(t.logprob, digits("logprob"))}
          </span>,
          fixed(t.entropy, digits("entropy")),
        ]
      : ["", "", ""];
  const rows = cmp.pair.rows.map((r) => ({ key: String(r.index), cells: [String(r.index), ...side(r.a), ...side(r.b), typeof r.delta === "number" ? fixed(r.delta, digits("delta"), true) : ""] }));
  return { columns, rows };
}

/** A row of figures per slot, and how far every two agree. */
function allTable(d: Describe, cmp: Compare, run: RunMirror, reference: number): { columns: TableColumn[]; rows: TableRow[] } {
  const defs = d.columns.arena_summary;
  const digits = (id: string) => columnOf(defs, id)?.digits;
  const n = run.sides.length;
  const columns: TableColumn[] = [
    ...defs.map((c) => ({ key: c.id, label: c.label, num: !["side", "variant", "model_id"].includes(c.id) })),
    ...run.sides.map((_, j) => ({ key: `same-${j}`, label: `= ${letter(j)}`, num: true, edge: j === 0 })),
  ];
  const rows = cmp.summary.slice(0, n).map((r, i) => {
    const side = run.sides[i];
    const figure: Record<string, ReactNode> = {
      side: <span className="mono">{`${letter(r.side)}${i === reference && n > 1 ? "  ref" : ""}`}</span>,
      variant: <span className={variantClass(side?.variant?.quant)}>{side?.variant?.label ?? ""}</span>,
      model_id: side?.name ?? "",
      n: String(r.n),
      mean_logprob: <span className={typeof r.mean_logprob === "number" && r.n > 0 ? heatClass(r.mean_logprob, d.tokens.heat) || undefined : undefined}>{r.n > 0 ? fixed(r.mean_logprob, digits("mean_logprob")) : "-"}</span>,
      ppl: r.n > 0 ? fixed(r.ppl, digits("ppl")) : "-",
      mean_entropy: r.n > 0 ? fixed(r.mean_entropy, digits("mean_entropy")) : "-",
      // (the speed here is the pane's own figure, as in the terminal)
      mac_tps: fixed(side?.macTps ?? r.mac_tps, digits("mac_tps")),
      n64_tps: <span className="n64">{fixed(r.n64_tps, digits("n64_tps"))}</span>,
      differs_at: typeof r.differs_at === "number" ? `#${r.differs_at}` : "-",
    };
    const same = run.sides.map((_, j) => {
      const share = cmp.agreement[i]?.[j];
      return typeof share === "number" ? <span className={i === j ? "muted" : undefined}>{`${(share * 100).toFixed(0)}%`}</span> : "-";
    });
    return { key: String(r.side), cells: [...defs.map((c) => figure[c.id] ?? ""), ...same] };
  });
  return { columns, rows };
}

function ComparePane({ wide }: { wide: boolean }) {
  const l = useStore(arena);
  const run = useStore(arenaRun.store);
  const cmp = useStore(arenaRun.compare);
  const d = useStore(tables);
  const box = useRef<HTMLDivElement>(null);
  const [view, setView_] = useState({ first: 0, last: 0 });
  const n = l.slots.length;
  const all = showsAll(l, n);
  const [a, b] = pairOf(l, n);
  const figures = cmp.figures;
  const any = run.sides.some((s) => s.count > 0);
  const rows = figures?.pair.rows.length ?? 0;

  // which rows of the pair are in view: for the line under the table
  const measure = () => {
    const el = box.current;
    const row = el?.querySelector<HTMLElement>("tbody tr");
    const head = el?.querySelector<HTMLElement>("thead");
    if (!el || !row || !row.offsetHeight) return;
    const first = Math.min(Math.max(0, rows - 1), Math.round(el.scrollTop / row.offsetHeight));
    const last = Math.min(Math.max(0, rows - 1), first + Math.max(1, Math.floor((el.clientHeight - (head?.offsetHeight ?? 0)) / row.offsetHeight)) - 1);
    setView_((v) => (v.first === first && v.last === last ? v : { first, last }));
  };
  useEffect(() => {
    // while a run streams the pair table follows its last row
    const el = box.current;
    if (el && !all && isLive(run)) el.scrollTop = el.scrollHeight;
    measure();
  });

  const buttons = (
    <>
      <TextButton pressed={!all} disabled={n < 2} tip={tip.action(ACTION.arena_table)} onPress={() => patch(arena, { table: "pair" })}>
        {n > 1 ? `pair ${letter(a)}/${letter(b)}` : "pair"}
      </TextButton>
      <TextButton pressed={all} tip={tip.action(ACTION.arena_table)} onPress={() => patch(arena, { table: "all" })}>
        all slots
      </TextButton>
    </>
  );
  const table = d && figures && any ? (all ? allTable(d, figures, run, l.reference) : pairTable(d, figures)) : null;
  return (
    <Pane id={PANE.table} className="cmp-pane" label="Token compare" tip={tip.text("Token compare", "The slots token by token, in nats: log-probability, entropy H, and the difference between two slots. y switches between one pair and a row per slot.")}>
      {wide ? <Title name="Token compare" meta="in nats" actions={buttons} /> : <Ruled name="Token compare" meta="in nats" tail={buttons} className="has-actions" />}
      <div ref={box} className="scroll cmp-scroll" onScroll={measure}>
        {table ? <Table label="Token compare" className="cmp" columns={table.columns} rows={table.rows} /> : <p className="empty">{any ? "Reading the comparison." : "Run all to compare the slots token by token."}</p>}
      </div>
      <div className="statsrow">
        {!table || !figures ? null : all ? (
          <>
            <span>% same token as the slot of the column</span>
            <span>
              differs at: first difference from <b>{letter(0)}</b>
            </span>
          </>
        ) : (
          <>
            <span>
              same token <b>{figures.pair.same_tokens}</b> of <b>{figures.pair.common}</b>
            </span>
            {typeof figures.pair.first_difference === "number" ? (
              <span>
                first difference at <b>#{figures.pair.first_difference}</b>
              </span>
            ) : figures.pair.common > 0 ? (
              <span>identical so far</span>
            ) : null}
            {rows > 0 ? (
              <span>
                rows <b>{view.first}</b> to <b>{view.last}</b> of <b>{rows}</b>
              </span>
            ) : null}
          </>
        )}
      </div>
    </Pane>
  );
}

export function Arena() {
  const l = useStore(arena);
  const run = useStore(arenaRun.store);
  const text = useStore(prompt);
  const list = useStore(presets);
  const d = useStore(tables);
  const wide = useMedia("(min-width: 1440px)");

  const n = l.slots.length;
  const waiting = useRef<HTMLElement>(null);
  const waited = useRef(false);

  useEffect(() => {
    enter();
    report();
  }, []);

  // The pane that stands for the slots until they are known has the keyboard first, and hands
  // it to its slot. (Without it the first pane is the model list, which opens over slot A.)
  useLayoutEffect(() => {
    if (n === 0) {
      const el = waiting.current;
      const note = () => {
        waited.current = document.activeElement === el;
      };
      note();
      document.addEventListener("focusin", note);
      return () => document.removeEventListener("focusin", note);
    }
    if (waited.current) slotPane(arena.get().focus)?.focus();
    waited.current = false;
    return undefined;
  }, [n]);

  const preset = list.find((p) => p.text === text);
  const heat = d?.tokens.heat ?? [];
  const marks = (m: Model) => l.slots.map((s, i) => (s.model === m.id ? letter(i) : "")).join("");
  const focus = Math.min(l.focus, Math.max(0, n - 1));

  return (
    <>
      <ModelsPanel marks={marks} onRun={(m) => add(runnable(m) ? m : undefined)} />
      <div className="col work">
        <Title
          className="only-narrow"
          name="Arena"
          meta={plural(n, "slot")}
          actions={
            <TextButton tip={tip.action(ACTION.arena_models)} onPress={() => void (leavePick(FOLDED) || focusPane(PANE.normal))}>
              models
            </TextButton>
          }
        />
        {l.zoom ? (
          <div className="slotbar">
            {l.slots.map((s, i) => (
              <TextButton
                key={i}
                pressed={i === focus}
                tip={tip.model(s.model)}
                onPress={() => {
                  patch(arena, { focus: i });
                  focusSlotPane(i);
                }}
              >
                {letter(i)}
              </TextButton>
            ))}
            <TextButton tip={tip.action(ACTION.arena_slot_add)} label="Add the highlighted model as a new slot" onPress={() => add()}>
              +
            </TextButton>
          </div>
        ) : null}
        <div className="slots" data-zoom={String(l.zoom)}>
          {n === 0 ? (
            <section ref={waiting} className="pane" tabIndex={0} data-pane={PANE.output} data-first="" aria-label="Slots">
              <p className="empty">Reading the slots.</p>
            </section>
          ) : null}
          {l.slots.map((_, i) => (
            <SlotPane key={i} index={i} count={n} planned={l.plan?.sides?.[i]} side={run.sides[i]} run={run} current={i === focus} reference={i === l.reference} first={i === focus} heat={heat} />
          ))}
        </div>
        {wide ? null : <ComparePane wide={false} />}
        <section className="pane" tabIndex={-1} data-pane={PANE.prompt} aria-label="Prompt" data-tip={tip.action(ACTION.prompt_edit)}>
          <Ruled name="Prompt" meta="raw completion" tail={preset ? `preset ${preset.id}` : "no preset"} />
          <div className="pad">
            <Field
              value={text}
              onChange={setPrompt}
              onCommit={() => {
                slotPane(focus)?.focus();
                runStop();
              }}
              label="Prompt"
              placeholder="Type a prompt"
              rows={2}
            />
          </div>
        </section>
      </div>
      <div className="col inspect">
        {wide ? <ComparePane wide /> : null}
        {wide ? <RunSettings view={VIEW.arena} ruled /> : null}
      </div>
    </>
  );
}
