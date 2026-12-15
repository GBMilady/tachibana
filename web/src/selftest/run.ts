// The run views' part of the page's self-test (the runner is `selftest/index.ts`, which
// is another package's: it imports `runSteps` and runs them in order). Each step drives
// the real page against the server it was served by: it does what a person would do (the
// view's Run, an action of the table), waits for what the core says, and reads the page.
//
// Nothing here writes a file: no flag, no export, no saved setting. The settings a step
// changes are of the session, and it puts them back.

import { perform, runStop, setView } from "../actions/effects";
import { call } from "../bus/client";
import { ACTION, OP, SETTING, VIEW } from "../gen/ids";
import type { ActionId, SettingKey, ViewId } from "../gen/ids";
import { chat, setMessage } from "../store/chat";
import { currentModel, highlight, models, modelSupportsFp32, runnable } from "../store/models";
import { isLive, isMarker, loadPresets, presets, setPrompt } from "../store/runs";
import { loadSettings } from "../store/settings";
import { ui } from "../store/store";
import { actionOf, tables } from "../store/tables";
import type { RunSlice } from "../store/runs";
import type { SettingValue } from "../types/common";
import { arena, arenaRun } from "../views/Arena";
import { playgroundRun } from "../views/Playground";

export interface SelftestStep {
  name: string;
  run: () => Promise<void>;
}

/** Waits until `ready` holds; fails with `what` when it does not within `ms`. */
async function until(ready: () => boolean, what: string, ms = 20000): Promise<void> {
  const end = Date.now() + ms;
  while (!ready()) {
    if (Date.now() > end) throw new Error(`timed out waiting for ${what}`);
    await new Promise((r) => setTimeout(r, 20));
  }
}

function check(holds: boolean, what: string): void {
  if (!holds) throw new Error(what);
}

async function show(view: ViewId): Promise<void> {
  setView(view);
  await until(() => ui.get().view === view && document.querySelector(`.body[data-view="${view}"] .pane`) !== null, `the ${view} view`);
}

function act(id: ActionId, view: ViewId, dir: 1 | -1 = 1): Promise<void> {
  const d = tables.get();
  const action = d ? actionOf(d, id, view) : undefined;
  if (!action) throw new Error(`the action table has no ${id}`);
  return perform(action, dir);
}

/** Sets values for the session (null: back to what was saved or built in). */
async function session(values: Partial<Record<SettingKey, SettingValue>>): Promise<void> {
  await call(OP.settings_set, { values, scope: "session" });
  await loadSettings();
}

const text = (selector: string) => document.querySelector(selector)?.textContent ?? "";

/** Presses the view's Run and waits until the run it started has an id: what the pane
    showed before (a run found again after a reload) is not the run that is meant. */
async function startRun(slice: RunSlice): Promise<void> {
  const before = slice.store.get().id;
  check(!isLive(slice.store.get()), "nothing runs in the view when the step begins");
  runStop();
  await until(() => slice.store.get().id !== "" && slice.store.get().id !== before, "the run to start");
}

/** What the pieces of a pane add up to. */
function pieces(items: readonly unknown[]): string {
  return (items as Parameters<typeof isMarker>[0][]).map((item) => (isMarker(item) ? ` ${item.marker} ` : item.piece)).join("");
}

async function playgroundRuns(): Promise<void> {
  await show(VIEW.playground);
  setPrompt("Signal propagation is");
  await session({ [SETTING.tui_pace]: false, [SETTING.sampling_max_tokens]: 16 });
  await startRun(playgroundRun);
  await until(() => !isLive(playgroundRun.store.get()), "the run's last `done`");
  // (tokens are handed to the page in batches, on an animation frame or a short timer: a
  // window nobody is looking at has no frames, so what is still held is handed over now)
  playgroundRun.flush();
  const run = playgroundRun.store.get();
  const side = run.sides[0];
  check(run.phase === "finished", `the run ended as ${run.phase}: ${run.error}`);
  check(!!side && side.generated > 0 && side.done !== "", "the side has tokens and a reason it stopped");
  await until(() => text(".body .output").endsWith(pieces(side?.items ?? [])), "the output to show every token it was sent");
  check(text(".body .output .prefix").includes("Signal propagation is"), "the prompt stands dimmed before the tokens");
  check(text(".statsrow").includes(`${side?.generated} tokens`), "the stats row counts the tokens");
}

async function playgroundRetunes(): Promise<void> {
  await show(VIEW.playground);
  const beforeModel = models.get().current;
  const loadedIds = new Set<string>();
  try {
    const loaded = (await call(OP.models_loaded, {})) as { models?: { model_id?: string }[] };
    for (const m of loaded?.models ?? []) {
      if (m.model_id) loadedIds.add(m.model_id);
    }
  } catch {
    // fall back to model catalog order
  }
  const candidates = models.get().list.filter((m) => runnable(m) && modelSupportsFp32(m));
  const cur = currentModel();
  const fp32Model =
    (cur && runnable(cur) && modelSupportsFp32(cur) && cur.precision?.supports_n64 !== false && (loadedIds.size === 0 || loadedIds.has(cur.id)) ? cur : undefined) ??
    candidates.find((m) => loadedIds.has(m.id) && m.precision?.supports_n64 !== false) ??
    candidates.find((m) => loadedIds.has(m.id)) ??
    (cur && runnable(cur) && modelSupportsFp32(cur) ? cur : undefined) ??
    candidates.find((m) => m.precision?.supports_n64 !== false) ??
    candidates[0];
  check(fp32Model !== undefined, "a runnable model that supports fp32");
  if (fp32Model && fp32Model.id !== beforeModel) highlight(fp32Model.id);

  // a built-in prompt (a run on a few words can end at its first token), and paced, so
  // that the run is still going when the precision changes
  await loadPresets();
  setPrompt(presets.get().find((p) => p.mode !== "chat")?.text ?? "Quantized weights store low-bit approximations so inference");
  await session({
    [SETTING.tui_pace]: true,
    [SETTING.sampling_max_tokens]: 64,
    ...(fp32Model?.precision?.supports_n64 !== false ? { [SETTING.sampling_precision]: "n64-qat" } : {}),
  });
  try {
    await startRun(playgroundRun);
    await until(() => playgroundRun.store.get().phase === "running" && (playgroundRun.store.get().sides[0]?.generated ?? 0) >= 2, "two tokens of a paced run");
    await act(ACTION.sampling_precision, VIEW.playground);
    await until(() => (playgroundRun.store.get().sides[0]?.items ?? []).some(isMarker), "the mark of the retune", 10000);
    await until(() => document.querySelector(".body .output .marker") !== null, "the mark in the output");
    check(playgroundRun.store.get().retuned, "the run says it was retuned");
    runStop();
    await until(() => !isLive(playgroundRun.store.get()), "the run to stop");
    check(playgroundRun.store.get().phase === "stopped", "a stopped run keeps what was shown");
  } finally {
    setPrompt("Signal propagation is");
    if (beforeModel && models.get().current !== beforeModel) highlight(beforeModel);
    await session({ [SETTING.tui_pace]: null, [SETTING.sampling_max_tokens]: null, [SETTING.sampling_precision]: null });
  }
}

async function markupStaysText(): Promise<void> {
  await show(VIEW.playground);
  // (written in parts: the page's own source never holds a tag that carries an address)
  const hostile = ["<im", "g s", "rc=x onerror=document.title='selftest:owned'>"].join("") + ["<scr", "ipt>document.title='selftest:owned'</scr", "ipt>"].join("");
  setPrompt(hostile);
  await session({ [SETTING.sampling_max_tokens]: 4 });
  try {
    await startRun(playgroundRun);
    await until(() => !isLive(playgroundRun.store.get()), "the run on the hostile prompt");
    await until(() => text(".body .output .prefix").length > 0, "the prompt in the output");
    check(document.querySelectorAll(".body img, .body script, .body iframe").length === 0, "markup in a prompt made an element");
    check((document.querySelector<HTMLTextAreaElement>(`.body textarea`)?.value ?? "") === hostile, "the prompt box holds the markup as typed");
    check(!document.title.includes("owned"), "markup in a prompt ran");
  } finally {
    setPrompt("Signal propagation is");
    await session({ [SETTING.sampling_max_tokens]: null });
  }
}

async function arenaRuns(): Promise<void> {
  await show(VIEW.arena);
  await until(() => arena.get().slots.length >= 1 && arena.get().plan !== null, "the arena's slots and their plan");
  setPrompt("Signal propagation is");
  await session({ [SETTING.tui_pace]: false, [SETTING.sampling_max_tokens]: 8 });
  try {
    await startRun(arenaRun);
    await until(() => !isLive(arenaRun.store.get()), "every side's last `done`");
    const run = arenaRun.store.get();
    check(run.phase === "finished", `the arena run ended as ${run.phase}: ${run.error}`);
    check(run.sides.length === arena.get().slots.length, "a pane per slot ran");
    check(document.querySelectorAll(".slot .output").length === run.sides.length, "a pane per side is drawn");
    await until(() => arenaRun.compare.get().figures !== null && document.querySelector(".cmp tbody tr") !== null, "the token table");
    const figures = arenaRun.compare.get().figures;
    const rows = document.querySelectorAll(".cmp tbody tr").length;
    check(rows === (run.sides.length < 2 || text(".cmp thead").includes("slot") ? figures?.summary.length : figures?.pair.rows.length), "the table has the rows the core sent");
  } finally {
    await session({ [SETTING.sampling_max_tokens]: null, [SETTING.tui_pace]: null });
  }
}

async function chatSends(): Promise<void> {
  await show(VIEW.chat);
  await until(() => chat.get().phase === "ready" && chat.get().state !== null, "the conversation");
  const before = chat.get().state?.turns ?? 0;
  setMessage("hello");
  runStop();
  // (the count of turns and the transcript arrive in separate answers: the reply has
  // ended when the transcript holds the turn, closed)
  const closed = () => {
    const last = chat.get().state?.transcript?.at(-1);
    return !!last && last.user === "hello" && last.stop !== null;
  };
  await until(() => (chat.get().state?.turns ?? 0) > before && !chat.get().running && closed(), "the reply to end", 60000);
  const turn = chat.get().state?.transcript?.at(-1);
  check(!!turn && turn.user === "hello" && turn.stop !== null, "the turn is in the transcript, closed");
  const said = document.querySelectorAll(".turn:last-of-type .said");
  check(said[0]?.textContent === "hello", "the message is in the transcript");
  check((said[1]?.textContent ?? "") === (turn?.visible ?? ""), "the reply shown is the core's visible reply");
  check(document.querySelector(".chat-state .meter") !== null, "the State panel has its context meter");
  // the turn is taken back: the conversation is left as it was found
  await act(ACTION.chat_undo, VIEW.chat);
  await until(() => (chat.get().state?.turns ?? 0) === before, "the turn to be taken back");
  setMessage("");
}

/** The steps of the run views, in the order the runner runs them. */
export const runSteps: SelftestStep[] = [
  { name: "playground: a run streams to its last done", run: playgroundRuns },
  { name: "playground: a precision change mid-stream leaves its mark", run: playgroundRetunes },
  { name: "playground: markup in a prompt stays text", run: markupStaysText },
  { name: "arena: every slot runs and the token table has the core's rows", run: arenaRuns },
  { name: "chat: a turn is sent, shown and taken back", run: chatSends },
];
