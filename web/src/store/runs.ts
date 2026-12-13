// A run as the page mirrors it: what the core said of it (`run_start`, `run_state`) and
// the events of its topic (`run:<run_id>`) since. Nothing is figured out here: a pane
// holds the tokens it was sent, in the order and at the time they arrived (the core
// paces), and every figure is one the core sent. On load a slice reads the runs of this
// window (`run_state {}`) and then the one it kept the id of; after a gap, and when a
// token arrives that is not the next one, it reads the run again.
//
// The playground and the arena each have a slice. The window's one stream carries every
// run of every window: a slice keeps the events of its own run id and ignores the rest.
//
// The token stream is the page's one hot path. A token is put into the mirror at once and
// the mirror is published once per animation frame; everything else (the run began, a
// side is done, the run ended) is published at once.

import { call, cancel, nextCallId } from "../bus/client";
import { isBusError } from "../bus/errors";
import { listen, listenGap } from "../bus/events";
import { OP, SETTING } from "../gen/ids";
import type { ViewId } from "../gen/ids";
import type { SettingsGet } from "../types/common";
import { TOPIC, topicId } from "../types/events";
import type { BusEvent, Loading, PieceOfPrefix, RunDone, RunFlag, RunMarker, RunPrimed, RunStateEvent, RunToken } from "../types/events";
import type { Compare, PlanSide, Prompt, RunFlagMark, RunItem, RunList, RunSideArg, RunSideState, RunState, RunTokenState, Variant } from "../types/run";
import { models } from "./models";
import { rowOf } from "./settings";
import { createStore } from "./store";
import type { Store } from "./store";

export type Phase = "idle" | "starting" | "running" | "finished" | "stopped" | "failed";

/** One side of a run: a pane. `items` only ever grows while the run goes on (a token or
    the mark of a retune is appended), so a part of it that was drawn stays as drawn;
    `count` is how many of them are published. */
export interface Side {
  side: number;
  modelId: string;
  name: string;
  variant: Variant | null;
  prefix: PieceOfPrefix[];
  items: RunItem[];
  count: number;
  /** Tokens shown, the marks of retunes not counted: the `index` of the next token. */
  generated: number;
  /** Tokens sampled and not shown yet (a paced run). */
  pending: number;
  macTps: number | null;
  n64Tps: number | null;
  prime: { prompt_tokens: number; dropped: number; ms?: number } | null;
  /** Why the side stopped; empty while it runs. */
  done: string;
  flagged: string;
  /** Whether something arrived since the run was last read: tells a late copy of a mark
      that the read already held from a new one. */
  fresh: boolean;
}

export interface RunMirror {
  /** The run's id; empty when the view shows no run. */
  id: string;
  phase: Phase;
  seed: number | null;
  prompt: string;
  maxTokens: number | null;
  pace: boolean;
  retuned: boolean;
  sides: Side[];
  flags: RunFlagMark[];
  error: string;
  /** What the status line should say of a start that is still loading (`loading <id>`). */
  progress: string;
}

export const NO_RUN: RunMirror = { id: "", phase: "idle", seed: null, prompt: "", maxTokens: null, pace: false, retuned: false, sides: [], flags: [], error: "", progress: "" };

export function isLive(m: RunMirror): boolean {
  return m.phase === "starting" || m.phase === "running";
}

export function isMarker(item: RunItem): item is { marker: string } {
  return "marker" in item;
}

function lastMarker(items: RunItem[]): string | undefined {
  for (let i = items.length - 1; i >= 0; i--) {
    const item = items[i];
    if (item && isMarker(item)) return item.marker;
  }
  return undefined;
}

function emptySide(side: number, modelId: string, name: string, variant: Variant | null, n64Tps: number | null): Side {
  return { side, modelId, name, variant, prefix: [], items: [], count: 0, generated: 0, pending: 0, macTps: null, n64Tps, prime: null, done: "", flagged: "", fresh: false };
}

function sideOfState(s: RunSideState, name: string): Side {
  const items = s.tokens ? [...s.tokens] : [];
  return {
    side: s.side,
    modelId: s.model_id,
    name,
    variant: s.variant ?? null,
    prefix: s.prefix ?? [],
    items,
    count: items.length,
    generated: s.generated ?? items.filter((i) => !isMarker(i)).length,
    pending: s.pending ?? 0,
    macTps: s.mac_tps ?? null,
    n64Tps: s.n64_tps ?? null,
    prime: s.prime ?? null,
    done: s.stop_reason ?? "",
    flagged: s.flagged ?? "",
    fresh: false,
  };
}

/** The mirror a state of the run describes (`run_state`, `run_stop`). `names` are the
    panes' titles, which a run does not carry (its sides name models by id). */
export function mirrorOfState(state: RunState, names: (modelId: string, side: number) => string): RunMirror {
  return {
    id: state.run_id,
    phase: state.state,
    seed: state.seed ?? null,
    prompt: state.prompt ?? "",
    maxTokens: state.params?.max_tokens ?? null,
    pace: state.params?.pace === true,
    retuned: state.retuned === true,
    sides: (state.sides ?? []).map((s) => sideOfState(s, names(s.model_id, s.side))),
    flags: state.flags ?? [],
    error: state.error ?? "",
    progress: "",
  };
}

/** What an event of a run does to its mirror. The mirror is changed in place (the token
    path must not copy what a pane holds); `publish` says whether it must be shown at once
    or may wait for the frame, `reread` that the run has to be read again. */
export function applyRunEvent(m: RunMirror, event: BusEvent): { changed: boolean; now: boolean; reread: boolean } {
  const none = { changed: false, now: false, reread: false };
  const sideOf = (n: unknown) => m.sides[typeof n === "number" ? n : 0];
  switch (event.kind) {
    case "primed": {
      const d = event.data as unknown as RunPrimed;
      const s = sideOf(d.side);
      if (!s) return none;
      s.prefix = d.prefix ?? [];
      s.prime = { prompt_tokens: d.prompt_tokens, dropped: d.dropped, ...(d.seconds === undefined ? {} : { ms: d.seconds * 1e3 }) };
      return { changed: true, now: true, reread: false };
    }
    case "token": {
      const d = event.data as unknown as RunToken;
      const s = sideOf(d.side);
      if (!s) return none;
      // `index` counts the side's tokens from the start of the run: one that the last
      // read already held is a late copy, one further on means something was missed
      if (d.index < s.generated) return none;
      if (d.index > s.generated) return { changed: false, now: false, reread: true };
      const token: RunTokenState = { id: d.id, piece: d.piece, special: d.special, logprob: d.logprob, entropy: d.entropy, rank: d.rank };
      s.items.push(token);
      s.generated += 1;
      s.fresh = true;
      if (typeof d.mac_tps === "number") s.macTps = d.mac_tps;
      return { changed: true, now: false, reread: false };
    }
    case "marker": {
      const d = event.data as unknown as RunMarker;
      const s = sideOf(d.side);
      if (!s) return none;
      // (a late copy of a mark the last read already held)
      if (!s.fresh && lastMarker(s.items) === d.text) return none;
      // the core has dropped what it had not shown: nothing of it was ever sent
      s.items.push({ marker: d.text });
      s.fresh = true;
      if (d.variant && typeof d.variant === "object") s.variant = d.variant as Variant;
      s.flagged = "";
      s.done = "";
      s.pending = 0;
      m.retuned = true;
      return { changed: true, now: true, reread: false };
    }
    case "done": {
      const d = event.data as unknown as RunDone;
      const s = sideOf(d.side);
      if (!s) return none;
      s.done = d.reason;
      s.pending = 0;
      return { changed: true, now: true, reread: false };
    }
    case "state": {
      const d = event.data as unknown as RunStateEvent;
      // (that it runs is known from the answer of the start; a late copy must not wake an ended run)
      if (d.state === "running") return none;
      m.phase = d.state;
      m.error = d.error ?? "";
      m.progress = "";
      if (d.state === "failed") for (const s of m.sides) if (!s.done) s.done = "cancelled";
      return { changed: true, now: true, reread: false };
    }
    case "flag": {
      const d = event.data as unknown as RunFlag;
      if (typeof d.winner === "number") {
        m.sides.forEach((s, i) => (s.flagged = i === d.winner ? "winner" : ""));
        for (const id of d.flag_ids ?? []) m.flags.push({ winner: d.winner, flag_id: id });
      } else {
        const s = sideOf(d.side);
        if (s && d.label) s.flagged = d.label;
        for (const id of d.flag_ids ?? []) m.flags.push({ side: d.side ?? 0, label: d.label, flag_id: id });
      }
      return { changed: true, now: true, reread: false };
    }
    case "closed":
      Object.assign(m, structuredClone(NO_RUN));
      return { changed: true, now: true, reread: false };
    default:
      return none;
  }
}

/** The mirror as a value of its own: every side a new object with what it holds counted,
    so that what reads the store sees a change. The items themselves are not copied. */
function published(m: RunMirror): RunMirror {
  return { ...m, sides: m.sides.map((s) => ({ ...s, count: s.items.length })), flags: [...m.flags] };
}

/** Runs `f` once, at the next animation frame. A page that is not on screen gets no
    frames, so a timer stands behind it: the mirror of a hidden window still follows its run. */
const frame: (f: () => void) => void = (f) => {
  let ran = false;
  const once = () => {
    if (ran) return;
    ran = true;
    f();
  };
  if (typeof requestAnimationFrame === "function") requestAnimationFrame(once);
  setTimeout(once, 120);
};

function keep(key: string, value: string): void {
  try {
    if (value) sessionStorage.setItem(key, value);
    else sessionStorage.removeItem(key);
  } catch {
    // a browser without storage finds no run after a reload
  }
}

function kept(key: string): string {
  try {
    return sessionStorage.getItem(key) ?? "";
  } catch {
    return "";
  }
}

export interface StartArgs {
  /** The sides as `run_plan` resolved them (`run_sides`), and the plan's own (`sides`). */
  sides: RunSideArg[];
  plan: PlanSide[];
  prompt: string;
  temperature?: number;
  top_p?: number;
  max_tokens?: number;
  /** Left out: the core draws one and says which. */
  seed?: number;
  pace: boolean;
  /** One "run anyway" of the memory dialog: this call passes the guard. */
  force?: boolean;
  /** The memory-guard scope the run is started in (`arena`). */
  scope?: string;
}

export interface RunSlice {
  store: Store<RunMirror>;
  /** The comparison of the run's sides, as last read (`run_state {compare}`). */
  compare: Store<{ key: string; a: number; b: number; figures: Compare | null }>;
  /** Starts a run; rejects with the `BusError` of `run_start` (a refusal has its numbers). */
  start(args: StartArgs): Promise<void>;
  /** Stops what runs: a start that has not answered is cancelled. */
  stop(): Promise<void>;
  /** Forgets the run here and in the core (a slot edit, a cleared output). */
  close(): Promise<void>;
  /** The run was closed by an operation of the action table: forget it here. */
  closed(): void;
  /** Reads the run again and makes the mirror what it says. */
  sync(): Promise<void>;
  /** Asks the core for the comparison of sides `a` and `b`, if the panes changed. */
  readCompare(a: number, b: number): void;
  /** Finds this window's run again after a reload. */
  restore(): Promise<void>;
  /** One event of the stream (the slice listens itself; a test may call it). */
  onEvent(event: BusEvent): void;
  /** Publishes what waits for the frame (a test does not wait for one). */
  flush(): void;
  /** Starts listening to the stream; returns the way to stop. */
  follow(): () => void;
  /** Back to no run, nothing kept (tests). */
  reset(): void;
}

/** The name a pane shows for a model: the models list has it, a run only the id. */
export type Names = (modelId: string, side: number) => string;

let listRead: Promise<RunList["runs"]> | null = null;

/** The runs of this window, read once per load (both slices ask). */
function runsOfWindow(): Promise<RunList["runs"]> {
  listRead ??= call(OP.run_state, {})
    .then((r) => ("runs" in r && Array.isArray(r.runs) ? r.runs : []))
    .catch(() => []);
  return listRead;
}

export function createRunSlice(view: ViewId, names: Names): RunSlice {
  const storageKey = `tachibana.run.${view}`;
  const store = createStore<RunMirror>(NO_RUN);
  const compare = createStore<{ key: string; a: number; b: number; figures: Compare | null }>({ key: "", a: 0, b: 0, figures: null });
  /** The mirror events are applied to; the store holds its last published copy. */
  let work: RunMirror = structuredClone(NO_RUN);
  let waiting = false;
  /** Grows with every start, stop and close: an answer that comes back to another number
      belongs to a run the view has given up. */
  let epoch = 0;
  let startCall = "";
  let reading: Promise<void> | null = null;
  let readAgain = false;
  let comparing = false;
  let compareWanted: { a: number; b: number } | null = null;
  let pendingRead = false;

  const publish = () => {
    waiting = false;
    store.set(published(work));
  };
  const later = () => {
    if (waiting) return;
    waiting = true;
    frame(() => {
      if (waiting) publish();
    });
  };
  const set = (next: RunMirror) => {
    work = next;
    publish();
  };

  const readPending = () => {
    // a paced run is ahead of its panes: how far, asked once at a time
    if (pendingRead || !work.pace || work.phase !== "running" || !work.id) return;
    pendingRead = true;
    const id = work.id;
    call(OP.run_state, { run_id: id, tokens: false })
      .then((r) => {
        if (work.id !== id || !("sides" in r) || !Array.isArray(r.sides)) return;
        r.sides.forEach((s, i) => {
          const mine = work.sides[i];
          if (mine) mine.pending = mine.done ? 0 : (s.pending ?? 0);
        });
        later();
      })
      .catch(() => undefined)
      .finally(() => setTimeout(() => (pendingRead = false), 250));
  };

  const sync = (): Promise<void> => {
    if (reading) {
      readAgain = true;
      return reading;
    }
    const id = work.id;
    if (!id) return Promise.resolve();
    const at = epoch;
    reading = call(OP.run_state, { run_id: id })
      .then((r) => {
        if (at !== epoch || work.id !== id || !("sides" in r) || !Array.isArray(r.sides)) return;
        // a read that was sent while the run was going can arrive after the stream said
        // that it ended: the run does not start again, so the read is the older of the
        // two, and the next one says how it ended
        if (r.state === "running" && work.phase !== "running" && work.phase !== "starting") {
          readAgain = true;
          return;
        }
        set({ ...mirrorOfState(r, names), progress: "" });
      })
      .catch((e: unknown) => {
        // the run is gone: somebody closed it, or the server is another one
        if (at !== epoch || work.id !== id || !isBusError(e) || e.status !== null) return;
        keep(storageKey, "");
        set({ ...work, phase: isLive(work) ? "failed" : work.phase, error: isLive(work) ? e.message : work.error, id: "" });
      })
      .finally(() => {
        reading = null;
        if (readAgain) {
          readAgain = false;
          void sync();
        }
      });
    return reading;
  };

  const onEvent = (event: BusEvent) => {
    if (!work.id || topicId(event.topic) !== work.id) return;
    const did = applyRunEvent(work, event);
    if (did.reread) void sync();
    if (!did.changed) return;
    if (event.kind === "closed") keep(storageKey, "");
    if (did.now) publish();
    else {
      later();
      readPending();
    }
  };

  const closeQuietly = (id: string) => {
    if (id) call(OP.run_close, { run_id: id }).catch(() => undefined);
  };

  return {
    store,
    compare,
    onEvent,
    sync,
    flush: () => {
      if (waiting) publish();
    },
    async start(args) {
      epoch += 1;
      const at = epoch;
      const replaced = work.id;
      const callId = nextCallId();
      startCall = callId;
      compare.set({ key: "", a: 0, b: 0, figures: null });
      set({
        ...structuredClone(NO_RUN),
        phase: "starting",
        prompt: args.prompt,
        maxTokens: args.max_tokens ?? null,
        pace: args.pace,
        seed: args.seed ?? null,
        sides: args.plan.map((p, i) => emptySide(i, p.model_id, p.display_name, p.variant, p.n64_tps)),
      });
      keep(storageKey, "");
      try {
        const started = await call(
          OP.run_start,
          {
            sides: args.sides,
            prompt: args.prompt,
            temperature: args.temperature,
            top_p: args.top_p,
            max_tokens: args.max_tokens,
            pace: args.pace,
            ...(args.seed === undefined ? {} : { seed: args.seed }),
            ...(replaced ? { replace: replaced } : {}),
            ...(args.force ? { mem_guard: "off" as const } : {}),
          },
          { callId, ...(args.scope ? { scope: args.scope } : {}) },
        );
        if (at !== epoch) {
          // a start the view gave up (stopped before it answered, or started again): the
          // run it made all the same is closed
          closeQuietly(started.run_id);
          return;
        }
        startCall = "";
        keep(storageKey, started.run_id);
        work.id = started.run_id;
        work.phase = "running";
        if (typeof started.seed === "number") work.seed = started.seed;
        publish();
        // what the run said before its id was known
        await sync();
      } catch (e) {
        if (at !== epoch) return;
        startCall = "";
        // the start would have closed the run the panes showed before: the view does
        closeQuietly(replaced);
        set({ ...work, phase: "idle", sides: work.sides.map((s) => ({ ...s, done: "cancelled" })) });
        throw e;
      }
    },
    async stop() {
      if (work.phase === "starting") {
        epoch += 1;
        const id = startCall;
        startCall = "";
        set({ ...work, phase: "stopped", sides: work.sides.map((s) => ({ ...s, done: s.done || "cancelled" })) });
        if (id) await cancel(id).catch(() => undefined);
        return;
      }
      if (work.phase !== "running" || !work.id) return;
      const id = work.id;
      const stopped = await call(OP.run_stop, { run_id: id });
      // the panes keep what the core says was shown
      if (work.id === id && "sides" in stopped && Array.isArray(stopped.sides)) set(mirrorOfState(stopped, names));
    },
    async close() {
      epoch += 1;
      const id = work.id;
      const starting = startCall;
      startCall = "";
      keep(storageKey, "");
      compare.set({ key: "", a: 0, b: 0, figures: null });
      set(structuredClone(NO_RUN));
      if (starting) await cancel(starting).catch(() => undefined);
      if (id) await call(OP.run_close, { run_id: id }).catch(() => undefined);
    },
    closed() {
      epoch += 1;
      keep(storageKey, "");
      compare.set({ key: "", a: 0, b: 0, figures: null });
      set(structuredClone(NO_RUN));
    },
    readCompare(a, b) {
      const id = work.id;
      if (!id || work.sides.length === 0) return;
      // asked again only when the panes hold something else than the last time
      const held = work.sides.map((s) => `${s.items.length}${s.done ? "." : ""}`).join(" ");
      const key = `${id} ${a} ${b} ${held}`;
      if (compare.get().key === key) return;
      if (comparing) {
        compareWanted = { a, b };
        return;
      }
      comparing = true;
      call(OP.run_state, { run_id: id, tokens: false, compare: { a, b } })
        .then((r) => {
          if (work.id !== id) return;
          const figures = "compare" in r && r.compare && typeof r.compare === "object" ? r.compare : null;
          compare.set({ key, a, b, figures });
        })
        .catch(() => undefined)
        .finally(() => {
          // while a run streams the figures follow it a few times a second, not per token
          setTimeout(
            () => {
              comparing = false;
              const next = compareWanted;
              compareWanted = null;
              if (next) this.readCompare(next.a, next.b);
            },
            work.phase === "running" ? 120 : 0,
          );
        });
    },
    async restore() {
      const id = kept(storageKey);
      if (!id || work.id || work.phase !== "idle") return;
      const runs = await runsOfWindow();
      if (work.id || work.phase !== "idle") return;
      if (!runs.some((r) => r.run_id === id)) {
        keep(storageKey, "");
        return;
      }
      work.id = id;
      await sync();
    },
    follow() {
      const stops = [
        listen(TOPIC.run, onEvent),
        // while a start is still loading, its call says which model
        listen(TOPIC.call, (event) => {
          if (!startCall || event.kind !== "loading" || topicId(event.topic) !== startCall || work.phase !== "starting") return;
          work.progress = `loading ${(event.data as unknown as Loading).model_id} …`;
          publish();
        }),
        listenGap(() => void sync()),
      ];
      return () => stops.forEach((stop) => stop());
    },
    reset() {
      epoch += 1;
      startCall = "";
      waiting = false;
      listRead = null;
      keep(storageKey, "");
      compare.set({ key: "", a: 0, b: 0, figures: null });
      work = structuredClone(NO_RUN);
      store.set(NO_RUN);
    },
  };
}

// ---- the built-in prompts ---------------------------------------------------------------------

/** The built-in prompts (`prompts {}`), read once: the playground steps through them. */
export const presets = createStore<Prompt[]>([]);
let presetsRead: Promise<void> | null = null;

export function loadPresets(): Promise<void> {
  presetsRead ??= call(OP.prompts, {})
    .then((r) => presets.set(Array.isArray(r.prompts) ? r.prompts : []))
    .catch(() => {
      presetsRead = null;
    });
  return presetsRead;
}

/** A text kept for the life of the tab (a prompt being written survives a reload). */
export const draft = {
  get: (name: string, otherwise = ""): string => kept(`tachibana.draft.${name}`) || otherwise,
  set: (name: string, text: string): void => keep(`tachibana.draft.${name}`, text),
};

/** The prompt of the playground and the arena: one text for both, as in the terminal. */
export const prompt = createStore<string>(draft.get("prompt"));

export function setPrompt(text: string): void {
  draft.set("prompt", text);
  prompt.set(text);
}

/** The first built-in prompt that is not a chat, where nothing has been written yet. */
export function firstPrompt(): void {
  void loadPresets().then(() => {
    const first = presets.get().find((p) => p.mode !== "chat");
    if (!prompt.get() && first) setPrompt(first.text);
  });
}

/** The letter of a slot or a side: A, B, C, .. */
export function letter(i: number): string {
  return i < 26 ? String.fromCharCode(65 + i) : `#${i + 1}`;
}

// ---- what a run is started with ------------------------------------------------------------------

/** What a slot left on auto follows in a plan (`run_plan`'s `defaults`): the precision and
    the top-k of the strip. The setting's value names the precision as the settings file
    does; the plan takes the operation's word for it. */
export function planDefaults(get: SettingsGet | null): { quant: "fp32" | "n64"; top_k?: number } {
  const k = rowOf(get, SETTING.sampling_top_k)?.value;
  return { quant: rowOf(get, SETTING.sampling_precision)?.value === "fp32" ? "fp32" : "n64", ...(typeof k === "number" ? { top_k: k } : {}) };
}

/** The sampling values of the strip as `run_start` takes them. A random seed is the
    core's to draw: it is left out, and the answer says which it drew. */
export function samplingOf(get: SettingsGet | null): { temperature?: number; top_p?: number; max_tokens?: number; seed?: number; pace: boolean } {
  const n = (key: string) => {
    const v = rowOf(get, key)?.value;
    return typeof v === "number" ? v : undefined;
  };
  const random = rowOf(get, SETTING.sampling_seed_random)?.value === true;
  return {
    temperature: n(SETTING.sampling_temperature),
    top_p: n(SETTING.sampling_top_p),
    max_tokens: n(SETTING.sampling_max_tokens),
    ...(random ? {} : { seed: n(SETTING.sampling_seed) }),
    pace: rowOf(get, SETTING.tui_pace)?.value === true,
  };
}

/** The name a pane shows for a model id: the models list's, else the id itself. */
export function modelName(id: string): string {
  return models.get().list.find((m) => m.id === id)?.display_name ?? id;
}
