import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { call, cancel } from "../bus/client";
import type * as Client from "../bus/client";
import { BusError } from "../bus/errors";
import { dispatch, dispatchGap } from "../bus/events";
import { fakeServer, fixtures } from "../bus/fake";
import type { FakeServer } from "../bus/fake";
import arenaJson from "../fixtures/run_arena.json";
import runJson from "../fixtures/run.json";
import planJson from "../fixtures/run_plan.json";
import { OP, SETTING, VIEW } from "../gen/ids";
import type { BusEvent } from "../types/events";
import type { RunPlan, RunStart, RunState } from "../types/run";
import { applyRunEvent, createRunSlice, isMarker, mirrorOfState, NO_RUN, planDefaults, samplingOf } from "./runs";
import type { RunMirror, RunSlice, Side } from "./runs";

vi.mock("../bus/client", async (original) => ({ ...(await original<typeof Client>()), call: vi.fn(), cancel: vi.fn(async () => true) }));

const runFixture = runJson as unknown as { start: RunStart; state: RunState; events: Omit<BusEvent, "seq" | "at_ms">[] };
const arenaFixture = arenaJson as unknown as { start: RunStart; state: RunState; events: Omit<BusEvent, "seq" | "at_ms">[] };
const plan = planJson as unknown as RunPlan;

let seq = 0;
/** A recorded event as the stream delivers it (a recording is scrubbed of its numbering). */
function delivered(e: Omit<BusEvent, "seq" | "at_ms">, runId?: string): BusEvent {
  seq += 1;
  return { ...structuredClone(e), topic: runId ? `run:${runId}` : e.topic, seq, at_ms: seq } as BusEvent;
}

const names = (id: string) => `model ${id}`;
/** What a pane holds, without the bookkeeping that tells a late copy from a new event. */
const held = (m: RunMirror) => ({ ...m, progress: "", sides: m.sides.map((s: Side) => ({ ...s, fresh: false })) });

let server: FakeServer;
let slice: RunSlice;
let stops: (() => void)[] = [];

function serve(fixture: { start: RunStart; state: RunState }): void {
  server.more[OP.run_plan] = () => plan;
  server.more[OP.run_start] = () => fixture.start;
  server.more[OP.run_stop] = () => ({ ...fixture.state, state: "stopped" });
  server.more[OP.run_state] = (args) => (args.run_id ? fixture.state : { ...fixture.state, runs: [{ run_id: fixture.start.run_id, state: "finished", sides: fixture.start.sides.length }] });
}

function startArgs(fixture: { start: RunStart }) {
  return { sides: fixture.start.sides.map((s) => ({ model: s.model_id })), plan: fixture.start.sides.map((s, i) => ({ slot: i, model_id: s.model_id, display_name: names(s.model_id), variant: s.variant, own: false, resolved: "default", n64_tps: s.n64_tps })), prompt: fixture.start.prompt, pace: false };
}

beforeEach(() => {
  server = fakeServer();
  vi.mocked(call).mockImplementation(server.answer as never);
  vi.mocked(cancel).mockClear();
  sessionStorage.clear();
  slice = createRunSlice(VIEW.playground, names);
  slice.reset();
  stops = [slice.follow()];
});

afterEach(() => {
  stops.forEach((stop) => stop());
});

describe("a run's mirror", () => {
  it("fed the recorded stream of a run ends in the state run_state shows", async () => {
    // the core says the run is going before any state can be read: an empty run of that id
    server.more[OP.run_start] = () => runFixture.start;
    server.more[OP.run_state] = () => ({ ...runFixture.state, state: "running", sides: runFixture.state.sides.map((s) => ({ ...s, tokens: [], generated: 0, text: "", stop_reason: undefined, prefix: [], prime: null })) });
    await slice.start(startArgs(runFixture));
    expect(slice.store.get().phase).toBe("running");
    for (const e of runFixture.events) dispatch(delivered(e));
    slice.flush();
    expect(held(slice.store.get())).toEqual(held(mirrorOfState(runFixture.state, names)));
    const side = slice.store.get().sides[0] as Side;
    expect(side.items.filter((i) => !isMarker(i)).map((i) => (isMarker(i) ? "" : i.piece)).join("")).toBe(runFixture.state.sides[0]?.text);
    expect(side.done).toBe("max tokens");
  });

  it("fed the recorded stream of a two-sided run ends in its state, side by side", async () => {
    server.more[OP.run_start] = () => arenaFixture.start;
    server.more[OP.run_state] = () => ({ ...arenaFixture.state, state: "running", compare: undefined, sides: arenaFixture.state.sides.map((s) => ({ ...s, tokens: [], generated: 0, text: "", stop_reason: undefined, prefix: [], prime: null })) });
    await slice.start(startArgs(arenaFixture));
    for (const e of arenaFixture.events) dispatch(delivered(e));
    slice.flush();
    const want = mirrorOfState(arenaFixture.state, names);
    expect(held(slice.store.get())).toEqual(held(want));
    expect(slice.store.get().sides.map((s) => s.generated)).toEqual([4, 4]);
  });

  it("shows a token when the frame comes, and what ends a side at once", async () => {
    serve(runFixture);
    server.more[OP.run_state] = () => ({ ...runFixture.state, state: "running", sides: runFixture.state.sides.map((s) => ({ ...s, tokens: [], generated: 0, stop_reason: undefined })) });
    await slice.start(startArgs(runFixture));
    const tokens = runFixture.events.filter((e) => e.kind === "token");
    dispatch(delivered(tokens[0] as BusEvent));
    dispatch(delivered(tokens[1] as BusEvent));
    // the tokens are in the mirror, and the store has not been told yet
    expect(slice.store.get().sides[0]?.count).toBe(0);
    slice.flush();
    expect(slice.store.get().sides[0]?.count).toBe(2);
    dispatch(delivered(tokens[2] as BusEvent));
    dispatch(delivered(runFixture.events.find((e) => e.kind === "done") as BusEvent));
    expect(slice.store.get().sides[0]?.count).toBe(3);
    expect(slice.store.get().sides[0]?.done).toBe("max tokens");
  });

  it("keeps what a pane drew: a new token appends to the same list", async () => {
    serve(runFixture);
    server.more[OP.run_state] = () => ({ ...runFixture.state, state: "running", sides: runFixture.state.sides.map((s) => ({ ...s, tokens: [], generated: 0, stop_reason: undefined })) });
    await slice.start(startArgs(runFixture));
    const tokens = runFixture.events.filter((e) => e.kind === "token");
    dispatch(delivered(tokens[0] as BusEvent));
    slice.flush();
    const before = slice.store.get().sides[0]?.items;
    dispatch(delivered(tokens[1] as BusEvent));
    slice.flush();
    expect(slice.store.get().sides[0]?.items).toBe(before);
    expect(slice.store.get().sides[0]?.count).toBe(2);
  });

  it("ignores the events of a run that is not its own, and a late copy of a token", async () => {
    serve(runFixture);
    await slice.start(startArgs(runFixture));
    const before = slice.store.get();
    const token = runFixture.events.find((e) => e.kind === "token") as BusEvent;
    dispatch(delivered(token, "run-of-another-window"));
    // (index 0 is already in what the state read gave)
    dispatch(delivered(token));
    slice.flush();
    expect(slice.store.get().sides[0]?.generated).toBe(before.sides[0]?.generated);
    expect(slice.store.get().sides[0]?.items.length).toBe(6);
  });

  it("reads the run again when a token is not the next one, and after a gap", async () => {
    serve(runFixture);
    await slice.start(startArgs(runFixture));
    const reads = () => server.calls.filter((c) => c.op === OP.run_state && c.arguments.run_id).length;
    const had = reads();
    dispatch(delivered({ topic: runFixture.events[0]?.topic ?? "", kind: "token", data: { side: 0, index: 40, id: 1, piece: "x", special: false, logprob: -1, entropy: 1, rank: 0 } }));
    await vi.waitFor(() => expect(reads()).toBe(had + 1));
    dispatchGap();
    await vi.waitFor(() => expect(reads()).toBe(had + 2));
    expect(held(slice.store.get())).toEqual(held(mirrorOfState(runFixture.state, names)));
  });

  it("does not go back to running when a read that was sent before the end arrives after it", async () => {
    server.more[OP.run_start] = () => runFixture.start;
    let answer: (state: RunState) => void = () => undefined;
    let reads = 0;
    server.more[OP.run_state] = () => {
      reads += 1;
      // the first read is held back until the stream has said that the run ended
      return reads === 1 ? new Promise<RunState>((resolve) => (answer = resolve)) : runFixture.state;
    };
    const starting = slice.start(startArgs(runFixture));
    await vi.waitFor(() => expect(reads).toBe(1));
    for (const e of runFixture.events) dispatch(delivered(e));
    expect(slice.store.get().phase).toBe("finished");
    answer({ ...runFixture.state, state: "running", sides: runFixture.state.sides.map((s) => ({ ...s, tokens: [], generated: 0, stop_reason: undefined })) });
    await starting;
    await vi.waitFor(() => expect(reads).toBe(2));
    await vi.waitFor(() => expect(held(slice.store.get())).toEqual(held(mirrorOfState(runFixture.state, names))));
    expect(slice.store.get().phase).toBe("finished");
  });

  it("puts the mark of a retune between the tokens, with the new variant and no flag", () => {
    const m = mirrorOfState(runFixture.state, names);
    m.phase = "running";
    (m.sides[0] as Side).flagged = "good";
    (m.sides[0] as Side).done = "";
    const event = (kind: string, data: Record<string, unknown>): BusEvent => ({ seq: 1, at_ms: 1, topic: "run:x", kind, data });
    const fp32 = { quant: "fp32", top_k: null, label: "FP32" };
    // a late copy of a mark the last read held is told from a new one by what came since
    (m.sides[0] as Side).items.push({ marker: "[FP32]" });
    expect(applyRunEvent(m, event("marker", { side: 0, text: "[FP32]", variant: fp32 })).changed).toBe(false);
    expect(applyRunEvent(m, event("token", { side: 0, index: 6, id: 9, piece: "!", special: false, logprob: -0.1, entropy: 0.2, rank: 0, mac_tps: 900 })).changed).toBe(true);
    expect(applyRunEvent(m, event("marker", { side: 0, text: "[N64-QAT]", variant: { quant: "n64", top_k: null, label: "N64-QAT" } }))).toEqual({ changed: true, now: true, reread: false });
    const side = m.sides[0] as Side;
    expect(side.items.slice(-3)).toEqual([{ marker: "[FP32]" }, { id: 9, piece: "!", special: false, logprob: -0.1, entropy: 0.2, rank: 0 }, { marker: "[N64-QAT]" }]);
    expect(side.variant?.label).toBe("N64-QAT");
    expect(side.flagged).toBe("");
    expect(side.macTps).toBe(900);
    // the marks are not tokens: the next token is number 7
    expect(side.generated).toBe(7);
    expect(m.retuned).toBe(true);
  });

  it("follows the run to its end: stopped, failed, flagged, closed", () => {
    const event = (kind: string, data: Record<string, unknown>): BusEvent => ({ seq: 1, at_ms: 1, topic: "run:x", kind, data });
    const m = mirrorOfState(arenaFixture.state, names);
    m.phase = "running";
    (m.sides[1] as Side).done = "";
    // a late copy of the first event must not wake a run that has ended
    expect(applyRunEvent(m, event("state", { state: "running" })).changed).toBe(false);
    applyRunEvent(m, event("state", { state: "failed", error: "out of luck" }));
    expect([m.phase, m.error, m.sides[1]?.done]).toEqual(["failed", "out of luck", "cancelled"]);
    applyRunEvent(m, event("flag", { winner: 1, flag_ids: ["f1"] }));
    expect(m.sides.map((s) => s.flagged)).toEqual(["", "winner"]);
    applyRunEvent(m, event("flag", { side: 0, label: "bad", flag_ids: ["f2"] }));
    expect(m.sides[0]?.flagged).toBe("bad");
    expect(m.flags.map((f) => f.flag_id)).toEqual(["f1", "f2"]);
    applyRunEvent(m, event("closed", {}));
    expect(m).toEqual(NO_RUN);
  });
});

describe("starting and stopping a run", () => {
  it("starts with the sides of the plan, replaces the run the pane showed, and keeps the id for a reload", async () => {
    serve(runFixture);
    await slice.start({ ...startArgs(runFixture), temperature: 0.7, top_p: 0.9, max_tokens: 6, seed: 5 });
    const first = server.calls.find((c) => c.op === OP.run_start);
    expect(first?.arguments).toEqual({ sides: [{ model: "tiny-dense" }], prompt: "The Wired is", temperature: 0.7, top_p: 0.9, max_tokens: 6, pace: false, seed: 5 });
    expect(sessionStorage.getItem("tachibana.run.playground")).toBe(runFixture.start.run_id);
    expect(slice.store.get().seed).toBe(5);

    // the next start closes that run first (`replace`); a random seed is left to the core
    await slice.start({ ...startArgs(runFixture), force: true, scope: "arena" });
    const second = server.calls.filter((c) => c.op === OP.run_start)[1];
    expect(second?.arguments).toMatchObject({ replace: runFixture.start.run_id, mem_guard: "off" });
    expect(second?.arguments).not.toHaveProperty("seed");
    expect(second?.scope).toBe("arena");
  });

  it("hands a refusal of the memory guard to the view, and closes the run the start would have replaced", async () => {
    serve(runFixture);
    await slice.start(startArgs(runFixture));
    server.more[OP.run_start] = () => {
      throw new BusError("resource_refused", "not enough memory", { needed_bytes: 10, available_bytes: 1 });
    };
    await expect(slice.start(startArgs(runFixture))).rejects.toMatchObject({ kind: "resource_refused", assessment: { needed_bytes: 10 } });
    expect(slice.store.get().phase).toBe("idle");
    expect(server.calls.filter((c) => c.op === OP.run_close).map((c) => c.arguments.run_id)).toEqual([runFixture.start.run_id]);
  });

  it("cancels a start that has not answered, and closes the run it made all the same", async () => {
    serve(runFixture);
    let answer: (v: RunStart) => void = () => undefined;
    server.more[OP.run_start] = () => new Promise<RunStart>((resolve) => (answer = resolve));
    const starting = slice.start(startArgs(runFixture));
    await vi.waitFor(() => expect(server.calls.some((c) => c.op === OP.run_start)).toBe(true));
    expect(slice.store.get().phase).toBe("starting");
    await slice.stop();
    expect(vi.mocked(cancel)).toHaveBeenCalledTimes(1);
    expect(slice.store.get().phase).toBe("stopped");
    answer(runFixture.start);
    await starting;
    await vi.waitFor(() => expect(server.calls.filter((c) => c.op === OP.run_close).map((c) => c.arguments.run_id)).toEqual([runFixture.start.run_id]));
    expect(slice.store.get().id).toBe("");
  });

  it("stops through run_stop and keeps what the core says was shown", async () => {
    serve(runFixture);
    server.more[OP.run_state] = () => ({ ...runFixture.state, state: "running" });
    await slice.start(startArgs(runFixture));
    await slice.stop();
    expect(server.calls.at(-1)).toMatchObject({ op: OP.run_stop, arguments: { run_id: runFixture.start.run_id } });
    expect(slice.store.get().phase).toBe("stopped");
    expect(slice.store.get().sides[0]?.items.length).toBe(6);
  });

  it("finds its run again after a reload, and forgets one the core no longer has", async () => {
    serve(runFixture);
    sessionStorage.setItem("tachibana.run.playground", runFixture.start.run_id);
    await slice.restore();
    expect(held(slice.store.get())).toEqual(held(mirrorOfState(runFixture.state, names)));

    slice.reset();
    sessionStorage.setItem("tachibana.run.playground", "run-that-is-gone");
    await slice.restore();
    expect(slice.store.get()).toEqual(NO_RUN);
    expect(sessionStorage.getItem("tachibana.run.playground")).toBeNull();
  });

  it("asks for the comparison once per change of what the panes hold", async () => {
    serve(arenaFixture);
    await slice.start(startArgs(arenaFixture));
    const asked = () => server.calls.filter((c) => c.op === OP.run_state && c.arguments.compare);
    slice.readCompare(0, 1);
    slice.readCompare(0, 1);
    await vi.waitFor(() => expect(slice.compare.get().figures).not.toBeNull());
    expect(asked().length).toBe(1);
    expect(asked()[0]?.arguments).toEqual({ run_id: arenaFixture.start.run_id, tokens: false, compare: { a: 0, b: 1 } });
    expect(slice.compare.get().figures?.pair.common).toBe(4);
    // the same panes, the same pair: nothing is asked again
    await new Promise((r) => setTimeout(r, 5));
    slice.readCompare(0, 1);
    expect(asked().length).toBe(1);
  });
});

describe("what a run is started with", () => {
  it("takes the strip's values, and leaves a random seed to the core", () => {
    const get = structuredClone(fixtures.settings);
    expect(samplingOf(get)).toEqual({ temperature: 0.7, top_p: 0.9, max_tokens: 128, seed: 42, pace: false });
    expect(planDefaults(get)).toEqual({ quant: "n64" });
    for (const row of get.settings) {
      if (row.key === SETTING.sampling_seed_random) row.value = true;
      if (row.key === SETTING.sampling_precision) row.value = "fp32";
      if (row.key === SETTING.sampling_top_k) row.value = 2;
      if (row.key === SETTING.tui_pace) row.value = true;
    }
    expect(samplingOf(get)).toEqual({ temperature: 0.7, top_p: 0.9, max_tokens: 128, pace: true });
    expect(planDefaults(get)).toEqual({ quant: "fp32", top_k: 2 });
  });
});
