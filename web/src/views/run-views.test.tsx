import { act, cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { perform, setView } from "../actions/effects";
import { call, cancel } from "../bus/client";
import type * as Client from "../bus/client";
import { BusError } from "../bus/errors";
import { dispatch } from "../bus/events";
import type * as Events from "../bus/events";
import { fakeServer, fixtures } from "../bus/fake";
import type { FakeServer } from "../bus/fake";
import chatJson from "../fixtures/chat.json";
import promptsJson from "../fixtures/prompts.json";
import runJson from "../fixtures/run.json";
import arenaJson from "../fixtures/run_arena.json";
import planJson from "../fixtures/run_plan.json";
import { ACTION, GUARD_DIALOG, OP, SETTING, VIEW } from "../gen/ids";
import { App } from "../shell/App";
import { message } from "../store/chat";
import { highlight, models } from "../store/models";
import { resources } from "../store/resources";
import { setPrompt } from "../store/runs";
import { settings } from "../store/settings";
import { ui } from "../store/store";
import { actionOf, tables } from "../store/tables";
import type { ChatOpen, ChatState, ChatTurn } from "../types/chat";
import type { Action } from "../types/common";
import type { BusEvent } from "../types/events";
import type { RunPlan, RunStart, RunState } from "../types/run";
import { arenaRun, resetArena } from "./Arena";
import { resetChatView } from "./Chat";
import { playgroundRun, resetPlayground } from "./Playground";

vi.mock("../bus/client", async (original) => ({ ...(await original<typeof Client>()), call: vi.fn(), cancel: vi.fn(async () => true) }));
vi.mock("../bus/events", async (original) => ({ ...(await original<typeof Events>()), startStream: vi.fn(() => ({ close: () => undefined })) }));

type Recording = Omit<BusEvent, "seq" | "at_ms">[];
const run = runJson as unknown as { start: RunStart; state: RunState; events: Recording; flag: unknown; closed: unknown };
const arenaRec = arenaJson as unknown as { start: RunStart; state: RunState; events: Recording };
const plan = planJson as unknown as RunPlan;
const chatRec = chatJson as unknown as { open: ChatOpen; send: ChatTurn; state: ChatState; events: Recording };
const d = fixtures.describe;
/** The plan of one slot: what the playground asks for. */
const one: RunPlan = { ...plan, slots: plan.slots.slice(0, 1), sides: plan.sides.slice(0, 1), run_sides: plan.run_sides.slice(0, 1) };

let server: FakeServer;
let seq = 0;

/** Hands the page a recording, as the stream would. */
function play(events: Recording): void {
  act(() => {
    for (const e of events) dispatch({ ...structuredClone(e), seq: ++seq, at_ms: seq } as BusEvent);
    playgroundRun.flush();
    arenaRun.flush();
  });
}

const callsOf = (op: string) => server.calls.filter((c) => c.op === op);
const last = (op: string) => callsOf(op).at(-1);
const statusText = () => document.querySelector(".status .message")?.textContent ?? "";

async function open(view: string): Promise<ReturnType<typeof userEvent.setup>> {
  history.replaceState(null, "", `#/${view}`);
  render(<App />);
  await screen.findByRole("tablist");
  return userEvent.setup();
}

/** A state of the recorded run before anything was shown. */
function blank(state: RunState): RunState {
  return { ...state, state: "running", compare: undefined, sides: state.sides.map((s) => ({ ...s, tokens: [], generated: 0, text: "", stop_reason: undefined, prefix: [], prime: null })) };
}

beforeEach(() => {
  server = fakeServer();
  vi.mocked(call).mockImplementation(server.answer as never);
  vi.mocked(cancel).mockClear();
  sessionStorage.clear();
  localStorage.clear();
  resetPlayground();
  resetArena();
  resetChatView();
  setPrompt("");
  tables.set(null);
  settings.set(null);
  resources.set(null);
  models.set({ root: "", list: [], current: "" });
  ui.set({ ready: false, failed: "", view: VIEW.playground, message: "", messageKind: "", pane: null, menu: null, balloon: null, dialog: null, lab: null });
  server.more[OP.prompts] = () => promptsJson;
  server.more[OP.run_plan] = (args) => (Array.isArray(args.slots) && args.slots.length === 1 ? one : plan);
});

afterEach(cleanup);

// ---------------------------------------------------------------------------------- playground

describe("the playground", () => {
  /** The recorded run, served: it runs when started, and its state follows what was played. */
  function serveRun(): { state: RunState } {
    const held = { state: blank(run.state) };
    server.more[OP.run_start] = () => run.start;
    server.more[OP.run_state] = (args) => (args.run_id ? held.state : { runs: [] });
    server.more[OP.run_flag] = () => run.flag;
    server.more[OP.run_close] = () => run.closed;
    return held;
  }

  it("runs the highlighted model on the prompt and draws the run's events to its end", async () => {
    const held = serveRun();
    const user = await open(VIEW.playground);
    // the prompt box opens on the first built-in prompt that is not a chat
    const box = (await screen.findByRole("textbox", { name: "Prompt" })) as HTMLTextAreaElement;
    await waitFor(() => expect(box.value).toBe(promptsJson.prompts[0]?.text));
    // (Studio picks the preset on the prompt's own rule)
    expect(screen.getByRole<HTMLSelectElement>("combobox", { name: "Prompt preset" }).value).toBe("wired");
    expect(screen.getByText("Pick a model and press Run.")).toBeTruthy();
    // what the highlighted model would run as is the plan's word
    await waitFor(() => expect(document.querySelector(".title .variant")?.textContent).toBe("N64-QAT"));

    await user.keyboard("{Enter}");
    await waitFor(() => expect(callsOf(OP.run_start).length).toBe(1));
    expect(last(OP.run_plan)?.arguments).toEqual({ slots: [{ model: "tiny-dense" }], defaults: { quant: "n64" } });
    expect(last(OP.run_start)?.arguments).toEqual({ sides: one.run_sides, prompt: promptsJson.prompts[0]?.text, temperature: 0.7, top_p: 0.9, max_tokens: 128, pace: false, seed: 42 });
    await waitFor(() => expect(screen.getByRole("button", { name: /Stop$/ })).toBeTruthy());
    expect(document.querySelector(".tab[aria-selected=true] .info")?.getAttribute("data-busy")).toBe("true");

    play(run.events.slice(0, 5));
    const output = document.querySelector(".output") as HTMLElement;
    expect(output.querySelector(".prefix")?.textContent).toBe("The Wired is");
    expect(output.textContent).toBe("The Wired isig?ways");
    expect(output.querySelector(".cursor")).not.toBeNull();
    // (the run's own cap, as its state says it)
    expect(document.querySelector(".readout")?.textContent).toContain("3 of 6");

    held.state = run.state;
    play(run.events.slice(5));
    expect(output.textContent).toBe(`The Wired is${run.state.sides[0]?.text}`);
    expect(output.querySelector(".cursor")).toBeNull();
    expect(statusText()).toBe("finished: max tokens");
    expect(screen.getByRole("button", { name: /Run$/ })).toBeTruthy();
    const stats = document.querySelector(".statsrow")?.textContent ?? "";
    expect(stats).toContain("30.0 tok/s Target");
    expect(stats).toContain("6 tokens");
    expect(stats).toContain("max tokens");
    expect(stats).toContain("prompt 6 tok");
  });

  it("stops a run, flags its output into the ledger in force, and clears it", async () => {
    const held = serveRun();
    server.more[OP.run_stop] = () => ({ ...run.state, state: "stopped", sides: run.state.sides.map((s) => ({ ...s, stop_reason: "stopped" })) });
    const user = await open(VIEW.playground);
    await user.keyboard("{Enter}");
    await waitFor(() => expect(playgroundRun.store.get().phase).toBe("running"));
    play(run.events.slice(0, 4));
    await user.keyboard("{Escape}");
    await waitFor(() => expect(statusText()).toBe("stopped: 6 tokens kept"));
    expect(last(OP.run_stop)?.arguments).toEqual({ run_id: run.start.run_id });

    // the flag is the action table's: the run, the label, the ledger of the settings
    held.state = { ...run.state, state: "stopped", sides: run.state.sides.map((s) => ({ ...s, flagged: "good" })) };
    await user.click(screen.getByRole("button", { name: "+ good" }));
    await waitFor(() => expect(last(OP.run_flag)?.arguments).toEqual({ run_id: run.start.run_id, label: "good", ledger: "tests/fixtures/root_tiny/flags" }));
    expect(await screen.findByRole("button", { name: "+ flagged good" })).toBeTruthy();
    await waitFor(() => expect(statusText()).toMatch(/^flagged good → .*flags\.jsonl \(1 flag\)$/));

    // (Ctrl-L is the browser's own on this platform: the table's twin is Alt-L)
    await user.keyboard("{Alt>}l{/Alt}");
    await waitFor(() => expect(last(OP.run_close)?.arguments).toEqual({ run_id: run.start.run_id }));
    await waitFor(() => expect(screen.getByText("Pick a model and press Run.")).toBeTruthy());
    expect(sessionStorage.getItem("tachibana.run.playground")).toBeNull();
  });

  it("sends a change of precision or pace to the run that is going, and nothing when none is", async () => {
    serveRun();
    const user = await open(VIEW.playground);
    await user.keyboard("q");
    await waitFor(() => expect(callsOf(OP.settings_set).length).toBe(1));
    expect(callsOf(OP.run_retune).length).toBe(0);

    await user.keyboard("{Enter}");
    await waitFor(() => expect(playgroundRun.store.get().phase).toBe("running"));
    await user.keyboard("q");
    // only what changed is sent: the core makes the mark from the difference
    await waitFor(() => expect(last(OP.run_retune)?.arguments).toEqual({ run_id: run.start.run_id, variant: { quant: "n64" } }));
    await user.keyboard("n");
    await waitFor(() => expect(last(OP.run_retune)?.arguments).toEqual({ run_id: run.start.run_id, pace: true }));

    // the mark the core sends stands between the tokens, and the title follows the variant
    play([{ topic: `run:${run.start.run_id}`, kind: "marker", data: { side: 0, text: "[FP32]", variant: { quant: "fp32", top_k: null, label: "FP32" } } }]);
    expect(document.querySelector(".output .marker")?.textContent).toBe(" [FP32] ");
    expect(document.querySelector(".title .variant")?.textContent).toBe("FP32");
  });

  it("re-primes a MoE run under another top-k, and keeps the terminal's old key for the chat", async () => {
    serveRun();
    const user = await open(VIEW.playground);
    act(() => highlight("tiny-moe"));
    await user.keyboard("{Enter}");
    await waitFor(() => expect(playgroundRun.store.get().phase).toBe("running"));
    expect(last(OP.run_plan)?.arguments.slots).toEqual([{ model: "tiny-moe" }]);
    // MoE top-k steps from `native` to 2: only the top-k is sent
    await user.keyboard("k");
    await waitFor(() => expect(last(OP.run_retune)?.arguments).toEqual({ run_id: run.start.run_id, variant: { top_k: 2 } }));
    await user.keyboard("c");
    expect(screen.getByRole("tab", { selected: true }).textContent).toContain("3Chat");
  });

  it("asks what to do when the memory guard refuses, with the core's four answers", async () => {
    serveRun();
    let refuse = true;
    server.more[OP.run_start] = () => {
      if (!refuse) return run.start;
      throw new BusError("resource_refused", "tiny-dense needs 2.00 GiB and 1.00 GiB is available", { plan: OP.run_start, needed_bytes: 2 ** 31, available_bytes: 2 ** 30 });
    };
    server.more[OP.run_stop] = () => ({ ...run.state, state: "stopped" });
    const stopped = async () => {
      await waitFor(() => expect(playgroundRun.store.get().phase).toBe("running"));
      await user.keyboard("{Escape}");
      await waitFor(() => expect(playgroundRun.store.get().phase).toBe("stopped"));
    };
    const user = await open(VIEW.playground);
    await user.keyboard("{Enter}");
    const dialog = await screen.findByRole("dialog", { name: "Memory guard" });
    const choices = d.dialogs.memory_guard[GUARD_DIALOG.rerun];
    expect(Array.from(dialog.querySelectorAll(".choice")).map((c) => c.textContent)).toEqual(choices.map((c) => c.key + c.label));
    expect(dialog.querySelector(".lead")?.textContent).toBe("This run was not started.");
    expect(dialog.querySelector(".text")?.textContent).toBe("tiny-dense needs 2.00 GiB and 1.00 GiB is available");
    expect(dialog.querySelector(".sized")?.textContent).toBe(`${OP.run_start}2.00 GiB`);

    // "this session": the policy of the window's own scope, then the same run again
    refuse = false;
    await user.keyboard("2");
    await waitFor(() => expect(last(OP.resources_policy)?.arguments).toEqual({ scope: "session", policy: "off" }));
    await waitFor(() => expect(callsOf(OP.run_start).length).toBe(2));
    expect(last(OP.run_start)?.arguments).not.toHaveProperty("mem_guard");

    // "this run": the refused call again, past the guard this once
    await stopped();
    refuse = true;
    await user.keyboard("{Enter}");
    await screen.findByRole("dialog", { name: "Memory guard" });
    refuse = false;
    await user.keyboard("1");
    await waitFor(() => expect(callsOf(OP.run_start).length).toBe(4));
    expect(last(OP.run_start)?.arguments).toMatchObject({ mem_guard: "off" });

    // Cancel: nothing is started
    await stopped();
    refuse = true;
    await user.keyboard("{Enter}");
    await screen.findByRole("dialog", { name: "Memory guard" });
    await user.keyboard("{Escape}");
    expect(statusText()).toBe("run cancelled: nothing was loaded");
    expect(callsOf(OP.run_start).length).toBe(5);
  });

  it("keeps markup in a model's name, a prompt and a token as text", async () => {
    // (written in parts: the page's own source never holds a tag that carries an address)
    const hostile = ["<im", "g s", "rc=x onerror=alert(1)>"].join("");
    server.models.models[0] = { ...(server.models.models[0] as (typeof server.models.models)[0]), display_name: hostile };
    const held = serveRun();
    const user = await open(VIEW.playground);
    setPrompt(hostile);
    await user.keyboard("{Enter}");
    await waitFor(() => expect(playgroundRun.store.get().phase).toBe("running"));
    held.state = run.state;
    play([
      { topic: `run:${run.start.run_id}`, kind: "primed", data: { side: 0, prompt_tokens: 3, dropped: 0, prefix: [{ text: hostile, special: false }] } },
      { topic: `run:${run.start.run_id}`, kind: "token", data: { side: 0, index: 0, id: 1, piece: hostile, special: false, logprob: -1, entropy: 1, rank: 0 } },
    ]);
    expect(document.querySelectorAll("img").length).toBe(0);
    expect(document.querySelector(".output")?.textContent).toBe(hostile + hostile);
    expect(document.querySelector(".title .meta .cut")?.textContent).toBe(hostile);
    expect((screen.getByRole("textbox", { name: "Prompt" }) as HTMLTextAreaElement).value).toBe(hostile);
  });
});

// --------------------------------------------------------------------------------------- arena

describe("the arena", () => {
  function serveArena(): { state: RunState } {
    const held = { state: blank(arenaRec.state) };
    server.more[OP.run_start] = () => arenaRec.start;
    server.more[OP.run_state] = (args) => (args.run_id ? (args.compare ? { ...arenaRec.state, sides: arenaRec.state.sides.map((s) => ({ ...s, tokens: undefined })) } : held.state) : { runs: [] });
    return held;
  }
  const chips = () => Array.from(document.querySelectorAll(".slot > .title")).map((t) => t.textContent);

  it("opens on the core's default slots and asks the plan again on every edit", async () => {
    serveArena();
    const user = await open(VIEW.arena);
    await waitFor(() => expect(chips()).toEqual(["ATiny dense (fixture)N64-QATreference", "BTiny MoE (fixture)N64-QAT k=2"]));
    expect(callsOf(OP.run_plan)[0]).toEqual({ op: OP.run_plan, arguments: { start: "first-two", defaults: { quant: "n64" } }, scope: "arena" });
    expect(screen.getByRole("button", { name: /Run both$/ })).toBeTruthy();
    expect(document.querySelector(".tab[aria-selected=true] .info")?.textContent).toBe("2 slots");
    expect(Array.from(document.querySelectorAll(".slot .placeholder")).map((p) => p.textContent)).toEqual(["Tiny dense (fixture) at N64-QAT runs here.", "Tiny MoE (fixture) at N64-QAT k=2 runs here."]);
    // the models say which slots they are in
    expect(Array.from(document.querySelectorAll(".col.pick .item .mono.muted")).map((m) => m.textContent?.trim())).toEqual(["A", "B"]);

    await user.keyboard("+");
    await waitFor(() => expect(last(OP.run_plan)?.arguments.slots).toEqual([{ model: "tiny-dense", quant: null, top_k: null }, { model: "tiny-moe", quant: null, top_k: null }, { model: "tiny-dense", quant: null, top_k: null }]));
    expect(statusText()).toBe("arena slot C = tiny-dense (3 slots)");
    expect(screen.getByRole("button", { name: /Run all$/ })).toBeTruthy();
    // what the app remembers between runs
    expect(last(OP.settings_set)?.arguments).toEqual({ state: { arena_slots: ["tiny-dense", "tiny-moe", "tiny-dense"] } });

    // `Q`: the focused slot's own precision; `-`: the focused slot goes
    await user.keyboard("Q");
    await waitFor(() => expect((last(OP.run_plan)?.arguments.slots as { quant: string | null }[])[2]?.quant).toBe("fp32"));
    await user.keyboard("-");
    await waitFor(() => expect((last(OP.run_plan)?.arguments.slots as unknown[]).length).toBe(2));
    expect(statusText()).toBe("removed slot C (tiny-dense); 2 left");
    await user.keyboard("{ArrowLeft}K");
    expect(statusText()).toBe("slot A: not a MoE, no top-k");
    await user.keyboard("{ArrowRight}K");
    await waitFor(() => expect((last(OP.run_plan)?.arguments.slots as { top_k: number | null }[])[1]?.top_k).toBe(1));
    await user.keyboard("<");
    await waitFor(() => expect((last(OP.run_plan)?.arguments.slots as { model: string }[]).map((s) => s.model)).toEqual(["tiny-moe", "tiny-dense"]));
    expect(statusText()).toBe("slot moved to A");
  });

  it("gives the keyboard to the slots while the core is still asked for them, never to the model list", async () => {
    // (below 900 px the list is a panel that is open while the keyboard is in it)
    serveArena();
    let answer: (p: RunPlan) => void = () => undefined;
    server.more[OP.run_plan] = () => new Promise<RunPlan>((done) => (answer = done));
    await open(VIEW.arena);
    await screen.findByText("Reading the slots.");
    expect(document.activeElement?.getAttribute("aria-label")).toBe("Slots");
    expect(document.activeElement?.closest(".col.pick")).toBeNull();
    act(() => answer(plan));
    await waitFor(() => expect(document.activeElement?.getAttribute("aria-label")).toBe("Slot A"));
  });

  it("leaves the keyboard where the user put it when the slots arrive", async () => {
    serveArena();
    let answer: (p: RunPlan) => void = () => undefined;
    server.more[OP.run_plan] = () => new Promise<RunPlan>((done) => (answer = done));
    await open(VIEW.arena);
    await screen.findByText("Reading the slots.");
    const box = screen.getByRole("textbox", { name: "Prompt" });
    act(() => box.focus());
    act(() => answer(plan));
    await waitFor(() => expect(chips().length).toBe(2));
    expect(document.activeElement).toBe(box);
  });

  it("puts the highlighted model into a slot, and moves a slot by key and by its foot's buttons", async () => {
    serveArena();
    const user = await open(VIEW.arena);
    await waitFor(() => expect(chips().length).toBe(2));
    const models = () => (last(OP.run_plan)?.arguments.slots as { model: string }[]).map((s) => s.model);
    act(() => highlight("tiny-moe"));
    await user.keyboard("a");
    await waitFor(() => expect(models()).toEqual(["tiny-moe", "tiny-moe"]));
    expect(statusText()).toBe("arena A = tiny-moe");
    act(() => highlight("tiny-dense"));
    await user.keyboard("b");
    await waitFor(() => expect(models()).toEqual(["tiny-moe", "tiny-dense"]));
    // `>`: the focused slot (A) moves right; the foot's `◂` of slot B moves it back
    await user.keyboard(">");
    await waitFor(() => expect(models()).toEqual(["tiny-dense", "tiny-moe"]));
    expect(statusText()).toBe("slot moved to B");
    await user.click(screen.getByRole("button", { name: "Move slot B left" }));
    await waitFor(() => expect(models()).toEqual(["tiny-moe", "tiny-dense"]));
    await user.click(screen.getByRole("button", { name: "Remove slot B" }));
    await waitFor(() => expect(models()).toEqual(["tiny-moe"]));
    // one slot always stays
    await user.keyboard("-");
    expect(statusText()).toBe("the arena keeps at least one slot");
  });

  it("runs every slot in the arena's scope and shows the core's comparison", async () => {
    const held = serveArena();
    const user = await open(VIEW.arena);
    await waitFor(() => expect(chips().length).toBe(2));
    expect(screen.getByText("Run all to compare the slots token by token.")).toBeTruthy();
    await user.keyboard("{Enter}");
    await waitFor(() => expect(arenaRun.store.get().phase).toBe("running"));
    expect(last(OP.run_start)).toMatchObject({ arguments: { sides: plan.run_sides, pace: false, seed: 42 }, scope: "arena" });

    held.state = arenaRec.state;
    play(arenaRec.events);
    expect(statusText()).toBe("arena run finished");
    const outputs = Array.from(document.querySelectorAll(".slot .output")).map((o) => o.textContent);
    expect(outputs).toEqual(arenaRec.state.sides.map((s) => `The Wired is${s.text}`));
    expect(Array.from(document.querySelectorAll(".slot-foot")).map((f) => f.textContent?.includes("4 tok"))).toEqual([true, true]);

    // the pair table: the core's rows, its figures, its count of what is the same
    const table = await screen.findByRole("table", { name: "Token compare" });
    expect(last(OP.run_state)?.arguments).toEqual({ run_id: arenaRec.start.run_id, tokens: false, compare: { a: 0, b: 1 } });
    expect(Array.from(table.querySelectorAll("th")).map((th) => th.textContent)).toEqual(["#", "A token", "log-p", "H", "B token", "log-p", "H", "B - A"]);
    const first = Array.from(table.querySelectorAll("tbody tr")[0]?.querySelectorAll("td") ?? []).map((td) => td.textContent);
    expect(first).toEqual(["0", "ig", "-4.838", "5.804", "�", "-4.843", "5.812", "-0.00"]);
    expect(table.querySelectorAll("tbody tr").length).toBe(4);
    expect(document.querySelector(".cmp-pane .statsrow")?.textContent).toContain("same token 0 of 4");
    expect(document.querySelector(".cmp-pane .statsrow")?.textContent).toContain("first difference at #0");

    // `y`: a row of figures per slot and how far every two agree
    await user.keyboard("y");
    const all = await screen.findByRole("table", { name: "Token compare" });
    expect(Array.from(all.querySelectorAll("th")).map((th) => th.textContent)).toEqual([...d.columns.arena_summary.map((c) => c.label), "= A", "= B"]);
    const row = Array.from(all.querySelectorAll("tbody tr")[1]?.querySelectorAll("td") ?? []).map((td) => td.textContent);
    expect(row).toEqual(["B", "FP32", "Tiny dense (fixture)", "4", "-3.826", "45.9", "5.600", "-", "30.0", "#0", "0%", "100%"]);

    // the focused slot wins: the action table's flag, with the side that has the keyboard
    server.more[OP.run_flag] = () => ({ run_id: arenaRec.start.run_id, flag_ids: ["f"], report: { ledger: "tests/fixtures/root_tiny/flags/flags.jsonl", records: 1, flag: { id: "f", kind: "arena", label: "good", model: "tiny-dense", preview: "" } } });
    await user.keyboard("{ArrowRight}w");
    await waitFor(() => expect(last(OP.run_flag)?.arguments).toEqual({ run_id: arenaRec.start.run_id, winner: 1, ledger: "tests/fixtures/root_tiny/flags" }));
  });

  it("asks first when the slots would load more than the limit, and runs anyway in the arena's scope", async () => {
    serveArena();
    const asking: RunPlan = { ...plan, ask_first: { limit_bytes: 2 ** 20, estimate_bytes: 3 * 2 ** 30, exceeded: true, models: [{ model_id: "tiny-dense", bytes: 2 ** 30 }, { model_id: "tiny-moe", bytes: 2 ** 31 }] } };
    server.more[OP.run_plan] = () => asking;
    const user = await open(VIEW.arena);
    await waitFor(() => expect(chips().length).toBe(2));
    await user.keyboard("{Enter}");
    const dialog = await screen.findByRole("dialog", { name: "Memory guard" });
    expect(Array.from(dialog.querySelectorAll(".choice")).map((c) => c.textContent)).toEqual(d.dialogs.memory_guard[GUARD_DIALOG.arena].map((c) => c.key + c.label));
    expect(dialog.querySelector(".text")?.textContent).toContain("These slots would load about 3.00 GiB of weights");
    expect(dialog.querySelector(".sized")?.textContent).toBe("tiny-dense1.00 GiBtiny-moe2.00 GiB");
    expect(callsOf(OP.run_start).length).toBe(0);

    await user.keyboard("2");
    await waitFor(() => expect(last(OP.resources_policy)).toEqual({ op: OP.resources_policy, arguments: { scope: "session", policy: "off" }, scope: "arena" }));
    await waitFor(() => expect(callsOf(OP.run_start).length).toBe(1));
    await waitFor(() => expect(arenaRun.store.get().phase).toBe("running"));
    play(arenaRec.events);
    // the next run does not ask again; leaving the arena ends "this session"
    await user.keyboard("{Enter}");
    await waitFor(() => expect(callsOf(OP.run_start).length).toBe(2));
    expect(screen.queryByRole("dialog")).toBeNull();
    act(() => setView(VIEW.playground));
    await waitFor(() => expect(last(OP.resources_policy)).toEqual({ op: OP.resources_policy, arguments: { scope: "session", policy: "clear" }, scope: "arena" }));
  });
});

// ---------------------------------------------------------------------------------------- chat

describe("the chat", () => {
  /** An open conversation with nothing said yet, served; `state` is what `chat_state` answers. */
  function serveChat(): { state: ChatState } {
    const s = structuredClone(chatRec.state);
    const held = { state: { ...s, turns: 0, transcript: [], episodes: [], panel: s.panel ? { ...s.panel, last_turn: null, ctx: null } : undefined } as ChatState };
    server.more[OP.chat_open] = () => chatRec.open;
    server.more[OP.chat_state] = () => held.state;
    server.more[OP.chat_send] = () => chatRec.send;
    server.more[OP.chat_edit] = () => held.state;
    return held;
  }
  const rowText = (label: string) => Array.from(document.querySelectorAll(".chat-state .item.kv")).find((r) => r.querySelector(".muted")?.textContent === label)?.querySelector(".value")?.textContent;

  it("opens a conversation with the strip's values and draws the State panel from the core's panel", async () => {
    serveChat().state = chatRec.state;
    await open(VIEW.chat);
    await waitFor(() => expect(callsOf(OP.chat_open).length).toBe(1));
    // (the seed is left out: "Random seed every turn" is on)
    expect(last(OP.chat_open)?.arguments).toEqual({
      model: "tiny-dense",
      variant: { quant: "n64" },
      config: { kv_mode: "stream", history: "fit", reply_cap: 128, stop: "eos+end", card: "verbose", episodes: true, heuristics: true, exec_tags: true, sim_tools: true, auto_episode: true, system: "" },
      temperature: 0.7,
      top_p: 0.9,
    });
    await waitFor(() => expect(rowText("tier")).toBe("stranger  (2·aff + trust = 0)"));
    expect(rowText("name")).toBe("? (unknown)");
    expect(rowText("mood")).toBe("idle (1 of 26)");
    expect(document.querySelector(".chat-state .card")?.textContent).toBe(chatRec.state.panel?.card);
    expect(document.querySelector(".chat-state .meter .val")?.textContent).toBe("68 of 128 tokens");
    expect(rowText("last turn")).toBe("36 prompt = 0 reused + 36 fed");
    expect(rowText("N64 KV")).toBe("12 KiB now, 16 KiB at the cap");
    expect(Array.from(document.querySelectorAll(".chat-state .ruled.fold")).map((h) => h.textContent)).toEqual(["Identity, bond, mood", "Context", "Memory0 of 128", "Episodes1 of 32", "Tools0", "Session19 settings, folded", "Tokens32 rows, folded", "Not simulated1 row, folded", "Log1 row, folded"]);
    expect(rowText("#1")).toBe("u:hello;l:thatnacsor where");
    // the transcript: the turn, and under it what it cost
    expect(document.querySelector(".turn .said")?.textContent).toBe("hello");
    expect(document.querySelector(".turn .under")?.textContent).toBe("+ good- bad32 tokensseed 4max tokens");
    expect(document.querySelector(".tab[aria-selected=true] .info")?.textContent).toBe("1 turn");
  });

  it("sends a message, writes the reply as its events arrive, and Esc stops it", async () => {
    const held = serveChat();
    let answer: (turn: ChatTurn) => void = () => undefined;
    server.more[OP.chat_send] = () => new Promise<ChatTurn>((resolve) => (answer = resolve));
    const user = await open(VIEW.chat);
    await waitFor(() => expect(callsOf(OP.chat_open).length).toBe(1));
    // the keyboard starts in the message
    const box = screen.getByRole("textbox", { name: "Message" }) as HTMLTextAreaElement;
    await waitFor(() => expect(document.activeElement).toBe(box));
    await user.keyboard("hello{Enter}");
    await waitFor(() => expect(last(OP.chat_send)?.arguments).toEqual({ session_id: chatRec.open.session_id, user: "hello", pace: false }));
    expect(box.value).toBe("");
    expect(screen.getByRole("button", { name: /Stop$/ })).toBeTruthy();
    expect(document.querySelector(".turn .said")?.textContent).toBe("hello");

    const s = structuredClone(chatRec.state);
    held.state = { ...s, transcript: [{ ...(s.transcript?.[0] as ChatTurn), stop: null, raw: "", visible: "" }], panel: s.panel ? { ...s.panel, reply: { turn: 0, seed: 4, call_id: "w#1.9", pace: false, prime: null, queued: 0 } } : undefined };
    play(chatRec.events.slice(0, 9));
    const said = () => document.querySelectorAll(".turn .said")[1];
    // the visible reply is the sum of what the `text` events carried, nothing else
    const shown = chatRec.events.slice(0, 9).filter((e) => e.kind === "text").map((e) => String(e.data.visible)).join("");
    expect(shown.length).toBeGreaterThan(2);
    expect(said()?.textContent).toBe(shown);
    expect(said()?.querySelector(".cursor")).not.toBeNull();
    expect(document.querySelector(".turn .under")?.textContent).toBe("3 tokens");

    await user.keyboard("{Escape}");
    await waitFor(() => expect(vi.mocked(cancel)).toHaveBeenCalledTimes(1));

    held.state = chatRec.state;
    play(chatRec.events.slice(9));
    answer(chatRec.send);
    await waitFor(() => expect(statusText()).toBe("reply finished: max tokens"));
    await waitFor(() => expect(said()?.textContent).toBe(chatRec.send.visible));
    expect(said()?.querySelector(".cursor")).toBeNull();
    expect(screen.getByRole("button", { name: /Send$/ })).toBeTruthy();
  });

  it("edits the State panel's rows through chat_edit, by key and by pointer", async () => {
    const held = serveChat();
    held.state = chatRec.state;
    const user = await open(VIEW.chat);
    await waitFor(() => expect(rowText("name")).toBe("? (unknown)"));
    const pane = screen.getByLabelText("State", { selector: "section" });
    act(() => pane.focus());
    // the cursor starts on the first header: Down to name, Enter edits, Enter saves
    await user.keyboard("{ArrowDown}{Enter}");
    const field = await screen.findByRole("textbox", { name: "name" });
    await user.type(field, "Alice{Enter}");
    await waitFor(() => expect(last(OP.chat_edit)?.arguments).toEqual({ session_id: chatRec.open.session_id, op: "set_name", args: { name: "Alice" } }));
    // affinity: Right is one more, Left one less
    await user.keyboard("{ArrowDown}{ArrowDown}{ArrowRight}");
    await waitFor(() => expect(last(OP.chat_edit)?.arguments).toMatchObject({ op: "adjust_rel", args: { aff: 1 } }));
    await user.keyboard("{ArrowLeft}");
    await waitFor(() => expect(last(OP.chat_edit)?.arguments).toMatchObject({ op: "adjust_rel", args: { aff: -1 } }));
    // `a` adds a memory; `d` on an episode deletes it
    await user.keyboard("a");
    const add = await screen.findByRole("textbox", { name: "+ add" });
    await user.clear(add);
    await user.type(add, "like:tea=green tea{Enter}");
    await waitFor(() => expect(last(OP.chat_edit)?.arguments).toMatchObject({ op: "upsert_memory", args: { kind: "like", key: "tea", text: "green tea" } }));
    await user.click(Array.from(document.querySelectorAll(".chat-state .item.kv")).find((r) => r.querySelector(".muted")?.textContent === "#1") as HTMLElement);
    await user.keyboard("d");
    await waitFor(() => expect(last(OP.chat_edit)?.arguments).toMatchObject({ op: "delete_episode", args: { index: 0 } }));
    // Session unfolds; the context cap steps by the setting's own step from the conversation's value
    await user.click(screen.getByRole("button", { name: /^Session/ }));
    await user.click(Array.from(document.querySelectorAll(".chat-state .item.kv")).find((r) => r.querySelector(".muted")?.textContent === "ctx cap") as HTMLElement);
    await user.keyboard("{ArrowRight}");
    await waitFor(() => expect(last(OP.chat_edit)?.arguments).toMatchObject({ op: "set_config", args: { ctx_cap: 192 } }));
  });

  it("tells the conversation what the strip changed, and gives the cache back on leaving", async () => {
    serveChat();
    const user = await open(VIEW.chat);
    await waitFor(() => expect(callsOf(OP.chat_open).length).toBe(1));
    await waitFor(() => expect(document.querySelector(".chat-state .ruled.fold")).not.toBeNull());
    act(() => screen.getByLabelText("Transcript").focus());
    await user.keyboard("t");
    await waitFor(() => expect(last(OP.chat_edit)?.arguments).toEqual({ session_id: chatRec.open.session_id, op: "set_sampling", args: { temperature: 0.8 } }));
    await user.keyboard("q");
    await waitFor(() => expect(last(OP.chat_edit)?.arguments).toEqual({ session_id: chatRec.open.session_id, op: "set_model", args: { model: "tiny-dense", variant: { quant: "fp32" } } }));
    await user.keyboard("z");
    await waitFor(() => expect(last(OP.chat_edit)?.arguments).toMatchObject({ op: "set_sampling", args: { seed: 42 } }));
    await user.keyboard("n");
    await waitFor(() => expect(last(OP.chat_edit)?.arguments).toMatchObject({ op: "set_sampling", args: { pace: true } }));
    // the reply cap is the conversation's own: the setting of the strip follows it
    server.more[OP.chat_edit] = (args) => ({ ...chatRec.state, config: { ...chatRec.state.config, reply_cap: (args.args as { reply_cap?: number } | undefined)?.reply_cap ?? 6 } });
    await user.keyboard("m");
    await waitFor(() => expect(last(OP.chat_edit)?.arguments).toMatchObject({ op: "set_config", args: { reply_cap: 136 } }));
    await waitFor(() => expect(callsOf(OP.settings_set).some((c) => (c.arguments.values as Record<string, unknown> | undefined)?.[SETTING.chat_reply_cap] === 136)).toBe(true));

    act(() => setView(VIEW.playground));
    await waitFor(() => expect(last(OP.chat_edit)?.arguments).toEqual({ session_id: chatRec.open.session_id, op: "release" }));
  });

  it("talks to another model by key and from the Model menu's entry, and pins, deletes and reorders in the State panel", async () => {
    const held = serveChat();
    const s = structuredClone(chatRec.state);
    held.state = { ...s, memory: [{ index: 0, kind: "like", key: "tea", text: "green tea", importance: 7, valence: 2, pinned: false, model: false, locked: false }] };
    const user = await open(VIEW.chat);
    await waitFor(() => expect(rowText("like")).toBe("tea: green tea  i7 v+2"));
    const edits = () => callsOf(OP.chat_edit).map((c) => c.arguments);

    // from the transcript: `v` shows replies as the model wrote them, `i` goes to the message
    act(() => screen.getByLabelText("Transcript").focus());
    await user.keyboard("v");
    expect(screen.getByRole("button", { name: "raw replies" }).getAttribute("aria-pressed")).toBe("true");
    expect(statusText()).toBe("raw replies: tags and special tokens are shown");
    await user.keyboard("i");
    expect(document.activeElement).toBe(screen.getByRole("textbox", { name: "Message" }));

    // `]` from the transcript: the next runnable model, with the strip's variant
    act(() => screen.getByLabelText("Transcript").focus());
    await user.keyboard("]");
    await waitFor(() => expect(edits().at(-1)).toEqual({ session_id: chatRec.open.session_id, op: "set_model", args: { model: "tiny-moe", variant: { quant: "n64" } } }));
    expect(models.get().current).toBe("tiny-moe");

    // "Open in chat" from another view: the highlighted model is the one that is talked to
    act(() => setView(VIEW.playground));
    act(() => highlight("tiny-moe"));
    const before = edits().length;
    await act(() => perform(actionOf(d, ACTION.model_chat, VIEW.playground) as Action, 1));
    await waitFor(() => expect(screen.getByRole("tab", { selected: true }).textContent).toContain("3Chat"));
    await waitFor(() => expect(edits().slice(before).some((e) => e.op === "set_model" && (e.args as { model: string }).model === "tiny-moe")).toBe(true));

    // the State panel: `p` pins a memory, `d` deletes it, `s` puts Session first
    await waitFor(() => expect(rowText("like")).toBe("tea: green tea  i7 v+2"));
    await user.click(Array.from(document.querySelectorAll(".chat-state .item.kv")).find((r) => r.querySelector(".muted")?.textContent === "like") as HTMLElement);
    await user.keyboard("p");
    await waitFor(() => expect(edits().at(-1)).toMatchObject({ op: "pin", args: { index: 0, pinned: true } }));
    await user.keyboard("d");
    await waitFor(() => expect(edits().at(-1)).toMatchObject({ op: "delete_memory", args: { index: 0 } }));
    await user.keyboard("s");
    expect(document.querySelector(".chat-state .ruled.fold")?.textContent).toMatch(/^Session/);
    await user.keyboard("p");
    expect(statusText()).toBe("Only a memory can be pinned.");
  });

  it("takes a turn back into the box, and offers every token of the palette", async () => {
    const held = serveChat();
    held.state = chatRec.state;
    const user = await open(VIEW.chat);
    await waitFor(() => expect(document.querySelector(".turn")).not.toBeNull());
    server.more[OP.chat_edit] = () => ({ ...held.state, undone: { user: "hello" } });
    await user.click(screen.getByRole("button", { name: "undo" }));
    await waitFor(() => expect(last(OP.chat_edit)?.arguments).toEqual({ session_id: chatRec.open.session_id, op: "undo" }));
    await waitFor(() => expect(message.get()).toBe("hello"));
    await waitFor(() => expect(statusText()).toBe("turn taken back: your message is in the box again"));

    const box = screen.getByRole("textbox", { name: "Message" }) as HTMLTextAreaElement;
    act(() => box.focus());
    // (Ctrl-T is the browser's own on this platform: the table's twin is Alt-T)
    await user.keyboard("{Alt>}t{/Alt}");
    const dialog = await screen.findByRole("dialog", { name: "Token palette" });
    const all = [...d.tokens.specials.map((t) => t.text), ...d.tokens.moods.map((m) => `<mood:${m}>`)];
    expect(within(dialog).getAllByRole("option").map((o) => o.textContent)).toEqual(all);
    await user.keyboard("smile");
    expect(within(dialog).getAllByRole("option").map((o) => o.textContent)).toEqual(["<mood:smile>", "<mood:smile_closed>"]);
    await user.keyboard("{Enter}");
    await waitFor(() => expect(message.get()).toContain("<mood:smile>"));
    expect(screen.queryByRole("dialog")).toBeNull();
  });
});
