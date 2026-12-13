import { act, cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { call } from "../bus/client";
import type * as Client from "../bus/client";
import { BusError } from "../bus/errors";
import { dispatch } from "../bus/events";
import type * as Events from "../bus/events";
import { fakeServer, fixtures } from "../bus/fake";
import type { FakeServer } from "../bus/fake";
import evalJson from "../fixtures/eval_job.json";
import { OP, SETTING, VIEW } from "../gen/ids";
import { App } from "../shell/App";
import { evalRun, resetEval } from "../store/evalRun";
import { jobs } from "../store/jobs";
import { models } from "../store/models";
import { resources } from "../store/resources";
import { rowOf, settings } from "../store/settings";
import { ui } from "../store/store";
import { tables } from "../store/tables";
import type { JobStatus } from "../types/common";
import type { EvalRow, EvalStatus } from "../types/eval";
import type { BusEvent } from "../types/events";
import { ordered, resetEvalView, sortOf } from "./Eval";

vi.mock("../bus/client", async (original) => ({ ...(await original<typeof Client>()), call: vi.fn(), cancel: vi.fn(async () => true) }));
vi.mock("../bus/events", async (original) => ({ ...(await original<typeof Events>()), startStream: vi.fn(() => ({ close: () => undefined })) }));

type Recording = Omit<BusEvent, "seq" | "at_ms">[];
const rec = evalJson as unknown as { queued: JobStatus; events: Recording; status: EvalStatus };
const id = rec.queued.job_id;
const results = rec.status.result!.report.results;
const columns = fixtures.describe.columns.eval;
const reports = rowOf(fixtures.settings, SETTING.paths_reports)!.effective;

let server: FakeServer;
let seq = 0;

function play(events: Recording): void {
  act(() => {
    for (const e of events) dispatch({ ...structuredClone(e), seq: ++seq, at_ms: seq } as BusEvent);
  });
}

const callsOf = (op: string) => server.calls.filter((c) => c.op === op);
const last = (op: string) => callsOf(op).at(-1);
const statusText = () => document.querySelector(".status .message")?.textContent ?? "";
const bodyRows = () => Array.from(document.querySelectorAll<HTMLTableRowElement>(".eval-table tbody tr"));
const cellsOf = (tr: HTMLTableRowElement) => Array.from(tr.cells).map((c) => c.textContent ?? "");

async function open(): Promise<ReturnType<typeof userEvent.setup>> {
  history.replaceState(null, "", `#/${VIEW.eval}`);
  render(<App />);
  await screen.findByRole("tablist");
  return userEvent.setup();
}

/** The recorded job, served: `eval` answers with its first status, `job_status` with what is held. */
function serveJob(): { status: EvalStatus } {
  const held = { status: rec.queued as unknown as EvalStatus };
  server.more[OP.eval] = () => rec.queued;
  server.more[OP.job_status] = () => held.status;
  server.more[OP.job_cancel] = () => held.status;
  return held;
}

beforeEach(() => {
  server = fakeServer();
  vi.mocked(call).mockImplementation(server.answer as never);
  sessionStorage.clear();
  localStorage.clear();
  resetEval();
  resetEvalView();
  jobs.set([]);
  tables.set(null);
  settings.set(null);
  resources.set(null);
  models.set({ root: "", list: [], current: "" });
  ui.set({ ready: false, failed: "", view: VIEW.playground, message: "", messageKind: "", pane: null, menu: null, balloon: null, dialog: null, lab: null });
});

afterEach(cleanup);

describe("the eval view", () => {
  it("draws the columns describe names, starts the eval job into the reports directory in force, and fills the table from its events", async () => {
    const held = serveJob();
    const user = await open();
    const heads = Array.from(document.querySelectorAll(".eval-table thead th")).map((th) => th.textContent);
    expect(heads).toEqual(columns.map((c) => c.label));
    expect(screen.getByText("Press Run eval to score every model.")).toBeTruthy();
    expect(screen.getByRole("tab", { selected: true }).textContent).toBe("4Evalnot run");
    expect(reports).toBeTruthy();

    await user.keyboard("{Enter}");
    await waitFor(() => expect(last(OP.eval)?.arguments).toEqual({ builtin: true, files: [], out_dir: reports }));
    await waitFor(() => expect(screen.getByRole("button", { name: /Stop$/ })).toBeTruthy());
    expect(screen.getByText("Scoring the first row.")).toBeTruthy();

    // the rows arrive one by one; the tab and the readout follow the progress
    const first = rec.events.findIndex((e) => e.kind === "partial");
    play(rec.events.slice(0, first + 1));
    expect(bodyRows().length).toBe(1);
    expect(screen.getByRole("tab", { selected: true }).textContent).toMatch(/^4Eval\d+ %$/);
    expect(document.querySelector(".eval-table .meter")).toBeTruthy();
    expect(document.querySelector(".best-mark")).toBeNull();

    held.status = rec.status;
    play(rec.events.slice(first + 1));
    await waitFor(() => expect(evalRun.get().report).not.toBeNull());
    // (the status is read right after the start, and when the stream says the job ended)
    expect(callsOf(OP.job_status).length).toBe(2);
    // every cell is the row's field of the column's id, with the column's decimals
    const shown = bodyRows();
    expect(shown.length).toBe(results.length);
    shown.forEach((tr, i) => {
      const row = results[i] as unknown as Record<string, unknown>;
      const want = columns.map((c) => {
        const v = row[c.id];
        const text = typeof v === "number" && c.digits !== undefined ? v.toFixed(c.digits) : v === null || v === undefined ? "-" : String(v);
        return i === rec.status.result?.best.n64_ce && c.id === "ce" ? `◆ ${text}` : text;
      });
      expect(cellsOf(tr)).toEqual(want);
    });
    // the mark is the result's, the report's place the result's
    expect(document.querySelectorAll(".best-mark").length).toBe(1);
    expect(statusText()).toBe(`eval report written: ${rec.status.result?.artifacts.md}`);
    expect(document.querySelector(".strip .note")?.textContent).toBe(`report ${rec.status.result?.artifacts.md}`);
    expect(screen.getByRole("tab", { selected: true }).textContent).toBe(`4Eval${results.length} rows`);
    expect(screen.getByRole("button", { name: /Run eval$/ })).toBeTruthy();
    // the detail of the cursor row: its prompts and figures
    const detail = screen.getByRole("region", { name: "Detail" });
    for (const p of results[0]!.prompts) expect(within(detail).getByText(p.id)).toBeTruthy();
    expect(detail.textContent).toContain(`row 1 of ${results.length}`);
    expect(detail.textContent).toContain("ReLU² active neurons by layer");
    expect(detail.querySelectorAll(".bars .meter").length).toBe(results[0]!.relu2_active_pct_by_layer!.length);
  });

  it("orders the rows by the setting eval.sort, and remembers a new order as that setting", async () => {
    const held = serveJob();
    held.status = rec.status;
    const user = await open();
    await user.keyboard("{Enter}");
    play(rec.events);
    await waitFor(() => expect(bodyRows().length).toBe(results.length));
    const ce = columns.find((c) => c.id === "ce")!;
    // a click on a head: lowest first, then highest first, then run order
    await user.click(screen.getByRole("columnheader", { name: ce.label }));
    await waitFor(() => expect(last(OP.settings_set)?.arguments).toEqual({ values: { [SETTING.eval_sort]: "ce asc" }, scope: "session" }));
    const byCe = [...results].sort((a, b) => a.ce - b.ce).map((r) => r.ce.toFixed(ce.digits));
    await waitFor(() => expect(bodyRows().map((tr) => cellsOf(tr)[2]?.replace("◆ ", ""))).toEqual(byCe));
    expect(screen.getByRole("columnheader", { name: ce.label }).getAttribute("aria-sort")).toBe("ascending");
    expect(statusText()).toBe(`sorted by ${ce.label}, lowest first`);
    await user.click(screen.getByRole("columnheader", { name: ce.label }));
    await waitFor(() => expect(last(OP.settings_set)?.arguments).toEqual({ values: { [SETTING.eval_sort]: "ce desc" }, scope: "session" }));
    await waitFor(() => expect(bodyRows().map((tr) => cellsOf(tr)[2]?.replace("◆ ", ""))).toEqual([...byCe].reverse()));
    await user.click(screen.getByRole("columnheader", { name: ce.label }));
    await waitFor(() => expect(last(OP.settings_set)?.arguments).toEqual({ values: { [SETTING.eval_sort]: "run" }, scope: "session" }));
    // o walks the columns, O reverses; keys pressed one after another step on from each other
    await user.keyboard("oooO");
    await waitFor(() => expect(last(OP.settings_set)?.arguments).toEqual({ values: { [SETTING.eval_sort]: "ce desc" }, scope: "session" }));
    await waitFor(() => expect(screen.getByRole("columnheader", { name: ce.label }).getAttribute("aria-sort")).toBe("descending"));
    // the setting names a column by its label or its id, as the terminal writes it
    const value = (v: string) => ({ ...fixtures.settings, settings: fixtures.settings.settings.map((r) => (r.key === SETTING.eval_sort ? { ...r, value: v } : r)) });
    expect(sortOf(value("val ce desc"), columns)).toEqual({ column: "val_ce", descending: true });
    expect(sortOf(value("n64_tps asc"), columns)).toEqual({ column: "n64_tps", descending: false });
    expect(sortOf(value("run"), columns)).toBeNull();
    // a row without the figure stands last either way
    const rows = [{ ce: 2, val_ce: null }, { ce: 1, val_ce: 3 }, { ce: 3, val_ce: 1 }] as unknown as EvalRow[];
    expect(ordered(rows, { column: "val_ce", descending: false }).map((r) => r.index)).toEqual([2, 1, 0]);
    expect(ordered(rows, { column: "val_ce", descending: true }).map((r) => r.index)).toEqual([1, 2, 0]);
  });

  it("stops the job with Esc, keeps the rows that arrived, and says no report was written", async () => {
    const held = serveJob();
    const user = await open();
    await user.keyboard("{Enter}");
    const first = rec.events.findIndex((e) => e.kind === "partial");
    play(rec.events.slice(0, first + 1));
    await waitFor(() => expect(bodyRows().length).toBe(1));
    await user.keyboard("{Escape}");
    await waitFor(() => expect(last(OP.job_cancel)?.arguments).toEqual({ job_id: id }));
    held.status = { ...(rec.queued as unknown as EvalStatus), state: "cancelled", partial: results.slice(0, 1) };
    play([{ topic: `job:${id}`, kind: "state", data: { state: "cancelled" } }]);
    await waitFor(() => expect(statusText()).toBe("stopped: 1 row kept, no report written"));
    expect(bodyRows().length).toBe(1);
    expect(screen.getByRole("button", { name: /Run eval$/ })).toBeTruthy();
    expect(document.querySelector(".strip .note")).toBeNull();
  });

  it("makes the cursor row's model the highlighted model, so that the Model menu and Space act on it", async () => {
    const held = serveJob();
    // two models: the second row is another model's
    const second = { ...results[1]!, model_id: "tiny-moe" };
    held.status = { ...rec.status, result: { ...rec.status.result!, report: { ...rec.status.result!.report, results: [results[0]!, second] } } };
    const user = await open();
    await user.keyboard("{Enter}");
    play(rec.events);
    await waitFor(() => expect(evalRun.get().report).not.toBeNull());
    await user.keyboard("{ArrowDown}");
    expect(bodyRows()[1]?.getAttribute("aria-selected")).toBe("true");
    expect(models.get().current).toBe("tiny-moe");
    expect(screen.getByRole("region", { name: "Detail" }).textContent).toContain("row 2 of 2");
    await user.keyboard(" ");
    expect((await screen.findByRole("dialog", { name: "Model actions" })).textContent).toContain(models.get().list.find((m) => m.id === "tiny-moe")?.display_name);
  });

  it("adds an eval file after the core read it as prompts, and says so when the core refuses it", async () => {
    const user = await open();
    server.more[OP.prompts] = (args) => ({ prompts: [{ id: "a" }, { id: "b" }], files: [{ path: (args.files as string[])[0], prompts: 2 }] });
    await user.keyboard("f");
    const dialog = await screen.findByRole("dialog", { name: "Add an eval file" });
    await user.type(within(dialog).getByRole("textbox", { name: "file" }), "more.jsonl{Enter}");
    await waitFor(() => expect(last(OP.prompts)?.arguments).toEqual({ builtin: false, files: ["more.jsonl"] }));
    await waitFor(() => expect(last(OP.settings_set)?.arguments).toEqual({ values: { [SETTING.eval_files]: ["more.jsonl"] }, scope: "session" }));
    await waitFor(() => expect(statusText()).toBe("added more.jsonl: 2 prompts, scored at the next run"));
    // the strip's lead is the setting, and the next run scores the file
    expect(document.querySelector(".strip .lead")?.textContent).toBe("filesmore.jsonl");
    serveJob();
    await user.keyboard("{Enter}");
    await waitFor(() => expect(last(OP.eval)?.arguments).toEqual({ builtin: true, files: ["more.jsonl"], out_dir: reports }));
    server.more[OP.prompts] = () => {
      throw new BusError("bad_args", "prompts: nope.bin is not a prompt file");
    };
    const before = callsOf(OP.settings_set).length;
    await user.keyboard("f");
    await user.type(within(await screen.findByRole("dialog", { name: "Add an eval file" })).getByRole("textbox", { name: "file" }), "nope.bin{Enter}");
    await waitFor(() => expect(statusText()).toBe("× Add an eval file: prompts: nope.bin is not a prompt file"));
    expect(callsOf(OP.settings_set).length).toBe(before);
    // x clears the files: the table's own call
    await user.keyboard("x");
    await waitFor(() => expect(last(OP.settings_set)?.arguments).toEqual({ values: { [SETTING.eval_files]: null }, scope: "session" }));
  });

  it("asks with the memory-guard dialog when the governor refused the job, and runs again past the guard", async () => {
    const held = serveJob();
    const user = await open();
    await user.keyboard("{Enter}");
    await waitFor(() => expect(callsOf(OP.eval).length).toBe(1));
    held.status = { ...(rec.queued as unknown as EvalStatus), state: "failed", error: "resource_refused: no room for the suite", resource_refused: { message: "no room for the suite", needed_bytes: 3 * 2 ** 30, plan: "eval" } };
    play([{ topic: `job:${id}`, kind: "state", data: { state: "failed", error: "resource_refused: no room for the suite" } }]);
    const dialog = await screen.findByRole("dialog", { name: "Memory guard" });
    expect(dialog.textContent).toContain("The eval suite was not started.");
    expect(dialog.textContent).toContain("no room for the suite");
    expect(dialog.textContent).toContain("3.00 GiB");
    await user.keyboard("1");
    await waitFor(() => expect(last(OP.eval)?.arguments).toEqual({ builtin: true, files: [], out_dir: reports, mem_guard: "off" }));
  });

  it("finds its job again after a reload, and keeps markup in a model id as text", async () => {
    const lt = "<";
    const hostile = `${lt}img ${"sr"}c=x onerror="document.title=1">`;
    sessionStorage.setItem("tachibana.eval.job", id);
    server.more[OP.job_status] = () => ({ ...rec.status, result: { ...rec.status.result!, report: { ...rec.status.result!.report, results: [{ ...results[0]!, model_id: hostile, variant: hostile }] } } });
    await open();
    await waitFor(() => expect(bodyRows().length).toBe(1));
    expect(last(OP.job_status)?.arguments).toEqual({ job_id: id });
    expect(cellsOf(bodyRows()[0]!).slice(0, 2)).toEqual([hostile, hostile]);
    expect(document.querySelector("img, [onerror]")).toBeNull();
    expect(document.title).not.toMatch(/1/);
  });
});
