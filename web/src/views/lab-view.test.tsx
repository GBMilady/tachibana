import { act, cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { perform } from "../actions/effects";
import { call, cancel } from "../bus/client";
import type * as Client from "../bus/client";
import { BusError } from "../bus/errors";
import { dispatch } from "../bus/events";
import type * as Events from "../bus/events";
import { fakeServer, fixtures } from "../bus/fake";
import type { FakeServer } from "../bus/fake";
import evalJson from "../fixtures/eval_job.json";
import formsJson from "../fixtures/forms.json";
import { ACTION, OP, PANE, VIEW } from "../gen/ids";
import type { ActionId } from "../gen/ids";
import type { OpName } from "../gen/ops";
import { rowsOf } from "../lab/draft";
import { App } from "../shell/App";
import { jobs } from "../store/jobs";
import { formOf, lab, resetLab, selectOp } from "../store/lab";
import { models } from "../store/models";
import { resources } from "../store/resources";
import { settings } from "../store/settings";
import { ui } from "../store/store";
import { actionOf, tables } from "../store/tables";
import type { JobStatus } from "../types/common";
import type { BusEvent } from "../types/events";
import type { FormNode, ResultView } from "../types/lab";
import { listed, resetLabView } from "./Lab";

vi.mock("../bus/client", async (original) => ({ ...(await original<typeof Client>()), call: vi.fn(), cancel: vi.fn(async () => true) }));
vi.mock("../bus/events", async (original) => ({ ...(await original<typeof Events>()), startStream: vi.fn(() => ({ close: () => undefined })) }));

const forms = formsJson as unknown as Record<string, { op: string; fields: FormNode }>;
const rec = evalJson as unknown as { queued: JobStatus; events: Omit<BusEvent, "seq" | "at_ms">[]; status: JobStatus; view: ResultView };
const d = fixtures.describe;

let server: FakeServer;
let seq = 0;

const callsOf = (op: string) => server.calls.filter((c) => c.op === op);
const last = (op: string) => callsOf(op).at(-1);
const statusText = () => document.querySelector(".status .message")?.textContent ?? "";
const pane = (name: string) => screen.getByRole("region", { name });

// (jsdom reads as a browser on Windows or Linux, where Ctrl-R is the browser's own: the
// table's twin for "run the op" there is Alt-R)
async function open(): Promise<ReturnType<typeof userEvent.setup>> {
  history.replaceState(null, "", `#/${VIEW.lab}`);
  render(<App />);
  await screen.findByRole("tablist");
  return userEvent.setup();
}

function act_(id: ActionId): Promise<void> {
  const action = actionOf(d, id, VIEW.lab);
  if (!action) throw new Error(`the action table has no ${id}`);
  return perform(action, 1);
}

/** The row of a field in the arguments, by its name. */
function arg(name: string): HTMLElement {
  const found = within(screen.getByRole("listbox", { name: "Arguments" }))
    .getAllByRole("option")
    .find((o) => o.firstElementChild?.textContent?.replace("*", "") === name);
  if (!found) throw new Error(`no field named ${name}`);
  return found;
}

async function pick(user: ReturnType<typeof userEvent.setup>, op: string): Promise<void> {
  await user.click(within(pane("Operations")).getByText(op, { selector: ".mono" }));
  await waitFor(() => expect(formOf(op)?.root).toBeTruthy());
}

beforeEach(() => {
  server = fakeServer();
  vi.mocked(call).mockImplementation(server.answer as never);
  vi.mocked(cancel).mockClear();
  sessionStorage.clear();
  localStorage.clear();
  resetLab();
  resetLabView();
  jobs.set([]);
  tables.set(null);
  settings.set(null);
  resources.set(null);
  models.set({ root: "", list: [], current: "" });
  ui.set({ ready: false, failed: "", view: VIEW.playground, message: "", messageKind: "", pane: null, menu: null, balloon: null, dialog: null, lab: null });
  // the form of an operation is the tree the core gives for it
  server.more[OP.describe] = (args) => (typeof args.op === "string" ? { form: forms[args.op] } : d);
});

afterEach(cleanup);

describe("the lab", () => {
  it("lists every operation of the registry under its group, filters by name, and reads the form of the one it opens on", async () => {
    const user = await open();
    const ops = pane("Operations");
    const names = Array.from(ops.querySelectorAll('[role="option"] .mono')).map((el) => el.textContent);
    expect(names).toEqual(listed(d, { filter: "", group: null }).map((o) => o.name));
    expect(names.length).toBe(d.ops.length);
    expect(Array.from(ops.querySelectorAll(".group-name")).map((el) => el.textContent)).toEqual(d.groups.filter((_, g) => d.ops.some((o) => o.group === g)));
    // a job op says so at the right of its row
    const job = d.ops.find((o) => o.kind === "job")!;
    expect(within(ops).getByText(job.name, { selector: ".mono" }).parentElement?.textContent).toBe(`${job.name}job`);
    // it opens on the first operation: one describe for the form, one row a field
    const first = d.ops[0]!.name;
    await waitFor(() => expect(formOf(first)?.root).toBeTruthy());
    expect(last(OP.describe)?.arguments).toEqual({ what: ["form"], op: first });
    expect(within(screen.getByRole("listbox", { name: "Arguments" })).getAllByRole("option").length).toBe(forms[first]!.fields.children!.length);
    expect(screen.getByRole("button", { name: /Run op$/ })).toBeTruthy();
    expect(screen.getByRole("tab", { selected: true }).textContent).toBe("5Labno jobs");
    // typing in the operations pane filters; Esc shows every operation again
    ops.focus();
    await user.keyboard("latent");
    await waitFor(() => expect(Array.from(ops.querySelectorAll('[role="option"] .mono')).every((el) => el.textContent?.includes("latent"))).toBe(true));
    expect(ops.textContent).toContain(` of ${d.ops.length}`);
    await user.keyboard("{Escape}");
    await waitFor(() => expect(ops.querySelectorAll('[role="option"]').length).toBe(d.ops.length));
  });

  it("draws the form of every operation from its tree: a row a field, its kind in words, required fields marked", async () => {
    await open();
    for (const o of d.ops) {
      await act(async () => {
        await selectOp(o.name);
      });
      const root = formOf(o.name)!.root!;
      const rows = rowsOf(root);
      const shown = within(screen.getByRole("listbox", { name: "Arguments" })).queryAllByRole("option");
      expect(shown.length, o.name).toBe(rows.length);
      shown.forEach((el, i) => {
        const f = rows[i]!.field;
        expect(el.firstElementChild?.textContent, o.name).toBe(`${f.key}${f.required && rows[i]!.list === undefined ? "*" : ""}`);
        expect(el.lastElementChild?.textContent, o.name).toBe(f.node.tag);
      });
      expect(pane("Arguments").textContent).toContain(o.kind === "job" ? "runs as a job" : "returns at once");
    }
    expect(callsOf(OP.describe).filter((c) => c.arguments.op).length).toBe(d.ops.length);
  }, 15_000);

  it("fills the form with the editor of each field's kind, sends exactly what was set, and shows the result as its view", async () => {
    const user = await open();
    await pick(user, OP.generate);
    const result = { schema: "lain-eval/generate/v1", text: "..." };
    server.more[OP.generate] = () => result;
    server.more[OP.result_view] = () => rec.view;
    // a required field that is empty stops the run, by name
    pane("Arguments").focus();
    await user.keyboard("{Alt>}r{/Alt}");
    await waitFor(() => expect(statusText()).toBe("× generate was not run: prompt: required"));
    expect(callsOf(OP.generate).length).toBe(0);
    // a text is typed in place
    await user.click(arg("prompt").firstElementChild!);
    await user.keyboard("{Enter}");
    expect(ui.get().pane).toBe(PANE.lab_edit);
    await user.type(await screen.findByRole("textbox", { name: "prompt" }), "The Wired is{Enter}");
    // a number steps from its default and stops at its limits, or is typed
    await user.click(arg("max_tokens").firstElementChild!);
    await user.keyboard("{ArrowRight}{ArrowRight}");
    expect(arg("max_tokens").children[1]?.textContent).toContain("130");
    await user.keyboard("{Enter}");
    const count = await screen.findByRole("textbox", { name: "max_tokens" });
    await user.clear(count);
    await user.type(count, "8{Enter}");
    // a switch flips with Space, a choice walks with the arrows
    await user.click(arg("per_token").firstElementChild!);
    await user.keyboard(" ");
    await user.click(arg("stop").firstElementChild!);
    await user.keyboard("{ArrowRight}");
    // a model opens the picker on the models of the root
    await user.click(arg("model").firstElementChild!);
    await user.keyboard("{Enter}");
    const picker = await screen.findByRole("dialog", { name: "Pick a model for model" });
    expect(within(picker).getAllByRole("option").map((o) => o.querySelector(".mono")?.textContent)).toEqual(fixtures.models.models.map((m) => m.id));
    await user.keyboard("{Enter}");
    await waitFor(() => expect(arg("model").children[1]?.textContent).toBe(fixtures.models.models[0]!.id));
    // a group unfolds, and a field of it makes the group be sent
    await user.click(arg("variant").firstElementChild!);
    await user.keyboard("{Enter}");
    await user.click(arg("quant").firstElementChild!);
    await user.keyboard("{ArrowRight}");
    // Del leaves a field out again; a field edited as JSON sends the JSON
    await user.click(arg("stop").firstElementChild!);
    await user.keyboard("{Delete}");
    await user.click(arg("seed").firstElementChild!);
    await act_(ACTION.lab_form_raw);
    expect(arg("seed").lastElementChild?.textContent).toBe("json");
    await user.keyboard("{Enter}");
    await user.type(await screen.findByRole("textbox", { name: "seed" }), "7{Enter}");
    const stop = forms.generate!.fields.children!.find((c) => c.key === "stop")!;
    const quant = forms.generate!.fields.children!.find((c) => c.key === "variant")!.children!.find((c) => c.key === "quant")!;
    // (a choice with a default steps on from it; one without starts at its first)
    const stepped = quant.default === undefined ? quant.choices![0] : quant.choices![(quant.choices!.indexOf(quant.default) + 1) % quant.choices!.length];
    const sent = { prompt: "The Wired is", max_tokens: 8, per_token: true, model: fixtures.models.models[0]!.id, variant: { quant: stepped }, seed: 7 };
    expect(stop.choices!.length).toBeGreaterThan(1);

    await user.keyboard("{Alt>}r{/Alt}");
    await waitFor(() => expect(last(OP.generate)).toEqual({ op: OP.generate, arguments: sent, scope: "lab" }));
    // the result is shaped by the core, with the arguments it was made with
    await waitFor(() => expect(last(OP.result_view)?.arguments).toEqual({ result, op: OP.generate, arguments: sent }));
    const shown = pane("Result");
    await waitFor(() => expect(within(shown).getByRole("tablist").textContent).toBe(`summaryjson${rec.view.sections.map((s) => s.title).join("")}`));
    for (const f of rec.view.summary.fields) expect(within(shown).getByText(f.key, { selector: ".mono" })).toBeTruthy();
    for (const f of rec.view.summary.folded) expect(shown.textContent).toContain(`${f.key}${f.display}`);
    expect(statusText()).toBe("generate: done");
    // ] walks the tabs: the JSON keeps every digit, a section is drawn by its kind
    shown.focus();
    await user.keyboard("]");
    expect(shown.querySelector(".json")?.textContent).toContain(JSON.stringify(rec.view.title).slice(1, 6));
    await user.keyboard("]");
    expect(shown.querySelector('.section[data-kind="table"]')).toBeTruthy();
    await user.keyboard("{ArrowDown}");
    expect(shown.querySelectorAll("tbody tr")[1]?.getAttribute("aria-selected")).toBe("true");
    // x closes the result
    await user.keyboard("x");
    expect(screen.getByText("Run the op to see its result here.")).toBeTruthy();
  });

  it("runs a job op beside the others, follows it on its topic, shows its result when it ends, and cancels one that runs", async () => {
    const user = await open();
    await pick(user, OP.eval);
    server.more[OP.eval] = () => ({ ...rec.queued, state: "running" });
    server.more[OP.job_status] = () => ({ ...rec.queued, state: "running" });
    server.more[OP.result_view] = () => rec.view;
    server.more[OP.job_cancel] = () => rec.queued;
    await user.click(arg("out_dir").firstElementChild!);
    await user.keyboard("{Enter}");
    await user.type(await screen.findByRole("textbox", { name: "out_dir" }), "out/eval{Enter}");
    await user.keyboard("{Alt>}r{/Alt}");
    await waitFor(() => expect(last(OP.eval)).toEqual({ op: OP.eval, arguments: { out_dir: "out/eval" }, scope: "lab" }));
    const list = () => within(screen.getByRole("listbox", { name: "Jobs" })).getAllByRole("option");
    await waitFor(() => expect(list().length).toBe(1));
    expect(list()[0]!.textContent).toContain("evalrunning");
    // a job does not turn Run into Stop: another can be started beside it
    expect(screen.getByRole("button", { name: /Run op$/ })).toBeTruthy();
    expect(screen.getByRole("tab", { selected: true }).textContent).toBe("5Lab1 running");
    // c cancels the job under the cursor
    pane("Jobs").focus();
    await user.keyboard("c");
    await waitFor(() => expect(last(OP.job_cancel)?.arguments).toEqual({ job_id: rec.queued.job_id }));
    // its progress is the stream's; when it ends its result is shown
    act(() => {
      for (const e of rec.events) dispatch({ ...structuredClone(e), seq: ++seq, at_ms: seq } as BusEvent);
    });
    await waitFor(() => expect(last(OP.result_view)?.arguments).toEqual({ job_id: rec.queued.job_id }));
    await waitFor(() => expect(list()[0]!.textContent).toContain("evaldone"));
    expect(list()[0]!.textContent).toContain(`${rec.status.progress.done}/${rec.status.progress.total}`);
    await waitFor(() => expect(pane("Result").textContent).toContain(rec.view.title));
    expect(screen.getByRole("tab", { selected: true }).textContent).toBe("5Lab1 done");
    // Enter on a job opens what it has
    const before = callsOf(OP.result_view).length;
    await user.keyboard("{Enter}");
    await waitFor(() => expect(callsOf(OP.result_view).length).toBe(before + 1));
  });

  it("shows the result of a job that ended before its call answered, also while another job's result is on show", async () => {
    const user = await open();
    await pick(user, OP.eval);
    // the job is done by the time the page asks: no event of it will come
    const done = (id: string) => ({ ...rec.status, job_id: id });
    let n = 0;
    server.more[OP.eval] = () => ({ ...rec.queued, job_id: `eval-short-${++n}`, state: "running" });
    server.more[OP.job_status] = (args) => done(String(args.job_id));
    server.more[OP.result_view] = () => rec.view;
    await user.click(arg("out_dir").firstElementChild!);
    await user.keyboard("{Enter}");
    await user.type(await screen.findByRole("textbox", { name: "out_dir" }), "out/eval{Enter}");
    await user.keyboard("{Alt>}r{/Alt}");
    await waitFor(() => expect(last(OP.result_view)?.arguments).toEqual({ job_id: "eval-short-1" }));
    await waitFor(() => expect(within(screen.getByRole("listbox", { name: "Jobs" })).getAllByRole("option")[0]!.textContent).toContain("evaldone"));
    // a second job, with the first one's result on show
    await user.keyboard("{Alt>}r{/Alt}");
    await waitFor(() => expect(last(OP.result_view)?.arguments).toEqual({ job_id: "eval-short-2" }));
    expect(callsOf(OP.result_view).length).toBe(2);
  });

  it("stops a call that has not answered, and asks with the memory-guard dialog when the governor refused", async () => {
    const user = await open();
    await pick(user, OP.tokenize);
    let answer: (v: unknown) => void = () => undefined;
    server.more[OP.tokenize] = () => new Promise((resolve) => (answer = resolve));
    pane("Arguments").focus();
    await user.keyboard("{Alt>}r{/Alt}");
    // while the call blocks the button reads Stop, and the call stands in the jobs pane
    await waitFor(() => expect(screen.getByRole("button", { name: /Stop$/ })).toBeTruthy());
    expect(within(screen.getByRole("listbox", { name: "Jobs" })).getAllByRole("option")[0]!.textContent).toContain("tokenizecalling");
    await user.keyboard("{Escape}");
    await waitFor(() => expect(vi.mocked(cancel)).toHaveBeenCalledTimes(1));
    expect(vi.mocked(cancel).mock.calls[0]![0]).toBe(lab.get().calls[0]!.callId);
    server.more[OP.result_view] = () => rec.view;
    act(() => answer({ schema: "lain-eval/tokenize/v1" }));
    await waitFor(() => expect(screen.getByRole("button", { name: /Run op$/ })).toBeTruthy());
    // a refusal of the memory guard: the dialog with the governor's numbers, and the call again past it
    let refused = true;
    server.more[OP.tokenize] = () => {
      if (refused) throw new BusError("resource_refused", "no room", { message: "no room for this call", needed_bytes: 2 ** 30, plan: "tokenize" });
      return { schema: "lain-eval/tokenize/v1" };
    };
    await user.keyboard("{Alt>}r{/Alt}");
    const dialog = await screen.findByRole("dialog", { name: "Memory guard" });
    expect(dialog.textContent).toContain("tokenize was not run.");
    expect(dialog.textContent).toContain("1.00 GiB");
    refused = false;
    await user.keyboard("1");
    await waitFor(() => expect(last(OP.tokenize)?.arguments).toEqual({ mem_guard: "off" }));
    // what the core refuses as a usage error is said in its words
    server.more[OP.tokenize] = () => {
      throw new BusError("bad_args", "tokenize: give one of text and ids");
    };
    pane("Arguments").focus();
    await user.keyboard("{Alt>}r{/Alt}");
    await waitFor(() => expect(statusText()).toBe("× tokenize: tokenize: give one of text and ids"));
  });

  it("saves and loads a form and opens a result file through the core, and edits the whole form as JSON", async () => {
    const user = await open();
    await pick(user, OP.tokenize);
    await user.click(arg("text").firstElementChild!);
    await user.keyboard("{Enter}");
    await user.type(await screen.findByRole("textbox", { name: "text" }), "The Wired{Enter}");
    // Ctrl-S: a path is asked for, and the core writes the file
    server.more[OP.form_save] = (args) => ({ path: args.path, bytes: 99 });
    await user.keyboard("{Control>}s{/Control}");
    await user.type(within(await screen.findByRole("dialog", { name: "Save the form" })).getByRole("textbox", { name: "file" }), "forms/tok.json{Enter}");
    await waitFor(() => expect(last(OP.form_save)?.arguments).toEqual({ op: OP.tokenize, arguments: { text: "The Wired" }, path: "forms/tok.json" }));
    await waitFor(() => expect(statusText()).toBe("form saved to forms/tok.json   (99 bytes)"));
    // Ctrl-O: the file names the operation and its arguments; a property the form has no field for keeps the form as JSON
    server.more[OP.form_load] = (args) => ({ path: args.path, op: OP.generate, arguments: { prompt: "Present day", max_tokens: 4, variant: { quant: "fp32" } } });
    await user.keyboard("{Control>}o{/Control}");
    await user.type(within(await screen.findByRole("dialog", { name: "Load a form" })).getByRole("textbox", { name: "file" }), "forms/gen.json{Enter}");
    await waitFor(() => expect(lab.get().op).toBe(OP.generate));
    await waitFor(() => expect(arg("prompt").children[1]?.textContent).toBe("Present day"));
    expect(arg("max_tokens").children[1]?.textContent).toContain("4");
    expect(statusText()).toBe("form loaded from forms/gen.json: generate, 3 arguments");
    // the whole form as JSON, edited, and run
    await act_(ACTION.lab_form_raw_all);
    const box = await screen.findByRole("textbox", { name: "The arguments of generate as JSON" });
    expect(JSON.parse((box as HTMLTextAreaElement).value)).toEqual({ prompt: "Present day", max_tokens: 4, variant: { quant: "fp32" } });
    await user.clear(box);
    await user.type(box, '{{"prompt": "typed as JSON", "surprise": 1}');
    server.more[OP.generate] = () => ({ schema: "lain-eval/generate/v1" });
    server.more[OP.result_view] = () => rec.view;
    await user.keyboard("{Alt>}r{/Alt}");
    await waitFor(() => expect(last(OP.generate)?.arguments).toEqual({ prompt: "typed as JSON", surprise: 1 }));
    // back to the fields: an argument the form has no field for keeps it JSON, and says so
    await act_(ACTION.lab_form_raw_all);
    await waitFor(() => expect(statusText()).toContain("the form stays JSON"));
    // Ctrl-P: a result file is shaped by the core from its path
    await user.keyboard("{Control>}p{/Control}");
    await user.type(within(await screen.findByRole("dialog", { name: "Open a result file" })).getByRole("textbox", { name: "file" }), "reports/eval/result.json{Enter}");
    await waitFor(() => expect(last(OP.result_view)?.arguments).toEqual({ path: "reports/eval/result.json" }));
  });

  it("opens on an operation the shell names with its model filled in, and on a group of the Tools menu", async () => {
    const user = await open();
    await user.keyboard("1");
    const info = actionOf(d, ACTION.model_info, VIEW.playground)!;
    await act(async () => {
      await perform(info, 1);
    });
    await waitFor(() => expect(lab.get().op).toBe(OP.model_info));
    await waitFor(() => expect(arg("model").children[1]?.textContent).toBe(models.get().current));
    expect(screen.getByRole("tab", { selected: true }).textContent).toContain("5Lab");
    await waitFor(() => expect(statusText()).toContain(`model_info: model is ${models.get().current}. Run op runs it.`));
    // a group: only its operations are listed, until typing or Esc
    act(() => ui.set({ ...ui.get(), lab: { group: 2, fill: {}, n: 99 } }));
    const ops = pane("Operations");
    await waitFor(() => expect(ops.querySelectorAll('[role="option"]').length).toBe(d.ops.filter((o) => o.group === 2).length));
    expect(ops.textContent).toContain(`only ${d.groups[2]}`);
    expect(d.ops.filter((o) => o.group === 2).map((o) => o.name as OpName)).toContain(lab.get().op);
  });
});
