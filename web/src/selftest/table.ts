// The table views' part of the page's self-test (the runner is `selftest/index.ts`, which
// is another package's: it imports `tableSteps` and runs them in order, as it runs the
// run views' `runSteps`). Each step drives the real page against the server it was served
// by: it does what a person would do (the view's Run, a key of the pane), waits for what
// the core says, and reads the page.
//
// What a step may write is refused before it starts: the eval step runs only when the
// reports directory in force is outside the models root, and the settings step only on a
// server that has no settings file to save to (start it with --no-settings). The lab's
// job is one that writes nothing unless it is given a directory, and it is given none.

import { runStop, setView } from "../actions/effects";
import { OP, PANE, SETTING, VIEW } from "../gen/ids";
import type { PaneId, ViewId } from "../gen/ids";
import type { OpName } from "../gen/ops";
import { evalRun, isLive } from "../store/evalRun";
import { jobs } from "../store/jobs";
import { fillForm, lab, selectOp } from "../store/lab";
import { models } from "../store/models";
import { rowOf, settings } from "../store/settings";
import { patch, ui } from "../store/store";
import { tables } from "../store/tables";
import type { SelftestStep } from "./run";

/** Waits until `ready` holds; fails with `what` when it does not within `ms`. */
async function until(ready: () => boolean, what: string, ms = 30000): Promise<void> {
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

/** A key pressed in the pane that has the keyboard, as a person presses it. */
function press(key: string): void {
  (document.activeElement ?? document.body).dispatchEvent(new KeyboardEvent("keydown", { key, bubbles: true, cancelable: true }));
}

function focus(pane: PaneId): void {
  const el = document.querySelector<HTMLElement>(`section[data-pane="${pane}"]`);
  check(el !== null, `the pane ${pane} is on the page`);
  el?.focus();
  // A window that is not in front moves the focus without telling anyone (no focus event),
  // and the page learns which pane has the keyboard from that event: say it here, so the
  // self-test holds in a window nobody is looking at.
  patch(ui, { pane });
}

const text = (selector: string) => document.querySelector(selector)?.textContent ?? "";

/** The Lab's form of an operation, filled, and Run pressed. */
async function runInLab(op: OpName, args: Record<string, unknown>): Promise<void> {
  await show(VIEW.lab);
  await selectOp(op);
  await fillForm(op, args);
  check(lab.get().op === op, `the Lab's form is ${op}`);
  check(document.querySelectorAll('[aria-label="Arguments"] [role="option"]').length > 0, `the form of ${op} has rows`);
  runStop();
}

export const tableSteps: SelftestStep[] = [
  {
    name: "eval: the suite runs to its end, row by row, and the best row is marked",
    run: async () => {
      const d = tables.get();
      const reports = rowOf(settings.get(), SETTING.paths_reports)?.effective ?? "";
      check(reports !== "", "a reports directory is in force");
      // a report is a file: never under the models root this page was served on
      check(!d || !reports.startsWith(d.about.root), `the eval step writes a report: point the setting Reports directory outside the models root (${reports} is inside it)`);
      await show(VIEW.eval);
      check(!isLive(evalRun.get()), "no eval runs when the step begins");
      const before = evalRun.get().jobId;
      runStop();
      await until(() => evalRun.get().jobId !== "" && evalRun.get().jobId !== before, "the eval job to start");
      await until(() => evalRun.get().phase === "done" && evalRun.get().report !== null, "the eval job to end and its report to be known", 120000);
      const m = evalRun.get();
      check(m.rows.length > 0, "the eval has rows");
      check(document.querySelectorAll(".eval-table tbody tr").length === m.rows.length, "the table has a row for every row of the job");
      check(document.querySelectorAll(".eval-table thead th").length === (d?.columns.eval.length ?? 0), "the table has the columns describe names");
      check(m.best === null || document.querySelectorAll(".eval-table .best-mark").length === 1, "the best row carries the mark");
      check(text(".strip .note").includes(m.report?.md ?? "\u0000"), "the strip names the report");
      check(jobs.get().some((j) => j.job_id === m.jobId && j.state === "done"), "the job is in the Lab's list, done");
    },
  },
  {
    name: "lab: a sync op runs from its form and its result is shown as its view",
    run: async () => {
      await runInLab(OP.tokenize, { text: "Signal processing is <b>not</b> markup" });
      await until(() => lab.get().shown?.view.op === OP.tokenize && lab.get().calls.length === 0, "the result of tokenize");
      check(text('[aria-label="Parts of the result"]').startsWith("summaryjson"), "the result has its summary and its JSON");
      check(document.querySelector(`[data-pane="${PANE.result}"] b`) === null, "markup in an argument stays text in the result");
    },
  },
  {
    name: "lab: a job runs beside the others and its result is shown when it ends",
    run: async () => {
      const model = models.get().list.find((m) => m.support.status === "ok");
      check(model !== undefined, "a model that can run");
      const before = lab.get().mine.length;
      // (no out_dir: this job writes nothing)
      await runInLab(OP.bench, { models: [model?.id], new_tokens: 4, repeats: 1, warmup: 0, seed: 1, prompt_tokens: [8] });
      await until(() => lab.get().mine.length === before + 1, "the bench job to start");
      const id = lab.get().mine[before] ?? "";
      check(document.querySelector('[aria-label="Jobs"] [role="option"]') !== null, "the job is in the jobs pane");
      await until(() => jobs.get().find((j) => j.job_id === id)?.state === "done", "the bench job to end", 120000);
      await until(() => lab.get().shown?.source.kind === "job" && lab.get().shown?.view.op === OP.bench, "the result of the job to be shown");
      // the result pane walks its sections with the pane's own key
      focus(PANE.result);
      const tabs = lab.get().shown?.view.sections.length ?? 0;
      press("]");
      press("]");
      await until(() => lab.get().tab === (tabs > 0 ? 0 : -2), "the result's tabs to follow the key");
    },
  },
  {
    name: "settings: a switch is changed and put back, and the row follows",
    run: async () => {
      check(!settings.get()?.save_target, "the settings step changes a setting: run the self-test on a server without a settings file (--no-settings)");
      await show(VIEW.settings);
      const before = rowOf(settings.get(), SETTING.display_hints);
      check(before !== undefined && before.type === "boolean", "the setting to change is a switch");
      const name = before?.name ?? "";
      const row = Array.from(document.querySelectorAll<HTMLElement>('[aria-label="Settings"] [role="option"]')).find((el) => el.firstElementChild?.textContent === name);
      check(row !== undefined, `the settings list has the row ${name}`);
      (row?.firstElementChild as HTMLElement | undefined)?.click();
      focus(PANE.settings);
      press(" ");
      await until(() => rowOf(settings.get(), SETTING.display_hints)?.value !== before?.value, "the switch to change");
      check(document.documentElement.dataset.hints === (before?.value === true ? "off" : "on"), "the page follows the changed setting");
      press("Delete");
      await until(() => rowOf(settings.get(), SETTING.display_hints)?.value === before?.value, "the switch to be back");
      check((row?.children[1]?.textContent ?? "").includes(before?.shown ?? "\u0000"), "the row shows the value again");
    },
  },
];
