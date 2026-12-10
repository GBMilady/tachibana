// The runner of the page's self-test: a separate chunk that the server sends only when it
// was started with --selftest, loaded by `/?selftest=1` (see `main.tsx`). It runs the steps
// of the run views (`run.ts`) and of the table views (`table.ts`) in order against the
// server that served the page, each step doing what a person would do and reading the page
// afterwards, and it writes the outcome where a person or a script can read it: the page's
// title becomes `selftest: N passed, M failed`, and the steps are listed at the foot of the
// page with what each failure said.
//
// `/?selftest=1&reports=<directory>` names a scratch directory for the one step that
// writes (the eval suite's report). It is set as the reports directory of this session
// only, before the first step; without it that step refuses to start rather than write into
// a models root, and is counted as failed. Nothing else is written: the steps change
// settings of the session and put them back.

import { call } from "../bus/client";
import { OP, SETTING } from "../gen/ids";
import { loadSettings } from "../store/settings";
import { ui } from "../store/store";
import { runSteps } from "./run";
import type { SelftestStep } from "./run";
import { tableSteps } from "./table";

interface Outcome {
  name: string;
  failed: string | null;
  ms: number;
}

function report(done: Outcome[], total: number): void {
  const failed = done.filter((o) => o.failed !== null).length;
  const running = done.length < total;
  document.title = running ? `selftest: running ${done.length + 1} of ${total}` : `selftest: ${done.length - failed} passed, ${failed} failed`;
  let list = document.querySelector<HTMLPreElement>("pre.selftest-report");
  if (!list) {
    list = document.createElement("pre");
    list.className = "selftest-report";
    document.body.appendChild(list);
  }
  // (text, never markup: a failure may quote a prompt with a tag in it)
  list.textContent = [document.title, ...done.map((o) => `${o.failed === null ? "ok    " : "FAILED"}  ${o.name}  (${o.ms} ms)${o.failed === null ? "" : `\n        ${o.failed}`}`)].join("\n");
}

/** Runs every step, in order, whatever the one before it came to. */
export async function runSelftest(reports: string | null): Promise<void> {
  const steps: SelftestStep[] = [...runSteps, ...tableSteps];
  const done: Outcome[] = [];
  report(done, steps.length);
  // the page first: its tables, settings and models are read before anything is driven
  const end = Date.now() + 30000;
  while (!ui.get().ready && Date.now() < end) await new Promise((r) => setTimeout(r, 20));
  if (reports) {
    await call(OP.settings_set, { values: { [SETTING.paths_reports]: reports }, scope: "session" });
    await loadSettings();
  }
  for (const step of steps) {
    const t0 = Date.now();
    let failed: string | null = null;
    try {
      await step.run();
    } catch (e) {
      failed = e instanceof Error ? e.message : String(e);
    }
    done.push({ name: step.name, failed, ms: Date.now() - t0 });
    report(done, steps.length);
  }
  if (reports) {
    await call(OP.settings_set, { values: { [SETTING.paths_reports]: null }, scope: "session" }).catch(() => undefined);
  }
}
