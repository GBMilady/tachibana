// The eval view's mirror of its job. `eval` is a job op: its call answers with the job's
// status at once, and the rows, the progress and the state follow as events on
// `job:<id>`. Events are deltas; `job_status` is the truth (the rows so far while it runs,
// the result when it is done), read when the stream says the job ended, after a gap, and
// when a reloaded page finds its job again.

import { call } from "../bus/client";
import { listen, listenGap } from "../bus/events";
import { OP } from "../gen/ids";
import type { OpArgs } from "../gen/ops";
import type { JobState } from "../types/common";
import type { EvalRow, EvalStatus } from "../types/eval";
import { TOPIC, topicId } from "../types/events";
import type { BusEvent, JobPartial, JobStateEvent, Loading, Progress } from "../types/events";
import { addJob } from "./jobs";
import { createStore } from "./store";

export interface EvalMirror {
  /** The job the view follows; empty: none yet. */
  jobId: string;
  /** `idle` before any job; then the job's own state. */
  phase: "idle" | JobState;
  /** What a queued job waits for (`memory`). */
  waiting: string;
  /** The rows that have arrived, by their index in run order. */
  rows: EvalRow[];
  progress: Progress;
  /** The index of the best row, as the result names it. */
  best: number | null;
  /** Where the report was written, once it was. */
  report: { dir: string; md: string; json: string } | null;
  error: string;
  /** The memory guard's numbers, when it refused the job. */
  refused: unknown;
  /** The model that is being loaded. */
  loading: string;
}

export const NO_EVAL: EvalMirror = { jobId: "", phase: "idle", waiting: "", rows: [], progress: { done: 0, total: 0, label: "" }, best: null, report: null, error: "", refused: null, loading: "" };

/** A job's status as the mirror: what `job_status` says is what the view shows. */
export function mirrorOfStatus(status: EvalStatus): EvalMirror {
  const result = status.result;
  const best = result?.best?.n64_ce;
  return {
    jobId: status.job_id,
    phase: status.state,
    waiting: status.waiting_on ?? "",
    rows: result?.report.results ?? status.partial ?? [],
    progress: { done: status.progress.done, total: status.progress.total, label: status.progress.label },
    best: typeof best === "number" ? best : null,
    report: result?.artifacts ? { dir: result.artifacts.dir, md: result.artifacts.md, json: result.artifacts.json } : null,
    error: status.error ?? "",
    refused: status.resource_refused ?? null,
    loading: "",
  };
}

/** One event of the job's topic applied to the mirror. Events of another job leave it as it is. */
export function applyEvalEvent(m: EvalMirror, event: BusEvent): EvalMirror {
  if (!m.jobId || topicId(event.topic) !== m.jobId) return m;
  switch (event.kind) {
    case "state": {
      const d = event.data as unknown as JobStateEvent;
      return { ...m, phase: d.state, waiting: d.waiting_on ?? "", error: d.error ?? m.error, loading: d.state === "running" ? m.loading : "" };
    }
    case "progress": {
      const d = event.data as unknown as Progress;
      return { ...m, progress: { done: d.done, total: d.total, label: d.label }, loading: "" };
    }
    case "partial": {
      const d = event.data as unknown as JobPartial;
      const rows = m.rows.slice();
      rows[d.index] = d.item as unknown as EvalRow;
      return { ...m, rows };
    }
    case "loading":
      return { ...m, loading: (event.data as unknown as Loading).model_id };
    default:
      return m;
  }
}

export function isLive(m: EvalMirror): boolean {
  return m.phase === "queued" || m.phase === "running";
}

/** How far the job is, 0 to 1. */
export function fraction(m: EvalMirror): number {
  if (m.phase === "done") return 1;
  return m.progress.total > 0 ? Math.min(1, m.progress.done / m.progress.total) : 0;
}

export const evalRun = createStore<EvalMirror>(NO_EVAL);

const JOB_KEY = "tachibana.eval.job";

function remember(id: string): void {
  try {
    if (id) sessionStorage.setItem(JOB_KEY, id);
    else sessionStorage.removeItem(JOB_KEY);
  } catch {
    // a window without storage starts the view empty after a reload
  }
}

/** Starts the suite: the job's first status is the mirror, and its events fill it. */
export async function startEval(args: OpArgs["eval"]): Promise<void> {
  const status = await call(OP.eval, args);
  addJob(status);
  remember(status.job_id);
  evalRun.set(mirrorOfStatus(status as unknown as EvalStatus));
  // A short job can end before its call has answered, and its events then came before the
  // mirror had the job: the status is the truth, read once.
  void syncEval().catch(() => undefined);
}

/** Cancels the job; the rows that arrived stay. */
export async function stopEval(): Promise<void> {
  const m = evalRun.get();
  if (!m.jobId || !isLive(m)) return;
  await call(OP.job_cancel, { job_id: m.jobId });
}

let reading = 0;

/** Reads the job again: the state operation is the truth. */
export async function syncEval(): Promise<void> {
  const id = evalRun.get().jobId;
  if (!id) return;
  const at = ++reading;
  const status = (await call(OP.job_status, { job_id: id })) as unknown as EvalStatus;
  // (a newer read, or another job since: this answer is old)
  if (at !== reading || evalRun.get().jobId !== id) return;
  evalRun.set(mirrorOfStatus(status));
}

/** After a reload: the job this window started, if the server still has it. */
export async function restoreEval(): Promise<void> {
  if (evalRun.get().jobId) return;
  let id: string | null = null;
  try {
    id = sessionStorage.getItem(JOB_KEY);
  } catch {
    id = null;
  }
  if (!id) return;
  try {
    const status = (await call(OP.job_status, { job_id: id })) as unknown as EvalStatus;
    if (!evalRun.get().jobId) evalRun.set(mirrorOfStatus(status));
  } catch {
    // the server is another one: it has no such job
    remember("");
  }
}

/** Back to a view that has run nothing (tests). */
export function resetEval(): void {
  reading += 1;
  evalRun.set(NO_EVAL);
}

/** Applies the job's events as they arrive. When the stream says the job ended, its status
    is read once more: the result (the best row, where the report is) is not an event. */
export function followEval(): () => void {
  const stops = [
    listen(TOPIC.job, (event) => {
      const before = evalRun.get();
      const next = applyEvalEvent(before, event);
      if (next === before) return;
      evalRun.set(next);
      if (isLive(before) && !isLive(next)) void syncEval().catch(() => undefined);
    }),
    listenGap(() => void syncEval().catch(() => undefined)),
  ];
  return () => stops.forEach((stop) => stop());
}
