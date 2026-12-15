// The Lab's state: the operation in the form, the draft of every form that was opened,
// the calls of this page that are in flight, and the result on show. A form is the tree
// `describe {what: ["form"], op}` gives; a result is what `result_view` makes of it; a job
// is followed on its topic (the list itself is the shell's `jobs` slice). Nothing here
// knows any operation.

import { call, cancel, nextCallId } from "../bus/client";
import { errorText, isBusError } from "../bus/errors";
import { listen } from "../bus/events";
import { build, collect, FormError, loadArguments } from "../lab/draft";
import type { Field } from "../lab/draft";
import { OP } from "../gen/ids";
import type { OpArgs, OpName } from "../gen/ops";
import type { JobStatus } from "../types/common";
import { TOPIC, topicId } from "../types/events";
import type { JobStateEvent } from "../types/events";
import type { FormOf, ResultView } from "../types/lab";
import { addJob, isLive, jobs } from "./jobs";
import { createStore, status } from "./store";
import { tables } from "./tables";

/** The memory-guard scope of the Lab's calls. */
export const LAB_SCOPE = "lab";

export interface FormState {
  /** The draft; null while the form is being read. */
  root: Field | null;
  /** The path of the cursor row. */
  cursor: string;
  /** The whole form is edited as one JSON object. */
  rawAll: boolean;
  rawText: string;
  /** Why the form could not be read. */
  failed: string;
}

/** Where a result on show came from: what `result_view` is asked with. */
export type Source = { kind: "result"; op: OpName; arguments: Record<string, unknown>; result: Record<string, unknown> } | { kind: "job"; id: string } | { kind: "path"; path: string };

export interface Shown {
  source: Source;
  view: ResultView;
  /** More results drawn into the first one's plot (a projection's further sites). */
  overlay: Record<string, unknown>[];
  /** Grows with every result shown, so that what is drawn for one is not kept for the next. */
  n: number;
}

export type LabMode = "form" | "compositor" | "notebook" | "schedules";

export interface LabSubmodeRunner {
  running: boolean;
  canRun: boolean;
  readout: string;
  info?: string;
  runLabel?: string;
  stopLabel?: string;
  run: () => void;
  stop?: () => void;
}

export const labSubmodeRunner = createStore<Partial<Record<LabMode, LabSubmodeRunner>>>({});

export function setLabSubmodeRunner(mode: LabMode, runner: LabSubmodeRunner | null): void {
  labSubmodeRunner.set((last) => {
    if (!runner) {
      if (!(mode in last)) return last;
      const next = { ...last };
      delete next[mode];
      return next;
    }
    return { ...last, [mode]: runner };
  });
}

export interface LabState {
  mode: LabMode;
  op: OpName | "";
  filter: string;
  /** Only the operations of this group are listed. */
  group: number | null;
  forms: Record<string, FormState>;
  /** Grows with every change of a draft (a draft is edited in place). */
  version: number;
  /** The calls of this page that have not answered yet. */
  calls: { callId: string; op: OpName }[];
  /** The jobs this page started, oldest first: the result of the newest is shown when it ends. */
  mine: string[];
  /** The cursor of the jobs pane: a job id, or a call id. */
  jobAt: string;
  shown: Shown | null;
  /** The result's tab: -2 the summary, -1 the JSON, else a section. */
  tab: number;
}

const EMPTY: LabState = { mode: "form", op: "", filter: "", group: null, forms: {}, version: 0, calls: [], mine: [], jobAt: "", shown: null, tab: -2 };

export const lab = createStore<LabState>(EMPTY);

export function setLabMode(mode: LabMode): void {
  if (lab.get().mode !== mode) patchLab({ mode });
}

/** Back to a Lab that has shown nothing (tests). */
export function resetLab(): void {
  lab.set(EMPTY);
  labSubmodeRunner.set({});
}

function patchLab(part: Partial<LabState>): void {
  lab.set((last) => ({ ...last, ...part }));
}

/** A draft was edited in place: who draws it draws again. */
export function touch(): void {
  lab.set((last) => ({ ...last, version: last.version + 1 }));
}

export function formOf(op: string, state: LabState = lab.get()): FormState | undefined {
  return state.forms[op];
}

function setForm(op: string, part: Partial<FormState>): void {
  lab.set((last) => ({ ...last, version: last.version + 1, forms: { ...last.forms, [op]: { root: null, cursor: "", rawAll: false, rawText: "", failed: "", ...last.forms[op], ...part } } }));
}

export function setCursor(op: string, cursor: string): void {
  if (formOf(op)?.cursor !== cursor) setForm(op, { cursor });
}

/** Reads the form of an operation once. */
export async function loadForm(op: OpName): Promise<FormState | undefined> {
  const have = formOf(op);
  if (have?.root) return have;
  try {
    const answer = (await call(OP.describe, { what: ["form"], op })) as unknown as FormOf;
    const root = build(answer.form.fields);
    root.open = true;
    setForm(op, { root, failed: "", cursor: root.children[0]?.key ?? "" });
  } catch (e) {
    setForm(op, { failed: errorText(e) });
  }
  return formOf(op);
}

/** Puts an operation into the form. */
export function selectOp(op: OpName): Promise<FormState | undefined> {
  patchLab({ op });
  return loadForm(op);
}

/** Fills the form of an operation from an arguments object: a form file, a follow-up call
    of a result. Arguments the form has no field for are kept: the form is then JSON. */
export async function fillForm(op: OpName, args: Record<string, unknown>): Promise<void> {
  const form = await loadForm(op);
  if (!form?.root) return;
  loadArguments(form.root, args);
  if (form.root.raw) {
    form.root = build(form.root.node);
    form.root.open = true;
    setForm(op, { root: form.root, rawAll: true, rawText: JSON.stringify(args, null, 2) });
  } else setForm(op, { rawAll: false });
}

/** The arguments the form of an operation sends now. Throws a `FormError`. */
export function argumentsOf(op: string): Record<string, unknown> {
  const form = formOf(op);
  if (!form?.root) throw new FormError("the form has not been read yet");
  if (!form.rawAll) return collect(form.root);
  let parsed: unknown;
  try {
    parsed = JSON.parse(form.rawText.trim() === "" ? "{}" : form.rawText);
  } catch (e) {
    throw new FormError(`the form is not valid JSON (${e instanceof Error ? e.message : String(e)})`);
  }
  if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) throw new FormError("the form must be a JSON object");
  return parsed as Record<string, unknown>;
}

/** Switches the whole form between its fields and one JSON object. */
export function toggleRawAll(op: OpName): void {
  const form = formOf(op);
  if (!form?.root) return;
  if (!form.rawAll) {
    let args: Record<string, unknown> = {};
    try {
      args = collect(form.root);
    } catch {
      // a required field is still empty: the JSON starts from what can be said
    }
    setForm(op, { rawAll: true, rawText: JSON.stringify(args, null, 2) });
    return status("the whole form as JSON: what is not written is left out of the call");
  }
  try {
    const args = argumentsOf(op);
    void fillForm(op, args).then(() => status(formOf(op)?.rawAll ? "the form stays JSON: it holds arguments the form has no field for" : "the form again"));
  } catch (e) {
    status(`${op}: ${errorText(e)}`, "error");
  }
}

// ---- results ---------------------------------------------------------------------------------

let shownCount = 0;

/** Asks the core to shape a result, and shows it. */
export async function showResult(source: Source, more: { overlay?: Record<string, unknown>[]; drill?: { section: number; row: number; col: number }; keepTab?: boolean } = {}): Promise<ResultView> {
  const overlay = more.overlay ?? [];
  const from = source.kind === "job" ? { job_id: source.id } : source.kind === "path" ? { path: source.path } : { result: source.result, op: source.op, arguments: source.arguments };
  const view = await call(OP.result_view, { ...from, ...(overlay.length ? { overlay } : {}), ...(more.drill ? { drill: more.drill } : {}) });
  shownCount += 1;
  patchLab({ shown: { source, view, overlay, n: shownCount }, ...(more.keepTab ? {} : { tab: -2 }) });
  return view;
}

export function closeResult(): void {
  patchLab({ shown: null, tab: -2 });
}

export function setTab(tab: number): void {
  patchLab({ tab });
}

// ---- running -----------------------------------------------------------------------------------

export function opKind(op: string): "sync" | "job" | undefined {
  return tables.get()?.ops.find((o) => o.name === op)?.kind;
}

export interface RunOutcome {
  /** A refusal of the memory guard: the error, for the dialog. */
  refused?: unknown;
}

/** Runs an operation with arguments. A job op answers with its job, which joins the list;
    a sync op answers with its result, which is shown. */
export async function runCall(op: OpName, args: Record<string, unknown>): Promise<RunOutcome> {
  if (opKind(op) === "job") {
    try {
      const job = (await call(op, args as OpArgs[OpName], { scope: LAB_SCOPE })) as unknown as JobStatus;
      addJob(job);
      lab.set((last) => ({ ...last, mine: [...last.mine, job.job_id], jobAt: job.job_id }));
      status(`${op}: started as ${job.job_id}`);
      // A short job can end before its call has answered: its last event then came before
      // the page knew the job was its own. The status is the truth: read once.
      void call(OP.job_status, { job_id: job.job_id })
        .then((now) => {
          addJob(now);
          const mine = lab.get().mine;
          const source = lab.get().shown?.source;
          const onShow = source?.kind === "job" && source.id === now.job_id;
          if (!isLive(now) && mine[mine.length - 1] === now.job_id && !onShow) openJob(now.job_id);
        })
        .catch(() => undefined);
    } catch (e) {
      if (isBusError(e) && e.kind === "resource_refused") return { refused: e };
      status(`${op}: ${errorText(e)}`, "error");
    }
    return {};
  }
  const callId = nextCallId();
  lab.set((last) => ({ ...last, calls: [...last.calls, { callId, op }], jobAt: callId }));
  status(`${op}: running`);
  try {
    const result = (await call(op, args as OpArgs[OpName], { scope: LAB_SCOPE, callId })) as unknown as Record<string, unknown>;
    await showResult({ kind: "result", op, arguments: args, result });
    status(`${op}: done`);
  } catch (e) {
    if (isBusError(e) && e.kind === "resource_refused") return { refused: e };
    if (isBusError(e) && e.kind === "cancelled") status(`${op}: cancelled`);
    else status(`${op}: ${errorText(e)}`, "error");
  } finally {
    lab.set((last) => ({ ...last, calls: last.calls.filter((c) => c.callId !== callId) }));
  }
  return {};
}

/** Cancels a call of this page that has not answered. */
export function cancelCall(callId: string): void {
  cancel(callId).catch((e: unknown) => status(`cancel: ${errorText(e)}`, "error"));
}

export function cancelJob(id: string): void {
  const job = jobs.get().find((j) => j.job_id === id);
  if (job && !isLive(job)) return status(`${id} is ${job.state}: there is nothing to cancel`);
  call(OP.job_cancel, { job_id: id })
    .then(() => status(`${job?.op ?? "job"}: cancel asked for   (${id})`))
    .catch((e: unknown) => status(`cancel: ${errorText(e)}`, "error"));
}

/** Shows what a job has: its result when it is done, its rows so far while it runs, why
    it failed. */
export function openJob(id: string): void {
  showResult({ kind: "job", id })
    .then((view) => status(`${view.op ?? "job"}: ${view.title}`))
    .catch((e: unknown) => status(`${id}: ${errorText(e)}`, "error"));
}

/** The result of the newest job this page started is shown when the job ends. */
export function followLab(): () => void {
  return listen(TOPIC.job, (event) => {
    if (event.kind !== "state") return;
    const id = topicId(event.topic);
    const state = (event.data as unknown as JobStateEvent).state;
    const mine = lab.get().mine;
    if (state === "queued" || state === "running" || mine[mine.length - 1] !== id) return;
    openJob(id);
  });
}

// ---- files -------------------------------------------------------------------------------------

export async function saveForm(op: OpName, path: string): Promise<void> {
  try {
    const saved = await call(OP.form_save, { op, arguments: argumentsOf(op), path });
    status(`form saved to ${saved.path}   (${saved.bytes} bytes)`);
  } catch (e) {
    status(`Save the form: ${errorText(e)}`, "error");
  }
}

export async function loadFormFile(path: string): Promise<void> {
  try {
    const loaded = await call(OP.form_load, { path });
    const known = tables.get()?.ops.find((o) => o.name === loaded.op)?.name;
    const op = known ?? lab.get().op;
    if (!op) return status(`Load a form: ${loaded.path} names no operation`, "warn");
    patchLab({ op, filter: "", group: null });
    await fillForm(op, loaded.arguments);
    status(`form loaded from ${loaded.path}: ${op}, ${Object.keys(loaded.arguments).length} argument${Object.keys(loaded.arguments).length === 1 ? "" : "s"}`);
  } catch (e) {
    status(`Load a form: ${errorText(e)}`, "error");
  }
}

export async function openResultFile(path: string): Promise<void> {
  try {
    const view = await showResult({ kind: "path", path });
    status(`result opened from ${view.title}`);
  } catch (e) {
    status(`Open a result file: ${errorText(e)}`, "error");
  }
}
