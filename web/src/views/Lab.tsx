// Lab: operations (a panel below 900 px) / arguments with the jobs under them / result.
// Every operation of the registry gets the same form, drawn from the tree `describe`
// gives for it, and the same result view, drawn from the sections `result_view` makes of
// what the operation returned. A sync operation is one call; a job op answers with its
// job, which runs beside the others and is followed on its topic.

import { useEffect, useState } from "react";
import type { KeyboardEvent } from "react";
import { isControl } from "../actions/focus";
import { errorText } from "../bus/errors";
import { DocTabBar } from "../components/ui/DocTabBar";
import { ScrollCue } from "../components/ui/ScrollCue";
import { GroupName, Item, List } from "../controls/List";
import { Meter } from "../controls/Meter";
import { Pane } from "../controls/Pane";
import { Ruled } from "../controls/Ruled";
import { TextButton } from "../controls/TextButton";
import { tip } from "../controls/tip";
import { Title } from "../controls/Title";
import { ask } from "../dialogs/Ask";
import { askMemoryGuard, refusalItems, refusalOf } from "../dialogs/MemoryGuard";
import { ACTION, GUARD_DIALOG, LOCAL, PANE, VIEW } from "../gen/ids";
import type { OpName } from "../gen/ops";
import { Compositor } from "../lab/Compositor";
import { formatScriptOpCall } from "../lab/catalog";
import { browseField, formKey, FormView, RawForm, toggleRawField } from "../lab/Form";
import { Notebook } from "../lab/Notebook";
import { SchedulesPanel } from "../lab/SchedulesPanel";
import type { ScheduleDraft } from "../lab/SchedulesPanel";
import { FormError, load } from "../lab/draft";
import { addSite, nextOfGroup, ResultBody, resultKey } from "../lab/Result";
import { isLive, jobs } from "../store/jobs";
import {
  activeDagTab,
  activeNotebookTab,
  closeDagTab,
  closeNotebookTab,
  createNewDagTab,
  createNewNotebookTab,
  drafts,
  markActiveDagSaved,
  markActiveNotebookSaved,
  openDagInTab,
  openNotebookInTab,
  selectDagTab,
  selectNotebookTab,
  updateActiveDag,
  updateActiveNotebook,
} from "../store/drafts";
import { models } from "../store/models";
import { argumentsOf, cancelCall, cancelJob, closeResult, fillForm, followLab, formOf, lab, labSubmodeRunner, loadForm, loadFormFile, openJob, openResultFile, opKind, runCall, saveForm, selectOp, setLabMode, showResult, toggleRawAll, touch } from "../store/lab";
import type { LabMode, LabState } from "../store/lab";
import { registerView, setViewShell, status, ui, useStore } from "../store/store";
import { tables } from "../store/tables";
import { parseDeepLink, replaceDeepLink } from "../shell/router";
import type { Describe, JobStatus, OpInfo } from "../types/common";
import "../styles/views-table.css";
import "../styles/views-compositor.css";

// ---- the list of operations ----------------------------------------------------------------------

/** The operations the list shows, in the order it shows them: by group, then registry order. */
export function listed(d: Describe, state: Pick<LabState, "filter" | "group">): OpInfo[] {
  const q = state.filter.trim().toLowerCase();
  const out: OpInfo[] = [];
  d.groups.forEach((_, g) => {
    if (state.group !== null && state.group !== g) return;
    for (const o of d.ops) if (o.group === g && (!q || o.name.includes(q))) out.push(o);
  });
  return out;
}

function focusSection(id: string): void {
  document.querySelector<HTMLElement>(`section[data-pane="${id}"]`)?.focus();
}

function pick(op: OpName): void {
  const d = tables.get();
  void selectOp(op);
  const summary = d?.ops.find((o) => o.name === op)?.summary;
  if (summary) status(summary);
}

function moveOp(by: number): void {
  const d = tables.get();
  if (!d) return;
  const list = listed(d, lab.get());
  if (!list.length) return;
  const at = list.findIndex((o) => o.name === lab.get().op);
  const next = list[at < 0 ? 0 : Math.max(0, Math.min(list.length - 1, at + by))];
  if (next) pick(next.name);
}

function setFilter(text: string, group: number | null = null): void {
  const d = tables.get();
  lab.set((last) => ({ ...last, filter: text, group }));
  if (!d) return;
  const list = listed(d, lab.get());
  const first = list[0];
  if (first && !list.some((o) => o.name === lab.get().op)) void selectOp(first.name);
}

// ---- running, files --------------------------------------------------------------------------------

async function run(force = false): Promise<void> {
  const op = lab.get().op;
  if (!op) return status("Pick an operation first.");
  await loadForm(op);
  let args: Record<string, unknown>;
  try {
    args = argumentsOf(op);
  } catch (e) {
    return status(`${op} was not run: ${e instanceof FormError ? e.message : errorText(e)}`, "error");
  }
  const outcome = await runCall(op, force ? { ...args, mem_guard: "off" } : args);
  const refusal = refusalOf(outcome.refused);
  if (!refusal) return;
  // nothing was started: the dialog, with the governor's numbers
  status(`${op} was not run: refused by the memory guard`, "warn");
  askMemoryGuard({
    kind: GUARD_DIALOG.lab,
    lead: `${op} was not run.`,
    text: refusal.message ?? "The memory guard refused this call.",
    items: refusalItems(refusal, op),
    retry: (again) => void run(again),
    cancelled: `${op} cancelled: nothing was loaded`,
    place: "for the lab",
  });
}

/** Stop: the call of this page that has waited longest for its answer is cancelled. */
function stop(): void {
  const first = lab.get().calls[0];
  if (first) cancelCall(first.callId);
}

function askPath(title: string, verb: string, text: string, done: (path: string) => void): void {
  ask({ title, label: "file", verb, path: { files: true }, text, done });
}

function save(): void {
  const op = lab.get().op;
  if (!op) return status("Pick an operation first.");
  askPath("Save the form", "Save", "The arguments of the form are written to this file, and nowhere else.", (path) => void saveForm(op, path));
}

// ---- what the shell is told, and what it acts through ------------------------------------------

function report(): void {
  const l = lab.get();
  if (l.mode === "form") {
    const list = jobs.get();
    const live = list.filter(isLive).length;
    const done = list.filter((j) => j.state === "done").length;
    const calling = l.calls.length;
    setViewShell(VIEW.lab, {
      // (only a call that blocks makes the button Stop: jobs run side by side with a new Run)
      running: calling > 0,
      canRun: l.op !== "",
      info: live + calling ? `${live + calling} running` : done ? `${done} done` : list.length ? `${list.length} job${list.length === 1 ? "" : "s"}` : "no jobs",
      readout: calling ? `${l.calls[0]?.op ?? ""}   waiting for its answer` : "",
      note: "",
    });
    return;
  }
  if (l.mode === "schedules") {
    setViewShell(VIEW.lab, {
      running: false,
      canRun: false,
      info: "timers",
      readout: "Schedules & Timers",
      note: "Cron, interval, or one-shot triggers managed on the server",
    });
    return;
  }
  const sub = labSubmodeRunner.get()[l.mode];
  setViewShell(VIEW.lab, {
    running: sub?.running ?? false,
    canRun: sub?.canRun ?? false,
    info: sub?.info ?? (l.mode === "compositor" ? "DAG" : "Script"),
    readout: sub?.readout ?? "",
    note:
      l.mode === "compositor"
        ? "Visual DAG Compositor · connect nodes and Run DAG"
        : "TachibanaScript Notebook · Shift+Enter runs a cell",
  });
}

function dispatchRun(): void {
  const m = lab.get().mode;
  if (m === "form") {
    void run();
    return;
  }
  if (m === "schedules") {
    status("Schedules run on their configured trigger or via Run Now.");
    return;
  }
  labSubmodeRunner.get()[m]?.run();
}

function dispatchStop(): void {
  const m = lab.get().mode;
  if (m === "form") {
    stop();
    return;
  }
  if (m === "schedules") return;
  labSubmodeRunner.get()[m]?.stop?.();
}

/** The rows of the jobs pane: this page's calls in flight, then the jobs, newest first. */
function jobRows(l: LabState, list: JobStatus[]): { id: string; call: boolean }[] {
  return [...l.calls.map((c) => ({ id: c.callId, call: true })), ...[...list].reverse().map((j) => ({ id: j.job_id, call: false }))];
}

function onKey(key: string, e: Event): boolean {
  const pane = ui.get().pane;
  const l = lab.get();
  if (l.mode !== "form") return false;
  if ((key === "Enter" || key === "Space") && isControl(e.target)) return false;
  if (pane === PANE.normal) {
    if (key === "Down" || key === "Up") return (moveOp(key === "Down" ? 1 : -1), true);
    if (key === "Enter") return (focusSection(PANE.form), true);
    if (key === "Esc" && (l.filter || l.group !== null)) return (setFilter(""), true);
    if (/^[a-z_]$/i.test(key)) {
      setFilter(l.filter + key.toLowerCase());
      document.querySelector<HTMLElement>(`[data-pane="${PANE.normal}"] input`)?.focus();
      return true;
    }
    return false;
  }
  if (pane === PANE.form) return l.op ? formKey(l.op, key) : false;
  if (pane === PANE.jobs) {
    const rows = jobRows(l, jobs.get());
    const at = Math.max(0, rows.findIndex((r) => r.id === l.jobAt));
    const row = rows[at];
    if (key === "Down" || key === "Up") {
      const next = rows[Math.max(0, Math.min(rows.length - 1, at + (key === "Down" ? 1 : -1)))];
      if (next) lab.set((last) => ({ ...last, jobAt: next.id }));
      return true;
    }
    if (!row) return false;
    if (key === "Enter") return (row.call ? status("This call has not answered yet.") : openJob(row.id), true);
    if (key === "c" || key === "Del") return (row.call ? cancelCall(row.id) : cancelJob(row.id), true);
    return false;
  }
  if (pane === PANE.result) {
    if (key === "x" && l.shown) return (closeResult(), status("result closed"), true);
    return resultKey(key);
  }
  return false;
}

/** What the shell asks the Lab to open on: an operation with fields filled, or a group. */
function openRequest(request: { op?: OpName; group?: number; fill: Record<string, string> }): void {
  const d = tables.get();
  if (request.op) {
    const op = request.op;
    lab.set((last) => ({ ...last, mode: "form", filter: "", group: null }));
    void selectOp(op).then((form) => {
      const filled: string[] = [];
      for (const [key, value] of Object.entries(request.fill)) {
        const field = form?.root?.children.find((c) => c.key === key);
        if (!field) continue;
        load(field, value);
        filled.push(`${key} is ${value}`);
      }
      touch();
      focusSection(PANE.form);
      status(`${op}: ${filled.length ? `${filled.join(", ")}. ` : ""}Run op runs it.`);
    });
  } else if (request.group !== undefined && d) {
    setFilter("", request.group);
    focusSection(PANE.normal);
    status(`the ${d.groups[request.group] ?? ""} operations: typing or Esc shows every operation again`);
  }
}

let seen = 0;
function watchRequests(): void {
  const request = ui.get().lab;
  if (!request || request.n === seen || !tables.get()) return;
  seen = request.n;
  openRequest(request);
}

/** Back to a view that has shown nothing (tests). */
export function resetLabView(): void {
  seen = 0;
  report();
}

registerView(VIEW.lab, {
  run: dispatchRun,
  stop: dispatchStop,
  locals: {
    [LOCAL.lab_form_save]: save,
    [LOCAL.lab_form_load]: () => askPath("Load a form", "Load", "A form file: the operation it names is put into the form, with its arguments.", (path) => void loadFormFile(path)),
    [LOCAL.lab_form_raw]: () => lab.get().op && toggleRawField(lab.get().op as OpName),
    [LOCAL.lab_form_raw_all]: () => lab.get().op && toggleRawAll(lab.get().op as OpName),
    [LOCAL.lab_result_open]: () => askPath("Open a result file", "Open", "A result file, or a job directory that holds result.json.", (path) => void openResultFile(path)),
    [LOCAL.lab_form_browse]: () => lab.get().op && browseField(lab.get().op as OpName),
    [LOCAL.lab_sweep_precision]: () => {
      const { shown, tab } = lab.get();
      if (shown) nextOfGroup(shown, tab);
    },
    [LOCAL.lab_projection_site]: () => {
      const { shown } = lab.get();
      if (shown) addSite(shown);
      else status("No result is on show.");
    },
  },
  onKey,
});
followLab();
lab.subscribe(report);
labSubmodeRunner.subscribe(report);
jobs.subscribe(report);
ui.subscribe(watchRequests);
tables.subscribe(watchRequests);

// ---- drawing ------------------------------------------------------------------------------------------

function Operations({ d, l }: { d: Describe; l: LabState }) {
  const list = listed(d, l);
  const filterKey = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      e.stopPropagation();
      moveOp(e.key === "ArrowDown" ? 1 : -1);
    } else if (e.key === "Enter") {
      e.preventDefault();
      e.stopPropagation();
      focusSection(PANE.form);
    } else if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      setFilter("");
      focusSection(PANE.normal);
    }
  };
  let last = -1;
  return (
    <Pane id={PANE.normal} grow label="Operations" tip={tip.text("Operations", "Every operation of the registry, by group. Type to filter by name. Enter goes to the arguments of the highlighted one.")}>
      <Title name="Operations" meta={list.length === d.ops.length ? String(d.ops.length) : `${list.length} of ${d.ops.length}`} />
      <div className="filter-row">
        <input className="field ui" type="text" spellCheck={false} placeholder="type to filter" aria-label="Filter the operations by name" value={l.filter} onChange={(e) => setFilter(e.target.value)} onKeyDown={filterKey} />
      </div>
      {l.group === null ? null : (
        <p className="pad muted">
          only <b>{d.groups[l.group]}</b>
          {"   Esc shows every operation"}
        </p>
      )}
      <List label="Operations">
        {list.map((o) => {
          const head = o.group !== last;
          last = o.group;
          return (
            <div key={o.name} role="presentation">
              {head ? <GroupName>{d.groups[o.group]}</GroupName> : null}
              <Item indent selected={o.name === l.op} tip={tip.op(o.name)} onSelect={() => pick(o.name)} onOpen={() => (pick(o.name), focusSection(PANE.form))}>
                <span className="mono cut">{o.name}</span>
                <span className="muted">{o.kind === "job" ? "job" : ""}</span>
              </Item>
            </div>
          );
        })}
        {list.length === 0 ? <p className="empty">{`No operation has ${l.filter.trim()} in its name.`}</p> : null}
      </List>
    </Pane>
  );
}

function Jobs({ l, list }: { l: LabState; list: JobStatus[] }) {
  const rows = jobRows(l, list);
  const live = list.filter(isLive).length + l.calls.length;
  const at = rows.find((r) => r.id === l.jobAt)?.id ?? rows[0]?.id;
  const kind = l.op ? opKind(l.op) : undefined;
  return (
    <Pane id={PANE.jobs} className="jobs-pane" label="Jobs" tip={tip.text("Jobs", "The operations that run as jobs, newest first, and this page's calls that have not answered. Enter opens a job's result, c cancels.")}>
      <Ruled name="Jobs" meta={live ? `${live} running` : rows.length ? "none running" : "none"} />
      <div className="list scroll" role="listbox" aria-label="Jobs">
        {rows.length === 0 ? <p className="empty">{kind === "job" ? `${l.op} runs here as a job, beside the others.` : `${l.op || "The operation"} returns at once. Operations marked job run here, side by side.`}</p> : null}
        {rows.map((row) => {
          const call = row.call ? l.calls.find((c) => c.callId === row.id) : undefined;
          const job = row.call ? undefined : list.find((j) => j.job_id === row.id);
          const waits = (job as { waiting_on?: string } | undefined)?.waiting_on;
          const state = call ? "calling" : waits && job?.state === "queued" ? `waits for ${waits}` : (job?.state ?? "");
          const p = job?.progress;
          return (
            <Item key={row.id} className="prop job" selected={row.id === at} tip={tip.text(row.id, call ? "A call of this page that has not answered yet." : (job?.error ?? `${job?.op ?? ""}: ${state}`))} onSelect={() => lab.set((last) => ({ ...last, jobAt: row.id }))} onOpen={() => (row.call ? undefined : openJob(row.id))}>
              <span className="mono cut">{call?.op ?? job?.op}</span>
              <Meter label={<span className={job?.state === "done" ? "good" : job?.state === "failed" ? "error-text" : undefined}>{state}</span>} fraction={job?.state === "done" ? 1 : p && p.total > 0 ? p.done / p.total : 0} value={p && p.total > 0 ? `${p.done}/${p.total}` : ""} text={`${state} ${p?.label ?? ""}`} />
              <span className="muted cut">{p?.label ?? ""}</span>
              <TextButton className="small" label={`Cancel ${row.id}`} disabled={job ? !isLive(job) : false} onPress={() => (row.call ? cancelCall(row.id) : cancelJob(row.id))}>
                ×
              </TextButton>
            </Item>
          );
        })}
      </div>
    </Pane>
  );
}

export function Lab() {
  const d = useStore(tables);
  const l = useStore(lab);
  const list = useStore(jobs);
  const draftState = useStore(drafts);
  const activeModelId = useStore(models, (m) => m.current);
  const mode = l.mode;
  const setMode = (next: LabMode) => {
    setLabMode(next);
    if (typeof location !== "undefined" && parseDeepLink(location.hash).route === VIEW.lab) {
      replaceDeepLink(VIEW.lab, { tab: next === "form" ? undefined : next, op: lab.get().op || undefined });
    }
  };
  const graph = activeDagTab(draftState).doc;
  const notebook = activeNotebookTab(draftState).doc;
  const setGraph = updateActiveDag;
  const setNotebook = updateActiveNotebook;
  const [schedDraft, setSchedDraft] = useState<ScheduleDraft | null>(null);
  // Sync Lab sub-tab from initial hash & external hash updates (e.g. "Fork in DAG" from Artifact Hub)
  useEffect(() => {
    if (typeof window === "undefined") return;
    const syncFromHash = () => {
      const parsed = parseDeepLink(location.hash);
      if (parsed.route !== VIEW.lab) return;
      const tab = parsed.params.tab;
      if (tab === "compositor" || tab === "notebook" || tab === "schedules" || tab === "form") {
        setLabMode(tab);
      }
    };
    syncFromHash();
    window.addEventListener("hashchange", syncFromHash);
    return () => window.removeEventListener("hashchange", syncFromHash);
  }, []);
  // the Lab opens on its deep-linked op (if valid), else its first operation, and reads that form
  useEffect(() => {
    const deepOp = typeof location !== "undefined" ? parseDeepLink(location.hash).params.op : undefined;
    const matchedDeep = deepOp ? d?.ops.find((o) => o.name === deepOp)?.name : undefined;
    const first = matchedDeep ?? d?.ops[0]?.name;
    if (!lab.get().op && first) void selectOp(first);
    watchRequests();
  }, [d]);
  if (!d) return null;

  const op = l.op;
  const info = d.ops.find((o) => o.name === op);
  const form = op ? formOf(op, l) : undefined;
  const shown = l.shown;
  const resultKeys = (e: KeyboardEvent<HTMLElement>) => {
    // (Backspace is no key of the action table: the pane takes it itself)
    if (e.key !== "Backspace" || !shown || l.tab < 0 || !shown.view.sections[l.tab]?.child) return;
    e.preventDefault();
    lab.set((last) => ({ ...last, tab: last.tab - 1 }));
  };

  function sendCurrentOpToDag(): void {
    if (!op) return;
    let args: Record<string, unknown> = {};
    try {
      args = argumentsOf(op);
    } catch {
      args = {};
    }
    const n = graph.nodes.length + 1;
    const id = `${op.slice(0, 12)}_${n}`;
    setGraph({
      ...graph,
      nodes: [
        ...graph.nodes,
        { id, label: op, kind: "op", op, node: "local", arguments: args, position: { x: 180 + (n % 4) * 60, y: 80 + (n % 4) * 55 } },
      ],
    });
    setMode("compositor");
    status(`added @${op} to the DAG`);
  }

  function sendCurrentOpToNotebook(): void {
    if (!op) return;
    let args: Record<string, unknown> = {};
    try {
      args = argumentsOf(op);
    } catch {
      args = {};
    }
    const id = `c_${Date.now().toString(36)}_${notebook.cells.length + 1}`;
    setNotebook({
      ...notebook,
      cells: [...notebook.cells, { id, kind: "code", source: formatScriptOpCall(op, args, `out_${op}`) }],
    });
    setMode("notebook");
    status(`appended @${op} to the notebook`);
  }

  function openOpInForm(targetOp: string, args: Record<string, unknown>): void {
    setMode("form");
    void selectOp(targetOp as OpName)
      .then(() => fillForm(targetOp as OpName, args))
      .then(() => status(`loaded ${targetOp} into the form`));
  }

  function inspectInLabResult(targetOp: string, raw: unknown): void {
    setMode("form");
    if (raw && typeof raw === "object" && !Array.isArray(raw)) {
      void showResult({ kind: "result", op: targetOp as OpName, result: raw as Record<string, unknown>, arguments: {} });
    }
  }

  return (
    <div className="lab-studio-wrap">
      <div className="lab-modebar">
        <ScrollCue trackClassName="lab-mode-tabs" surface="raised" role="group" ariaLabel="Lab mode">
          <button type="button" aria-pressed={mode === "form"} className={`lab-mode-tab${mode === "form" ? " active" : ""}`} onClick={() => setMode("form")}>
            Form
          </button>
          <button type="button" aria-pressed={mode === "compositor"} className={`lab-mode-tab${mode === "compositor" ? " active" : ""}`} onClick={() => setMode("compositor")}>
            Compositor (DAG)
          </button>
          <button type="button" aria-pressed={mode === "notebook"} className={`lab-mode-tab${mode === "notebook" ? " active" : ""}`} onClick={() => setMode("notebook")}>
            Notebook (Script)
          </button>
          <button type="button" aria-pressed={mode === "schedules"} className={`lab-mode-tab${mode === "schedules" ? " active" : ""}`} onClick={() => setMode("schedules")}>
            Schedules &amp; Timers
          </button>
        </ScrollCue>
        <span className="plat-sub">
          {mode === "form" && `${d.ops.length} operations`}
          {mode === "compositor" && `${graph.nodes.length} nodes · ${graph.edges.length} wires`}
          {mode === "notebook" && `${notebook.cells.length} cells`}
          {mode === "schedules" && "Cron, interval or one-shot triggers"}
        </span>
      </div>

      {mode === "form" && (
        <div className="lab-classic-grid">
          <div className="col lab-ops">
            <Operations d={d} l={l} />
          </div>
          <div className="col lab-args">
            <Pane id={PANE.form} first grow label="Arguments">
              <Title
                name="Arguments"
                meta={
                  <>
                    <span className="mono">{op}</span>
                    <span className="cut">{info ? (info.kind === "job" ? "runs as a job" : "returns at once") : ""}</span>
                  </>
                }
                actions={
                  <>
                    {op && (
                      <>
                        <TextButton className="small" label="Add operation to DAG Compositor" onPress={sendCurrentOpToDag}>
                          + DAG
                        </TextButton>
                        <TextButton className="small" label="Insert operation into Notebook" onPress={sendCurrentOpToNotebook}>
                          + Script
                        </TextButton>
                      </>
                    )}
                    <TextButton className="only-narrow" tip={tip.action(ACTION.lab_ops)} onPress={() => focusSection(PANE.normal)}>
                      operations
                    </TextButton>
                  </>
                }
              />
              {op ? form?.rawAll ? <RawForm op={op} /> : <FormView op={op} /> : <p className="empty">Pick an operation.</p>}
            </Pane>
            <Jobs l={l} list={list} />
          </div>
          <div className="col lab-result">
            <Pane id={PANE.result} grow label="Result" onKeyDown={resultKeys} tip={tip.text("Result", "What the operation returned. The summary rounds numbers for reading; json keeps every digit; the other tabs are the sections the result has.")}>
              <Title name="Result" meta={shown ? <span className="mono">{shown.view.op ?? ""}</span> : undefined} actions={shown ? <span className="faint mono cut">{shown.view.title}</span> : undefined} />
              {shown ? <ResultBody shown={shown} tab={l.tab} /> : <p className="empty">Run the op to see its result here.</p>}
            </Pane>
          </div>
        </div>
      )}

      {mode === "compositor" && (
        <Compositor
          graph={graph}
          onChangeGraph={setGraph}
          onMarkSaved={markActiveDagSaved}
          onOpenInTab={openDagInTab}
          tabBar={
            <DocTabBar
              label="Open DAG workflows"
              tabs={draftState.dags.map((t) => ({ tabId: t.tabId, title: t.doc.name, dirty: t.dirty }))}
              activeTabId={draftState.activeDagTabId}
              lastSavedAt={draftState.lastSavedAt}
              onSelect={selectDagTab}
              onClose={closeDagTab}
              onNew={() => createNewDagTab(activeModelId)}
            />
          }
          onOpenScript={(source) => {
            openNotebookInTab(
              {
                id: `${graph.id}-nb`,
                name: `${graph.name} (Script)`,
                cells: [{ id: "c1", kind: "code", source }],
              },
              false,
            );
            setMode("notebook");
          }}
          onScheduleWorkflow={(wf) => {
            setSchedDraft({ name: wf.name, kind: "workflow", workflow: wf });
            setMode("schedules");
          }}
          onOpenInForm={openOpInForm}
          onInspectResult={inspectInLabResult}
        />
      )}

      {mode === "notebook" && (
        <Notebook
          doc={notebook}
          onChangeDoc={setNotebook}
          onMarkSaved={markActiveNotebookSaved}
          onOpenInTab={openNotebookInTab}
          tabBar={
            <DocTabBar
              label="Open TachibanaScript notebooks"
              tabs={draftState.notebooks.map((t) => ({ tabId: t.tabId, title: t.doc.name, dirty: t.dirty }))}
              activeTabId={draftState.activeNotebookTabId}
              lastSavedAt={draftState.lastSavedAt}
              onSelect={selectNotebookTab}
              onClose={closeNotebookTab}
              onNew={createNewNotebookTab}
            />
          }
          onOpenGraph={(wf) => {
            openDagInTab(wf, false);
            setMode("compositor");
          }}
          onScheduleScript={(source, name) => {
            setSchedDraft({ name, kind: "script", scriptSource: source });
            setMode("schedules");
          }}
          onInspectResult={inspectInLabResult}
        />
      )}

      {mode === "schedules" && <SchedulesPanel draft={schedDraft} onClearDraft={() => setSchedDraft(null)} />}
    </div>
  );
}
