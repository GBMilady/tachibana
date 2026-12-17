// Eval: one column, the table of the suite and the detail of the selected row. There is
// no pick column: the suite scores every model, and the table lists them. Run eval starts
// the `eval` job; the rows are its `partial` events, the bar its `progress`, and the mark
// and the report's place come with its result. The nine columns are `describe`'s
// (`columns.eval`); the order of the rows on screen is the setting `eval.sort`.

import { Fragment, useEffect, useState } from "react";
import { perform } from "../actions/effects";
import { isControl } from "../actions/focus";
import { call } from "../bus/client";
import { errorText } from "../bus/errors";
import { HorizontalBarChart } from "../components/ui/MetricChart";
import { UiButton, UiPopover, UiRadixSelect, UiSlider, UiSwitch } from "../components/ui/primitives";
import type { UiSelectOption } from "../components/ui/primitives";
import { useLayoutStore } from "../store/layout";
import { Meter } from "../controls/Meter";
import { Pane } from "../controls/Pane";
import { Ruled } from "../controls/Ruled";
import { Table } from "../controls/Table";
import type { TableColumn, TableRow } from "../controls/Table";
import { tip } from "../controls/tip";
import { Title } from "../controls/Title";
import { ask } from "../dialogs/Ask";
import { askMemoryGuard, refusalItems } from "../dialogs/MemoryGuard";
import { ACTION, GUARD_DIALOG, LOCAL, OP, PANE, SETTING, VALUE, VIEW } from "../gen/ids";
import type { OpName } from "../gen/ops";
import { evalRun, followEval, fraction, isLive, restoreEval, startEval, stopEval } from "../store/evalRun";
import type { EvalMirror } from "../store/evalRun";
import { highlight, models } from "../store/models";
import { loadSettings, rowOf, settings } from "../store/settings";
import { createStore, patch, registerView, setViewShell, status, ui, useStore } from "../store/store";
import { actionOf, tables } from "../store/tables";
import type { Column, Describe, SettingsGet } from "../types/common";
import type { EvalRow } from "../types/eval";
import "../styles/views-table.css";

// ---- the order of the rows: the setting `eval.sort` ---------------------------------------------

export interface Sort {
  /** A column of `describe` (`columns.eval[].id`). */
  column: string;
  descending: boolean;
}

/** A name without what is not a letter or a digit, in lower case: how the setting names a column. */
function plain(text: string): string {
  return text.replace(/[^a-z0-9]/gi, "").toLowerCase();
}

/** The setting's value (`run`, or a column and a direction: `ce asc`) as the table's sort.
    A column is named by its label or by its id. Null: run order. */
export function sortOf(get: SettingsGet | null, columns: Column[]): Sort | null {
  const value = rowOf(get, SETTING.eval_sort)?.value;
  if (typeof value !== "string") return null;
  const cut = value.trim().lastIndexOf(" ");
  if (cut < 0) return null;
  const want = plain(value.slice(0, cut));
  const column = columns.find((c) => plain(c.label) === want || plain(c.id) === want);
  return column ? { column: column.id, descending: value.slice(cut + 1).toLowerCase() === "desc" } : null;
}

/** The sort as the setting holds it. */
function sortText(sort: Sort | null, columns: Column[]): string {
  const column = sort ? columns.find((c) => c.id === sort.column) : undefined;
  return column && sort ? `${plain(column.label)} ${sort.descending ? "desc" : "asc"}` : "run";
}

function cell(row: EvalRow, id: string): unknown {
  return (row as unknown as Record<string, unknown>)[id];
}

/** The rows in the order the table shows them, each with its place in run order. */
export function ordered(rows: EvalRow[], sort: Sort | null): { row: EvalRow; index: number }[] {
  const all = rows.map((row, index) => ({ row, index })).filter((r) => r.row !== undefined);
  if (!sort) return all;
  const dir = sort.descending ? -1 : 1;
  return all.sort((a, b) => {
    const x = cell(a.row, sort.column);
    const y = cell(b.row, sort.column);
    // a row without the figure stands last, whichever way the column is sorted
    if (x === null || x === undefined) return y === null || y === undefined ? a.index - b.index : 1;
    if (y === null || y === undefined) return -1;
    const by = typeof x === "number" && typeof y === "number" ? x - y : String(x).localeCompare(String(y));
    return by * dir || a.index - b.index;
  });
}

// ---- the view's own state ----------------------------------------------------------------------

interface Local {
  /** The selected row, as its place in run order. */
  at: number;
}

const local = createStore<Local>({ at: 0 });

function columnsNow(): Column[] {
  return tables.get()?.columns.eval ?? [];
}

/** A sort that was asked for and is on its way to the setting: the table shows it at once,
    and the next key steps on from it. */
let asked: { sort: Sort | null; n: number } | null = null;
let asks = 0;

/** The order in force: what was just asked for, else what the setting says. */
function sortNow(get: SettingsGet | null = settings.get()): Sort | null {
  return asked ? asked.sort : sortOf(get, columnsNow());
}

function shown(): { row: EvalRow; index: number }[] {
  return ordered(evalRun.get().rows, sortNow());
}

/** The cursor row; the row's model is the highlighted model, so the Model menu acts on it. */
function select(index: number): void {
  patch(local, { at: index });
  const row = evalRun.get().rows[index];
  if (row) highlight(row.model_id);
}

function move(by: number): void {
  const list = shown();
  if (!list.length) return;
  const at = list.findIndex((r) => r.index === local.get().at);
  const next = list[Math.max(0, Math.min(list.length - 1, (at < 0 ? 0 : at) + by))];
  if (next) select(next.index);
}

function setSort(sort: Sort | null): void {
  const columns = columnsNow();
  const mine = { sort, n: ++asks };
  asked = mine;
  const column = sort ? columns.find((c) => c.id === sort.column) : undefined;
  const way = !column || !sort ? "" : column.digits === undefined ? (sort.descending ? "Z to A" : "A to Z") : sort.descending ? "highest first" : "lowest first";
  status(column ? `sorted by ${column.label}, ${way}` : "run order");
  local.set((l) => ({ ...l }));
  // the order is remembered as the setting, for this session
  call(OP.settings_set, { values: { [SETTING.eval_sort]: sortText(sort, columns) }, scope: "session" })
    .then(() => loadSettings())
    .catch((e: unknown) => status(`sort: ${errorText(e)}`, "error"))
    .finally(() => {
      if (asked === mine) asked = null;
      local.set((l) => ({ ...l }));
    });
}

/** A click on a header: lowest first, then highest first, then run order again. */
function sortBy(id: string): void {
  const now = sortNow();
  if (now?.column !== id) return setSort({ column: id, descending: false });
  setSort(now.descending ? null : { column: id, descending: true });
}

function sortNext(): void {
  const columns = columnsNow();
  const now = sortNow();
  const next = columns[columns.findIndex((c) => c.id === now?.column) + 1];
  setSort(next ? { column: next.id, descending: false } : null);
}

function sortReverse(): void {
  const now = sortNow();
  if (!now) return status("Run order has no reverse: sort by a column first.");
  setSort({ ...now, descending: !now.descending });
}

// ---- files, running ------------------------------------------------------------------------------

function filesNow(): string[] {
  const value = rowOf(settings.get(), SETTING.eval_files)?.value;
  return Array.isArray(value) ? value : [];
}

function addFile(): void {
  ask({
    title: "Add an eval file",
    label: "file",
    verb: "Add",
    path: { files: true },
    text: "A file of prompts (.txt or .jsonl), scored beside the built-in ones.",
    done: (path) => {
      if (filesNow().includes(path)) return status(`${path} is already in the list`);
      // the core reads it as prompts: a file it cannot read as such is refused by name
      call(OP.prompts, { builtin: false, files: [path] })
        .then((read) => call(OP.settings_set, { values: { [SETTING.eval_files]: [...filesNow(), path] }, scope: "session" }).then(() => read))
        .then(async (read) => {
          await loadSettings();
          const n = read.files.find((f) => f.path === path)?.prompts ?? read.prompts.length;
          status(`added ${path}: ${n} prompt${n === 1 ? "" : "s"}, scored at the next run`);
        })
        .catch((e: unknown) => status(`Add an eval file: ${errorText(e)}`, "error"));
    },
  });
}

async function run(force = false): Promise<void> {
  const get = settings.get();
  const out = rowOf(get, SETTING.paths_reports)?.effective;
  if (!out) return status("Run eval: no reports directory is in force (the setting Reports directory names it)", "error");
  const builtin = rowOf(get, SETTING.eval_builtin)?.value !== false;
  const files = filesNow();
  patch(local, { at: 0 });
  status(`scoring over ${builtin ? "the built-in prompts" : "no built-in prompts"}${files.length ? ` and ${files.length} file${files.length === 1 ? "" : "s"}` : ""}`);
  try {
    await startEval({ builtin, files, out_dir: out, ...(force ? { mem_guard: "off" as const } : {}) });
    started = evalRun.get().jobId;
  } catch (e) {
    status(`Run eval: ${errorText(e)}`, "error");
  }
}

function stop(): void {
  stopEval().catch((e: unknown) => status(`Stop: ${errorText(e)}`, "error"));
}

// ---- what the shell is told, and what it acts through ------------------------------------------

function percent(m: EvalMirror): string {
  return `${Math.round(fraction(m) * 100)} %`;
}

function rowsText(n: number): string {
  return `${n} row${n === 1 ? "" : "s"}`;
}

let lastPhase = "idle";
/** The job whose report was announced. */
let reported = "";
/** The job this page started last, and the one whose refusal was asked about. */
let started = "";
let asked_guard = "";

function report(): void {
  const m = evalRun.get();
  const live = isLive(m);
  const sort = sortNow();
  const column = sort ? columnsNow().find((c) => c.id === sort.column) : undefined;
  setViewShell(VIEW.eval, {
    running: live,
    info: live ? percent(m) : m.rows.length ? rowsText(m.rows.length) : "not run",
    readout: live ? `${percent(m)}   ${m.loading ? `loading ${m.loading}` : m.progress.label}` : "",
    note: m.report ? `report ${m.report.md}` : "",
    values: { [VALUE.eval_sort]: column && sort ? `${column.label} ${sort.descending ? "▾" : "▴"}` : "run order" },
  });
  // the result arrives after the stream said the job ended: the report is said once it is known
  if (m.phase === "done" && m.report && reported !== m.jobId) {
    reported = m.jobId;
    status(`eval report written: ${m.report.md}`);
  }
  askAboutRefusal(m);
  if (m.phase === lastPhase) return;
  lastPhase = m.phase;
  if (m.phase === "queued" && m.waiting) status(`waiting for ${m.waiting}: the suite starts when there is room`, "warn");
  if (m.phase === "cancelled") status(`stopped: ${rowsText(m.rows.length)} kept, no report written`);
  if (m.phase === "failed") status(`failed: ${m.error || "the eval job failed"}`, "error");
}

/** The governor refused the job this page started: nothing was loaded, and the answers of
    the dialog are the core's. The refusal's numbers come with the job's status. */
function askAboutRefusal(m: EvalMirror): void {
  if (m.phase !== "failed" || !m.refused || m.jobId !== started || asked_guard === m.jobId) return;
  asked_guard = m.jobId;
  const refusal = m.refused as { message?: string; needed_bytes?: number; plan?: string };
  askMemoryGuard({
    kind: GUARD_DIALOG.rerun,
    lead: "The eval suite was not started.",
    text: refusal.message ?? "The memory guard refused this run.",
    items: refusalItems(refusal, "the eval suite"),
    retry: (again) => void run(again),
    cancelled: "eval cancelled: nothing was loaded",
    place: "for the playground, chat and eval views",
  });
}

function onKey(key: string, e: Event): boolean {
  const pane = ui.get().pane;
  if (pane !== PANE.table && pane !== PANE.detail) return false;
  if (isControl(e.target)) return false;
  if (key === "Down" || key === "Up") return (move(key === "Down" ? 1 : -1), true);
  if (key === "PgDn" || key === "PgUp") return (move(key === "PgDn" ? 10 : -10), true);
  if (key === "Home" || key === "End") return (move(key === "Home" ? -1e6 : 1e6), true);
  return false;
}

function onResult(op: OpName): void {
  // "Clear eval files" is the table's own call: the strip follows the settings
  if (op === OP.settings_set) setTimeout(() => status(filesNow().length ? `${filesNow().length} eval files` : "eval files cleared: the built-in prompts stay"), 0);
}

let entered = false;

/** What the view does once, whichever way it is first reached: it finds its job again. */
function enter(): void {
  if (entered) return;
  entered = true;
  void restoreEval();
}

/** Back to a view that has shown nothing (tests). */
export function resetEvalView(): void {
  entered = false;
  lastPhase = "idle";
  reported = "";
  started = "";
  asked_guard = "";
  asked = null;
  local.set({ at: 0 });
}

registerView(VIEW.eval, {
  run: () => void run(),
  stop,
  locals: {
    [LOCAL.eval_file_add]: addFile,
    [LOCAL.eval_sort_next]: sortNext,
    [LOCAL.eval_sort_reverse]: sortReverse,
  },
  onKey,
  onResult,
  onEnter: enter,
});
followEval();
evalRun.subscribe(report);
settings.subscribe(report);
local.subscribe(report);

// ---- drawing ------------------------------------------------------------------------------------------

function figure(value: unknown, digits: number | undefined): string {
  if (typeof value !== "number") return value === null || value === undefined ? "-" : String(value);
  return digits === undefined ? String(value) : value.toFixed(digits);
}

/** The role a variant is drawn in: the float reference, or the console's arithmetic. */
function variantClass(row: EvalRow): string {
  return row.quant.toLowerCase().startsWith("fp") ? "fp32" : "n64";
}

function modelActions(): void {
  const d = tables.get();
  const action = d ? actionOf(d, ACTION.model_actions, VIEW.eval) : undefined;
  if (action) void perform(action, 1);
}

function whatIsScored(): string {
  const list = models.get().list.filter((m) => m.support.status === "ok");
  const moe = list.some((m) => m.is_moe);
  const qatOnly = list.filter((m) => m.precision && !m.precision.supports_fp32).length;
  const fpCapable = list.length - qatOnly;
  const modeText =
    qatOnly === list.length && list.length > 0
      ? "native N64-QAT"
      : fpCapable === list.length
        ? "FP32 and N64-QAT"
        : `${qatOnly} QAT-only (N64-QAT) and ${fpCapable} FP32-capable`;
  return `${list.length} model${list.length === 1 ? "" : "s"} in ${modeText}${moe ? ", MoE also at alternate top-k" : ""}`;
}

function Bars({ title, note, labels, values, shownAs, full }: { title: string; note: string; labels: (i: number) => string; values: number[]; shownAs: (v: number) => string; full?: number }) {
  // a bar is its share of `full` (100 for a percentage), else of the longest one
  const max = full ?? Math.max(...values, 0);
  return (
    <div className="bars">
      <p>
        {title}
        {note ? <span className="muted">{`   ${note}`}</span> : null}
      </p>
      {values.map((v, i) => (
        <Meter key={i} label={<span className="mono muted">{labels(i)}</span>} fraction={max > 0 ? v / max : 0} value={shownAs(v)} text={`${labels(i)} ${shownAs(v)}`} />
      ))}
    </div>
  );
}

function Detail({ row, place, count }: { row: EvalRow | undefined; place: number; count: number }) {
  if (!row) {
    return (
      <>
        <Ruled name="Detail" />
        <p className="empty">The figures of the cursor row appear here.</p>
      </>
    );
  }
  const load = row.expert_load ?? [];
  const total = load.reduce((a, b) => a + b, 0);
  const layers = (row.relu2_active_pct_by_layer ?? []).filter((x): x is number => typeof x === "number");
  const share = (x: number | null) => (x === null ? "-" : (x * 100).toFixed(1));
  return (
    <>
      <Ruled
        name="Detail"
        meta={
          <>
            <span className="mono">{row.model_id}</span>
            {"  "}
            <span className={variantClass(row)}>{row.variant}</span>
          </>
        }
        tail={`row ${place + 1} of ${count}`}
      />
      <div className="scroll">
        <div className="eval-detail">
          <div>
            <p className="pad muted">CE by prompt</p>
            <div className="figures">
              {row.prompts.map((p) => (
                <span key={p.id} className="figure-row">
                  <span className="mono">{p.id}</span>
                  <span className="num">{p.ce.toFixed(3)}</span>
                </span>
              ))}
              <span className="gap" />
              {row.val_ce === null ? null : <Figure label="training val CE" value={row.val_ce.toFixed(4)} />}
              {row.relu2_active_pct === null ? null : <Figure label="ReLU² active" value={`${row.relu2_active_pct.toFixed(2)} %`} />}
              {row.block_active_pct === null ? null : <Figure label="blocks active" value={`${row.block_active_pct.toFixed(1)} %`} />}
              {row.n64_tps === null ? null : <Figure label="speed on N64" value={`${row.n64_tps.toFixed(1)} tok/s`} tone="n64" />}
              {row.rdram_mb === null ? null : <Figure label="RDRAM" value={`${row.rdram_mb.toFixed(2)} MB`} tone="n64" />}
              {typeof row.mac_tps === "number" ? <Figure label="host speed" value={`${row.mac_tps.toFixed(0)} tok/s Host`} /> : null}
              <Figure label="tokens scored" value={String(row.tokens_scored)} />
            </div>
          </div>
          <div>
            {load.length && total > 0 ? (
              <Bars
                title={`Expert load, top-${row.top_k ?? 0}`}
                note={`per-layer share ${share(row.expert_share_min)} % to ${share(row.expert_share_max)} %, uniform ${(100 / load.length).toFixed(1)} %`}
                labels={(i) => `E${i}`}
                values={load}
                shownAs={(v) => `${((100 * v) / total).toFixed(1)} %`}
              />
            ) : null}
            {layers.length ? <Bars title="ReLU² active neurons by layer" note={row.relu2_active_pct === null ? "" : `mean ${row.relu2_active_pct.toFixed(2)} %`} labels={(i) => `L${i}`} values={layers} shownAs={(v) => `${v.toFixed(1)} %`} full={100} /> : null}
          </div>
        </div>
      </div>
    </>
  );
}

function Figure({ label, value, tone }: { label: string; value: string; tone?: string }) {
  return (
    <span className="figure-row">
      <span className="muted">{label}</span>
      <span className={tone ? `num ${tone}` : "num"}>{value}</span>
    </span>
  );
}

function StateOf({ m }: { m: EvalMirror }) {
  if (isLive(m)) {
    const what = m.phase === "queued" ? (m.waiting ? `waiting for ${m.waiting}` : "queued") : m.loading ? `loading ${m.loading}` : m.progress.label || "running";
    return <Meter label={what} fraction={fraction(m)} value={percent(m)} text={`${what}, ${percent(m)}`} />;
  }
  if (m.phase === "idle") return <span>not run</span>;
  return (
    <span>
      {m.phase === "cancelled" ? "stopped" : m.phase}
      {"  "}
      <span className="mono">{percent(m)}</span>
    </span>
  );
}

function table(d: Describe, m: EvalMirror, sort: Sort | null): { columns: TableColumn[]; rows: TableRow[] } {
  const columns: TableColumn[] = d.columns.eval.map((c) => ({ key: c.id, label: c.label, num: c.digits !== undefined, tip: tip.text(c.title, `${c.tip} Click to sort by this column: lowest first, then highest first, then run order again.`), className: c.tone }));
  const rows: TableRow[] = ordered(m.rows, sort).map(({ row, index }) => ({
    key: String(index),
    tip: tip.model(row.model_id),
    cells: d.columns.eval.map((c, i) => {
      const value = cell(row, c.id);
      if (i === 0) {
        return (
          <span key={c.id} className="mono">
            {String(value ?? "")}
          </span>
        );
      }
      if (c.digits === undefined) {
        return (
          <span key={c.id} className={variantClass(row)}>
            {String(value ?? "")}
          </span>
        );
      }
      // the mark of the best row stands before its cross-entropy
      return (
        <Fragment key={c.id}>
          {index === m.best && c.id === d.columns.eval.find((x) => x.digits !== undefined)?.id ? <span className="good best-mark">◆ </span> : null}
          {figure(value, c.digits)}
        </Fragment>
      );
    }),
  }));
  return { columns, rows };
}

const EVAL_VARIANT_OPTIONS: readonly UiSelectOption[] = [
  { value: "all", label: "All precisions" },
  { value: "quant", label: "N64-QAT only" },
  { value: "fp32", label: "FP32 only" },
];

export function Eval() {
  const d = useStore(tables);
  const get = useStore(settings);
  const m = useStore(evalRun);
  const l = useStore(local);
  const layoutMode = useLayoutStore((s) => s.mode);
  const [filterText, setFilterText] = useState("");
  const [variantKind, setVariantKind] = useState<"all" | "quant" | "fp32">("all");
  const [showChart, setShowChart] = useState(true);
  const [chartLimit, setChartLimit] = useState(16);
  useStore(models, (s) => s.list);
  // (a page that opens on this view never "enters" it)
  useEffect(enter, []);
  if (!d) return null;

  const sort = sortNow(get);
  const allOrdered = ordered(m.rows, sort);
  const q = filterText.trim().toLowerCase();
  const list = allOrdered.filter(({ row }) => {
    if (variantKind === "fp32" && !row.variant.startsWith("FP32")) return false;
    if (variantKind === "quant" && row.variant.startsWith("FP32")) return false;
    if (!q) return true;
    return `${row.model_id} ${row.variant}`.toLowerCase().includes(q);
  });
  const current = list.find((r) => r.index === l.at) ?? list[0];
  const filteredMirror: EvalMirror =
    q || variantKind !== "all"
      ? { ...m, rows: list.map((x) => x.row) }
      : m;
  const { columns, rows } = table(d, filteredMirror, sort);

  const copyCsv = () => {
    if (list.length === 0) return;
    const header = d.columns.eval.map((c) => c.id).join(",");
    const body = list.map(({ row }) =>
      d.columns.eval.map((c) => JSON.stringify((row as unknown as Record<string, unknown>)[c.id] ?? "")).join(","),
    );
    void navigator.clipboard?.writeText([header, ...body].join("\n")).catch(() => undefined);
    status(`Copied ${list.length} eval rows as CSV.`);
  };

  return (
    <div className="col work whole">
      <Pane id={PANE.table} first className="eval-table" label="Eval suite" tip={tip.view(VIEW.eval)}>
        <Title
          name="Eval suite"
          meta={
            <>
              <span>{m.rows.length ? rowsText(m.rows.length) : "not run"}</span>
              <span className="cut">{whatIsScored()}</span>
            </>
          }
          actions={<StateOf m={m} />}
        />
        {layoutMode === "studio" && m.rows.length > 0 ? (
          <div className="studio-quickbar" aria-label="Eval filter and export">
            <input
              type="search"
              className="studio-eval-filter"
              placeholder="Filter models or variants…"
              aria-label="Filter eval rows"
              value={filterText}
              onChange={(e) => setFilterText(e.target.value)}
            />
            <UiRadixSelect
              size="sm"
              ariaLabel="Precision filter"
              value={variantKind}
              onValueChange={(v) => setVariantKind(v as "all" | "quant" | "fp32")}
              options={EVAL_VARIANT_OPTIONS}
            />
            <UiSwitch
              checked={showChart}
              onCheckedChange={setShowChart}
              label="Chart"
            />
            <span className="spacer" />
            <span className="studio-quick-lbl mono">
              {list.length}/{allOrdered.length} rows
            </span>
            <UiPopover
              ariaLabel="Eval display options"
              trigger={<UiButton size="sm">Display</UiButton>}
            >
              <div className="rx-popover-row">
                <span>Comparison chart</span>
                <UiSwitch checked={showChart} onCheckedChange={setShowChart} ariaLabel="Toggle comparison chart" />
              </div>
              <div className="rx-popover-col">
                <div className="rx-popover-row">
                  <span>Chart max rows</span>
                  <span className="mono muted">{chartLimit}</span>
                </div>
                <UiSlider
                  ariaLabel="Chart max rows"
                  min={4}
                  max={24}
                  step={1}
                  value={[chartLimit]}
                  onValueChange={(vals) => setChartLimit(vals[0] ?? 16)}
                />
              </div>
              <div className="rx-popover-row">
                <UiButton size="sm" onClick={copyCsv}>Copy CSV</UiButton>
                <UiButton size="sm" onClick={() => window.print()}>Print report</UiButton>
              </div>
            </UiPopover>
            <UiButton size="sm" onClick={copyCsv}>Copy CSV</UiButton>
          </div>
        ) : null}
        <div className="scroll">
          <Table label="Eval results" columns={columns} rows={rows} selected={current ? String(current.index) : ""} onSelect={(key) => select(Number(key))} onOpen={(key) => (select(Number(key)), modelActions())} sort={sort ? { key: sort.column, descending: sort.descending } : undefined} onSort={sortBy} />
          {showChart && list.length > 1 ? (
            <div className="eval-chart-wrap">
              <HorizontalBarChart
                title="Cross-Entropy Comparison"
                lowerIsBetter
                formatValue={(v) => v.toFixed(3)}
                items={list.slice(0, chartLimit).map(({ row, index }) => ({
                  id: `${index}-${row.model_id}-${row.variant}`,
                  label: `${row.model_id} · ${row.variant}`,
                  value: row.ce,
                  tone: row.variant.startsWith("FP32") ? "fp32" : "n64",
                }))}
              />
            </div>
          ) : null}
          {m.phase === "failed" ? <p className="empty error">{`× ${m.error || "the eval job failed"}`}</p> : null}
          {list.length === 0 && m.phase !== "failed" ? <p className="empty">{isLive(m) ? "Scoring the first row." : "Press Run eval to score every model."}</p> : null}
        </div>
        {list.length ? (
          <p className="eval-caption">
            <span>
              <span className="good">◆</span>
              {m.best === null ? " lowest quantized CE: marked when the suite is done" : " lowest quantized CE"}
            </span>
            <span>val CE is the training run&apos;s own validation set, shown for scale</span>
          </p>
        ) : null}
      </Pane>
      <Pane id={PANE.detail} grow label="Detail">
        <Detail row={current?.row} place={current ? list.indexOf(current) : 0} count={list.length} />
      </Pane>
    </div>
  );
}
