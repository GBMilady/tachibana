// The result on show: a summary, the JSON tree, and one tab per section of the view. The
// summary is the core's (the text first, the fields rounded for reading, what is nested
// folded); the tree keeps every digit. The follow-ups of a result are the `actions` the
// view came with: a row that asks again, a row added to a direction as a term, a site
// added to a plot, a cell of a map opened.

import { openExplore } from "../actions/effects";
import { call } from "../bus/client";
import { errorText } from "../bus/errors";
import { Row, Rows } from "../controls/Rows";
import { TextButton } from "../controls/TextButton";
import { vars } from "../controls/vars";
import { ask } from "../dialogs/Ask";
import { OP } from "../gen/ids";
import type { OpName } from "../gen/ops";
import type { FlowReport } from "../explore/types";
import { fillForm, argumentsOf, formOf, lab, LAB_SCOPE, setTab, showResult } from "../store/lab";
import type { Shown } from "../store/lab";
import { createStore, status, useStore } from "../store/store";
import { tables } from "../store/tables";
import type { ResultView, Section, SummaryFold, ViewAction } from "../types/lab";
import { SectionView, tableOrder } from "./Sections";
import type { SectionUi } from "./Sections";
import { findResultRenderer, findSectionRenderer, useResultRenderers } from "./resultRegistry";

// ---- what is drawn of one result: cursors, sorts, folds ---------------------------------------

interface Marks {
  /** The result these marks are of. */
  n: number;
  /** The cursor of a section, by its index: a row and a column. */
  at: Record<number, { row: number; col: number }>;
  sort: Record<number, { column: number; descending: boolean } | null>;
  mode: Record<number, number>;
  /** The folds that were opened or closed by hand, by path. */
  folds: Record<string, boolean>;
}

const NONE: Marks = { n: 0, at: {}, sort: {}, mode: {}, folds: {} };
const marks = createStore<Marks>(NONE);

function marksOf(shown: Shown | null): Marks {
  const m = marks.get();
  return shown && m.n === shown.n ? m : { ...NONE, n: shown?.n ?? 0 };
}

function mark(shown: Shown, change: (m: Marks) => Marks): void {
  marks.set(change(marksOf(shown)));
}

/** The tabs of a result: the summary, the JSON, then its sections. */
export function tabsOf(view: ResultView): { tab: number; name: string }[] {
  return [{ tab: -2, name: "summary" }, { tab: -1, name: "json" }, ...view.sections.map((s, i) => ({ tab: i, name: s.title }))];
}

function cursorOf(shown: Shown, section: number): { row: number; col: number } {
  return marksOf(shown).at[section] ?? { row: 0, col: 0 };
}

// ---- the follow-ups ----------------------------------------------------------------------------

function actionOf(view: ResultView, id: ViewAction["id"], section: number): ViewAction | undefined {
  return view.actions.find((a) => a.id === id && a.section === section);
}

async function runAndShow(op: OpName, args: Record<string, unknown>): Promise<void> {
  status(`${op}: running`);
  try {
    const result = (await call(op, args as never, { scope: LAB_SCOPE })) as unknown as Record<string, unknown>;
    await showResult({ kind: "result", op, arguments: args, result });
    status(`${op}: done`);
  } catch (e) {
    status(`${op}: ${errorText(e)}`, "error");
  }
}

/** Enter on a section: a cell of a map that opens, a row of a table that asks again. */
export function openAt(shown: Shown, section: number, row: number, col: number): void {
  const s = shown.view.sections[section];
  if (!s) return;
  if (s.kind === "heatmap") {
    if (!s.drill) return status("This map has nothing under its cells.");
    showResult(shown.source, { overlay: shown.overlay, drill: { section, row, col }, keepTab: true })
      .then((view) => {
        // the opened cell is the section right after its map
        if (view.sections[section + 1]?.child) setTab(section + 1);
      })
      .catch((e: unknown) => status(`open: ${errorText(e)}`, "error"));
    return;
  }
  if (s.kind === "table") {
    const again = actionOf(shown.view, "requery", section);
    const args = again?.rows?.[row];
    if (!again) return status("This table's rows open nothing.");
    if (!args) return status("This row cannot be asked about again.");
    void runAndShow(again.op, args);
  }
}

/** `+` and `-`: the cursor row of a neighbour table becomes a term of a direction, in the
    form of the operation the result names (the form is filled; nothing is run). */
export async function addTerm(shown: Shown, section: number, sign: 1 | -1): Promise<void> {
  const action = actionOf(shown.view, "add_term", section);
  const term = action?.terms?.[cursorOf(shown, section).row];
  if (!action) return status("This result has no row to add to a direction.");
  if (!term) return status("This row cannot be a term.");
  // the terms the form holds already, if it has been opened and filled
  let have: Record<string, unknown> = action.arguments;
  if (formOf(action.op)?.root) {
    try {
      have = argumentsOf(action.op);
    } catch {
      have = action.arguments;
    }
  }
  const spec = (have.spec ?? {}) as Record<string, unknown>;
  const terms = Array.isArray(spec.terms) ? spec.terms : [];
  const next = { ...action.arguments, ...have, spec: { ...(action.arguments.spec as object), ...spec, terms: [...terms, { ...term, weight: sign }] } };
  await fillForm(action.op, next);
  status(`${sign > 0 ? "+" : "-"} term ${terms.length + 1} in the form of ${action.op}: open it in Operations and run it`);
}

/** `a`: one more site in a projection's plot. The site is asked for, the operation runs
    again there, and the core draws the new result into the first one's plot. */
export function addSite(shown: Shown): void {
  const action = shown.view.actions.find((a) => a.id === "add_site");
  if (!action) return status("This result is not a projection that takes another site.");
  const path = (action.ask ?? "").split(".");
  const read = (o: unknown, keys: string[]): unknown => keys.reduce<unknown>((at, k) => (typeof at === "object" && at !== null ? (at as Record<string, unknown>)[k] : undefined), o);
  ask({
    title: "Add a site",
    meta: (action.sites ?? []).join(", "),
    text: action.label,
    label: path[path.length - 1] ?? "site",
    value: String(read(action.arguments, path) ?? ""),
    verb: "Add",
    done: (site) => {
      // the action's arguments with the asked-for one replaced
      const args = JSON.parse(JSON.stringify(action.arguments)) as Record<string, unknown>;
      let at: Record<string, unknown> = args;
      path.slice(0, -1).forEach((k) => (at = (at[k] ?? (at[k] = {})) as Record<string, unknown>));
      at[path[path.length - 1] ?? "site"] = site;
      status(`${action.op}: running at ${site}`);
      call(action.op, args as never, { scope: LAB_SCOPE })
        .then((more) => showResult(shown.source, { overlay: [...shown.overlay, more as unknown as Record<string, unknown>], keepTab: true }))
        .then(() => status(`${site} added to the plot`))
        .catch((e: unknown) => status(`Add a site: ${errorText(e)}`, "error"));
    },
  });
}

/** `q`: the next section that holds the same rows another way (a sweep in FP32 and in N64). */
export function nextOfGroup(shown: Shown, tab: number): void {
  const s = shown.view.sections[tab];
  const group = s?.kind === "table" ? s.select?.group : undefined;
  if (!group) return status("This section has no other precision to switch to.");
  const twins = shown.view.sections.map((x, i) => ({ x, i })).filter(({ x }) => x.kind === "table" && x.select?.group === group);
  const next = twins[(twins.findIndex((t) => t.i === tab) + 1) % twins.length];
  if (!next || next.i === tab) return status("This section has no other precision to switch to.");
  // the row stays under the cursor
  const row = cursorOf(shown, tab).row;
  mark(shown, (m) => ({ ...m, at: { ...m.at, [next.i]: { row, col: 0 } } }));
  setTab(next.i);
  status(`${group}: ${next.x.title}`);
}

// ---- keys of the result pane --------------------------------------------------------------------

function extent(s: Section): { rows: number; cols: number } {
  if (s.kind === "heatmap") return { rows: s.rows.length, cols: s.cols.length };
  if (s.kind === "table") return { rows: s.rows.length, cols: 1 };
  if (s.kind === "bars") return { rows: s.items.length, cols: 1 };
  if (s.kind === "scatter") return { rows: s.points.length, cols: 1 };
  return { rows: 0, cols: 0 };
}

/** Moves the cursor of a section by rows and columns; in a table, along the order on screen. */
function moveCursor(shown: Shown, tab: number, dr: number, dc: number): void {
  const s = shown.view.sections[tab];
  if (!s) return;
  const { rows, cols } = extent(s);
  if (!rows) return;
  const m = marksOf(shown);
  const at = m.at[tab] ?? { row: 0, col: 0 };
  let row = Math.max(0, Math.min(rows - 1, at.row + dr));
  if (s.kind === "table") {
    const order = tableOrder(s, m.sort[tab]);
    const place = Math.max(0, order.indexOf(at.row));
    row = order[Math.max(0, Math.min(order.length - 1, place + dr))] ?? at.row;
  }
  mark(shown, (x) => ({ ...x, at: { ...x.at, [tab]: { row, col: Math.max(0, Math.min(cols - 1, at.col + dc)) } } }));
}

function sortNext(shown: Shown, tab: number, reverse: boolean): void {
  const s = shown.view.sections[tab];
  if (!s) return;
  if (s.kind === "scatter") {
    const now = marksOf(shown).mode[tab] ?? s.mode;
    const next = (now + 1) % Math.max(1, s.by.length);
    mark(shown, (m) => ({ ...m, mode: { ...m.mode, [tab]: next } }));
    return status(`coloured by ${s.by[next] ?? ""}`);
  }
  if (s.kind === "bars") {
    const now = marksOf(shown).sort[tab];
    const next = reverse ? (now ? { column: 0, descending: !now.descending } : { column: 0, descending: false }) : now ? null : { column: 0, descending: true };
    mark(shown, (m) => ({ ...m, sort: { ...m.sort, [tab]: next } }));
    return status(next ? `sorted by size, ${next.descending ? "largest" : "smallest"} first` : "the result's own order");
  }
  if (s.kind !== "table") return;
  const kept = marksOf(shown).sort[tab];
  const now = kept === undefined ? (s.sort ?? null) : kept;
  let next: { column: number; descending: boolean } | null;
  if (reverse) next = now ? { column: now.column, descending: !now.descending } : null;
  else next = now && now.column + 1 >= s.columns.length ? null : { column: now ? now.column + 1 : 0, descending: false };
  if (reverse && !now) return status("The result's own order has no reverse: sort by a column first.");
  mark(shown, (m) => ({ ...m, sort: { ...m.sort, [tab]: next } }));
  status(next ? `sorted by ${s.columns[next.column]?.label ?? ""}, ${next.descending ? "descending" : "ascending"}` : "the result's own order");
}

/** A key of the result pane, in the table's notation. True when it was used. */
export function resultKey(key: string): boolean {
  const { shown, tab } = lab.get();
  if (!shown) return false;
  const tabs = tabsOf(shown.view);
  const place = Math.max(0, tabs.findIndex((t) => t.tab === tab));
  const go = (by: number) => setTab(tabs[(place + by + tabs.length) % tabs.length]?.tab ?? -2);
  if (key === "]") return (go(1), true);
  if (key === "[") return (go(-1), true);
  if (tab < 0) {
    // the summary and the JSON have no cursor: the arrows walk the tabs
    if (key === "Right" || key === "Left") return (go(key === "Right" ? 1 : -1), true);
    return false;
  }
  if (key === "Down" || key === "Up") return (moveCursor(shown, tab, key === "Down" ? 1 : -1, 0), true);
  if (key === "Right" || key === "Left") return (moveCursor(shown, tab, 0, key === "Right" ? 1 : -1), true);
  if (key === "PgDn" || key === "PgUp") return (moveCursor(shown, tab, key === "PgDn" ? 10 : -10, 0), true);
  if (key === "o" || key === "O") return (sortNext(shown, tab, key === "O"), true);
  if (key === "Enter") {
    const at = cursorOf(shown, tab);
    return (openAt(shown, tab, at.row, at.col), true);
  }
  if (key === "Backspace" && shown.view.sections[tab]?.child) return (setTab(tab - 1), true);
  if (key === "+" || key === "-") return (void addTerm(shown, tab, key === "+" ? 1 : -1), true);
  return false;
}

// ---- drawing --------------------------------------------------------------------------------------

function scalar(v: unknown): boolean {
  return v === null || typeof v !== "object";
}

function preview(v: object): string {
  const keys = Object.keys(v);
  if (Array.isArray(v)) return `${v.length} ${v.length === 1 ? "item" : "items"}`;
  return `${keys.length} ${keys.length === 1 ? "field" : "fields"}`;
}

/** The value a path of the summary names in the result. */
function valueAt(result: unknown, path: string): unknown {
  let at: unknown = result;
  for (const key of path.split("/").filter(Boolean)) {
    if (typeof at !== "object" || at === null) return undefined;
    at = (at as Record<string, unknown>)[key];
  }
  return at;
}

function FoldMark({ open, onToggle }: { open: boolean; onToggle: () => void }) {
  return (
    <TextButton className="small mono fold-mark" label={open ? "fold" : "unfold"} onPress={onToggle}>
      {open ? "▾" : "▸"}
    </TextButton>
  );
}

/** The JSON tree, with every digit; an object or a list folds. */
function Tree({ label, value, path, depth, folds, onFold }: { label: string | null; value: unknown; path: string; depth: number; folds: Record<string, boolean>; onFold: (path: string, open: boolean) => void }) {
  const name = label === null ? "" : `${JSON.stringify(label)}: `;
  if (scalar(value)) {
    return (
      <div className="json-line" style={vars({ "--d": depth })}>
        <span />
        <span>
          <span className="muted">{name}</span>
          {JSON.stringify(value)}
        </span>
      </div>
    );
  }
  const obj = value as Record<string, unknown>;
  const isList = Array.isArray(value);
  const keys = Object.keys(obj);
  const open = folds[path] ?? (depth < 1 || (depth < 2 && keys.length <= 4));
  const [l, r] = isList ? ["[", "]"] : ["{", "}"];
  return (
    <>
      <div className="json-line" style={vars({ "--d": depth })}>
        {keys.length ? <FoldMark open={open} onToggle={() => onFold(path, !open)} /> : <span />}
        <span>
          <span className="muted">{name}</span>
          {open && keys.length ? l : `${l}${keys.length ? ` ${preview(obj)} ` : ""}${r}`}
        </span>
      </div>
      {open && keys.length ? (
        <>
          {keys.map((k) => (
            <Tree key={k} label={isList ? null : k} value={obj[k]} path={`${path}/${k}`} depth={depth + 1} folds={folds} onFold={onFold} />
          ))}
          <div className="json-line" style={vars({ "--d": depth })}>
            <span />
            <span>{r}</span>
          </div>
        </>
      ) : null}
    </>
  );
}

function SummaryView({ shown, folds, onFold }: { shown: Shown; folds: Record<string, boolean>; onFold: (path: string, open: boolean) => void }) {
  const { summary, result } = shown.view;
  const groups = [...new Set(summary.fields.map((f) => f.group))].sort((a, b) => a - b);
  const fold = (f: SummaryFold) => {
    const at = `summary${f.path}`;
    const open = folds[at] === true;
    return (
      <div key={f.path}>
        <div className="fold-line">
          <FoldMark open={open} onToggle={() => onFold(at, !open)} />
          <span className="mono">{f.key}</span>
          <span className="muted">{f.display}</span>
        </div>
        {open ? (
          <div className="json nested">
            <Tree label={null} value={valueAt(result, f.path)} path={`json${f.path}`} depth={1} folds={{ [`json${f.path}`]: true, ...folds }} onFold={onFold} />
          </div>
        ) : null}
      </div>
    );
  };
  return (
    <div className="summary">
      {typeof summary.text === "string" && summary.text !== "" ? (
        <>
          <p className="result-label muted">{summary.text_key ?? "text"}</p>
          <p className="result-text">{summary.text}</p>
        </>
      ) : null}
      {groups.map((g) => (
        <Rows key={g} className="summary-rows">
          {summary.fields
            .filter((f) => f.group === g)
            .map((f) => (
              <Row key={f.path} label={<span className="mono">{f.key}</span>} mono={typeof f.value !== "string"}>
                {f.display}
              </Row>
            ))}
        </Rows>
      ))}
      {summary.folded.map(fold)}
    </div>
  );
}

const OPS_3D = new Set<string>([
  OP.trace_flow,
  OP.trace_lens,
  OP.trace_attn,
  OP.trace_dla,
  OP.trace_patch,
  OP.latent_project,
  OP.neuron_find,
  OP.neuron_edit,
  OP.steer_fit,
  OP.steer_apply,
  OP.steer_sweep,
  OP.moe_router,
]);

function openResultIn3D(shown: Shown): void {
  const op = shown.view.op ?? "";
  const raw = shown.view.result as Record<string, unknown>;
  openExplore();
  void import("../explore/store").then((m) => {
    if (op === OP.latent_project) {
      m.loadExternalLatentCloud(raw);
      return;
    }
    if (op === OP.trace_flow) {
      const rep = (raw.report ?? raw) as FlowReport;
      if (rep && Array.isArray(rep.steps)) {
        m.patchExplore({ report: rep, model: rep.model_id, step: Math.max(0, rep.steps.length - 1), mode: "lattice", traverseT: 1 });
        return;
      }
    }
    const rep = (raw.report ?? raw) as { model_id?: string };
    const mode = op === OP.trace_attn ? "cascade" : op === OP.neuron_find || op === OP.neuron_edit ? "neurons" : op === OP.trace_lens ? "stream" : "lattice";
    if (rep.model_id) m.patchExplore({ model: rep.model_id, mode });
    else m.patchExplore({ mode });
  });
}

/** The tabs and the body of the result pane. */
export function ResultBody({ shown, tab }: { shown: Shown; tab: number }) {
  const all = useStore(marks);
  const d = useStore(tables);
  const m = all.n === shown.n ? all : { ...NONE, n: shown.n };
  const onFold = (path: string, open: boolean) => mark(shown, (x) => ({ ...x, folds: { ...x.folds, [path]: open } }));
  const tabs = tabsOf(shown.view);
  const section = tab >= 0 ? shown.view.sections[tab] : undefined;
  const at = m.at[tab] ?? { row: 0, col: 0 };
  const ui: SectionUi = {
    row: at.row,
    col: at.col,
    sort: m.sort[tab],
    mode: m.mode[tab],
    heat: d?.tokens.heat ?? [],
    onMove: (row, col) => mark(shown, (x) => ({ ...x, at: { ...x.at, [tab]: { row, col } } })),
    onOpen: (row, col) => {
      mark(shown, (x) => ({ ...x, at: { ...x.at, [tab]: { row, col } } }));
      openAt(shown, tab, row, col);
    },
    onSort: (column) => {
      const kept = m.sort[tab];
      const now = kept === undefined && section?.kind === "table" ? (section.sort ?? null) : (kept ?? null);
      const next = now?.column !== column ? { column, descending: false } : now.descending ? null : { column, descending: true };
      mark(shown, (x) => ({ ...x, sort: { ...x.sort, [tab]: next } }));
    },
    onMode: (mode) => mark(shown, (x) => ({ ...x, mode: { ...x.mode, [tab]: mode } })),
  };
  useResultRenderers();
  const customResult = findResultRenderer(shown);
  const customSection = section ? findSectionRenderer(section.kind) : undefined;
  const offers = section ? shown.view.actions.filter((a) => a.section === tab) : [];
  return (
    <>
      <div className="result-tabs" role="tablist" aria-label="Parts of the result">
        {tabs.map((t) => (
          <TextButton key={t.tab} pressed={t.tab === tab} onPress={() => setTab(t.tab)}>
            {t.name}
          </TextButton>
        ))}
        {customResult ? (
          <TextButton pressed={tab === -3} onPress={() => setTab(-3)}>
            {customResult.label ?? customResult.id}
          </TextButton>
        ) : null}
        {shown.view.op && OPS_3D.has(shown.view.op) ? (
          <TextButton className="small" onPress={() => openResultIn3D(shown)}>
            Observatory
          </TextButton>
        ) : null}
      </div>
      <div className="scroll result-scroll">
        {tab === -3 && customResult?.renderResult ? customResult.renderResult(shown) : null}
        {tab === -2 || (!section && tab !== -1 && tab !== -3) ? <SummaryView shown={shown} folds={m.folds} onFold={onFold} /> : null}
        {tab === -1 ? (
          <div className="json">
            <Tree label={null} value={shown.view.result} path="json" depth={0} folds={m.folds} onFold={onFold} />
          </div>
        ) : null}
        {section ? (customSection?.renderSection ? customSection.renderSection(section, shown) : <SectionView section={section} ui={ui} />) : null}
        {offers.length ? (
          <p className="pad offers">
            {offers.map((a) => (
              <span key={a.id} className="muted">
                {a.id === "requery" ? `Enter: ${a.label}` : a.id === "add_term" ? `+ / -: ${a.label}` : `a: ${a.label}`}
              </span>
            ))}
          </p>
        ) : null}
      </div>
    </>
  );
}
