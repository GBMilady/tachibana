// Stateful TachibanaScript Notebook reconciled with Lab's typed operation registry.
// Supports Code & Markdown cells, persistent kernel scope, execution counts, rich table/JSON/
// artifact output rendering, Run Cell / Run Above / Run Below / Run All, op snippet drawer,
// bi-directional DAG compilation, and 1-click handoff to Lab Result, 3D Observatory, & Schedules.

import { useEffect, useMemo, useRef, useState } from "react";
import type { ReactNode } from "react";
import { openExplore } from "../actions/effects";
import { call, cancel } from "../bus/client";
import { errorText } from "../bus/errors";
import { CodeEditor } from "../components/ui/CodeEditor";
import { OP } from "../gen/ids";
import { setLabSubmodeRunner } from "../store/lab";
import { status, useStore } from "../store/store";
import { tables } from "../store/tables";
import { loadNodeCatalog, snippetForDescriptor } from "./catalog";
import type { NodeDescriptor, WorkflowGraph } from "./catalog";

export interface NotebookCell {
  id: string;
  kind: "code" | "markdown";
  source: string;
}

export interface NotebookDoc {
  id: string;
  name: string;
  description?: string;
  tags?: string[];
  cells: NotebookCell[];
}

interface CellRunOut {
  execNum: number;
  duration_ms: number;
  value: unknown;
  outputs: unknown[];
  artifacts: string[];
  error?: string;
}

interface NotebookSummary {
  id: string;
  name: string;
  cells: number;
  builtin?: boolean;
}

type SideTab = "scope" | "ops" | "ref";

function isTabularArray(v: unknown): v is Record<string, unknown>[] {
  if (!Array.isArray(v) || v.length === 0 || v.length > 200) return false;
  const first = v[0];
  if (!first || typeof first !== "object" || Array.isArray(first)) return false;
  const keys = Object.keys(first as Record<string, unknown>);
  if (keys.length === 0 || keys.length > 12) return false;
  return v.every((row) => row && typeof row === "object" && !Array.isArray(row));
}

function formatCellValue(v: unknown): string {
  if (v === null || v === undefined) return "—";
  if (typeof v === "string") return v.length > 140 ? `${v.slice(0, 140)}…` : v;
  if (typeof v === "number") return Number.isInteger(v) ? String(v) : v.toFixed(4);
  if (typeof v === "boolean") return String(v);
  const s = JSON.stringify(v);
  return s.length > 100 ? `${s.slice(0, 100)}…` : s;
}

function RichValue({
  val,
  onInspectResult,
}: {
  val: unknown;
  onInspectResult?: (op: string, raw: unknown) => void;
}) {
  if (typeof val === "string") {
    return <div className="nb-out-text">{val}</div>;
  }
  if (isTabularArray(val)) {
    const cols = Array.from(new Set(val.flatMap((row) => Object.keys(row))));
    return (
      <div className="nb-table-wrap">
        <table className="nb-table">
          <thead>
            <tr>
              {cols.map((c) => (
                <th key={c}>{c}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {val.map((row, idx) => (
              <tr key={idx}>
                {cols.map((c) => (
                  <td key={c}>{formatCellValue(row[c])}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    );
  }
  const hasSchema = Boolean(val && typeof val === "object" && !Array.isArray(val) && "schema" in (val as Record<string, unknown>));
  const isTraceFlow = hasSchema && String((val as Record<string, unknown>).schema ?? "").includes("flow");
  return (
    <div className="nb-out-obj">
      {hasSchema && (
        <div className="plat-actions">
          {onInspectResult && (
            <button type="button" className="plat-btn" onClick={() => onInspectResult(OP.script_run, val)}>
              View in Lab Result
            </button>
          )}
          {isTraceFlow && (
            <button type="button" className="plat-btn primary" onClick={openExplore}>
              Open in Observatory
            </button>
          )}
        </div>
      )}
      <pre className="nb-out-pre">{JSON.stringify(val, null, 2)}</pre>
    </div>
  );
}

function MarkdownPreview({ text }: { text: string }) {
  const lines = text.split("\n");
  return (
    <div className="nb-md-view">
      {lines.map((line, i) => {
        if (line.startsWith("### ")) return <h4 key={i}>{line.slice(4)}</h4>;
        if (line.startsWith("## ")) return <h3 key={i}>{line.slice(3)}</h3>;
        if (line.startsWith("# ")) return <h2 key={i}>{line.slice(2)}</h2>;
        if (line.startsWith("- ") || line.startsWith("* ")) return <div key={i} className="nb-md-li">• {line.slice(2)}</div>;
        if (!line.trim()) return <div key={i} className="nb-md-gap" />;
        return <p key={i}>{line}</p>;
      })}
    </div>
  );
}

export function Notebook({
  doc,
  onChangeDoc,
  onMarkSaved,
  onOpenInTab,
  onOpenGraph,
  onScheduleScript,
  onInspectResult,
  tabBar,
}: {
  doc: NotebookDoc;
  onChangeDoc: (next: NotebookDoc) => void;
  onMarkSaved?: (saved: NotebookDoc) => void;
  onOpenInTab?: (doc: NotebookDoc, markClean?: boolean) => void;
  onOpenGraph: (wf: WorkflowGraph) => void;
  onScheduleScript: (source: string, name: string) => void;
  onInspectResult?: (op: string, raw: unknown) => void;
  tabBar?: ReactNode;
}) {
  const describe = useStore(tables);
  const [library, setLibrary] = useState<NotebookSummary[]>([]);
  const [catalog, setCatalog] = useState<NodeDescriptor[]>([]);
  const [kernelId] = useState(() => `nb-${Math.random().toString(36).slice(2, 8)}`);
  const [scopeVars, setScopeVars] = useState<Record<string, unknown>>({});
  const [cellOut, setCellOut] = useState<Record<string, CellRunOut>>({});
  const [execCounter, setExecCounter] = useState(0);
  const [runningCell, setRunningCell] = useState<string | null>(null);
  const [sliceProgress, setSliceProgress] = useState<{ done: number; total: number } | null>(null);
  const [activeCellId, setActiveCellId] = useState<string | null>(doc.cells[0]?.id ?? null);
  const [editingMd, setEditingMd] = useState<Record<string, boolean>>({});
  const [sideTab, setSideTab] = useState<SideTab>("scope");
  const [opQuery, setOpQuery] = useState("");
  const stopSliceRef = useRef(false);
  const activeCallIdRef = useRef<string | null>(null);
  const runAllRef = useRef<() => void>(() => undefined);
  const stopRunRef = useRef<() => void>(() => undefined);

  useEffect(() => {
    void refreshLibrary();
    void loadNodeCatalog(describe).then(setCatalog);
  }, [describe]);

  const opCatalog = useMemo(() => {
    const q = opQuery.trim().toLowerCase();
    return catalog.filter((d) => {
      if (d.kind !== "op") return false;
      if (!q) return true;
      return d.id.toLowerCase().includes(q) || d.group.toLowerCase().includes(q) || d.summary.toLowerCase().includes(q);
    });
  }, [catalog, opQuery]);

  async function refreshLibrary(): Promise<void> {
    try {
      const res = (await call(OP.notebook_list, {})) as { notebooks?: NotebookSummary[] };
      setLibrary(res.notebooks ?? []);
    } catch {
      // ignore offline
    }
  }

  async function loadNotebook(id: string): Promise<void> {
    if (!id) return;
    try {
      const res = (await call(OP.notebook_load, { id })) as unknown as { notebook: NotebookDoc };
      if (onOpenInTab) onOpenInTab(res.notebook, true);
      else onChangeDoc(res.notebook);
      setActiveCellId(res.notebook.cells[0]?.id ?? null);
      setCellOut({});
      status(`Loaded notebook ${res.notebook.name}`);
    } catch (e) {
      status(`Load notebook failed: ${errorText(e)}`, "error");
    }
  }

  async function saveNotebook(): Promise<void> {
    try {
      await call(OP.notebook_save, { notebook: doc as unknown as Record<string, unknown> });
      if (onMarkSaved) onMarkSaved(doc);
      await refreshLibrary();
      status(`Saved notebook ${doc.id}`);
    } catch (e) {
      status(`Save notebook failed: ${errorText(e)}`, "error");
    }
  }

  function stopNotebookRun(): void {
    stopSliceRef.current = true;
    const cid = activeCallIdRef.current;
    if (cid) {
      void cancel(cid);
    }
    status("Stopping notebook execution…", "warn");
  }

  async function runCell(cell: NotebookCell, reset = false, nextSeq?: number): Promise<boolean> {
    if (cell.kind !== "code") return true;
    const seq = nextSeq ?? execCounter + 1;
    setExecCounter(seq);
    setRunningCell(cell.id);
    const cid = `nb-${Date.now().toString(36)}-${seq}`;
    activeCallIdRef.current = cid;
    try {
      const res = (await call(
        OP.script_run,
        { source: cell.source, kernel_id: kernelId, reset },
        { callId: cid },
      )) as unknown as {
        duration_ms: number;
        value: unknown;
        outputs: unknown[];
        artifacts: string[];
        variables: Record<string, unknown>;
      };
      setScopeVars(res.variables ?? {});
      setCellOut((prev) => ({
        ...prev,
        [cell.id]: {
          execNum: seq,
          duration_ms: res.duration_ms,
          value: res.value,
          outputs: res.outputs ?? [],
          artifacts: res.artifacts ?? [],
        },
      }));
      status(`Cell [${seq}] finished in ${res.duration_ms} ms`);
      return true;
    } catch (e) {
      setCellOut((prev) => ({
        ...prev,
        [cell.id]: { execNum: seq, duration_ms: 0, value: null, outputs: [], artifacts: [], error: errorText(e) },
      }));
      status(`Cell [${seq}] error: ${errorText(e)}`, "error");
      return false;
    } finally {
      activeCallIdRef.current = null;
      setRunningCell(null);
    }
  }

  async function runSlice(cells: NotebookCell[], resetFirst: boolean): Promise<void> {
    const codeCells = cells.filter((c) => c.kind === "code");
    stopSliceRef.current = false;
    setSliceProgress({ done: 0, total: codeCells.length });
    let seq = execCounter;
    let first = resetFirst;
    let done = 0;
    for (const cell of codeCells) {
      if (stopSliceRef.current) break;
      seq += 1;
      const ok = await runCell(cell, first, seq);
      first = false;
      done += 1;
      setSliceProgress({ done, total: codeCells.length });
      if (!ok || stopSliceRef.current) break;
    }
    setSliceProgress(null);
  }

  runAllRef.current = () => void runSlice(doc.cells, true);
  stopRunRef.current = stopNotebookRun;

  useEffect(() => {
    const codeCount = doc.cells.filter((c) => c.kind === "code").length;
    const isRunning = runningCell !== null;
    const readout = isRunning
      ? sliceProgress
        ? `cell ${sliceProgress.done}/${sliceProgress.total} · ${doc.name}`
        : `running cell · ${doc.name}`
      : `${codeCount} code cell${codeCount === 1 ? "" : "s"} · ${doc.name}`;
    setLabSubmodeRunner("notebook", {
      running: isRunning,
      canRun: codeCount > 0,
      readout,
      info: isRunning ? "running script" : `${doc.cells.length} cells`,
      runLabel: "Run all",
      stopLabel: "Stop",
      run: () => runAllRef.current(),
      stop: () => stopRunRef.current(),
    });
  }, [runningCell, sliceProgress, doc.cells, doc.name]);

  useEffect(() => () => setLabSubmodeRunner("notebook", null), []);

  async function resetKernel(): Promise<void> {
    try {
      await call(OP.script_run, { source: "null", kernel_id: kernelId, reset: true });
      setScopeVars({});
      setCellOut({});
      setExecCounter(0);
      status(`Kernel ${kernelId} reset.`);
    } catch (e) {
      status(`Reset failed: ${errorText(e)}`, "error");
    }
  }

  function combinedSource(): string {
    return doc.cells
      .filter((c) => c.kind === "code")
      .map((c) => c.source)
      .join("\n\n");
  }

  async function compileToGraph(): Promise<void> {
    try {
      const res = (await call(OP.script_compile, {
        source: combinedSource(),
        id: `${doc.id}-dag`,
        name: `${doc.name} (DAG)`,
      })) as unknown as { workflow: WorkflowGraph };
      onOpenGraph(res.workflow);
      status(`Compiled into ${res.workflow.nodes.length}-node DAG workflow.`);
    } catch (e) {
      status(`Compile to DAG failed: ${errorText(e)}`, "error");
    }
  }

  function addCell(kind: "code" | "markdown", initialSource?: string): void {
    const id = `c_${Date.now().toString(36)}_${doc.cells.length + 1}`;
    const cell: NotebookCell = {
      id,
      kind,
      source: initialSource ?? (kind === "markdown" ? "## Section Notes\n" : "# TachibanaScript cell\n"),
    };
    const at = activeCellId ? doc.cells.findIndex((c) => c.id === activeCellId) : doc.cells.length - 1;
    const next = [...doc.cells];
    next.splice(at >= 0 ? at + 1 : next.length, 0, cell);
    onChangeDoc({ ...doc, cells: next });
    setActiveCellId(id);
    if (kind === "markdown") setEditingMd((prev) => ({ ...prev, [id]: true }));
  }

  function updateCell(id: string, source: string): void {
    onChangeDoc({ ...doc, cells: doc.cells.map((c) => (c.id === id ? { ...c, source } : c)) });
  }

  function moveCell(id: string, delta: number): void {
    const idx = doc.cells.findIndex((c) => c.id === id);
    const target = idx + delta;
    if (idx < 0 || target < 0 || target >= doc.cells.length) return;
    const next = [...doc.cells];
    const [item] = next.splice(idx, 1);
    if (!item) return;
    next.splice(target, 0, item);
    onChangeDoc({ ...doc, cells: next });
  }

  function duplicateCell(cell: NotebookCell): void {
    const id = `c_${Date.now().toString(36)}_${doc.cells.length + 1}`;
    const idx = doc.cells.findIndex((c) => c.id === cell.id);
    const next = [...doc.cells];
    next.splice(idx + 1, 0, { ...cell, id });
    onChangeDoc({ ...doc, cells: next });
    setActiveCellId(id);
  }

  function removeCell(id: string): void {
    if (doc.cells.length <= 1) return;
    onChangeDoc({ ...doc, cells: doc.cells.filter((c) => c.id !== id) });
    if (activeCellId === id) setActiveCellId(doc.cells[0]?.id ?? null);
  }

  function insertOpSnippet(desc: NodeDescriptor): void {
    const snippet = snippetForDescriptor(desc);
    const target = doc.cells.find((c) => c.id === activeCellId && c.kind === "code");
    if (target) {
      const joined = target.source.trim().length > 0 ? `${target.source.trimEnd()}\n${snippet}` : snippet;
      updateCell(target.id, joined);
    } else {
      addCell("code", snippet);
    }
    status(`Inserted @${desc.id}(...)`);
  }

  return (
    <div className="nb-shell">
      <div className="nb-main">
        {tabBar}
        <div className="comp-toolbar">
          <select className="plat-select" value="" onChange={(e) => void loadNotebook(e.target.value)} aria-label="Load notebook">
            <option value="">Load notebook…</option>
            {library.map((n) => (
              <option key={n.id} value={n.id}>
                {n.builtin ? "[starter] " : ""}{n.name} ({n.cells} cells)
              </option>
            ))}
          </select>
          <input
            type="text"
            className="plat-input comp-name-input"
            value={doc.name}
            onChange={(e) => onChangeDoc({ ...doc, name: e.target.value })}
            aria-label="Notebook name"
          />
          {runningCell !== null ? (
            <button type="button" className="plat-btn danger" onClick={stopNotebookRun}>
              ■ Stop{sliceProgress ? ` (${sliceProgress.done}/${sliceProgress.total})` : ""}
            </button>
          ) : (
            <button type="button" className="plat-btn primary" onClick={() => void runSlice(doc.cells, true)}>
              ▸ Run All
            </button>
          )}
          <button type="button" className="plat-btn" onClick={() => addCell("code")}>+ Code</button>
          <button type="button" className="plat-btn" onClick={() => addCell("markdown")}>+ Markdown</button>
          <button type="button" className="plat-btn" onClick={() => setCellOut({})}>Clear Out</button>
          <button type="button" className="plat-btn" onClick={() => void resetKernel()}>Reset</button>
          <button type="button" className="plat-btn" onClick={() => void saveNotebook()}>Save</button>
          <button type="button" className="plat-btn" onClick={() => void compileToGraph()}>→ DAG</button>
          <button type="button" className="plat-btn" onClick={() => onScheduleScript(combinedSource(), doc.name)}>
            Schedule
          </button>
        </div>

        <div className="nb-cells">
          {doc.cells.map((cell, idx) => {
            const out = cellOut[cell.id];
            const busy = runningCell === cell.id;
            const active = activeCellId === cell.id;
            const mdEdit = cell.kind === "markdown" && (editingMd[cell.id] ?? false);
            return (
              <div
                key={cell.id}
                className={`nb-cell${active ? " active" : ""}${cell.kind === "markdown" ? " md" : ""}`}
                onClick={() => setActiveCellId(cell.id)}
              >
                <div className="nb-cell-head">
                  <span className="nb-cell-tag">
                    {cell.kind === "code" ? `In [${busy ? "*" : out ? out.execNum : " "}]` : "Markdown"}
                    {out && !out.error ? ` · ${out.duration_ms}ms` : ""}
                  </span>
                  <div className="plat-actions">
                    {cell.kind === "code" ? (
                      <>
                        <button type="button" className="plat-btn primary" disabled={runningCell !== null} onClick={() => void runCell(cell)}>
                          {busy ? "…" : "▸ Run"}
                        </button>
                        {idx < doc.cells.length - 1 ? (
                          <button
                            type="button"
                            className="plat-btn"
                            title="Run this cell and all cells below"
                            disabled={runningCell !== null}
                            onClick={() => void runSlice(doc.cells.slice(idx), false)}
                          >
                            ▾ Below
                          </button>
                        ) : null}
                      </>
                    ) : (
                      <button
                        type="button"
                        className="plat-btn"
                        onClick={() => setEditingMd((prev) => ({ ...prev, [cell.id]: !mdEdit }))}
                      >
                        {mdEdit ? "Preview" : "Edit"}
                      </button>
                    )}
                    <button type="button" className="plat-btn" disabled={idx === 0} onClick={() => moveCell(cell.id, -1)}>↑</button>
                    <button type="button" className="plat-btn" disabled={idx === doc.cells.length - 1} onClick={() => moveCell(cell.id, 1)}>↓</button>
                    <button type="button" className="plat-btn" onClick={() => duplicateCell(cell)}>Dup</button>
                    <button type="button" className="plat-btn danger" onClick={() => removeCell(cell.id)}>×</button>
                  </div>
                </div>

                {cell.kind === "markdown" && !mdEdit ? (
                  <div onDoubleClick={() => setEditingMd((prev) => ({ ...prev, [cell.id]: true }))}>
                    <MarkdownPreview text={cell.source} />
                  </div>
                ) : cell.kind === "code" ? (
                  <CodeEditor
                    language="tachibanascript"
                    ariaLabel={`Code cell ${idx + 1}`}
                    minRows={Math.max(3, Math.min(18, cell.source.split("\n").length))}
                    value={cell.source}
                    onChange={(next) => updateCell(cell.id, next)}
                    onRunShortcut={() => void runCell(cell)}
                    placeholder="# Write TachibanaScript (Shift+Enter to run)…"
                  />
                ) : (
                  <textarea
                    className="nb-editor"
                    spellCheck={true}
                    rows={Math.max(3, Math.min(18, cell.source.split("\n").length + 1))}
                    value={cell.source}
                    onFocus={() => setActiveCellId(cell.id)}
                    onChange={(e) => updateCell(cell.id, e.target.value)}
                    onKeyDown={(e) => {
                      if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
                        e.preventDefault();
                        setEditingMd((prev) => ({ ...prev, [cell.id]: false }));
                      }
                    }}
                  />
                )}

                {out && cell.kind === "code" && (
                  <div className={`nb-output${out.error ? " err" : ""}`}>
                    {out.error ? (
                      <div className="nb-out-err">{out.error}</div>
                    ) : (
                      <>
                        {out.outputs.length > 0 ? (
                          out.outputs.map((item, oi) => (
                            <RichValue key={oi} val={item} onInspectResult={onInspectResult} />
                          ))
                        ) : out.value !== null && out.value !== undefined ? (
                          <RichValue val={out.value} onInspectResult={onInspectResult} />
                        ) : (
                          <span className="plat-sub">(null)</span>
                        )}
                        {out.artifacts.length > 0 && (
                          <div className="nb-artifacts">
                            {out.artifacts.map((uri) => (
                              <button
                                key={uri}
                                type="button"
                                className="plat-badge"
                                title="Copy artifact URI"
                                onClick={() => {
                                  void navigator.clipboard?.writeText(uri).catch(() => undefined);
                                  status(`Copied ${uri}`);
                                }}
                              >
                                {uri}
                              </button>
                            ))}
                          </div>
                        )}
                      </>
                    )}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>

      {/* Right Sidebar: Kernel Scope | Op Inserter | Language Reference */}
      <aside className="nb-vars">
        <div className="nb-side-tabs" role="group" aria-label="Notebook inspector">
          <button type="button" aria-pressed={sideTab === "scope"} className={`lab-mode-tab${sideTab === "scope" ? " active" : ""}`} onClick={() => setSideTab("scope")}>
            Scope ({Object.keys(scopeVars).length})
          </button>
          <button type="button" aria-pressed={sideTab === "ops"} className={`lab-mode-tab${sideTab === "ops" ? " active" : ""}`} onClick={() => setSideTab("ops")}>
            Ops ({catalog.filter((d) => d.kind === "op").length})
          </button>
          <button type="button" aria-pressed={sideTab === "ref"} className={`lab-mode-tab${sideTab === "ref" ? " active" : ""}`} onClick={() => setSideTab("ref")}>
            Ref
          </button>
        </div>

        {sideTab === "scope" && (
          <>
            <div className="plat-sub mono">kernel {kernelId} · {execCounter} runs</div>
            {Object.keys(scopeVars).length === 0 ? (
              <div className="plat-sub">No variables in scope. Run a code cell (Ctrl/Cmd+Enter).</div>
            ) : (
              Object.entries(scopeVars).map(([k, v]) => (
                <div key={k} className="plat-card">
                  <div className="plat-card-head">
                    <strong className="mono">{k}</strong>
                    <div className="plat-actions">
                      <span className="plat-badge">{Array.isArray(v) ? `arr[${v.length}]` : typeof v}</span>
                      <button
                        type="button"
                        className="plat-btn"
                        title="Emit variable in a new cell"
                        onClick={() => addCell("code", `emit(${k})`)}
                      >
                        +
                      </button>
                    </div>
                  </div>
                  <pre className="plat-pre">{JSON.stringify(v, null, 2).slice(0, 360)}</pre>
                </div>
              ))
            )}
          </>
        )}

        {sideTab === "ops" && (
          <>
            <input
              type="text"
              className="plat-input"
              placeholder="Search operations to insert…"
              value={opQuery}
              onChange={(e) => setOpQuery(e.target.value)}
            />
            <div className="nb-op-list">
              {opCatalog.map((d) => (
                <div key={d.id} className="plat-card nb-op-card">
                  <div className="plat-card-head">
                    <strong className="mono cut">@{d.id}</strong>
                    <button type="button" className="plat-btn primary" onClick={() => insertOpSnippet(d)}>Insert</button>
                  </div>
                  <div className="plat-sub">{d.summary}</div>
                  <div className="comp-field-help mono">
                    in: {d.inputs.slice(0, 4).map((p) => p.name).join(", ") || "none"} · out: {d.outputs.slice(1, 4).map((p) => p.name).join(", ") || "result"}
                  </div>
                </div>
              ))}
            </div>
          </>
        )}

        {sideTab === "ref" && (
          <div className="plat-card">
            <div className="plat-title">TachibanaScript</div>
            <pre className="plat-pre">{`# Bindings & Op calls
let m = "tiny-dense"
let res = @generate(model: m, prompt: "Hi", max_tokens: 16)
let rem = @tokenize@peer1(text: "Hello")

# Control flow & pipelines
for p in ["a", "b"] {
  let t = @tokenize(text: p)
  emit(len(t.ids))
}
let avg = rows |> pluck("ce") |> mean()

# Builtins
len, keys, values, str, num, json, range,
push, slice, pluck, sort_by, get, merge,
sum, mean, min, max, abs, round, floor, ceil,
join, split, contains, replace, lower, upper,
typeof, is_null, emit, artifact`}</pre>
          </div>
        )}
      </aside>
    </div>
  );
}
