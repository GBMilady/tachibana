// Jupyter-style Interactive TachibanaScript Notebook inside Lab.
// Maintains persistent kernel variables across cell evaluations, runs individual cells
// or the whole notebook, compiles scripts bi-directionally into Visual DAG Workflows,
// and schedules notebooks on cron/interval/one-shot timers.

import { useEffect, useState } from "react";
import { call } from "../bus/client";
import { errorText } from "../bus/errors";
import { OP } from "../gen/ids";
import { status } from "../store/store";
import type { WorkflowGraph } from "./Compositor";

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

export function Notebook({
  doc,
  onChangeDoc,
  onOpenGraph,
  onScheduleScript,
}: {
  doc: NotebookDoc;
  onChangeDoc: (next: NotebookDoc) => void;
  onOpenGraph: (wf: WorkflowGraph) => void;
  onScheduleScript: (source: string, name: string) => void;
}) {
  const [library, setLibrary] = useState<NotebookSummary[]>([]);
  const [kernelId] = useState(() => `nb-${Math.random().toString(36).slice(2, 8)}`);
  const [vars, setVars] = useState<Record<string, unknown>>({});
  const [cellOut, setCellOut] = useState<Record<string, CellRunOut>>({});
  const [runningCell, setRunningCell] = useState<string | null>(null);

  useEffect(() => {
    void refreshLibrary();
  }, []);

  async function refreshLibrary(): Promise<void> {
    try {
      const res = (await call(OP.notebook_list, {})) as { notebooks?: NotebookSummary[] };
      setLibrary(res.notebooks ?? []);
    } catch {
      // ignore
    }
  }

  async function loadNotebook(id: string): Promise<void> {
    if (!id) return;
    try {
      const res = (await call(OP.notebook_load, { id })) as unknown as { notebook: NotebookDoc };
      onChangeDoc(res.notebook);
      setCellOut({});
      status(`Loaded notebook ${res.notebook.name}`);
    } catch (e) {
      status(`Load notebook failed: ${errorText(e)}`, "error");
    }
  }

  async function saveNotebook(): Promise<void> {
    try {
      await call(OP.notebook_save, { notebook: doc as unknown as Record<string, unknown> });
      await refreshLibrary();
      status(`Saved notebook ${doc.id}`);
    } catch (e) {
      status(`Save notebook failed: ${errorText(e)}`, "error");
    }
  }

  async function runCell(cell: NotebookCell, reset = false): Promise<void> {
    if (cell.kind !== "code") return;
    setRunningCell(cell.id);
    try {
      const res = (await call(OP.script_run, { source: cell.source, kernel_id: kernelId, reset })) as unknown as {
        duration_ms: number;
        value: unknown;
        outputs: unknown[];
        artifacts: string[];
        variables: Record<string, unknown>;
      };
      setVars(res.variables ?? {});
      setCellOut((prev) => ({
        ...prev,
        [cell.id]: {
          duration_ms: res.duration_ms,
          value: res.value,
          outputs: res.outputs ?? [],
          artifacts: res.artifacts ?? [],
        },
      }));
      status(`Cell ${cell.id} executed in ${res.duration_ms} ms`);
    } catch (e) {
      setCellOut((prev) => ({
        ...prev,
        [cell.id]: { duration_ms: 0, value: null, outputs: [], artifacts: [], error: errorText(e) },
      }));
      status(`Cell ${cell.id} error: ${errorText(e)}`, "error");
    } finally {
      setRunningCell(null);
    }
  }

  async function runAll(): Promise<void> {
    let first = true;
    for (const cell of doc.cells) {
      if (cell.kind === "code") {
        await runCell(cell, first);
        first = false;
      }
    }
  }

  async function resetKernel(): Promise<void> {
    try {
      await call(OP.script_run, { source: "null", kernel_id: kernelId, reset: true });
      setVars({});
      setCellOut({});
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
      status(`Compiled script into ${res.workflow.nodes.length}-node DAG workflow!`);
    } catch (e) {
      status(`Compile to DAG failed: ${errorText(e)}`, "error");
    }
  }

  function addCell(): void {
    const id = `c${doc.cells.length + 1}`;
    onChangeDoc({ ...doc, cells: [...doc.cells, { id, kind: "code", source: "# New TachibanaScript cell\n" }] });
  }

  function updateCell(id: string, source: string): void {
    onChangeDoc({ ...doc, cells: doc.cells.map((c) => (c.id === id ? { ...c, source } : c)) });
  }

  function removeCell(id: string): void {
    if (doc.cells.length <= 1) return;
    onChangeDoc({ ...doc, cells: doc.cells.filter((c) => c.id !== id) });
  }

  return (
    <div className="nb-shell">
      <div className="nb-main">
        <div className="comp-toolbar">
          <select className="plat-select" value="" onChange={(e) => void loadNotebook(e.target.value)}>
            <option value="">Load notebook…</option>
            {library.map((n) => (
              <option key={n.id} value={n.id}>
                {n.builtin ? "[starter] " : ""}{n.name} ({n.cells} cells)
              </option>
            ))}
          </select>
          <input
            type="text"
            className="plat-input"
            value={doc.name}
            onChange={(e) => onChangeDoc({ ...doc, name: e.target.value })}
            aria-label="Notebook name"
          />
          <button type="button" className="plat-btn primary" disabled={runningCell !== null} onClick={() => void runAll()}>
            ▶▶ Run All
          </button>
          <button type="button" className="plat-btn" onClick={addCell}>+ Cell</button>
          <button type="button" className="plat-btn" onClick={() => void resetKernel()}>↺ Reset</button>
          <button type="button" className="plat-btn" onClick={() => void saveNotebook()}>Save</button>
          <button type="button" className="plat-btn" onClick={() => void compileToGraph()}>→ Visual Graph</button>
          <button type="button" className="plat-btn" onClick={() => onScheduleScript(combinedSource(), doc.name)}>
            ⏱ Schedule
          </button>
        </div>

        <div className="nb-cells">
          {doc.cells.map((cell, idx) => {
            const out = cellOut[cell.id];
            const busy = runningCell === cell.id;
            return (
              <div key={cell.id} className="nb-cell">
                <div className="nb-cell-head">
                  <span>In [{idx + 1}] · {cell.id} · TachibanaScript</span>
                  <div className="plat-actions">
                    <button type="button" className="plat-btn primary" disabled={busy} onClick={() => void runCell(cell)}>
                      {busy ? "Running…" : "▶ Run"}
                    </button>
                    <button type="button" className="plat-btn danger" onClick={() => removeCell(cell.id)}>×</button>
                  </div>
                </div>
                <textarea
                  className="nb-editor"
                  spellCheck={false}
                  value={cell.source}
                  onChange={(e) => updateCell(cell.id, e.target.value)}
                  onKeyDown={(e) => {
                    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
                      e.preventDefault();
                      void runCell(cell);
                    }
                  }}
                />
                {out && (
                  <div className={`nb-output${out.error ? " err" : ""}`}>
                    {out.error ? (
                      `Error: ${out.error}`
                    ) : (
                      <>
                        {out.outputs.length > 0
                          ? out.outputs.map((item) => (typeof item === "string" ? item : JSON.stringify(item, null, 2))).join("\n")
                          : JSON.stringify(out.value, null, 2)}
                        {out.artifacts.length > 0 ? `\nArtifacts: ${out.artifacts.join(", ")}` : ""}
                        {`\n(${out.duration_ms} ms)`}
                      </>
                    )}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>

      {/* Live Kernel Variable Explorer */}
      <aside className="nb-vars">
        <div className="plat-title">Kernel Scope ({kernelId})</div>
        <div className="plat-sub">
          Syntax: <code>let x = @op(k: v)</code>, <code>@op@peer(...)</code>, <code>for x in arr {"{}"}</code>, <code>|&gt;</code>, <code>emit()</code>, <code>artifact()</code>. Press <code>Ctrl/Cmd+Enter</code> to run cell.
        </div>
        {Object.keys(vars).length === 0 ? (
          <div className="plat-sub">No variables bound yet. Run a cell to populate scope.</div>
        ) : (
          Object.entries(vars).map(([k, v]) => (
            <div key={k} className="plat-card">
              <div className="plat-card-head">
                <strong>{k}</strong>
                <span className="plat-badge">{Array.isArray(v) ? `array[${v.length}]` : typeof v}</span>
              </div>
              <pre className="plat-pre">{JSON.stringify(v, null, 2).slice(0, 420)}</pre>
            </div>
          ))
        )}
      </aside>
    </div>
  );
}
