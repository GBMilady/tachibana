// Visual DAG / Node-Graph Workflow Compositor inside Lab.
// Drag nodes on a zoomable canvas, click-and-drag Bézier wires from output sockets to
// input sockets, customize JSON pointer data shuttling, run parallel DAG waves locally
// or across cluster peers, save/load/export portable workflows, compile to TachibanaScript,
// or schedule on a cron/interval timer.

import { useEffect, useRef, useState } from "react";
import type { MouseEvent as ReactMouseEvent, WheelEvent as ReactWheelEvent } from "react";
import { openExplore } from "../actions/effects";
import { call } from "../bus/client";
import { errorText } from "../bus/errors";
import { vars } from "../controls/vars";
import { OP } from "../gen/ids";
import { status, useStore } from "../store/store";
import { tables } from "../store/tables";

export type GraphNodeKind = "input" | "op" | "transform" | "fanout" | "output";

export interface GraphNode {
  id: string;
  label: string;
  kind: GraphNodeKind;
  op?: string | null;
  node?: string | null;
  arguments: Record<string, unknown>;
  position: { x: number; y: number };
  continue_on_error?: boolean;
}

export interface GraphEdge {
  id: string;
  from_node: string;
  from_path: string;
  to_node: string;
  to_arg: string;
}

export interface WorkflowGraph {
  schema?: string;
  id: string;
  name: string;
  description?: string;
  tags?: string[];
  nodes: GraphNode[];
  edges: GraphEdge[];
}

interface NodeResult {
  node_id: string;
  status: string;
  duration_ms: number;
  target_node: string;
  artifact_uri?: string | null;
  error?: string | null;
  output?: unknown;
}

interface WorkflowRunResult {
  run_id: string;
  state: string;
  elapsed_ms: number;
  nodes_done: number;
  nodes_total: number;
  node_results: Record<string, NodeResult>;
  outputs: Record<string, unknown>;
  artifacts: string[];
  error?: string | null;
}

interface WorkflowSummary {
  id: string;
  name: string;
  builtin?: boolean;
  nodes: number;
  edges: number;
}

const NODE_W = 212;
const NODE_H = 74;

function bezierPath(x1: number, y1: number, x2: number, y2: number): string {
  const dx = Math.max(48, Math.abs(x2 - x1) * 0.55);
  return `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`;
}

export function Compositor({
  graph,
  onChangeGraph,
  onOpenScript,
  onScheduleWorkflow,
}: {
  graph: WorkflowGraph;
  onChangeGraph: (next: WorkflowGraph) => void;
  onOpenScript: (source: string) => void;
  onScheduleWorkflow: (wf: WorkflowGraph) => void;
}) {
  const describe = useStore(tables);
  const [library, setLibrary] = useState<WorkflowSummary[]>([]);
  const [paletteQuery, setPaletteQuery] = useState("");
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [selectedEdgeId, setSelectedEdgeId] = useState<string | null>(null);
  const [pan, setPan] = useState({ x: 24, y: 24 });
  const [zoom, setZoom] = useState(1);
  const [running, setRunning] = useState(false);
  const [runState, setRunState] = useState<WorkflowRunResult | null>(null);
  const [argsDraft, setArgsDraft] = useState("");
  const [argsErr, setArgsErr] = useState("");

  // Interactive drag state (node drag, canvas pan, wire draft)
  const [dragNode, setDragNode] = useState<{ id: string; startX: number; startY: number; origX: number; origY: number } | null>(null);
  const [panDrag, setPanDrag] = useState<{ startX: number; startY: number; origX: number; origY: number } | null>(null);
  const [wireDraft, setWireDraft] = useState<{ fromId: string; curX: number; curY: number } | null>(null);
  const canvasRef = useRef<HTMLDivElement>(null);

  const selectedNode = graph.nodes.find((n) => n.id === selectedNodeId) ?? null;
  const selectedEdge = graph.edges.find((e) => e.id === selectedEdgeId) ?? null;

  useEffect(() => {
    void refreshLibrary();
  }, []);

  useEffect(() => {
    const cur = graph.nodes.find((n) => n.id === selectedNodeId);
    if (cur) {
      setArgsDraft(JSON.stringify(cur.arguments ?? {}, null, 2));
      setArgsErr("");
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedNodeId]);

  async function refreshLibrary(): Promise<void> {
    try {
      const res = (await call(OP.workflow_list, {})) as { workflows?: WorkflowSummary[] };
      setLibrary(res.workflows ?? []);
    } catch {
      // ignore if offline
    }
  }

  async function loadById(id: string): Promise<void> {
    if (!id) return;
    try {
      const res = (await call(OP.workflow_load, { id })) as unknown as { workflow: WorkflowGraph };
      onChangeGraph(res.workflow);
      setSelectedNodeId(res.workflow.nodes[0]?.id ?? null);
      setSelectedEdgeId(null);
      setRunState(null);
      status(`Loaded workflow ${res.workflow.name}`);
    } catch (e) {
      status(`Load failed: ${errorText(e)}`, "error");
    }
  }

  async function saveWorkflow(): Promise<void> {
    try {
      const res = (await call(OP.workflow_save, { graph: graph as unknown as Record<string, unknown> })) as unknown as { workflow: WorkflowGraph };
      onChangeGraph(res.workflow);
      await refreshLibrary();
      status(`Saved workflow ${res.workflow.id} (${res.workflow.nodes.length} nodes)`);
    } catch (e) {
      status(`Save failed: ${errorText(e)}`, "error");
    }
  }

  async function validateNow(): Promise<void> {
    try {
      const res = (await call(OP.workflow_validate, { graph: graph as unknown as Record<string, unknown> })) as unknown as { report: { valid: boolean; errors: string[]; waves: string[][] } };
      if (res.report.valid) {
        status(`Valid DAG: ${res.report.waves.length} parallel waves across ${graph.nodes.length} nodes.`);
      } else {
        status(`Invalid DAG: ${res.report.errors.join("; ")}`, "error");
      }
    } catch (e) {
      status(`Validate failed: ${errorText(e)}`, "error");
    }
  }

  async function runGraph(): Promise<void> {
    setRunning(true);
    try {
      const res = (await call(OP.workflow_run, { graph: graph as unknown as Record<string, unknown>, wait: true })) as unknown as { run: WorkflowRunResult };
      setRunState(res.run);
      if (res.run.state === "done") {
        status(`Workflow done in ${res.run.elapsed_ms} ms (${res.run.nodes_done}/${res.run.nodes_total} nodes, ${res.run.artifacts.length} artifacts)`);
      } else {
        status(`Workflow ${res.run.state}: ${res.run.error ?? ""}`, "error");
      }
    } catch (e) {
      status(`Workflow run failed: ${errorText(e)}`, "error");
    } finally {
      setRunning(false);
    }
  }

  async function exportToScript(): Promise<void> {
    try {
      const res = (await call(OP.script_compile, { graph: graph as unknown as Record<string, unknown> })) as unknown as { source: string };
      onOpenScript(res.source);
      status("Exported DAG workflow to TachibanaScript Notebook!");
    } catch (e) {
      status(`Export to script failed: ${errorText(e)}`, "error");
    }
  }

  function exportJsonBundle(): void {
    const text = JSON.stringify(graph, null, 2);
    void navigator.clipboard?.writeText(text).catch(() => undefined);
    status("Copied portable WorkflowGraph JSON bundle to clipboard.");
  }

  function importJsonBundle(): void {
    const raw = window.prompt("Paste WorkflowGraph JSON bundle:");
    if (!raw) return;
    try {
      const parsed = JSON.parse(raw) as WorkflowGraph;
      if (!Array.isArray(parsed.nodes) || !Array.isArray(parsed.edges)) {
        throw new Error("missing nodes/edges arrays");
      }
      onChangeGraph(parsed);
      setSelectedNodeId(parsed.nodes[0]?.id ?? null);
      setSelectedEdgeId(null);
      status(`Imported workflow ${parsed.name || parsed.id}`);
    } catch (e) {
      status(`Import failed: ${errorText(e)}`, "error");
    }
  }

  function addNode(kind: GraphNodeKind, opName?: string): void {
    const n = graph.nodes.length + 1;
    const id = opName ? `${opName.slice(0, 10)}_${n}` : `${kind}_${n}`;
    const pos = { x: Math.round((120 - pan.x) / zoom + (n % 4) * 36), y: Math.round((80 - pan.y) / zoom + (n % 5) * 32) };
    const defaultArgs: Record<string, unknown> =
      kind === "input"
        ? { model: "tiny-dense", prompt: "Present day, present time." }
        : kind === "transform"
          ? { mode: "merge" }
          : kind === "output"
            ? { name: `out_${n}` }
            : kind === "fanout"
              ? { item_arg: "prompt", items: ["Present day", "The Wired"], base_arguments: {} }
              : {};
    const node: GraphNode = {
      id,
      label: opName ?? `${kind.toUpperCase()} ${n}`,
      kind,
      op: opName ?? (kind === "fanout" ? OP.tokenize : null),
      node: kind === "op" || kind === "fanout" ? "local" : null,
      arguments: defaultArgs,
      position: pos,
    };
    onChangeGraph({ ...graph, nodes: [...graph.nodes, node] });
    setSelectedNodeId(id);
    setSelectedEdgeId(null);
  }

  function updateNode(id: string, patchNode: Partial<GraphNode>): void {
    onChangeGraph({
      ...graph,
      nodes: graph.nodes.map((n) => (n.id === id ? { ...n, ...patchNode } : n)),
    });
  }

  function deleteNode(id: string): void {
    onChangeGraph({
      ...graph,
      nodes: graph.nodes.filter((n) => n.id !== id),
      edges: graph.edges.filter((e) => e.from_node !== id && e.to_node !== id),
    });
    if (selectedNodeId === id) setSelectedNodeId(null);
  }

  function updateEdge(id: string, patchEdge: Partial<GraphEdge>): void {
    onChangeGraph({
      ...graph,
      edges: graph.edges.map((e) => (e.id === id ? { ...e, ...patchEdge } : e)),
    });
  }

  function deleteEdge(id: string): void {
    onChangeGraph({ ...graph, edges: graph.edges.filter((e) => e.id !== id) });
    if (selectedEdgeId === id) setSelectedEdgeId(null);
  }

  function clientToWorld(clientX: number, clientY: number): { x: number; y: number } {
    const rect = canvasRef.current?.getBoundingClientRect();
    if (!rect) return { x: 0, y: 0 };
    return {
      x: (clientX - rect.left - pan.x) / zoom,
      y: (clientY - rect.top - pan.y) / zoom,
    };
  }

  function onCanvasMouseDown(e: ReactMouseEvent<HTMLDivElement>): void {
    if (e.target !== canvasRef.current && !(e.target as HTMLElement).classList.contains("comp-world")) return;
    setSelectedNodeId(null);
    setSelectedEdgeId(null);
    setPanDrag({ startX: e.clientX, startY: e.clientY, origX: pan.x, origY: pan.y });
  }

  function onCanvasMouseMove(e: ReactMouseEvent<HTMLDivElement>): void {
    if (dragNode) {
      const dx = (e.clientX - dragNode.startX) / zoom;
      const dy = (e.clientY - dragNode.startY) / zoom;
      updateNode(dragNode.id, { position: { x: Math.round(dragNode.origX + dx), y: Math.round(dragNode.origY + dy) } });
      return;
    }
    if (panDrag) {
      setPan({ x: panDrag.origX + (e.clientX - panDrag.startX), y: panDrag.origY + (e.clientY - panDrag.startY) });
      return;
    }
    if (wireDraft) {
      const w = clientToWorld(e.clientX, e.clientY);
      setWireDraft({ ...wireDraft, curX: w.x, curY: w.y });
    }
  }

  function onCanvasMouseUp(): void {
    setDragNode(null);
    setPanDrag(null);
    setWireDraft(null);
  }

  function onCanvasWheel(e: ReactWheelEvent<HTMLDivElement>): void {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.08 : 0.92;
    setZoom((z) => Math.max(0.45, Math.min(1.85, Number((z * factor).toFixed(3)))));
  }

  function finishWire(toId: string): void {
    if (!wireDraft || wireDraft.fromId === toId) {
      setWireDraft(null);
      return;
    }
    const id = `e_${Date.now().toString(36)}_${graph.edges.length + 1}`;
    const edge: GraphEdge = {
      id,
      from_node: wireDraft.fromId,
      from_path: "",
      to_node: toId,
      to_arg: "value",
    };
    onChangeGraph({ ...graph, edges: [...graph.edges, edge] });
    setSelectedEdgeId(id);
    setSelectedNodeId(null);
    setWireDraft(null);
    status(`Wired ${edge.from_node} -> ${edge.to_node} (configure JSON pointer in Inspector)`);
  }

  const ops = (describe?.ops ?? []).filter((o) => {
    const q = paletteQuery.trim().toLowerCase();
    return !q || o.name.toLowerCase().includes(q) || o.summary.toLowerCase().includes(q);
  });

  const fromDraftNode = wireDraft ? graph.nodes.find((n) => n.id === wireDraft.fromId) : null;

  return (
    <div className="comp-shell">
      {/* Left Palette */}
      <aside className="comp-palette">
        <div className="comp-palette-head">
          <div className="plat-title">Node Palette</div>
          <input
            type="text"
            className="plat-input"
            placeholder="Filter 128 ops…"
            value={paletteQuery}
            onChange={(e) => setPaletteQuery(e.target.value)}
          />
          <div className="plat-actions">
            <button type="button" className="comp-pal-btn special" onClick={() => addNode("input")}>+ Input</button>
            <button type="button" className="comp-pal-btn special" onClick={() => addNode("transform")}>+ Transform</button>
            <button type="button" className="comp-pal-btn special" onClick={() => addNode("fanout")}>+ Fanout</button>
            <button type="button" className="comp-pal-btn special" onClick={() => addNode("output")}>+ Output</button>
          </div>
        </div>
        <div className="comp-palette-list">
          {ops.map((o) => (
            <button key={o.name} type="button" className="comp-pal-btn" title={o.summary} onClick={() => addNode("op", o.name)}>
              <span>{o.name}</span>
              <span className="plat-sub">{o.kind}</span>
            </button>
          ))}
        </div>
      </aside>

      {/* Center Canvas */}
      <div className="comp-stage-col">
        <div className="comp-toolbar">
          <select className="plat-select" value="" onChange={(e) => void loadById(e.target.value)}>
            <option value="">Load workflow / template…</option>
            {library.map((w) => (
              <option key={w.id} value={w.id}>
                {w.builtin ? "[template] " : ""}{w.name} ({w.nodes}n/{w.edges}e)
              </option>
            ))}
          </select>
          <input
            type="text"
            className="plat-input"
            value={graph.name}
            onChange={(e) => onChangeGraph({ ...graph, name: e.target.value })}
            aria-label="Workflow name"
          />
          <button type="button" className="plat-btn primary" disabled={running} onClick={() => void runGraph()}>
            {running ? "Running…" : "▶ Run Graph"}
          </button>
          <button type="button" className="plat-btn" onClick={() => void validateNow()}>Validate</button>
          <button type="button" className="plat-btn" onClick={() => void saveWorkflow()}>Save</button>
          <button type="button" className="plat-btn" onClick={() => void exportToScript()}>→ Script</button>
          <button type="button" className="plat-btn" onClick={() => onScheduleWorkflow(graph)}>⏱ Schedule</button>
          <button type="button" className="plat-btn" onClick={exportJsonBundle}>Export</button>
          <button type="button" className="plat-btn" onClick={importJsonBundle}>Import</button>
          <span className="plat-sub">{Math.round(zoom * 100)}%</span>
        </div>

        <div
          ref={canvasRef}
          className="comp-canvas"
          onMouseDown={onCanvasMouseDown}
          onMouseMove={onCanvasMouseMove}
          onMouseUp={onCanvasMouseUp}
          onWheel={onCanvasWheel}
        >
          <div className="comp-world" style={vars({ "--pan-x": `${pan.x}px`, "--pan-y": `${pan.y}px`, "--zoom": String(zoom) })}>
            {/* SVG Wire Layer */}
            <svg className="comp-wires">
              {graph.edges.map((edge) => {
                const fromNode = graph.nodes.find((n) => n.id === edge.from_node);
                const toNode = graph.nodes.find((n) => n.id === edge.to_node);
                if (!fromNode || !toNode) return null;
                const x1 = fromNode.position.x + NODE_W;
                const y1 = fromNode.position.y + NODE_H / 2;
                const x2 = toNode.position.x;
                const y2 = toNode.position.y + NODE_H / 2;
                const d = bezierPath(x1, y1, x2, y2);
                const active = runState?.node_results[edge.from_node]?.status === "done";
                const mx = (x1 + x2) / 2;
                const my = (y1 + y2) / 2 - 6;
                const wireTag = `${edge.from_path || "*"} → ${edge.to_arg || "value"}`;
                return (
                  <g key={edge.id}>
                    <path
                      className="comp-wire-hit"
                      d={d}
                      onClick={(ev) => {
                        ev.stopPropagation();
                        setSelectedEdgeId(edge.id);
                        setSelectedNodeId(null);
                      }}
                    />
                    <path className={`comp-wire${selectedEdgeId === edge.id ? " selected" : ""}${active ? " active" : ""}`} d={d} />
                    <text x={mx} y={my} textAnchor="middle" className="comp-wire-label">
                      {wireTag}
                    </text>
                  </g>
                );
              })}
              {wireDraft && fromDraftNode && (
                <path
                  className="comp-wire draft"
                  d={bezierPath(fromDraftNode.position.x + NODE_W, fromDraftNode.position.y + NODE_H / 2, wireDraft.curX, wireDraft.curY)}
                />
              )}
            </svg>

            {/* Draggable Nodes */}
            {graph.nodes.map((node) => {
              const nr = runState?.node_results[node.id];
              return (
                <div
                  key={node.id}
                  className={`comp-node${selectedNodeId === node.id ? " selected" : ""}`}
                  data-status={nr?.status ?? "idle"}
                  style={vars({ "--x": `${node.position.x}px`, "--y": `${node.position.y}px` })}
                  onMouseDown={(ev) => {
                    ev.stopPropagation();
                    setSelectedNodeId(node.id);
                    setSelectedEdgeId(null);
                    setDragNode({ id: node.id, startX: ev.clientX, startY: ev.clientY, origX: node.position.x, origY: node.position.y });
                  }}
                >
                  <div
                    className="comp-socket in"
                    title="Drop wire here to shuttle data into this node"
                    onMouseUp={(ev) => {
                      ev.stopPropagation();
                      finishWire(node.id);
                    }}
                  />
                  <div className="comp-node-head">
                    <span>{node.label || node.id}</span>
                    <span className="comp-node-kind">{node.kind}</span>
                  </div>
                  <div className="comp-node-body">
                    <span>{node.op ? `@${node.op}` : node.id}</span>
                    <span>
                      {node.node && node.node !== "local" ? `node:${node.node} · ` : ""}
                      {nr ? `${nr.status} (${nr.duration_ms}ms)` : "idle"}
                    </span>
                  </div>
                  <div
                    className="comp-socket out"
                    title="Click and drag to wire output to another node"
                    onMouseDown={(ev) => {
                      ev.stopPropagation();
                      const w = clientToWorld(ev.clientX, ev.clientY);
                      setWireDraft({ fromId: node.id, curX: w.x, curY: w.y });
                    }}
                  />
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* Right Inspector */}
      <aside className="comp-inspector">
        {selectedNode ? (
          <>
            <div className="plat-card-head">
              <span className="plat-title">{selectedNode.label || selectedNode.id}</span>
              <button type="button" className="plat-btn danger" onClick={() => deleteNode(selectedNode.id)}>Delete</button>
            </div>
            <label className="login-field">
              <span>Label</span>
              <input className="plat-input" value={selectedNode.label} onChange={(e) => updateNode(selectedNode.id, { label: e.target.value })} />
            </label>
            {(selectedNode.kind === "op" || selectedNode.kind === "fanout") && (
              <>
                <label className="login-field">
                  <span>Operation</span>
                  <input className="plat-input" value={selectedNode.op ?? ""} onChange={(e) => updateNode(selectedNode.id, { op: e.target.value })} />
                </label>
                <label className="login-field">
                  <span>Cluster Target (`local`, `auto`, or peer name)</span>
                  <input className="plat-input" value={selectedNode.node ?? "local"} onChange={(e) => updateNode(selectedNode.id, { node: e.target.value })} />
                </label>
              </>
            )}
            <label className="login-field">
              <span>Arguments / Config (JSON)</span>
              <textarea
                className="plat-textarea"
                value={argsDraft}
                onChange={(e) => {
                  const text = e.target.value;
                  setArgsDraft(text);
                  try {
                    const parsed = JSON.parse(text) as Record<string, unknown>;
                    updateNode(selectedNode.id, { arguments: parsed });
                    setArgsErr("");
                  } catch (err) {
                    setArgsErr(errorText(err));
                  }
                }}
              />
            </label>
            {argsErr && <div className="login-error">{argsErr}</div>}
            {(() => {
              const nr = runState?.node_results[selectedNode.id];
              if (!nr) return null;
              return (
                <div className="plat-card">
                  <div className="plat-card-head">
                    <span>Last Output</span>
                    <span className={`plat-badge ${nr.status}`}>{nr.status}</span>
                  </div>
                  {selectedNode.op === OP.trace_flow && (
                    <button type="button" className="plat-btn primary" onClick={openExplore}>
                      Open in 3D Observatory
                    </button>
                  )}
                  <pre className="plat-pre">{JSON.stringify(nr.error ?? nr.output ?? {}, null, 2)}</pre>
                </div>
              );
            })()}
          </>
        ) : selectedEdge ? (
          <>
            <div className="plat-card-head">
              <span className="plat-title">Wire Data Mapping</span>
              <button type="button" className="plat-btn danger" onClick={() => deleteEdge(selectedEdge.id)}>Unwire</button>
            </div>
            <div className="plat-sub">
              {selectedEdge.from_node} → {selectedEdge.to_node}
            </div>
            <label className="login-field">
              <span>From Output Path (empty = whole object, or e.g. `text`, `ids`, `report.summary`)</span>
              <input
                className="plat-input"
                value={selectedEdge.from_path}
                onChange={(e) => updateEdge(selectedEdge.id, { from_path: e.target.value })}
              />
            </label>
            <label className="login-field">
              <span>Into Downstream Argument (e.g. `prompt`, `model`, `spec.prompt`, `a`)</span>
              <input
                className="plat-input"
                value={selectedEdge.to_arg}
                onChange={(e) => updateEdge(selectedEdge.id, { to_arg: e.target.value })}
              />
            </label>
          </>
        ) : (
          <>
            <div className="plat-title">Workflow Overview</div>
            <div className="plat-sub">
              Drag nodes to arrange. Click &amp; drag from a node&apos;s right socket to another node&apos;s left socket to shuttle data and arguments.
            </div>
            <label className="login-field">
              <span>Workflow ID</span>
              <input className="plat-input" value={graph.id} onChange={(e) => onChangeGraph({ ...graph, id: e.target.value })} />
            </label>
            <label className="login-field">
              <span>Description</span>
              <textarea
                className="plat-textarea"
                value={graph.description ?? ""}
                onChange={(e) => onChangeGraph({ ...graph, description: e.target.value })}
              />
            </label>
            {runState && (
              <div className="plat-card">
                <div className="plat-card-head">
                  <span>Run {runState.run_id}</span>
                  <span className={`plat-badge ${runState.state}`}>{runState.state}</span>
                </div>
                <div className="plat-sub">{runState.nodes_done}/{runState.nodes_total} nodes · {runState.elapsed_ms} ms</div>
                <pre className="plat-pre">{JSON.stringify(runState.outputs, null, 2)}</pre>
              </div>
            )}
          </>
        )}
      </aside>
    </div>
  );
}
