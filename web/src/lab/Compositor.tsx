// Visual DAG Workflow Compositor reconciled with the Lab 128-op registry.
// Displays typed input/output port sockets on every node, supports drag-and-drop or
// click-to-click socket wiring, auto-layout, zoom/pan, schema-driven argument editing,
// live wave telemetry, and 1-click handoff to Lab Form, Lab Result, Notebook, and Schedules.

import { useEffect, useMemo, useRef, useState } from "react";
import type { MouseEvent as ReactMouseEvent, WheelEvent as ReactWheelEvent } from "react";
import { openExplore } from "../actions/effects";
import { call } from "../bus/client";
import { errorText } from "../bus/errors";
import { CodeEditor } from "../components/ui/CodeEditor";
import { ResizableSplit } from "../components/ui/ResizableSplit";
import { vars } from "../controls/vars";
import { OP } from "../gen/ids";
import { models } from "../store/models";
import { status, useStore } from "../store/store";
import { tables } from "../store/tables";
import { descriptorForNode, loadNodeCatalog, socketsForNode } from "./catalog";
import type { GraphEdge, GraphNode, GraphNodeKind, NodeDescriptor, PortDescriptor, WorkflowGraph } from "./catalog";

export type { GraphEdge, GraphNode, GraphNodeKind, WorkflowGraph };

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

const NODE_W = 246;
const HEAD_H = 30;
const META_H = 22;
const PORT_ROW_H = 22;
const FOOT_H = 22;
const MAX_VISIBLE_PORTS = 7;

function bezierPath(x1: number, y1: number, x2: number, y2: number): string {
  const dx = Math.max(52, Math.abs(x2 - x1) * 0.5);
  return `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`;
}

function visiblePorts(ports: PortDescriptor[], wiredNames: Set<string>): { shown: PortDescriptor[]; hidden: number } {
  if (ports.length <= MAX_VISIBLE_PORTS) return { shown: ports, hidden: 0 };
  const priority = ports.filter((p) => p.required || wiredNames.has(p.name));
  const rest = ports.filter((p) => !p.required && !wiredNames.has(p.name));
  const combined = [...priority, ...rest];
  const shown = combined.slice(0, MAX_VISIBLE_PORTS);
  return { shown, hidden: combined.length - shown.length };
}

function socketY(nodeY: number, index: number): number {
  return nodeY + HEAD_H + META_H + index * PORT_ROW_H + PORT_ROW_H / 2;
}

function nodeHeight(inCount: number, outCount: number): number {
  const rows = Math.max(1, inCount, outCount);
  return HEAD_H + META_H + rows * PORT_ROW_H + FOOT_H;
}

function computeWaves(nodes: GraphNode[], edges: GraphEdge[]): Map<string, number> {
  const inDeg = new Map<string, number>();
  const adj = new Map<string, string[]>();
  for (const n of nodes) {
    inDeg.set(n.id, 0);
    adj.set(n.id, []);
  }
  for (const e of edges) {
    if (!inDeg.has(e.from_node) || !inDeg.has(e.to_node) || e.from_node === e.to_node) continue;
    adj.get(e.from_node)?.push(e.to_node);
    inDeg.set(e.to_node, (inDeg.get(e.to_node) ?? 0) + 1);
  }
  const waveOf = new Map<string, number>();
  let frontier = nodes.filter((n) => (inDeg.get(n.id) ?? 0) === 0).map((n) => n.id);
  let wave = 0;
  while (frontier.length > 0 && wave < 64) {
    const next: string[] = [];
    for (const id of frontier) {
      waveOf.set(id, wave);
      for (const dst of adj.get(id) ?? []) {
        const d = (inDeg.get(dst) ?? 1) - 1;
        inDeg.set(dst, d);
        if (d === 0) next.push(dst);
      }
    }
    frontier = next;
    wave += 1;
  }
  return waveOf;
}

function autoLayoutGraph(graph: WorkflowGraph): WorkflowGraph {
  const waveOf = computeWaves(graph.nodes, graph.edges);
  const byWave = new Map<number, GraphNode[]>();
  for (const n of graph.nodes) {
    const w = waveOf.get(n.id) ?? 0;
    const arr = byWave.get(w) ?? [];
    arr.push(n);
    byWave.set(w, arr);
  }
  const posById = new Map<string, { x: number; y: number }>();
  const colGap = NODE_W + 84;
  for (const [w, list] of [...byWave.entries()].sort((a, b) => a[0] - b[0])) {
    list.forEach((n, idx) => {
      posById.set(n.id, { x: 40 + w * colGap, y: 40 + idx * 210 });
    });
  }
  return {
    ...graph,
    nodes: graph.nodes.map((n) => ({ ...n, position: posById.get(n.id) ?? n.position })),
  };
}

function getNestedValue(obj: Record<string, unknown>, path: string): unknown {
  if (!path.includes(".")) return obj[path];
  let cur: unknown = obj;
  for (const part of path.split(".")) {
    if (cur && typeof cur === "object" && !Array.isArray(cur)) {
      cur = (cur as Record<string, unknown>)[part];
    } else {
      return undefined;
    }
  }
  return cur;
}

function setNestedValue(obj: Record<string, unknown>, path: string, val: unknown): Record<string, unknown> {
  if (!path.includes(".")) {
    const next = { ...obj };
    if (val === undefined) delete next[path];
    else next[path] = val;
    return next;
  }
  const parts = path.split(".");
  const head = parts[0];
  if (!head) return obj;
  const tail = parts.slice(1);
  const sub = obj[head] && typeof obj[head] === "object" && !Array.isArray(obj[head])
    ? (obj[head] as Record<string, unknown>)
    : {};
  return { ...obj, [head]: setNestedValue(sub, tail.join("."), val) };
}

export function Compositor({
  graph,
  onChangeGraph,
  onOpenScript,
  onScheduleWorkflow,
  onOpenInForm,
  onInspectResult,
}: {
  graph: WorkflowGraph;
  onChangeGraph: (next: WorkflowGraph) => void;
  onOpenScript: (source: string) => void;
  onScheduleWorkflow: (wf: WorkflowGraph) => void;
  onOpenInForm?: (op: string, args: Record<string, unknown>) => void;
  onInspectResult?: (op: string, raw: unknown) => void;
}) {
  const describe = useStore(tables);
  const modelState = useStore(models);
  const [catalog, setCatalog] = useState<NodeDescriptor[]>([]);
  const [library, setLibrary] = useState<WorkflowSummary[]>([]);
  const [paletteQuery, setPaletteQuery] = useState("");
  const [groupFilter, setGroupFilter] = useState<string>("all");
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(graph.nodes[0]?.id ?? null);
  const [selectedEdgeId, setSelectedEdgeId] = useState<string | null>(null);
  const [pan, setPan] = useState({ x: 24, y: 24 });
  const [zoom, setZoom] = useState(0.95);
  const [running, setRunning] = useState(false);
  const [runState, setRunState] = useState<WorkflowRunResult | null>(null);
  const [rawJsonMode, setRawJsonMode] = useState(false);
  const [argsDraft, setArgsDraft] = useState("");
  const [argsErr, setArgsErr] = useState("");
  const [newParamKey, setNewParamKey] = useState("");
  const [bundleModal, setBundleModal] = useState<{ mode: "export" | "import"; text: string } | null>(null);

  const [dragNode, setDragNode] = useState<{ id: string; startX: number; startY: number; origX: number; origY: number } | null>(null);
  const [panDrag, setPanDrag] = useState<{ startX: number; startY: number; origX: number; origY: number } | null>(null);
  const [wireDraft, setWireDraft] = useState<{
    fromId: string;
    fromPath: string;
    fromY: number;
    curX: number;
    curY: number;
    clickMode?: boolean;
  } | null>(null);
  const canvasRef = useRef<HTMLDivElement>(null);

  const selectedNode = graph.nodes.find((n) => n.id === selectedNodeId) ?? null;
  const selectedEdge = graph.edges.find((e) => e.id === selectedEdgeId) ?? null;
  const waveOf = useMemo(() => computeWaves(graph.nodes, graph.edges), [graph.nodes, graph.edges]);

  useEffect(() => {
    void refreshLibrary();
    void loadNodeCatalog(describe).then(setCatalog);
  }, [describe]);

  useEffect(() => {
    const cur = graph.nodes.find((n) => n.id === selectedNodeId);
    if (cur) {
      setArgsDraft(JSON.stringify(cur.arguments ?? {}, null, 2));
      setArgsErr("");
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedNodeId, rawJsonMode]);

  const nodeLayouts = useMemo(() => {
    const map = new Map<
      string,
      {
        allInputs: PortDescriptor[];
        allOutputs: PortDescriptor[];
        inShown: PortDescriptor[];
        inHidden: number;
        outShown: PortDescriptor[];
        outHidden: number;
        wiredIn: Map<string, GraphEdge>;
        wiredOut: Set<string>;
        height: number;
      }
    >();
    for (const n of graph.nodes) {
      const inc = graph.edges.filter((e) => e.to_node === n.id);
      const outEdges = graph.edges.filter((e) => e.from_node === n.id);
      const { inputs, outputs } = socketsForNode(n, catalog, inc);
      const wiredInMap = new Map<string, GraphEdge>();
      for (const e of inc) wiredInMap.set(e.to_arg || "value", e);
      const wiredOutSet = new Set<string>(outEdges.map((e) => e.from_path || ""));
      const { shown: inShown, hidden: inHidden } = visiblePorts(inputs, new Set(wiredInMap.keys()));
      const { shown: outShown, hidden: outHidden } = visiblePorts(outputs, wiredOutSet);
      map.set(n.id, {
        allInputs: inputs,
        allOutputs: outputs,
        inShown,
        inHidden,
        outShown,
        outHidden,
        wiredIn: wiredInMap,
        wiredOut: wiredOutSet,
        height: nodeHeight(inShown.length, outShown.length),
      });
    }
    return map;
  }, [graph.nodes, graph.edges, catalog]);

  async function refreshLibrary(): Promise<void> {
    try {
      const res = (await call(OP.workflow_list, {})) as { workflows?: WorkflowSummary[] };
      setLibrary(res.workflows ?? []);
    } catch {
      // ignore offline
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
      status(`Saved workflow ${res.workflow.id}`);
    } catch (e) {
      status(`Save failed: ${errorText(e)}`, "error");
    }
  }

  async function validateNow(): Promise<void> {
    try {
      const res = (await call(OP.workflow_validate, { graph: graph as unknown as Record<string, unknown> })) as unknown as {
        report: { valid: boolean; errors: string[]; waves: string[][] };
      };
      if (res.report.valid) {
        status(`Valid DAG: ${res.report.waves.length} wave(s), ${graph.nodes.length} nodes, ${graph.edges.length} wires.`);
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
      const res = (await call(OP.workflow_run, { graph: graph as unknown as Record<string, unknown>, wait: true })) as unknown as {
        run: WorkflowRunResult;
      };
      setRunState(res.run);
      if (res.run.state === "done") {
        status(`Done in ${res.run.elapsed_ms} ms (${res.run.nodes_done}/${res.run.nodes_total} nodes, ${res.run.artifacts.length} artifacts).`);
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
      status("Compiled DAG into TachibanaScript Notebook.");
    } catch (e) {
      status(`Compile to script failed: ${errorText(e)}`, "error");
    }
  }

  function fitView(): void {
    if (graph.nodes.length === 0 || !canvasRef.current) return;
    const rect = canvasRef.current.getBoundingClientRect();
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    for (const n of graph.nodes) {
      const h = nodeLayouts.get(n.id)?.height ?? 110;
      minX = Math.min(minX, n.position.x);
      minY = Math.min(minY, n.position.y);
      maxX = Math.max(maxX, n.position.x + NODE_W);
      maxY = Math.max(maxY, n.position.y + h);
    }
    const bw = Math.max(200, maxX - minX + 80);
    const bh = Math.max(200, maxY - minY + 80);
    const nextZoom = Math.max(0.45, Math.min(1.25, Math.min(rect.width / bw, rect.height / bh)));
    setZoom(Number(nextZoom.toFixed(2)));
    setPan({
      x: Math.round(32 - minX * nextZoom),
      y: Math.round(32 - minY * nextZoom),
    });
  }

  function addDescriptorNode(desc: NodeDescriptor): void {
    const n = graph.nodes.length + 1;
    const baseId = desc.op ? desc.op.slice(0, 14) : desc.kind;
    let id = `${baseId}_${n}`;
    while (graph.nodes.some((x) => x.id === id)) {
      id = `${baseId}_${n}_${Math.random().toString(36).slice(2, 5)}`;
    }
    const pos = {
      x: Math.round((110 - pan.x) / zoom + (n % 4) * 42),
      y: Math.round((70 - pan.y) / zoom + (n % 5) * 38),
    };
    const initArgs: Record<string, unknown> = { ...(desc.default_arguments ?? {}) };
    if (desc.inputs.some((p) => p.name === "model" && p.required) && !initArgs.model && modelState.current) {
      initArgs.model = modelState.current;
    }
    const node: GraphNode = {
      id,
      label: desc.title,
      kind: desc.kind,
      op: desc.op ?? null,
      node: desc.kind === "op" || desc.kind === "fanout" ? "local" : null,
      arguments: initArgs,
      position: pos,
    };
    onChangeGraph({ ...graph, nodes: [...graph.nodes, node] });
    setSelectedNodeId(id);
    setSelectedEdgeId(null);
  }

  function duplicateNode(node: GraphNode): void {
    const id = `${node.id}_copy_${graph.nodes.length + 1}`;
    const copy: GraphNode = {
      ...node,
      id,
      label: `${node.label} (copy)`,
      arguments: JSON.parse(JSON.stringify(node.arguments ?? {})) as Record<string, unknown>,
      position: { x: node.position.x + 36, y: node.position.y + 36 },
    };
    onChangeGraph({ ...graph, nodes: [...graph.nodes, copy] });
    setSelectedNodeId(id);
    setSelectedEdgeId(null);
  }

  function updateNode(id: string, patchNode: Partial<GraphNode>): void {
    onChangeGraph({
      ...graph,
      nodes: graph.nodes.map((n) => (n.id === id ? { ...n, ...patchNode } : n)),
    });
  }

  function updateNodeArg(node: GraphNode, path: string, value: unknown): void {
    const nextArgs = setNestedValue(node.arguments ?? {}, path, value);
    updateNode(node.id, { arguments: nextArgs });
    if (rawJsonMode) setArgsDraft(JSON.stringify(nextArgs, null, 2));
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
    setWireDraft(null);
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
    if (wireDraft && !wireDraft.clickMode) {
      setWireDraft(null);
    }
  }

  function onCanvasWheel(e: ReactWheelEvent<HTMLDivElement>): void {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.08 : 0.92;
    setZoom((z) => Math.max(0.4, Math.min(1.85, Number((z * factor).toFixed(2)))));
  }

  function finishWire(toId: string, toArg: string): void {
    if (!wireDraft || wireDraft.fromId === toId) {
      setWireDraft(null);
      return;
    }
    const existing = graph.edges.find((e) => e.to_node === toId && e.to_arg === toArg);
    const id = `e_${Date.now().toString(36)}_${graph.edges.length + 1}`;
    const edge: GraphEdge = {
      id,
      from_node: wireDraft.fromId,
      from_path: wireDraft.fromPath,
      to_node: toId,
      to_arg: toArg,
    };
    const nextEdges = existing ? graph.edges.map((e) => (e.id === existing.id ? edge : e)) : [...graph.edges, edge];
    onChangeGraph({ ...graph, edges: nextEdges });
    setSelectedEdgeId(id);
    setSelectedNodeId(null);
    setWireDraft(null);
    status(`Wired ${edge.from_node}.${edge.from_path || "*"} → ${edge.to_node}.${edge.to_arg}`);
  }

  const flowDescriptors = useMemo(() => catalog.filter((d) => d.kind !== "op"), [catalog]);
  const opGroups = useMemo(() => {
    const names = Array.from(new Set(catalog.filter((d) => d.kind === "op").map((d) => d.group)));
    return names;
  }, [catalog]);

  const filteredOps = useMemo(() => {
    const q = paletteQuery.trim().toLowerCase();
    return catalog.filter((d) => {
      if (d.kind !== "op") return false;
      if (groupFilter !== "all" && d.group !== groupFilter) return false;
      if (!q) return true;
      return (
        d.id.toLowerCase().includes(q) ||
        d.group.toLowerCase().includes(q) ||
        d.summary.toLowerCase().includes(q) ||
        d.inputs.some((p) => p.name.toLowerCase().includes(q)) ||
        d.outputs.some((p) => p.name.toLowerCase().includes(q))
      );
    });
  }, [catalog, paletteQuery, groupFilter]);

  const groupedOps = useMemo(() => {
    const out: { group: string; items: NodeDescriptor[] }[] = [];
    const byGroup = new Map<string, NodeDescriptor[]>();
    for (const d of filteredOps) {
      const list = byGroup.get(d.group) ?? [];
      list.push(d);
      byGroup.set(d.group, list);
    }
    for (const [group, items] of byGroup) out.push({ group, items });
    return out;
  }, [filteredOps]);

  const fromDraftNode = wireDraft ? graph.nodes.find((n) => n.id === wireDraft.fromId) : null;
  const selectedDesc = selectedNode ? descriptorForNode(selectedNode, catalog) : undefined;
  const selectedLayout = selectedNode ? nodeLayouts.get(selectedNode.id) : undefined;

  return (
    <ResizableSplit
      dockId="lab-compositor"
      className="comp-shell"
      defaultLeft={262}
      defaultRight={336}
      minLeft={210}
      maxLeft={420}
      minRight={260}
      maxRight={520}
      leftLabel="Node palette"
      rightLabel="Node inspector"
      left={
      <aside className="comp-palette">
        <div className="comp-palette-head">
          <div className="plat-card-head">
            <span className="plat-title">Nodes</span>
            <span className="plat-badge">{filteredOps.length}</span>
          </div>
          <input
            type="text"
            className="plat-input"
            placeholder="Filter…"
            value={paletteQuery}
            onChange={(e) => setPaletteQuery(e.target.value)}
          />
          <select className="plat-select" value={groupFilter} onChange={(e) => setGroupFilter(e.target.value)} aria-label="Filter by Lab group">
            <option value="all">All Lab groups</option>
            {opGroups.map((g) => (
              <option key={g} value={g}>{g}</option>
            ))}
          </select>
          <div className="comp-flow-grid">
            {flowDescriptors.map((d) => (
              <button
                key={d.id}
                type="button"
                className="comp-pal-btn special"
                data-kind={d.kind}
                title={d.summary}
                onClick={() => addDescriptorNode(d)}
              >
                <span>+ {d.kind}</span>
              </button>
            ))}
          </div>
        </div>
        <div className="comp-palette-list">
          {groupedOps.map(({ group, items }) => (
            <div key={group} className="comp-pal-group">
              <div className="comp-pal-group-name">{group}</div>
              {items.map((d) => (
                <button
                  key={d.id}
                  type="button"
                  className="comp-pal-btn"
                  title={`${d.summary}\nInputs: ${d.inputs.length} · Outputs: ${d.outputs.length} · Role: ${d.role}`}
                  onClick={() => addDescriptorNode(d)}
                >
                  <span className="cut">{d.title}</span>
                  <span className="comp-pal-meta">
                    {d.execution === "job" ? "job " : ""}
                    {d.inputs.length}→{d.outputs.length}
                  </span>
                </button>
              ))}
            </div>
          ))}
          {groupedOps.length === 0 && <div className="plat-sub">No operation matches.</div>}
        </div>
      </aside>
      }
      center={
      <div className="comp-stage-col">
        <div className="comp-toolbar">
          <select className="plat-select" value="" onChange={(e) => void loadById(e.target.value)} aria-label="Load workflow template">
            <option value="">Load workflow…</option>
            {library.map((w) => (
              <option key={w.id} value={w.id}>
                {w.builtin ? "[template] " : ""}{w.name} ({w.nodes}n/{w.edges}e)
              </option>
            ))}
          </select>
          <input
            type="text"
            className="plat-input comp-name-input"
            value={graph.name}
            onChange={(e) => onChangeGraph({ ...graph, name: e.target.value })}
            aria-label="Workflow name"
          />
          <button type="button" className="plat-btn primary" disabled={running} onClick={() => void runGraph()}>
            {running ? "Running…" : "▸ Run"}
          </button>
          <button type="button" className="plat-btn" onClick={() => void validateNow()}>Validate</button>
          <button type="button" className="plat-btn" onClick={() => onChangeGraph(autoLayoutGraph(graph))}>Auto-Layout</button>
          <button type="button" className="plat-btn" onClick={fitView}>Fit</button>
          <div className="comp-zoom-grp">
            <button type="button" className="plat-btn" onClick={() => setZoom((z) => Math.max(0.4, Number((z - 0.1).toFixed(2))))}>−</button>
            <span className="plat-sub">{Math.round(zoom * 100)}%</span>
            <button type="button" className="plat-btn" onClick={() => setZoom((z) => Math.min(1.85, Number((z + 0.1).toFixed(2))))}>+</button>
          </div>
          <button type="button" className="plat-btn" onClick={() => void saveWorkflow()}>Save</button>
          <button type="button" className="plat-btn" onClick={() => void exportToScript()}>→ Notebook</button>
          <button type="button" className="plat-btn" onClick={() => onScheduleWorkflow(graph)}>Schedule</button>
          <button type="button" className="plat-btn" onClick={() => setBundleModal({ mode: "export", text: JSON.stringify(graph, null, 2) })}>
            JSON
          </button>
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
            {/* SVG Typed Wire Layer */}
            <svg className="comp-wires">
              {graph.edges.map((edge) => {
                const fromNode = graph.nodes.find((n) => n.id === edge.from_node);
                const toNode = graph.nodes.find((n) => n.id === edge.to_node);
                if (!fromNode || !toNode) return null;
                const fromLay = nodeLayouts.get(fromNode.id);
                const toLay = nodeLayouts.get(toNode.id);
                const outIdx = Math.max(0, fromLay?.outShown.findIndex((p) => p.name === (edge.from_path || "")) ?? 0);
                const inIdx = Math.max(0, toLay?.inShown.findIndex((p) => p.name === (edge.to_arg || "value")) ?? 0);
                const portType = fromLay?.outShown[outIdx]?.port_type ?? "any";
                const x1 = fromNode.position.x + NODE_W;
                const y1 = socketY(fromNode.position.y, outIdx);
                const x2 = toNode.position.x;
                const y2 = socketY(toNode.position.y, inIdx);
                const d = bezierPath(x1, y1, x2, y2);
                const active = runState?.node_results[edge.from_node]?.status === "done";
                const mx = (x1 + x2) / 2;
                const my = (y1 + y2) / 2 - 7;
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
                    <path
                      className={`comp-wire${selectedEdgeId === edge.id ? " selected" : ""}${active ? " active" : ""}`}
                      data-ptype={portType}
                      d={d}
                    />
                    <text x={mx} y={my} textAnchor="middle" className="comp-wire-label">
                      {wireTag}
                    </text>
                  </g>
                );
              })}
              {wireDraft && fromDraftNode && (
                <path
                  className="comp-wire draft"
                  d={bezierPath(fromDraftNode.position.x + NODE_W, wireDraft.fromY, wireDraft.curX, wireDraft.curY)}
                />
              )}
            </svg>

            {/* Typed Multi-Socket Nodes */}
            {graph.nodes.map((node) => {
              const nr = runState?.node_results[node.id];
              const lay = nodeLayouts.get(node.id);
              const inShown = lay?.inShown ?? [];
              const outShown = lay?.outShown ?? [];
              const rowCount = Math.max(1, inShown.length, outShown.length);
              const wave = waveOf.get(node.id);
              return (
                <div
                  key={node.id}
                  className={`comp-node${selectedNodeId === node.id ? " selected" : ""}`}
                  data-kind={node.kind}
                  data-status={nr?.status ?? "idle"}
                  style={vars({ "--x": `${node.position.x}px`, "--y": `${node.position.y}px` })}
                  onMouseDown={(ev) => {
                    ev.stopPropagation();
                    setSelectedNodeId(node.id);
                    setSelectedEdgeId(null);
                    setDragNode({ id: node.id, startX: ev.clientX, startY: ev.clientY, origX: node.position.x, origY: node.position.y });
                  }}
                >
                  <div className="comp-node-head">
                    <span className="cut">{node.label || node.id}</span>
                    <span className="comp-node-kind" data-kind={node.kind}>
                      {node.kind}
                    </span>
                  </div>
                  <div className="comp-node-meta">
                    <span className="cut">{node.op ? `@${node.op}` : node.kind === "transform" ? `mode:${String(node.arguments?.mode ?? "merge")}` : node.id}</span>
                    <span>
                      {wave !== undefined ? `W${wave + 1}` : ""}
                      {node.node && node.node !== "local" ? ` · ${node.node}` : ""}
                    </span>
                  </div>

                  {/* Typed Input / Output Socket Rows */}
                  <div className="comp-ports">
                    {Array.from({ length: rowCount }, (_, i) => {
                      const inp = inShown[i];
                      const outp = outShown[i];
                      const inpWired = inp ? lay?.wiredIn.has(inp.name) : false;
                      const outWired = outp ? lay?.wiredOut.has(outp.name) : false;
                      return (
                        <div key={i} className="comp-port-row">
                          <div className="comp-port-side in">
                            {inp && (
                              <>
                                <button
                                  type="button"
                                  className={`comp-socket in${inpWired ? " wired" : ""}${wireDraft ? " target" : ""}`}
                                  data-ptype={inp.port_type}
                                  aria-label={`Input ${inp.label} (${inp.port_type})`}
                                  title={`${inp.name} (${inp.port_type})${inp.required ? " *required" : ""}\n${inp.description ?? ""}`}
                                  onMouseDown={(ev) => ev.stopPropagation()}
                                  onMouseUp={(ev) => {
                                    ev.stopPropagation();
                                    finishWire(node.id, inp.name);
                                  }}
                                  onClick={(ev) => {
                                    ev.stopPropagation();
                                    if (wireDraft) finishWire(node.id, inp.name);
                                  }}
                                />
                                <span className={`comp-port-lbl${inp.required ? " req" : ""}`} title={inp.description}>
                                  {inp.label}
                                  {inp.required ? "*" : ""}
                                </span>
                              </>
                            )}
                          </div>
                          <div className="comp-port-side out">
                            {outp && (
                              <>
                                <span className="comp-port-lbl" title={outp.description}>{outp.label}</span>
                                <button
                                  type="button"
                                  className={`comp-socket out${outWired ? " wired" : ""}`}
                                  data-ptype={outp.port_type}
                                  aria-label={`Output ${outp.label} (${outp.port_type})`}
                                  title={`Drag or click to wire ${outp.name || "result"} (${outp.port_type})\n${outp.description ?? ""}`}
                                  onMouseDown={(ev) => {
                                    ev.stopPropagation();
                                    const w = clientToWorld(ev.clientX, ev.clientY);
                                    setWireDraft({
                                      fromId: node.id,
                                      fromPath: outp.name,
                                      fromY: socketY(node.position.y, i),
                                      curX: w.x,
                                      curY: w.y,
                                    });
                                  }}
                                  onClick={(ev) => {
                                    ev.stopPropagation();
                                    setWireDraft({
                                      fromId: node.id,
                                      fromPath: outp.name,
                                      fromY: socketY(node.position.y, i),
                                      curX: node.position.x + NODE_W + 40,
                                      curY: socketY(node.position.y, i),
                                      clickMode: true,
                                    });
                                  }}
                                />
                              </>
                            )}
                          </div>
                        </div>
                      );
                    })}
                  </div>

                  <div className="comp-node-foot">
                    <span>
                      {(lay?.inHidden ?? 0) > 0 ? `+${lay?.inHidden} args` : nr ? nr.status : "ready"}
                    </span>
                    <span>{nr ? `${nr.duration_ms}ms` : ""}</span>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>
      }
      right={
      <aside className="comp-inspector">
        {selectedNode ? (
          <>
            <div className="plat-card-head">
              <span className="plat-title cut">{selectedNode.label || selectedNode.id}</span>
              <div className="plat-actions">
                <button type="button" className="plat-btn" onClick={() => duplicateNode(selectedNode)}>Dup</button>
                <button type="button" className="plat-btn danger" onClick={() => deleteNode(selectedNode.id)}>Del</button>
              </div>
            </div>
            {selectedDesc && (
              <div className="comp-desc-box">
                <div className="comp-desc-badges">
                  <span className="plat-badge">{selectedDesc.group}</span>
                  <span className="plat-badge">{selectedDesc.execution}</span>
                  <span className="plat-badge">{selectedDesc.role}</span>
                </div>
                <div className="plat-sub">{selectedDesc.summary}</div>
                {selectedNode.kind === "op" && selectedNode.op && onOpenInForm && (
                  <button
                    type="button"
                    className="plat-btn"
                    onClick={() => onOpenInForm(selectedNode.op!, selectedNode.arguments ?? {})}
                  >
                    Open in Lab Form
                  </button>
                )}
              </div>
            )}

            <label className="login-field">
              <span>Label</span>
              <input className="plat-input" value={selectedNode.label} onChange={(e) => updateNode(selectedNode.id, { label: e.target.value })} />
            </label>

            {(selectedNode.kind === "op" || selectedNode.kind === "fanout") && (
              <>
                <label className="login-field">
                  <span>Operation</span>
                  <select
                    className="plat-select"
                    value={selectedNode.op ?? ""}
                    onChange={(e) => {
                      const nextOp = e.target.value;
                      const d = catalog.find((x) => x.kind === "op" && x.op === nextOp);
                      updateNode(selectedNode.id, {
                        op: nextOp,
                        label: selectedNode.kind === "op" ? nextOp : selectedNode.label,
                        arguments: selectedNode.kind === "op" ? { ...(d?.default_arguments ?? {}) } : selectedNode.arguments,
                      });
                    }}
                  >
                    {catalog
                      .filter((d) => d.kind === "op")
                      .map((d) => (
                        <option key={d.id} value={d.op ?? d.id}>
                          {d.id} ({d.group})
                        </option>
                      ))}
                  </select>
                </label>
                <label className="login-field">
                  <span>Cluster Target (`local`, `auto`, or peer)</span>
                  <input className="plat-input" value={selectedNode.node ?? "local"} onChange={(e) => updateNode(selectedNode.id, { node: e.target.value })} />
                </label>
              </>
            )}

            {/* Input Node Parameter Builder */}
            {selectedNode.kind === "input" && (
              <div className="plat-card">
                <div className="plat-card-head">
                  <strong>Input Parameters</strong>
                </div>
                {Object.entries(selectedNode.arguments ?? {}).map(([k, v]) => (
                  <div key={k} className="comp-kv-row">
                    <span className="mono">{k}</span>
                    {k === "model" && modelState.list.length > 0 ? (
                      <select
                        className="plat-select"
                        value={String(v ?? "")}
                        onChange={(e) => updateNodeArg(selectedNode, k, e.target.value)}
                      >
                        {modelState.list.map((m) => (
                          <option key={m.id} value={m.id}>{m.id}</option>
                        ))}
                      </select>
                    ) : (
                      <input
                        className="plat-input"
                        value={typeof v === "string" ? v : JSON.stringify(v)}
                        onChange={(e) => {
                          const raw = e.target.value;
                          let next: unknown = raw;
                          if (raw.startsWith("[") || raw.startsWith("{")) {
                            try {
                              next = JSON.parse(raw);
                            } catch {
                              next = raw;
                            }
                          }
                          updateNodeArg(selectedNode, k, next);
                        }}
                      />
                    )}
                    <button type="button" className="plat-btn danger" onClick={() => updateNodeArg(selectedNode, k, undefined)}>×</button>
                  </div>
                ))}
                <div className="comp-kv-add">
                  <input
                    className="plat-input"
                    placeholder="New key (e.g. prompt, texts)…"
                    value={newParamKey}
                    onChange={(e) => setNewParamKey(e.target.value)}
                  />
                  <button
                    type="button"
                    className="plat-btn"
                    onClick={() => {
                      const k = newParamKey.trim();
                      if (!k) return;
                      updateNodeArg(selectedNode, k, "");
                      setNewParamKey("");
                    }}
                  >
                    + Add
                  </button>
                </div>
              </div>
            )}

            {/* Schema-Driven Arguments vs Raw JSON Toggle */}
            {selectedNode.kind !== "input" && (
              <div className="plat-card">
                <div className="plat-card-head">
                  <strong>Arguments</strong>
                  <button type="button" className="plat-btn" onClick={() => setRawJsonMode((v) => !v)}>
                    {rawJsonMode ? "Typed Form" : "Raw JSON"}
                  </button>
                </div>
                {rawJsonMode ? (
                  <>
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
                    {argsErr && <div className="login-error">{argsErr}</div>}
                  </>
                ) : (
                  <div className="comp-schema-fields">
                    {(selectedLayout?.allInputs ?? []).map((p) => {
                      const wiredEdge = selectedLayout?.wiredIn.get(p.name);
                      const curVal = getNestedValue(selectedNode.arguments ?? {}, p.name);
                      return (
                        <div key={p.name} className="comp-field">
                          <div className="comp-field-head">
                            <span className="mono">
                              {p.name}
                              {p.required ? "*" : ""}
                            </span>
                            <span className="comp-type-pill" data-ptype={p.port_type}>{p.port_type}</span>
                          </div>
                          {wiredEdge ? (
                            <div className="comp-wired-pill">
                              ← {wiredEdge.from_node}.{wiredEdge.from_path || "*"}
                              <button type="button" className="plat-btn danger" onClick={() => deleteEdge(wiredEdge.id)}>×</button>
                            </div>
                          ) : p.name === "source" && selectedNode.kind === "script" ? (
                            <textarea
                              className="plat-textarea"
                              spellCheck={false}
                              value={String(curVal ?? "")}
                              onChange={(e) => updateNodeArg(selectedNode, p.name, e.target.value)}
                            />
                          ) : p.enum_values && p.enum_values.length > 0 ? (
                            <select
                              className="plat-select"
                              value={String(curVal ?? p.default ?? "")}
                              onChange={(e) => updateNodeArg(selectedNode, p.name, e.target.value)}
                            >
                              <option value="">(unset)</option>
                              {p.enum_values.map((v) => (
                                <option key={v} value={v}>{v}</option>
                              ))}
                            </select>
                          ) : p.port_type === "model" && modelState.list.length > 0 ? (
                            <select
                              className="plat-select"
                              value={String(curVal ?? "")}
                              onChange={(e) => updateNodeArg(selectedNode, p.name, e.target.value || undefined)}
                            >
                              <option value="">(select model or wire)</option>
                              {modelState.list.map((m) => (
                                <option key={m.id} value={m.id}>{m.id}</option>
                              ))}
                            </select>
                          ) : p.port_type === "boolean" ? (
                            <label className="comp-check">
                              <input
                                type="checkbox"
                                checked={Boolean(curVal ?? p.default ?? false)}
                                onChange={(e) => updateNodeArg(selectedNode, p.name, e.target.checked)}
                              />
                              <span>{Boolean(curVal ?? p.default ?? false) ? "true" : "false"}</span>
                            </label>
                          ) : p.port_type === "number" ? (
                            <input
                              type="number"
                              className="plat-input"
                              value={curVal === undefined || curVal === null ? "" : String(curVal)}
                              placeholder={p.default !== undefined ? String(p.default) : ""}
                              onChange={(e) => updateNodeArg(selectedNode, p.name, e.target.value === "" ? undefined : Number(e.target.value))}
                            />
                          ) : p.port_type === "object" || p.port_type === "array" ? (
                            <input
                              className="plat-input"
                              placeholder={p.port_type === "array" ? "[...]" : "{...}"}
                              value={curVal === undefined ? "" : JSON.stringify(curVal)}
                              onChange={(e) => {
                                const raw = e.target.value.trim();
                                if (!raw) return updateNodeArg(selectedNode, p.name, undefined);
                                try {
                                  updateNodeArg(selectedNode, p.name, JSON.parse(raw));
                                } catch {
                                  // keep typing until valid JSON
                                }
                              }}
                            />
                          ) : (
                            <input
                              className="plat-input"
                              value={curVal === undefined || curVal === null ? "" : String(curVal)}
                              placeholder={p.description?.slice(0, 48) ?? ""}
                              onChange={(e) => updateNodeArg(selectedNode, p.name, e.target.value === "" ? undefined : e.target.value)}
                            />
                          )}
                          {p.description && <div className="comp-field-help">{p.description}</div>}
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            )}

            {/* Output Ports Descriptor Reference */}
            <div className="plat-card">
              <div className="plat-card-head">
                <strong>Outputs</strong>
                <span className="plat-badge">{selectedLayout?.allOutputs.length ?? 0}</span>
              </div>
              <div className="comp-out-list">
                {(selectedLayout?.allOutputs ?? []).map((o) => (
                  <div key={o.name || "_root"} className="comp-out-item" title={o.description}>
                    <span className="mono">{o.name || "(root)"}</span>
                    <span className="comp-type-pill" data-ptype={o.port_type}>{o.port_type}</span>
                  </div>
                ))}
              </div>
            </div>

            {/* Live Run Output */}
            {(() => {
              const nr = runState?.node_results[selectedNode.id];
              if (!nr) return null;
              return (
                <div className="plat-card">
                  <div className="plat-card-head">
                    <span>Output ({nr.duration_ms}ms)</span>
                    <span className={`plat-badge ${nr.status}`}>{nr.status}</span>
                  </div>
                  <div className="plat-actions">
                    {selectedNode.op === OP.trace_flow && (
                      <button type="button" className="plat-btn primary" onClick={openExplore}>
                        Open in Observatory
                      </button>
                    )}
                    {onInspectResult && nr.output !== undefined && (
                      <button
                        type="button"
                        className="plat-btn"
                        onClick={() => onInspectResult(selectedNode.op ?? selectedNode.kind, nr.output)}
                      >
                        View in Lab Result
                      </button>
                    )}
                  </div>
                  {nr.artifact_uri && <div className="plat-sub mono">{nr.artifact_uri}</div>}
                  <pre className="plat-pre">{JSON.stringify(nr.error ?? nr.output ?? {}, null, 2)}</pre>
                </div>
              );
            })()}
          </>
        ) : selectedEdge ? (
          (() => {
            const upLay = nodeLayouts.get(selectedEdge.from_node);
            const dnLay = nodeLayouts.get(selectedEdge.to_node);
            return (
              <>
                <div className="plat-card-head">
                  <span className="plat-title">Wire Mapping</span>
                  <button type="button" className="plat-btn danger" onClick={() => deleteEdge(selectedEdge.id)}>Unwire</button>
                </div>
                <div className="plat-sub mono">
                  {selectedEdge.from_node} → {selectedEdge.to_node}
                </div>
                <label className="login-field">
                  <span>Source Output Port</span>
                  <select
                    className="plat-select"
                    value={selectedEdge.from_path}
                    onChange={(e) => updateEdge(selectedEdge.id, { from_path: e.target.value })}
                  >
                    {(upLay?.allOutputs ?? [{ name: "", label: "result", port_type: "any" }]).map((p) => (
                      <option key={p.name || "_root"} value={p.name}>
                        {p.name || "(root result)"} [{p.port_type}]
                      </option>
                    ))}
                  </select>
                </label>
                <label className="login-field">
                  <span>Custom Output Path (dot-path / JSON pointer)</span>
                  <input
                    className="plat-input"
                    value={selectedEdge.from_path}
                    onChange={(e) => updateEdge(selectedEdge.id, { from_path: e.target.value })}
                  />
                </label>
                <label className="login-field">
                  <span>Target Input Port</span>
                  <select
                    className="plat-select"
                    value={selectedEdge.to_arg}
                    onChange={(e) => updateEdge(selectedEdge.id, { to_arg: e.target.value })}
                  >
                    {(dnLay?.allInputs ?? [{ name: "value", label: "value", port_type: "any" }]).map((p) => (
                      <option key={p.name} value={p.name}>
                        {p.name} [{p.port_type}]{p.required ? " *" : ""}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="login-field">
                  <span>Custom Target Argument</span>
                  <input
                    className="plat-input"
                    value={selectedEdge.to_arg}
                    onChange={(e) => updateEdge(selectedEdge.id, { to_arg: e.target.value })}
                  />
                </label>
              </>
            );
          })()
        ) : (
          <>
            <div className="plat-title">Workflow</div>
            <div className="plat-sub">
              Drag sockets to wire outputs to inputs, or click an output socket then an input socket.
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

        {/* Inline JSON Bundle Import/Export */}
        {bundleModal && (
          <div className="plat-card">
            <div className="plat-card-head">
              <strong>Workflow JSON</strong>
              <button type="button" className="plat-btn" onClick={() => setBundleModal(null)}>Close</button>
            </div>
            <CodeEditor
              language="json"
              ariaLabel="Workflow JSON"
              minRows={10}
              value={bundleModal.text}
              onChange={(next) => setBundleModal({ ...bundleModal, text: next })}
            />
            <div className="plat-actions">
              <button
                type="button"
                className="plat-btn"
                onClick={() => {
                  void navigator.clipboard?.writeText(bundleModal.text).catch(() => undefined);
                  status("Copied WorkflowGraph JSON to clipboard.");
                }}
              >
                Copy
              </button>
              <button
                type="button"
                className="plat-btn primary"
                onClick={() => {
                  try {
                    const parsed = JSON.parse(bundleModal.text) as WorkflowGraph;
                    if (!Array.isArray(parsed.nodes) || !Array.isArray(parsed.edges)) {
                      throw new Error("missing nodes/edges arrays");
                    }
                    onChangeGraph(parsed);
                    setSelectedNodeId(parsed.nodes[0]?.id ?? null);
                    setSelectedEdgeId(null);
                    setBundleModal(null);
                    status(`Imported workflow ${parsed.name || parsed.id}`);
                  } catch (e) {
                    status(`Invalid JSON: ${errorText(e)}`, "error");
                  }
                }}
              >
                Apply JSON
              </button>
            </div>
          </div>
        )}
      </aside>
      }
    />
  );
}
