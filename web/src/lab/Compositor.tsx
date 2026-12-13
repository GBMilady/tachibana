// Visual DAG Workflow Compositor reconciled with the Lab 128-op registry.
// Powered by lazy-loaded React Flow (`@xyflow/react`) with typed port sockets, MiniMap,
// snap-to-grid, box-select, undo/redo history, Kahn-wave auto-layout, schema-driven
// argument editing, live execution telemetry, and 1-click handoff to Form/Notebook/Schedules.

import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { openExplore } from "../actions/effects";
import { call } from "../bus/client";
import { errorText } from "../bus/errors";
import { CodeEditor } from "../components/ui/CodeEditor";
import { ErrorBoundary } from "../components/ui/ErrorBoundary";
import { ResizableSplit } from "../components/ui/ResizableSplit";
import { OP } from "../gen/ids";
import { models } from "../store/models";
import { status, useStore } from "../store/store";
import { tables } from "../store/tables";
import { descriptorForNode, loadNodeCatalog, socketsForNode } from "./catalog";
import type { GraphEdge, GraphNode, GraphNodeKind, NodeDescriptor, PortDescriptor, WorkflowGraph } from "./catalog";
import type { FlowNodeResult, NodeLayoutInfo } from "./FlowCanvas";

export type { GraphEdge, GraphNode, GraphNodeKind, WorkflowGraph };

const LazyFlowCanvas = lazy(() => import("./FlowCanvas"));

type NodeResult = FlowNodeResult;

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
const MAX_VISIBLE_PORTS = 7;
const MAX_HISTORY = 40;

function visiblePorts(ports: PortDescriptor[], wiredNames: Set<string>): { shown: PortDescriptor[]; hidden: number } {
  if (ports.length <= MAX_VISIBLE_PORTS) return { shown: ports, hidden: 0 };
  const priority = ports.filter((p) => p.required || wiredNames.has(p.name));
  const rest = ports.filter((p) => !p.required && !wiredNames.has(p.name));
  const combined = [...priority, ...rest];
  const shown = combined.slice(0, MAX_VISIBLE_PORTS);
  return { shown, hidden: combined.length - shown.length };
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
  const [snapToGrid, setSnapToGrid] = useState(true);
  const [fitNonce, setFitNonce] = useState(0);
  const [past, setPast] = useState<WorkflowGraph[]>([]);
  const [future, setFuture] = useState<WorkflowGraph[]>([]);
  const [running, setRunning] = useState(false);
  const [runState, setRunState] = useState<WorkflowRunResult | null>(null);
  const [rawJsonMode, setRawJsonMode] = useState(false);
  const [argsDraft, setArgsDraft] = useState("");
  const [argsErr, setArgsErr] = useState("");
  const [newParamKey, setNewParamKey] = useState("");
  const [bundleModal, setBundleModal] = useState<{ mode: "export" | "import"; text: string } | null>(null);

  const graphRef = useRef(graph);
  graphRef.current = graph;

  const commitGraph = useCallback(
    (next: WorkflowGraph) => {
      setPast((p) => [...p.slice(-(MAX_HISTORY - 1)), graphRef.current]);
      setFuture([]);
      onChangeGraph(next);
    },
    [onChangeGraph],
  );

  const undo = useCallback(() => {
    setPast((p) => {
      if (p.length === 0) return p;
      const prev = p[p.length - 1]!;
      setFuture((f) => [...f.slice(-(MAX_HISTORY - 1)), graphRef.current]);
      onChangeGraph(prev);
      return p.slice(0, -1);
    });
  }, [onChangeGraph]);

  const redo = useCallback(() => {
    setFuture((f) => {
      if (f.length === 0) return f;
      const next = f[f.length - 1]!;
      setPast((p) => [...p.slice(-(MAX_HISTORY - 1)), graphRef.current]);
      onChangeGraph(next);
      return f.slice(0, -1);
    });
  }, [onChangeGraph]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (!(e.metaKey || e.ctrlKey) || e.altKey) return;
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || (e.target as HTMLElement | null)?.isContentEditable) return;
      if (e.key.toLowerCase() === "z") {
        e.preventDefault();
        if (e.shiftKey) redo();
        else undo();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [undo, redo]);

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
    const map = new Map<string, NodeLayoutInfo>();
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
      commitGraph(res.workflow);
      setSelectedNodeId(res.workflow.nodes[0]?.id ?? null);
      setSelectedEdgeId(null);
      setRunState(null);
      setFitNonce((n) => n + 1);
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
    setFitNonce((n) => n + 1);
  }

  function addDescriptorNode(desc: NodeDescriptor): void {
    const n = graph.nodes.length + 1;
    const baseId = desc.op ? desc.op.slice(0, 14) : desc.kind;
    let id = `${baseId}_${n}`;
    while (graph.nodes.some((x) => x.id === id)) {
      id = `${baseId}_${n}_${Math.random().toString(36).slice(2, 5)}`;
    }
    const maxX = graph.nodes.reduce((acc, item) => Math.max(acc, item.position.x), 0);
    const pos = {
      x: graph.nodes.length === 0 ? 48 : Math.round((maxX + 64) / 16) * 16,
      y: Math.round((64 + ((n - 1) % 4) * 72) / 16) * 16,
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
    commitGraph({ ...graph, nodes: [...graph.nodes, node] });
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
      position: { x: node.position.x + 32, y: node.position.y + 32 },
    };
    commitGraph({ ...graph, nodes: [...graph.nodes, copy] });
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
    deleteNodes([id]);
  }

  const deleteNodes = useCallback(
    (ids: string[]) => {
      const dead = new Set(ids);
      const cur = graphRef.current;
      commitGraph({
        ...cur,
        nodes: cur.nodes.filter((n) => !dead.has(n.id)),
        edges: cur.edges.filter((e) => !dead.has(e.from_node) && !dead.has(e.to_node)),
      });
      setSelectedNodeId((sel) => (sel && dead.has(sel) ? null : sel));
    },
    [commitGraph],
  );

  function updateEdge(id: string, patchEdge: Partial<GraphEdge>): void {
    commitGraph({
      ...graph,
      edges: graph.edges.map((e) => (e.id === id ? { ...e, ...patchEdge } : e)),
    });
  }

  function deleteEdge(id: string): void {
    deleteEdges([id]);
  }

  const deleteEdges = useCallback(
    (ids: string[]) => {
      const dead = new Set(ids);
      const cur = graphRef.current;
      commitGraph({ ...cur, edges: cur.edges.filter((e) => !dead.has(e.id)) });
      setSelectedEdgeId((sel) => (sel && dead.has(sel) ? null : sel));
    },
    [commitGraph],
  );

  const handleMoveNodes = useCallback(
    (positions: Record<string, { x: number; y: number }>) => {
      const cur = graphRef.current;
      let changed = false;
      const nextNodes = cur.nodes.map((n) => {
        const nextPos = positions[n.id];
        if (!nextPos) return n;
        if (nextPos.x !== n.position.x || nextPos.y !== n.position.y) changed = true;
        return { ...n, position: nextPos };
      });
      if (changed) commitGraph({ ...cur, nodes: nextNodes });
    },
    [commitGraph],
  );

  const handleWire = useCallback(
    (fromNode: string, fromPath: string, toNode: string, toArg: string) => {
      if (fromNode === toNode) return;
      const cur = graphRef.current;
      const existing = cur.edges.find((e) => e.to_node === toNode && e.to_arg === toArg);
      const id = `e_${Date.now().toString(36)}_${cur.edges.length + 1}`;
      const edge: GraphEdge = {
        id,
        from_node: fromNode,
        from_path: fromPath,
        to_node: toNode,
        to_arg: toArg,
      };
      const nextEdges = existing ? cur.edges.map((e) => (e.id === existing.id ? edge : e)) : [...cur.edges, edge];
      commitGraph({ ...cur, edges: nextEdges });
      setSelectedEdgeId(id);
      setSelectedNodeId(null);
      status(`Wired ${edge.from_node}.${edge.from_path || "*"} → ${edge.to_node}.${edge.to_arg}`);
    },
    [commitGraph],
  );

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
          <button
            type="button"
            className="plat-btn"
            onClick={() => {
              commitGraph(autoLayoutGraph(graph));
              setFitNonce((n) => n + 1);
            }}
          >
            Auto-Layout
          </button>
          <button type="button" className="plat-btn" onClick={fitView}>Fit</button>
          <button
            type="button"
            className={`plat-btn${snapToGrid ? " active" : ""}`}
            aria-pressed={snapToGrid}
            title="Toggle 16px snap-to-grid"
            onClick={() => setSnapToGrid((s) => !s)}
          >
            Snap
          </button>
          <div className="comp-zoom-grp">
            <button type="button" className="plat-btn" disabled={past.length === 0} title="Undo (Cmd+Z)" onClick={undo}>↶</button>
            <button type="button" className="plat-btn" disabled={future.length === 0} title="Redo (Cmd+Shift+Z)" onClick={redo}>↷</button>
          </div>
          <button type="button" className="plat-btn" onClick={() => void saveWorkflow()}>Save</button>
          <button type="button" className="plat-btn" onClick={() => void exportToScript()}>→ Notebook</button>
          <button type="button" className="plat-btn" onClick={() => onScheduleWorkflow(graph)}>Schedule</button>
          <button type="button" className="plat-btn" onClick={() => setBundleModal({ mode: "export", text: JSON.stringify(graph, null, 2) })}>
            JSON
          </button>
        </div>

        <div className="comp-canvas comp-canvas-rf">
          <ErrorBoundary label="DAG Compositor Canvas" resetKey={graph.id}>
            <Suspense fallback={<div className="plat-sub comp-rf-loading">Loading React Flow DAG canvas…</div>}>
              <LazyFlowCanvas
                graph={graph}
                nodeLayouts={nodeLayouts}
                waveOf={waveOf}
                nodeResults={runState?.node_results}
                running={running}
                snapToGrid={snapToGrid}
                selectedNodeId={selectedNodeId}
                selectedEdgeId={selectedEdgeId}
                fitNonce={fitNonce}
                onSelectNode={setSelectedNodeId}
                onSelectEdge={setSelectedEdgeId}
                onMoveNodes={handleMoveNodes}
                onWire={handleWire}
                onDeleteNodes={deleteNodes}
                onDeleteEdges={deleteEdges}
              />
            </Suspense>
          </ErrorBoundary>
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
