// Visual DAG Workflow Compositor reconciled with the Lab 128-op registry.
// Orchestrates NodePalette, lazy-loaded React Flow (`FlowCanvas`), Undo/Redo history,
// Kahn-wave auto-layout, toolbar actions, and NodeInspector inside ResizableSplit.

import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { call } from "../bus/client";
import { errorText } from "../bus/errors";
import { ErrorBoundary } from "../components/ui/ErrorBoundary";
import { ResizableSplit } from "../components/ui/ResizableSplit";
import { OP } from "../gen/ids";
import { models } from "../store/models";
import { status, useStore } from "../store/store";
import { tables } from "../store/tables";
import { loadNodeCatalog, socketsForNode } from "./catalog";
import type { GraphEdge, GraphNode, GraphNodeKind, NodeDescriptor, WorkflowGraph } from "./catalog";
import type { NodeLayoutInfo } from "./FlowCanvas";
import { autoLayoutGraph, computeWaves, MAX_HISTORY, visiblePorts } from "./compositor/graphUtils";
import type { WorkflowRunResult, WorkflowSummary } from "./compositor/graphUtils";
import { NodeInspector } from "./compositor/NodeInspector";
import { NodePalette } from "./compositor/NodePalette";

export type { GraphEdge, GraphNode, GraphNodeKind, WorkflowGraph };

const LazyFlowCanvas = lazy(() => import("./FlowCanvas"));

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
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(graph.nodes[0]?.id ?? null);
  const [selectedEdgeId, setSelectedEdgeId] = useState<string | null>(null);
  const [snapToGrid, setSnapToGrid] = useState(true);
  const [fitNonce, setFitNonce] = useState(0);
  const [past, setPast] = useState<WorkflowGraph[]>([]);
  const [future, setFuture] = useState<WorkflowGraph[]>([]);
  const [running, setRunning] = useState(false);
  const [runState, setRunState] = useState<WorkflowRunResult | null>(null);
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
      left={<NodePalette catalog={catalog} onAddNode={addDescriptorNode} />}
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
            <button type="button" className="plat-btn" onClick={() => setFitNonce((n) => n + 1)}>Fit</button>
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
        <NodeInspector
          graph={graph}
          catalog={catalog}
          modelList={modelState.list}
          nodeLayouts={nodeLayouts}
          selectedNode={selectedNode}
          selectedEdge={selectedEdge}
          runState={runState}
          bundleModal={bundleModal}
          onChangeGraph={onChangeGraph}
          onUpdateNode={updateNode}
          onDuplicateNode={duplicateNode}
          onDeleteNode={(id) => deleteNodes([id])}
          onUpdateEdge={updateEdge}
          onDeleteEdge={(id) => deleteEdges([id])}
          onSelectNode={setSelectedNodeId}
          onSelectEdge={setSelectedEdgeId}
          onSetBundleModal={setBundleModal}
          onOpenInForm={onOpenInForm}
          onInspectResult={onInspectResult}
        />
      }
    />
  );
}
