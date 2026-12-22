// Visual DAG Workflow Compositor reconciled with the Lab typed operation registry.
// Orchestrates NodePalette, lazy-loaded React Flow (`FlowCanvas`), Undo/Redo history,
// Dagre LR/TB auto-layout, toolbar actions, and NodeInspector inside ResizableSplit.

import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { ReactNode } from "react";
import { call } from "../bus/client";
import { errorText } from "../bus/errors";
import { listen } from "../bus/events";
import { ErrorBoundary } from "../components/ui/ErrorBoundary";
import { ResizableSplit } from "../components/ui/ResizableSplit";
import { ScrollCue } from "../components/ui/ScrollCue";
import { OP } from "../gen/ids";
import { setLabSubmodeRunner } from "../store/lab";
import { activeModelId, models } from "../store/models";
import { status, useStore } from "../store/store";
import { tables } from "../store/tables";
import { TOPIC, topicId } from "../types/events";
import { loadNodeCatalog, socketsForNode } from "./catalog";
import type { GraphEdge, GraphNode, GraphNodeKind, NodeDescriptor, WorkflowGraph } from "./catalog";
import type { FlowNodeResult, NodeLayoutInfo } from "./FlowCanvas";
import { computeWaves, MAX_HISTORY, visiblePorts } from "./compositor/graphUtils";
import type { WorkflowRunResult, WorkflowSummary } from "./compositor/graphUtils";
import { NodeInspector } from "./compositor/NodeInspector";
import { NodePalette } from "./compositor/NodePalette";
import { autoLayoutGraph } from "./dagLayout";

interface LiveLogLine {
  id: number;
  at: string;
  kind: string;
  text: string;
}

export type { GraphEdge, GraphNode, GraphNodeKind, WorkflowGraph };

const LazyFlowCanvas = lazy(() => import("./FlowCanvas"));

export function Compositor({
  graph,
  onChangeGraph,
  onMarkSaved,
  onOpenInTab,
  onOpenScript,
  onScheduleWorkflow,
  onOpenInForm,
  onInspectResult,
  tabBar,
}: {
  graph: WorkflowGraph;
  onChangeGraph: (next: WorkflowGraph) => void;
  onMarkSaved?: (saved: WorkflowGraph) => void;
  onOpenInTab?: (wf: WorkflowGraph, markClean?: boolean) => void;
  onOpenScript: (source: string) => void;
  onScheduleWorkflow: (wf: WorkflowGraph) => void;
  onOpenInForm?: (op: string, args: Record<string, unknown>) => void;
  onInspectResult?: (op: string, raw: unknown) => void;
  tabBar?: ReactNode;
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
  const [cancelling, setCancelling] = useState(false);
  const [activeRunId, setActiveRunId] = useState<string | null>(null);
  const [waveProgress, setWaveProgress] = useState<{ current: number; total: number } | null>(null);
  const [liveLogs, setLiveLogs] = useState<LiveLogLine[]>([]);
  const [showLiveLogs, setShowLiveLogs] = useState(false);
  const [runState, setRunState] = useState<WorkflowRunResult | null>(null);
  const [bundleModal, setBundleModal] = useState<{ mode: "export" | "import"; text: string } | null>(null);

  // Where the canvas has no room for both side panels one is open at a time: the palette, until
  // something on the canvas is picked, and the inspector while it is.
  const [side, setSide] = useState<{ rest: "left" | "none" | null; inspect: boolean }>({ rest: null, inspect: false });
  const inspect = useCallback((on: boolean) => setSide((s) => (s.inspect === on ? s : { ...s, inspect: on })), []);
  const pickNode = useCallback(
    (id: string | null) => {
      setSelectedNodeId(id);
      if (id !== null) inspect(true);
    },
    [inspect],
  );
  const pickEdge = useCallback(
    (id: string | null) => {
      setSelectedEdgeId(id);
      if (id !== null) inspect(true);
    },
    [inspect],
  );

  const nonePicked = selectedNodeId === null && selectedEdgeId === null;
  useEffect(() => {
    if (nonePicked) inspect(false);
  }, [nonePicked, inspect]);

  const activeRunIdRef = useRef<string | null>(null);
  const logSeqRef = useRef(0);
  const graphRef = useRef(graph);
  graphRef.current = graph;
  const runGraphRef = useRef<() => void>(() => undefined);
  const cancelRunRef = useRef<() => void>(() => undefined);

  const appendLog = useCallback((kind: string, text: string) => {
    logSeqRef.current += 1;
    const at = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
    setLiveLogs((prev) => [...prev.slice(-79), { id: logSeqRef.current, at, kind, text }]);
  }, []);

  const finalizeRun = useCallback(
    async (runId: string) => {
      try {
        const res = (await call(OP.workflow_status, { run_id: runId })) as unknown as {
          run: WorkflowRunResult;
        };
        setRunState(res.run);
        if (res.run.state === "running") return false;
        activeRunIdRef.current = null;
        setActiveRunId(null);
        setRunning(false);
        setCancelling(false);
        if (res.run.state === "done") {
          status(`Done in ${res.run.elapsed_ms} ms (${res.run.nodes_done}/${res.run.nodes_total} nodes, ${res.run.artifacts.length} artifacts).`);
        } else if (res.run.state === "cancelled") {
          status(`Workflow ${runId} cancelled (${res.run.nodes_done}/${res.run.nodes_total} nodes done).`, "warn");
        } else {
          status(`Workflow ${res.run.state}: ${res.run.error ?? ""}`, "error");
        }
        return true;
      } catch {
        return false;
      }
    },
    [],
  );

  // Live SSE streaming for `workflow:<run_id>` wave and node lifecycle events.
  useEffect(() => {
    const off = listen(TOPIC.workflow, (ev) => {
      const targetId = activeRunIdRef.current;
      if (!targetId || topicId(ev.topic) !== targetId) return;
      const d = ev.data ?? {};
      if (ev.kind === "started") {
        const wt = Number(d.waves_total ?? 0);
        setWaveProgress(wt > 0 ? { current: 0, total: wt } : null);
        appendLog("started", `Run ${targetId} started (${Number(d.nodes ?? 0)} nodes, ${wt} waves)`);
      } else if (ev.kind === "wave_started") {
        const wi = Number(d.wave_index ?? 1);
        const wt = Number(d.waves_total ?? 1);
        const nodes = Array.isArray(d.nodes) ? d.nodes.map(String).join(", ") : "";
        setWaveProgress({ current: wi, total: wt });
        appendLog("wave", `Wave ${wi}/${wt} started: ${nodes}`);
      } else if (ev.kind === "node_started") {
        const nodeId = String(d.node_id ?? "");
        const targetNode = String(d.target_node ?? "local");
        if (nodeId) {
          setRunState((prev) => {
            if (!prev) return prev;
            const live: FlowNodeResult = {
              node_id: nodeId,
              status: "running",
              duration_ms: 0,
              target_node: targetNode,
            };
            return { ...prev, node_results: { ...prev.node_results, [nodeId]: live } };
          });
          appendLog("node", `▸ ${nodeId} running on ${targetNode}`);
        }
      } else if (ev.kind === "node_done") {
        const nodeId = String(d.node_id ?? "");
        const dur = Number(d.duration_ms ?? 0);
        const targetNode = String(d.target_node ?? "local");
        const artUri = typeof d.artifact_uri === "string" ? d.artifact_uri : null;
        if (nodeId) {
          setRunState((prev) => {
            if (!prev) return prev;
            const doneRes: FlowNodeResult = {
              node_id: nodeId,
              status: "done",
              duration_ms: dur,
              target_node: targetNode,
              artifact_uri: artUri,
            };
            return {
              ...prev,
              nodes_done: Math.min(prev.nodes_total, Object.values({ ...prev.node_results, [nodeId]: doneRes }).filter((r) => r.status === "done").length),
              artifacts: artUri && !prev.artifacts.includes(artUri) ? [...prev.artifacts, artUri] : prev.artifacts,
              node_results: { ...prev.node_results, [nodeId]: doneRes },
            };
          });
          appendLog("done", `✓ ${nodeId} done in ${dur} ms${artUri ? ` → ${artUri}` : ""}`);
        }
      } else if (ev.kind === "node_failed") {
        const nodeId = String(d.node_id ?? "");
        const err = String(d.error ?? "node failed");
        if (nodeId) {
          setRunState((prev) => {
            if (!prev) return prev;
            const failedRes: FlowNodeResult = {
              node_id: nodeId,
              status: "failed",
              duration_ms: 0,
              target_node: "local",
              error: err,
            };
            return { ...prev, node_results: { ...prev.node_results, [nodeId]: failedRes } };
          });
          appendLog("error", `✕ ${nodeId} failed: ${err}`);
        }
      } else if (ev.kind === "wave_done") {
        const wi = Number(d.wave_index ?? 1);
        const wt = Number(d.waves_total ?? 1);
        appendLog("wave", `Wave ${wi}/${wt} finished (${Number(d.nodes_done ?? 0)}/${Number(d.nodes_total ?? 0)} nodes, ${Number(d.elapsed_ms ?? 0)} ms)`);
      } else if (ev.kind === "cancelled") {
        appendLog("warn", `Cancellation requested for ${targetId}`);
      } else if (ev.kind === "finished") {
        appendLog("finished", `Run ${targetId} finished: ${String(d.state ?? "done")} (${Number(d.elapsed_ms ?? 0)} ms)`);
        void finalizeRun(targetId);
      }
    });
    return off;
  }, [appendLog, finalizeRun]);

  // Safety-net reconciliation poll in case the run finished before SSE caught up.
  useEffect(() => {
    if (!running || !activeRunId) return;
    const timer = setInterval(() => {
      void finalizeRun(activeRunId);
    }, 1500);
    return () => clearInterval(timer);
  }, [running, activeRunId, finalizeRun]);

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
      if (onOpenInTab) onOpenInTab(res.workflow, true);
      else commitGraph(res.workflow);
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
      if (onMarkSaved) onMarkSaved(res.workflow);
      else onChangeGraph(res.workflow);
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
    setCancelling(false);
    setLiveLogs([]);
    try {
      const res = (await call(OP.workflow_run, {
        graph: graph as unknown as Record<string, unknown>,
        wait: false,
      })) as unknown as {
        run: WorkflowRunResult;
      };
      setRunState(res.run);
      if (res.run.state === "running") {
        activeRunIdRef.current = res.run.run_id;
        setActiveRunId(res.run.run_id);
        const wt = res.run.waves_total ?? 1;
        setWaveProgress({ current: 1, total: Math.max(1, wt) });
        appendLog("started", `Streaming ${res.run.run_id} (${res.run.nodes_total} nodes across ${wt} wave(s))`);
        status(`Streaming DAG ${res.run.run_id}…`);
      } else {
        setRunning(false);
        if (res.run.state === "done") {
          status(`Done in ${res.run.elapsed_ms} ms (${res.run.nodes_done}/${res.run.nodes_total} nodes, ${res.run.artifacts.length} artifacts).`);
        } else {
          status(`Workflow ${res.run.state}: ${res.run.error ?? ""}`, "error");
        }
      }
    } catch (e) {
      setRunning(false);
      activeRunIdRef.current = null;
      setActiveRunId(null);
      status(`Workflow run failed: ${errorText(e)}`, "error");
    }
  }

  async function cancelActiveRun(): Promise<void> {
    const runId = activeRunIdRef.current;
    if (!runId) return;
    setCancelling(true);
    try {
      const res = (await call(OP.workflow_cancel, { run_id: runId })) as unknown as { run: WorkflowRunResult };
      setRunState(res.run);
      appendLog("warn", `Cancelled ${runId}`);
      status(`Cancelled workflow ${runId}.`, "warn");
      activeRunIdRef.current = null;
      setActiveRunId(null);
      setRunning(false);
    } catch (e) {
      status(`Cancel failed: ${errorText(e)}`, "error");
    } finally {
      setCancelling(false);
    }
  }

  runGraphRef.current = () => void runGraph();
  cancelRunRef.current = () => void cancelActiveRun();

  useEffect(() => {
    const readout = running
      ? waveProgress
        ? `wave ${waveProgress.current}/${waveProgress.total} · ${graph.name}`
        : `running ${graph.name}`
      : `${graph.nodes.length} nodes · ${graph.edges.length} wires`;
    setLabSubmodeRunner("compositor", {
      running,
      canRun: graph.nodes.length > 0,
      readout,
      info: running ? "running DAG" : `${graph.nodes.length}n`,
      runLabel: "Run DAG",
      stopLabel: "Stop DAG",
      run: () => runGraphRef.current(),
      stop: () => cancelRunRef.current(),
    });
  }, [running, graph.nodes.length, graph.edges.length, graph.name, waveProgress]);

  useEffect(() => () => setLabSubmodeRunner("compositor", null), []);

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
    const defaultModel = activeModelId(modelState);
    if (desc.inputs.some((p) => p.name === "model" && p.required) && !initArgs.model && defaultModel) {
      initArgs.model = defaultModel;
    } else if (desc.kind === "input" && "model" in initArgs && !initArgs.model && defaultModel) {
      initArgs.model = defaultModel;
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
      minCenter={560}
      solo={{
        open: side.inspect ? "right" : side.rest,
        onOpen: (open) => setSide((s) => (open === "right" ? { ...s, inspect: true } : { rest: s.inspect && open === "none" ? s.rest : open, inspect: false })),
      }}
      leftLabel="Node palette"
      rightLabel="Node inspector"
      left={<NodePalette catalog={catalog} onAddNode={addDescriptorNode} />}
      center={
        <div className="comp-stage-col">
          {tabBar}
          <ScrollCue className="comp-toolbar-cue" trackClassName="comp-toolbar">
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
            {running ? (
              <button type="button" className="plat-btn danger" disabled={cancelling} onClick={() => void cancelActiveRun()}>
                {cancelling ? "Stopping…" : "■ Stop"}
              </button>
            ) : (
              <button type="button" className="plat-btn run" onClick={() => void runGraph()}>
                ▸ Run
              </button>
            )}
            <button type="button" className="plat-btn" onClick={() => void validateNow()}>Validate</button>
            <button type="button" className="plat-btn" onClick={() => void saveWorkflow()}>Save</button>
            <button type="button" className="plat-btn" onClick={() => void exportToScript()}>→ Notebook</button>
            <button type="button" className="plat-btn" onClick={() => onScheduleWorkflow(graph)}>Schedule</button>
            <button
              type="button"
              className="plat-btn"
              onClick={() => {
                // (the inspector is where it is shown)
                setBundleModal({ mode: "export", text: JSON.stringify(graph, null, 2) });
                inspect(true);
              }}
            >
              JSON
            </button>
          </ScrollCue>

          {(running || liveLogs.length > 0) && (
            <div className="comp-live-bar" role="status" aria-live="polite">
              <div className="comp-live-summary">
                <span className={`comp-live-dot${running ? " live" : ""}`} aria-hidden="true" />
                <span className="mono">
                  {running
                    ? `Wave ${waveProgress?.current ?? 1}/${waveProgress?.total ?? Math.max(1, runState?.waves_total ?? 1)} · ${runState?.nodes_done ?? 0}/${runState?.nodes_total ?? graph.nodes.length} nodes`
                    : runState
                      ? `${runState.run_id} · ${runState.state} · ${runState.nodes_done}/${runState.nodes_total} nodes · ${runState.elapsed_ms}ms`
                      : "Execution log"}
                </span>
                {liveLogs.length > 0 && (
                  <span className="comp-live-last cut">{liveLogs[liveLogs.length - 1]?.text}</span>
                )}
                <button type="button" className="plat-btn comp-live-toggle" onClick={() => setShowLiveLogs((v) => !v)}>
                  {showLiveLogs ? "Hide log" : `Log (${liveLogs.length})`}
                </button>
              </div>
              {showLiveLogs && liveLogs.length > 0 && (
                <div className="comp-live-log">
                  {liveLogs.map((line) => (
                    <div key={line.id} className={`comp-live-line ${line.kind}`}>
                      <span className="comp-live-at">{line.at}</span>
                      <span>{line.text}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

          <div className="comp-canvas comp-canvas-rf">
            <div className="comp-toolbar comp-canvas-tools">
              <div className="comp-layout-grp" role="group" aria-label="Auto-layout direction">
                <button
                  type="button"
                  className="plat-btn"
                  aria-label="Lay out left to right"
                  title="Lay out left to right"
                  onClick={() => {
                    commitGraph(autoLayoutGraph(graph, "LR", nodeLayouts));
                    setFitNonce((n) => n + 1);
                  }}
                >
                  Layout →
                </button>
                <button
                  type="button"
                  className="plat-btn"
                  aria-label="Lay out top to bottom"
                  title="Lay out top to bottom"
                  onClick={() => {
                    commitGraph(autoLayoutGraph(graph, "TB", nodeLayouts));
                    setFitNonce((n) => n + 1);
                  }}
                >
                  ↓
                </button>
              </div>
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
                <button type="button" className="plat-btn" disabled={past.length === 0} aria-label="Undo" title="Undo (Cmd+Z)" onClick={undo}>↶</button>
                <button type="button" className="plat-btn" disabled={future.length === 0} aria-label="Redo" title="Redo (Cmd+Shift+Z)" onClick={redo}>↷</button>
              </div>
            </div>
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
                  onSelectNode={pickNode}
                  onSelectEdge={pickEdge}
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
