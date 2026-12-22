// Lazy-loaded React Flow (`@xyflow/react`) visual DAG canvas for the Lab Compositor.
// Features typed input/output port handles, wave badges, live execution status, animated
// dataflow wires, MiniMap, Controls, snap-to-grid, box-select, keyboard deletion, and
// 18-theme CSS-variable styling (`var(--*)` / `color-mix(...)`, zero raw colors).

import { memo, useCallback, useEffect, useMemo, useRef } from "react";
import {
  Background,
  BackgroundVariant,
  Controls,
  Handle,
  MarkerType,
  MiniMap,
  Position,
  ReactFlow,
  ReactFlowProvider,
  useNodesState,
  useReactFlow,
} from "@xyflow/react";
import type { Connection, Edge, Node, NodeProps } from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import type { GraphEdge, GraphNode, PortDescriptor, WorkflowGraph } from "./catalog";

export interface NodeLayoutInfo {
  allInputs: PortDescriptor[];
  allOutputs: PortDescriptor[];
  inShown: PortDescriptor[];
  inHidden: number;
  outShown: PortDescriptor[];
  outHidden: number;
  wiredIn: Map<string, GraphEdge>;
  wiredOut: Set<string>;
}

export interface FlowNodeResult {
  node_id: string;
  status: string;
  duration_ms: number;
  target_node: string;
  artifact_uri?: string | null;
  error?: string | null;
  output?: unknown;
}

export interface FlowCanvasProps {
  graph: WorkflowGraph;
  nodeLayouts: Map<string, NodeLayoutInfo>;
  waveOf: Map<string, number>;
  nodeResults?: Record<string, FlowNodeResult>;
  running: boolean;
  snapToGrid: boolean;
  selectedNodeId: string | null;
  selectedEdgeId: string | null;
  fitNonce: number;
  onSelectNode: (id: string | null) => void;
  onSelectEdge: (id: string | null) => void;
  onMoveNodes: (positions: Record<string, { x: number; y: number }>) => void;
  onWire: (fromNode: string, fromPath: string, toNode: string, toArg: string) => void;
  onDeleteNodes: (ids: string[]) => void;
  onDeleteEdges: (ids: string[]) => void;
}

interface TachibanaNodeData extends Record<string, unknown> {
  node: GraphNode;
  kind: GraphNode["kind"];
  layout?: NodeLayoutInfo;
  wave?: number;
  result?: FlowNodeResult;
}

type TachibanaRFNode = Node<TachibanaNodeData, "tachibana">;

const ROOT_HANDLE = "__root";

const TachibanaNodeCard = memo(function TachibanaNodeCard({ data, selected }: NodeProps<TachibanaRFNode>) {
  const { node, layout, wave, result } = data;
  const inShown = layout?.inShown ?? [];
  const outShown = layout?.outShown ?? [];
  const rowCount = Math.max(1, inShown.length, outShown.length);

  return (
    <div
      className={`comp-node rf-comp-node${selected ? " selected" : ""}`}
      data-kind={node.kind}
      data-status={result?.status ?? "idle"}
    >
      <div className="comp-node-head">
        <span className="cut">{node.label || node.id}</span>
        <span className="comp-node-kind" data-kind={node.kind}>
          {node.kind}
        </span>
      </div>
      <div className="comp-node-meta">
        <span className="cut">
          {node.op
            ? `@${node.op}`
            : node.kind === "transform"
              ? `mode:${String(node.arguments?.mode ?? "merge")}`
              : node.id}
        </span>
        <span>
          {wave !== undefined ? `W${wave + 1}` : ""}
          {node.node && node.node !== "local" ? ` · ${node.node}` : ""}
        </span>
      </div>

      <div className="comp-ports">
        {Array.from({ length: rowCount }, (_, i) => {
          const inp = inShown[i];
          const outp = outShown[i];
          const inpWired = inp ? Boolean(layout?.wiredIn.has(inp.name)) : false;
          const outWired = outp ? Boolean(layout?.wiredOut.has(outp.name)) : false;
          return (
            <div key={i} className="comp-port-row">
              <div className="comp-port-side in">
                {inp && (
                  <>
                    <Handle
                      type="target"
                      position={Position.Left}
                      id={inp.name}
                      className={`comp-socket rf-handle in${inpWired ? " wired" : ""}`}
                      data-ptype={inp.port_type}
                      title={`${inp.name} (${inp.port_type})${inp.required ? " *required" : ""}${inp.description ? `\n${inp.description}` : ""}`}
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
                    <span className="comp-port-lbl" title={outp.description}>
                      {outp.label}
                    </span>
                    <Handle
                      type="source"
                      position={Position.Right}
                      id={outp.name || ROOT_HANDLE}
                      className={`comp-socket rf-handle out${outWired ? " wired" : ""}`}
                      data-ptype={outp.port_type}
                      title={`Drag to wire ${outp.name || "result"} (${outp.port_type})${outp.description ? `\n${outp.description}` : ""}`}
                    />
                  </>
                )}
              </div>
            </div>
          );
        })}
      </div>

      <div className="comp-node-foot">
        <span>{(layout?.inHidden ?? 0) > 0 ? `+${layout?.inHidden} args` : result ? result.status : "ready"}</span>
        <span>{result ? `${result.duration_ms}ms` : ""}</span>
      </div>
    </div>
  );
});

const NODE_TYPES = { tachibana: TachibanaNodeCard };

// (a bare number is pixels to React Flow, and a fraction of one is none)
const FIT_PADDING = "7%";

function FlowCanvasInner({
  graph,
  nodeLayouts,
  waveOf,
  nodeResults,
  running,
  snapToGrid,
  selectedNodeId,
  selectedEdgeId,
  fitNonce,
  onSelectNode,
  onSelectEdge,
  onMoveNodes,
  onWire,
  onDeleteNodes,
  onDeleteEdges,
}: FlowCanvasProps) {
  const rf = useReactFlow();

  const buildNodes = useCallback((): TachibanaRFNode[] => {
    return graph.nodes.map((n) => ({
      id: n.id,
      type: "tachibana",
      position: { x: n.position.x, y: n.position.y },
      selected: n.id === selectedNodeId,
      data: {
        node: n,
        kind: n.kind,
        layout: nodeLayouts.get(n.id),
        wave: waveOf.get(n.id),
        result: nodeResults?.[n.id],
      },
    }));
  }, [graph.nodes, nodeLayouts, waveOf, nodeResults, selectedNodeId]);

  const [rfNodes, setRfNodes, handleNodesChange] = useNodesState<TachibanaRFNode>(buildNodes());

  useEffect(() => {
    setRfNodes((prev) => {
      const prevSel = new Map(prev.map((p) => [p.id, Boolean(p.selected)]));
      return graph.nodes.map((n) => ({
        id: n.id,
        type: "tachibana",
        position: { x: n.position.x, y: n.position.y },
        selected: selectedNodeId !== null ? n.id === selectedNodeId : (prevSel.get(n.id) ?? false),
        data: {
          node: n,
          kind: n.kind,
          layout: nodeLayouts.get(n.id),
          wave: waveOf.get(n.id),
          result: nodeResults?.[n.id],
        },
      }));
    });
  }, [graph.nodes, nodeLayouts, waveOf, nodeResults, selectedNodeId, setRfNodes]);

  const rfEdges = useMemo<Edge[]>(() => {
    return graph.edges.map((edge) => {
      const fromLay = nodeLayouts.get(edge.from_node);
      const outPort = fromLay?.allOutputs.find((p) => p.name === (edge.from_path || ""));
      const portType = outPort?.port_type ?? "any";
      const active = nodeResults?.[edge.from_node]?.status === "done";
      const label = `${edge.from_path || "*"} → ${edge.to_arg || "value"}`;
      return {
        id: edge.id,
        source: edge.from_node,
        sourceHandle: edge.from_path || ROOT_HANDLE,
        target: edge.to_node,
        targetHandle: edge.to_arg || "value",
        label,
        selected: edge.id === selectedEdgeId,
        animated: running || active,
        className: `rf-edge rf-edge-${portType}${active ? " rf-edge-active" : ""}`,
        markerEnd: { type: MarkerType.ArrowClosed, width: 14, height: 14 },
      };
    });
  }, [graph.edges, nodeLayouts, nodeResults, running, selectedEdgeId]);

  // The graph keeps to its pane as the pane changes size, until the user moves the view.
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const moved = useRef(false);
  useEffect(() => {
    const el = wrapRef.current;
    if (!el || typeof window.ResizeObserver !== "function") return;
    let raf = 0;
    const ro = new window.ResizeObserver(() => {
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(() => {
        if (!moved.current) void rf.fitView({ padding: FIT_PADDING });
      });
    });
    ro.observe(el);
    return () => {
      ro.disconnect();
      cancelAnimationFrame(raf);
    };
  }, [rf]);

  // Fit view on demand (Dagre auto-layout, or loading a workflow)
  useEffect(() => {
    if (fitNonce <= 0) return;
    moved.current = false;
    let raf2 = 0;
    const raf1 = requestAnimationFrame(() => {
      raf2 = requestAnimationFrame(() => {
        void rf.fitView({ padding: FIT_PADDING, duration: 180 });
      });
    });
    return () => {
      cancelAnimationFrame(raf1);
      if (raf2) cancelAnimationFrame(raf2);
    };
  }, [fitNonce, rf]);

  const handleNodeDragStop = useCallback(
    (_ev: unknown, _node: TachibanaRFNode, draggedNodes: TachibanaRFNode[]) => {
      const moved: Record<string, { x: number; y: number }> = {};
      for (const n of draggedNodes) {
        moved[n.id] = { x: Math.round(n.position.x), y: Math.round(n.position.y) };
      }
      if (Object.keys(moved).length > 0) {
        onMoveNodes(moved);
      }
    },
    [onMoveNodes],
  );

  const handleConnect = useCallback(
    (conn: Connection) => {
      if (!conn.source || !conn.target || conn.source === conn.target) return;
      const fromPath = !conn.sourceHandle || conn.sourceHandle === ROOT_HANDLE ? "" : conn.sourceHandle;
      const toArg = conn.targetHandle || "value";
      onWire(conn.source, fromPath, conn.target, toArg);
    },
    [onWire],
  );

  return (
    <div className="comp-rf-wrap" data-canvas="reactflow" ref={wrapRef}>
      <ReactFlow
        nodes={rfNodes}
        edges={rfEdges}
        nodeTypes={NODE_TYPES}
        onNodesChange={handleNodesChange}
        onNodeDragStop={handleNodeDragStop}
        onConnect={handleConnect}
        onMoveStart={(ev) => {
          // (a move the page makes itself carries no event)
          if (ev) moved.current = true;
        }}
        onNodeClick={(_ev, node) => {
          onSelectNode(node.id);
          onSelectEdge(null);
        }}
        onEdgeClick={(_ev, edge) => {
          onSelectEdge(edge.id);
          onSelectNode(null);
        }}
        onPaneClick={() => {
          onSelectNode(null);
          onSelectEdge(null);
        }}
        onNodesDelete={(deleted) => {
          if (deleted.length > 0) onDeleteNodes(deleted.map((d) => d.id));
        }}
        onEdgesDelete={(deleted) => {
          if (deleted.length > 0) onDeleteEdges(deleted.map((d) => d.id));
        }}
        snapToGrid={snapToGrid}
        snapGrid={[16, 16]}
        fitView
        fitViewOptions={{ padding: FIT_PADDING }}
        minZoom={0.35}
        maxZoom={2.0}
        deleteKeyCode={["Backspace", "Delete"]}
        multiSelectionKeyCode="Shift"
        selectionKeyCode="Shift"
        proOptions={{ hideAttribution: true }}
      >
        <Background variant={BackgroundVariant.Dots} gap={20} size={1.25} className="rf-bg-dots" />
        <Controls
          className="rf-controls"
          showInteractive={false}
          fitViewOptions={{ padding: FIT_PADDING }}
          onZoomIn={() => {
            moved.current = true;
          }}
          onZoomOut={() => {
            moved.current = true;
          }}
          onFitView={() => {
            moved.current = false;
          }}
        />
        <MiniMap
          className="rf-minimap"
          pannable
          zoomable
          nodeClassName={(n) => `rf-mini-node rf-mini-${String((n.data as TachibanaNodeData | undefined)?.kind ?? "op")}`}
        />
      </ReactFlow>
    </div>
  );
}

export default function FlowCanvas(props: FlowCanvasProps) {
  return (
    <ReactFlowProvider>
      <FlowCanvasInner {...props} />
    </ReactFlowProvider>
  );
}
