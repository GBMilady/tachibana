// Dagre-powered hierarchical DAG auto-layout (`@dagrejs/dagre`) for the Lab Compositor.
// Estimates node dimensions from live port counts (or edge/argument structure when called
// standalone) so multi-wave graphs arrange cleanly in LR or TB order with zero overlap.

import dagre from "@dagrejs/dagre";
import type { GraphEdge, GraphNode, WorkflowGraph } from "./catalog";
import type { NodeLayoutInfo } from "./FlowCanvas";

export type DagLayoutDirection = "LR" | "TB";

const BASE_NODE_WIDTH = 256;
const MAX_NODE_WIDTH = 296;
const BASE_NODE_HEIGHT = 112;
const PORT_ROW_HEIGHT = 26;
const MAX_PORT_ROWS = 7;
const LAYOUT_MARGIN = 40;

export interface NodeSizeEstimate {
  width: number;
  height: number;
}

/** Estimate rendered node bounding box from visible ports (or graph edges/args fallback). */
export function estimateNodeSize(
  node: GraphNode,
  edges: readonly GraphEdge[],
  layoutInfo?: Pick<NodeLayoutInfo, "inShown" | "outShown">,
): NodeSizeEstimate {
  let portRows = 1;
  if (layoutInfo) {
    portRows = Math.max(1, layoutInfo.inShown.length, layoutInfo.outShown.length);
  } else {
    const inPorts = new Set<string>();
    const outPorts = new Set<string>();
    for (const edge of edges) {
      if (edge.to_node === node.id) inPorts.add(edge.to_arg || "value");
      if (edge.from_node === node.id) outPorts.add(edge.from_path || "");
    }
    const argCount = Object.keys(node.arguments ?? {}).length;
    const estIn = node.kind === "input" ? 0 : Math.max(inPorts.size, Math.min(argCount, 4));
    const estOut = node.kind === "input" ? Math.max(outPorts.size, argCount + 1) : Math.max(1, outPorts.size);
    portRows = Math.max(1, estIn, estOut);
  }

  const clampedRows = Math.min(MAX_PORT_ROWS, portRows);
  const titleLen = Math.max((node.label || node.id).length, (node.op ?? "").length);
  const width = Math.min(MAX_NODE_WIDTH, Math.max(BASE_NODE_WIDTH, BASE_NODE_WIDTH + Math.max(0, titleLen - 22) * 4));
  const height = BASE_NODE_HEIGHT + clampedRows * PORT_ROW_HEIGHT;
  return { width, height };
}

/**
 * Compute a clean hierarchical layout for `graph` using `@dagrejs/dagre`.
 * Preserves all node configurations, IDs, edges, and metadata while returning
 * a new `WorkflowGraph` with rounded top-left `position: { x, y }` coordinates.
 */
export function autoLayoutGraph(
  graph: WorkflowGraph,
  direction: DagLayoutDirection = "LR",
  nodeLayouts?: ReadonlyMap<string, Pick<NodeLayoutInfo, "inShown" | "outShown">>,
): WorkflowGraph {
  if (graph.nodes.length === 0) {
    return { ...graph, nodes: [] };
  }

  const g = new dagre.graphlib.Graph({ multigraph: true });
  g.setDefaultEdgeLabel(() => ({}));
  g.setGraph({
    rankdir: direction,
    nodesep: direction === "LR" ? 56 : 64,
    ranksep: direction === "LR" ? 96 : 84,
    edgesep: 24,
    marginx: LAYOUT_MARGIN,
    marginy: LAYOUT_MARGIN,
  });

  const nodeIds = new Set<string>();
  const sizeById = new Map<string, NodeSizeEstimate>();

  for (const node of graph.nodes) {
    nodeIds.add(node.id);
    const size = estimateNodeSize(node, graph.edges, nodeLayouts?.get(node.id));
    sizeById.set(node.id, size);
    g.setNode(node.id, { width: size.width, height: size.height });
  }

  for (const edge of graph.edges) {
    if (edge.from_node === edge.to_node) continue;
    if (!nodeIds.has(edge.from_node) || !nodeIds.has(edge.to_node)) continue;
    g.setEdge(edge.from_node, edge.to_node, {}, edge.id);
  }

  dagre.layout(g);

  const rawPos = new Map<string, { x: number; y: number }>();
  let minX = Number.POSITIVE_INFINITY;
  let minY = Number.POSITIVE_INFINITY;

  for (const node of graph.nodes) {
    const placed = g.node(node.id);
    const size = sizeById.get(node.id) ?? { width: BASE_NODE_WIDTH, height: BASE_NODE_HEIGHT + PORT_ROW_HEIGHT };
    const x = typeof placed?.x === "number" && Number.isFinite(placed.x) ? placed.x - size.width / 2 : node.position.x;
    const y = typeof placed?.y === "number" && Number.isFinite(placed.y) ? placed.y - size.height / 2 : node.position.y;
    rawPos.set(node.id, { x, y });
    if (x < minX) minX = x;
    if (y < minY) minY = y;
  }

  const shiftX = Number.isFinite(minX) && minX < LAYOUT_MARGIN ? LAYOUT_MARGIN - minX : 0;
  const shiftY = Number.isFinite(minY) && minY < LAYOUT_MARGIN ? LAYOUT_MARGIN - minY : 0;

  return {
    ...graph,
    nodes: graph.nodes.map((node) => {
      const pos = rawPos.get(node.id);
      if (!pos) return { ...node, position: { ...node.position } };
      return {
        ...node,
        position: {
          x: Math.round(pos.x + shiftX),
          y: Math.round(pos.y + shiftY),
        },
      };
    }),
  };
}
