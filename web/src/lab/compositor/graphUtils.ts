// Pure DAG graph layout, wave topological sort, port prioritization, and nested argument helpers.

import type { GraphEdge, GraphNode, PortDescriptor, WorkflowGraph } from "../catalog";
import type { FlowNodeResult } from "../FlowCanvas";

export type NodeResult = FlowNodeResult;

export interface WorkflowRunResult {
  run_id: string;
  state: string;
  elapsed_ms: number;
  waves_total?: number;
  current_wave?: number;
  owner?: string | null;
  nodes_done: number;
  nodes_total: number;
  node_results: Record<string, NodeResult>;
  outputs: Record<string, unknown>;
  artifacts: string[];
  error?: string | null;
}

export interface WorkflowSummary {
  id: string;
  name: string;
  builtin?: boolean;
  nodes: number;
  edges: number;
}

export const NODE_W = 246;
export const MAX_VISIBLE_PORTS = 7;
export const MAX_HISTORY = 40;

export function visiblePorts(ports: PortDescriptor[], wiredNames: Set<string>): { shown: PortDescriptor[]; hidden: number } {
  if (ports.length <= MAX_VISIBLE_PORTS) return { shown: ports, hidden: 0 };
  const priority = ports.filter((p) => p.required || wiredNames.has(p.name));
  const rest = ports.filter((p) => !p.required && !wiredNames.has(p.name));
  const combined = [...priority, ...rest];
  const shown = combined.slice(0, MAX_VISIBLE_PORTS);
  return { shown, hidden: combined.length - shown.length };
}

export function computeWaves(nodes: GraphNode[], edges: GraphEdge[]): Map<string, number> {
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

export function autoLayoutGraph(graph: WorkflowGraph): WorkflowGraph {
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

export function getNestedValue(obj: Record<string, unknown>, path: string): unknown {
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

export function setNestedValue(obj: Record<string, unknown>, path: string, val: unknown): Record<string, unknown> {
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
