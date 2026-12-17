import { cleanup, render } from "@testing-library/react";
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";
import { OP } from "../gen/ids";
import FlowCanvas from "./FlowCanvas";
import type { NodeLayoutInfo } from "./FlowCanvas";
import type { WorkflowGraph } from "./catalog";
import { autoLayoutGraph, estimateNodeSize } from "./dagLayout";

beforeAll(() => {
  if (typeof globalThis.ResizeObserver === "undefined") {
    globalThis.ResizeObserver = class {
      observe() {}
      unobserve() {}
      disconnect() {}
    };
  }
});

afterEach(cleanup);

function makeMultiWaveDag(): WorkflowGraph {
  return {
    id: "wf-diamond",
    name: "Multi-Wave Compare",
    description: "Fan-out and fan-in DAG across 4 waves",
    nodes: [
      {
        id: "in_0",
        label: "Input Config",
        kind: "input",
        arguments: { model: "tiny-dense", prompt: "The Wired is" },
        position: { x: 0, y: 0 },
      },
      {
        id: "branch_a",
        label: "Trace Baseline",
        kind: "op",
        op: OP.trace_flow,
        node: "local",
        arguments: { max_tokens: 16 },
        position: { x: 0, y: 0 },
      },
      {
        id: "branch_b",
        label: "Score Perplexity",
        kind: "op",
        op: OP.score,
        node: "local",
        arguments: { batch: 1 },
        position: { x: 0, y: 0 },
      },
      {
        id: "merge_2",
        label: "Merge Metrics",
        kind: "transform",
        arguments: { mode: "merge" },
        position: { x: 0, y: 0 },
      },
      {
        id: "out_3",
        label: "Archive Result",
        kind: "output",
        arguments: { name: "diamond_out" },
        position: { x: 0, y: 0 },
      },
    ],
    edges: [
      { id: "e1", from_node: "in_0", from_path: "model", to_node: "branch_a", to_arg: "model" },
      { id: "e2", from_node: "in_0", from_path: "prompt", to_node: "branch_a", to_arg: "prompt" },
      { id: "e3", from_node: "in_0", from_path: "model", to_node: "branch_b", to_arg: "model" },
      { id: "e4", from_node: "branch_a", from_path: "", to_node: "merge_2", to_arg: "a" },
      { id: "e5", from_node: "branch_b", from_path: "", to_node: "merge_2", to_arg: "b" },
      { id: "e6", from_node: "merge_2", from_path: "", to_node: "out_3", to_arg: "value" },
    ],
  };
}

function assertNoNodeOverlap(graph: WorkflowGraph) {
  const boxes = graph.nodes.map((node) => {
    const size = estimateNodeSize(node, graph.edges);
    return {
      id: node.id,
      left: node.position.x,
      right: node.position.x + size.width,
      top: node.position.y,
      bottom: node.position.y + size.height,
    };
  });

  for (let i = 0; i < boxes.length; i += 1) {
    for (let j = i + 1; j < boxes.length; j += 1) {
      const a = boxes[i]!;
      const b = boxes[j]!;
      const overlapX = a.left < b.right && b.left < a.right;
      const overlapY = a.top < b.bottom && b.top < a.bottom;
      expect(overlapX && overlapY, `nodes ${a.id} and ${b.id} must not overlap`).toBe(false);
    }
  }
}

describe("FlowCanvas (@xyflow/react DAG canvas)", () => {
  it("renders typed Tachibana nodes, handles, controls, and minimap", () => {
    const graph: WorkflowGraph = {
      id: "wf-test",
      name: "Test Flow",
      nodes: [
        {
          id: "inp_1",
          label: "Prompt Input",
          kind: "input",
          arguments: { prompt: "hello" },
          position: { x: 40, y: 40 },
        },
        {
          id: "tok_2",
          label: OP.tokenize,
          kind: "op",
          op: OP.tokenize,
          node: "local",
          arguments: {},
          position: { x: 360, y: 40 },
        },
      ],
      edges: [
        {
          id: "e1",
          from_node: "inp_1",
          from_path: "prompt",
          to_node: "tok_2",
          to_arg: "text",
        },
      ],
    };

    const layouts = new Map<string, NodeLayoutInfo>([
      [
        "inp_1",
        {
          allInputs: [],
          allOutputs: [{ name: "prompt", label: "prompt", port_type: "string" }],
          inShown: [],
          inHidden: 0,
          outShown: [{ name: "prompt", label: "prompt", port_type: "string" }],
          outHidden: 0,
          wiredIn: new Map(),
          wiredOut: new Set(["prompt"]),
        },
      ],
      [
        "tok_2",
        {
          allInputs: [{ name: "text", label: "text", port_type: "string", required: true }],
          allOutputs: [{ name: "ids", label: "ids", port_type: "array" }],
          inShown: [{ name: "text", label: "text", port_type: "string", required: true }],
          inHidden: 0,
          outShown: [{ name: "ids", label: "ids", port_type: "array" }],
          outHidden: 0,
          wiredIn: new Map([["text", graph.edges[0]!]]),
          wiredOut: new Set(),
        },
      ],
    ]);

    render(
      <FlowCanvas
        graph={graph}
        nodeLayouts={layouts}
        waveOf={new Map([["inp_1", 0], ["tok_2", 1]])}
        running={false}
        snapToGrid
        selectedNodeId="tok_2"
        selectedEdgeId={null}
        fitNonce={0}
        onSelectNode={vi.fn()}
        onSelectEdge={vi.fn()}
        onMoveNodes={vi.fn()}
        onWire={vi.fn()}
        onDeleteNodes={vi.fn()}
        onDeleteEdges={vi.fn()}
      />,
    );

    expect(document.querySelector('[data-canvas="reactflow"]')).toBeTruthy();
    expect(document.querySelector(".react-flow__controls")).toBeTruthy();
    expect(document.querySelector(".react-flow__minimap")).toBeTruthy();
    expect(document.querySelectorAll(".rf-comp-node").length).toBe(2);
    expect(document.querySelectorAll(".rf-handle").length).toBe(3);
  });
});

describe("autoLayoutGraph (@dagrejs/dagre hierarchical layout)", () => {
  it("arranges multi-wave DAGs left-to-right (LR) with monotonic x, zero overlap, and preserved metadata", () => {
    const original = makeMultiWaveDag();
    const laid = autoLayoutGraph(original, "LR");

    expect(laid).not.toBe(original);
    expect(laid.id).toBe(original.id);
    expect(laid.name).toBe(original.name);
    expect(laid.description).toBe(original.description);
    expect(laid.edges).toEqual(original.edges);
    expect(laid.nodes.map((n) => n.id)).toEqual(original.nodes.map((n) => n.id));
    expect(laid.nodes[1]?.op).toBe(OP.trace_flow);
    expect(laid.nodes[1]?.arguments).toEqual({ max_tokens: 16 });
    // Original graph positions remain untouched
    expect(original.nodes.every((n) => n.position.x === 0 && n.position.y === 0)).toBe(true);

    const byId = new Map(laid.nodes.map((n) => [n.id, n]));
    const in0 = byId.get("in_0")!;
    const a = byId.get("branch_a")!;
    const b = byId.get("branch_b")!;
    const merge = byId.get("merge_2")!;
    const out = byId.get("out_3")!;

    for (const n of laid.nodes) {
      expect(Number.isInteger(n.position.x)).toBe(true);
      expect(Number.isInteger(n.position.y)).toBe(true);
      expect(n.position.x).toBeGreaterThanOrEqual(40);
      expect(n.position.y).toBeGreaterThanOrEqual(40);
    }

    expect(in0.position.x).toBeLessThan(a.position.x);
    expect(in0.position.x).toBeLessThan(b.position.x);
    expect(a.position.x).toBeLessThan(merge.position.x);
    expect(b.position.x).toBeLessThan(merge.position.x);
    expect(merge.position.x).toBeLessThan(out.position.x);
    expect(a.position.y).not.toBe(b.position.y);

    assertNoNodeOverlap(laid);
  });

  it("arranges multi-wave DAGs top-to-bottom (TB) with monotonic y, zero overlap, and preserved edges", () => {
    const original = makeMultiWaveDag();
    const laid = autoLayoutGraph(original, "TB");

    expect(laid.edges).toEqual(original.edges);
    const byId = new Map(laid.nodes.map((n) => [n.id, n]));
    const in0 = byId.get("in_0")!;
    const a = byId.get("branch_a")!;
    const b = byId.get("branch_b")!;
    const merge = byId.get("merge_2")!;
    const out = byId.get("out_3")!;

    expect(in0.position.y).toBeLessThan(a.position.y);
    expect(in0.position.y).toBeLessThan(b.position.y);
    expect(a.position.y).toBeLessThan(merge.position.y);
    expect(b.position.y).toBeLessThan(merge.position.y);
    expect(merge.position.y).toBeLessThan(out.position.y);
    expect(a.position.x).not.toBe(b.position.x);

    assertNoNodeOverlap(laid);
  });

  it("handles empty workflow graphs cleanly", () => {
    const empty: WorkflowGraph = { id: "wf-empty", name: "Empty", nodes: [], edges: [] };
    const laid = autoLayoutGraph(empty, "LR");
    expect(laid.nodes).toEqual([]);
    expect(laid.edges).toEqual([]);
  });
});
