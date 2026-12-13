import { cleanup, render } from "@testing-library/react";
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";
import FlowCanvas from "./FlowCanvas";
import type { NodeLayoutInfo } from "./FlowCanvas";
import type { WorkflowGraph } from "./catalog";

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
          label: "tokenize",
          kind: "op",
          op: "tokenize",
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
