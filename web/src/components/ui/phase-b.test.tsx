import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { parseRecipeDrafts, parseSlotsBundle, serializeSlotsBundle } from "../../explore/slotsStorage";
import { SETTING } from "../../gen/ids";
import { autoLayoutGraph, computeWaves, getNestedValue, setNestedValue } from "../../lab/compositor/graphUtils";
import type { WorkflowGraph } from "../../lab/catalog";
import { UiBadge, UiButton, UiCard, UiCardHead, UiEmptyState, UiField } from "./primitives";

afterEach(cleanup);

describe("Phase B: Unified Component Kit & Decomposed Modules", () => {
  it("renders unified UI primitives cleanly with theme classes", () => {
    render(
      <UiCard>
        <UiCardHead
          title="Experiment"
          meta="v1"
          actions={<UiButton variant="primary" size="sm">Run</UiButton>}
        />
        <UiField label="Prompt" hint="Raw input">
          <input aria-label="Prompt" defaultValue="hello" />
        </UiField>
        <UiBadge tone="good" mono>READY</UiBadge>
        <UiEmptyState title="No runs" description="Start a run to populate telemetry." />
      </UiCard>,
    );
    expect(screen.getByRole("button", { name: "Run" }).className).toContain("ui-btn-primary");
    expect(screen.getByText("READY").className).toContain("ui-badge-good");
    expect(screen.getByText("No runs")).toBeTruthy();
  });

  it("computes Kahn waves, auto-layout positions, and nested arg paths in graphUtils", () => {
    const graph: WorkflowGraph = {
      id: "g1",
      name: "Pipeline",
      nodes: [
        { id: "a", label: "A", kind: "input", arguments: {}, position: { x: 0, y: 0 } },
        { id: "b", label: "B", kind: "op", op: "tokenize", arguments: {}, position: { x: 0, y: 0 } },
        { id: "c", label: "C", kind: "output", arguments: {}, position: { x: 0, y: 0 } },
      ],
      edges: [
        { id: "e1", from_node: "a", from_path: "prompt", to_node: "b", to_arg: "text" },
        { id: "e2", from_node: "b", from_path: "ids", to_node: "c", to_arg: "value" },
      ],
    };
    const waves = computeWaves(graph.nodes, graph.edges);
    expect(waves.get("a")).toBe(0);
    expect(waves.get("b")).toBe(1);
    expect(waves.get("c")).toBe(2);

    const laid = autoLayoutGraph(graph);
    expect(laid.nodes[0]!.position.x).toBeLessThan(laid.nodes[1]!.position.x);
    expect(laid.nodes[1]!.position.x).toBeLessThan(laid.nodes[2]!.position.x);

    const updated = setNestedValue({}, SETTING.sampling_temperature, 0.7);
    expect(getNestedValue(updated, SETTING.sampling_temperature)).toBe(0.7);
  });

  it("round-trips Observatory slot bundles and recipe drafts in slotsStorage", () => {
    const raw = serializeSlotsBundle([null, null]);
    const parsed = parseSlotsBundle(raw);
    expect(parsed.length).toBe(12);
    expect(parsed.every((x) => x === null)).toBe(true);

    let n = 0;
    const recipe = parseRecipeDrafts(
      JSON.stringify({
        interventions: [{ kind: "ablate", layer: 2, target: "ffn", indices: [3, 7] }],
        doses: [{ label: "steer", site: "resid_post.2", scale: 1.5, vector: [3, 4] }],
      }),
      (p) => `${p}_${++n}`,
    );
    expect(recipe.interventions.length).toBe(1);
    expect(recipe.doses[0]?.norm).toBe(5);
  });
});
