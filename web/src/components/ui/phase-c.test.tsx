// Phase C tests: IndexedDB persistence + multi-document drafts & beforeunload guard,
// live SSE wave-by-wave DAG streaming + mid-flight cancellation, and Unified Artifact
// & Experiment Lineage Hub (filtering, A/B structural diff, Fork in DAG).

import { QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type * as BusClient from "../../bus/client";
import { dispatch } from "../../bus/events";
import { createTachibanaQueryClient } from "../../bus/query";
import { cacheSlotReport, hydrateSlotReports, slotReportCache } from "../../explore/slotsStorage";
import type { FlowReport } from "../../explore/types";
import { OP } from "../../gen/ids";
import { Compositor } from "../../lab/Compositor";
import { activeDagTab, closeDagTab, createNewDagTab, createNewNotebookTab, DEFAULT_DAG, drafts, hasDirtyDrafts, installBeforeUnloadGuard, markActiveDagSaved, resetDraftsForTest, selectDagTab, updateActiveDag } from "../../store/drafts";
import { resetIdbMemory } from "../../store/idb";
import { models } from "../../store/models";
import { ArtifactsView, computeArtifactDiff } from "../../views/ArtifactsView";
import { DocTabBar } from "./DocTabBar";

const mockCall = vi.fn();

vi.mock("../../bus/client", async (original) => {
  const actual = await original<typeof BusClient>();
  return {
    ...actual,
    call: (...args: unknown[]) => mockCall(...args),
  };
});

afterEach(() => {
  cleanup();
  mockCall.mockReset();
  models.set({ root: "", list: [], current: "" });
  resetDraftsForTest();
  resetIdbMemory();
  slotReportCache.clear();
});

describe("Phase C — Multi-Document Drafts & IndexedDB Persistence", () => {
  it("tracks dirty state, supports multi-tab CRUD, and guards beforeunload", () => {
    expect(hasDirtyDrafts()).toBe(false);
    const firstTab = activeDagTab();

    // Editing marks the active DAG tab dirty
    updateActiveDag({ ...firstTab.doc, name: "Edited Pipeline" });
    expect(activeDagTab().dirty).toBe(true);
    expect(hasDirtyDrafts()).toBe(true);

    // beforeunload calls preventDefault when dirty
    const cleanup = installBeforeUnloadGuard();
    const ev = new Event("beforeunload", { cancelable: true });
    window.dispatchEvent(ev);
    expect(ev.defaultPrevented).toBe(true);

    // Marking saved clears dirty
    markActiveDagSaved(activeDagTab().doc);
    expect(activeDagTab().dirty).toBe(false);
    expect(hasDirtyDrafts()).toBe(false);

    const cleanEv = new Event("beforeunload", { cancelable: true });
    window.dispatchEvent(cleanEv);
    expect(cleanEv.defaultPrevented).toBe(false);
    cleanup();

    // Multi-tab create, switch, and close
    createNewDagTab("tiny-dense");
    expect(drafts.get().dags).toHaveLength(2);
    const secondId = activeDagTab().tabId;
    selectDagTab(firstTab.tabId);
    expect(activeDagTab().tabId).toBe(firstTab.tabId);
    closeDagTab(secondId);
    expect(drafts.get().dags).toHaveLength(1);

    createNewNotebookTab();
    expect(drafts.get().notebooks).toHaveLength(2);
  });

  it("hydrates the clean starter DAG input model when models load and never fakes a selected model in the inspector", () => {
    // Initially before models load, starter DAG has an empty model
    expect(activeDagTab().doc.nodes[0]?.arguments?.model).toBe("");
    expect(activeDagTab().dirty).toBe(false);

    // Once models load, the clean starter DAG fills in the active model without marking the tab dirty
    models.set({
      root: "/models",
      list: [
        { id: "tiny-dense", support: { status: "ok" } } as unknown as (typeof models extends { get(): { list: (infer M)[] } } ? M : never),
      ],
      current: "tiny-dense",
    });
    expect(activeDagTab().doc.nodes[0]?.arguments?.model).toBe("tiny-dense");
    expect(activeDagTab().dirty).toBe(false);

    // If a graph still has an empty input model, Compositor's inspector shows "(select model)" instead of pretending a model is picked
    render(
      <Compositor
        graph={DEFAULT_DAG}
        onChangeGraph={vi.fn()}
        onOpenScript={vi.fn()}
        onScheduleWorkflow={vi.fn()}
      />,
    );
    const selects = screen.getAllByRole("combobox") as HTMLSelectElement[];
    const modelSelect = selects.find((s) => Array.from(s.options).some((o) => o.text === "(select model)"));
    expect(modelSelect).toBeTruthy();
    expect(modelSelect!.value).toBe("");
  });

  it("persists and hydrates Observatory FlowReports through IndexedDB store", async () => {
    const fakeReport = {
      model_id: "tiny-dense",
      quant_label: "fp32",
      prompt: "hello",
      edited_text: "world",
      arch: { n_layers: 4 },
      pca: { explained: [0.6, 0.3] },
      steps: [{ entropy: 1.2, kl_from_base: 0.15 }],
    } as unknown as FlowReport;

    cacheSlotReport(2, fakeReport);
    slotReportCache.clear();
    expect(slotReportCache.has(2)).toBe(false);

    const restored = await hydrateSlotReports();
    expect(restored.get(2)?.model_id).toBe("tiny-dense");
    expect(slotReportCache.get(2)?.edited_text).toBe("world");
  });

  it("renders DocTabBar with dirty indicator, close button, and + New action", () => {
    const onSelect = vi.fn();
    const onClose = vi.fn();
    const onNew = vi.fn();
    render(
      <DocTabBar
        label="Open DAGs"
        tabs={[
          { tabId: "t1", title: "Alpha DAG", dirty: true },
          { tabId: "t2", title: "Beta DAG", dirty: false },
        ]}
        activeTabId="t1"
        lastSavedAt={Date.now()}
        onSelect={onSelect}
        onClose={onClose}
        onNew={onNew}
      />,
    );
    expect(screen.getByLabelText("Unsaved changes")).toBeTruthy();
    fireEvent.click(screen.getByRole("tab", { name: "Beta DAG" }));
    expect(onSelect).toHaveBeenCalledWith("t2");
    fireEvent.click(screen.getByRole("button", { name: "Close Beta DAG" }));
    expect(onClose).toHaveBeenCalledWith("t2");
    fireEvent.click(screen.getByRole("button", { name: "+ New" }));
    expect(onNew).toHaveBeenCalledTimes(1);
  });
});

describe("Phase C — Live SSE DAG Streaming & Mid-Flight Cancel", () => {
  it("runs workflows with wait:false, streams wave/node SSE events, and cancels via workflow_cancel", async () => {
    const runId = "wf-live-123";
    mockCall.mockImplementation(async (op: string) => {
      if (op === OP.workflow_list) return { workflows: [] };
      if (op === OP.workflow_run) {
        return {
          run: {
            run_id: runId,
            workflow_id: DEFAULT_DAG.id,
            workflow_name: DEFAULT_DAG.name,
            state: "running",
            elapsed_ms: 0,
            waves_total: 3,
            nodes_total: 4,
            nodes_done: 0,
            node_results: {},
            outputs: {},
            artifacts: [],
          },
        };
      }
      if (op === OP.workflow_cancel) {
        return {
          run: {
            run_id: runId,
            workflow_id: DEFAULT_DAG.id,
            workflow_name: DEFAULT_DAG.name,
            state: "cancelled",
            elapsed_ms: 42,
            waves_total: 3,
            nodes_total: 4,
            nodes_done: 1,
            node_results: {},
            outputs: {},
            artifacts: [],
            error: "cancelled by caller",
          },
        };
      }
      return {};
    });

    render(
      <Compositor
        graph={DEFAULT_DAG}
        onChangeGraph={vi.fn()}
        onOpenScript={vi.fn()}
        onScheduleWorkflow={vi.fn()}
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: "▸ Run" }));

    await waitFor(() => {
      expect(mockCall).toHaveBeenCalledWith(
        OP.workflow_run,
        expect.objectContaining({ wait: false }),
      );
    });

    // Live Stop button appears while streaming
    const stopBtn = await screen.findByRole("button", { name: "■ Stop" });
    expect(stopBtn).toBeTruthy();

    // Stream live wave & node SSE events
    act(() => {
      dispatch({
        seq: 10,
        topic: `workflow:${runId}`,
        kind: "wave_started",
        at_ms: 100,
        data: { run_id: runId, wave_index: 2, waves_total: 3, nodes: ["tok_1", "gen_1"] },
      });
      dispatch({
        seq: 11,
        topic: `workflow:${runId}`,
        kind: "node_done",
        at_ms: 120,
        data: { run_id: runId, node_id: "tok_1", duration_ms: 12, target_node: "local", artifact_uri: "tachibana://artifact/art-1" },
      });
    });

    await waitFor(() => {
      expect(screen.getByText(/Wave 2\/3/)).toBeTruthy();
      expect(screen.getByText(/tok_1 done in 12 ms/)).toBeTruthy();
    });

    // Click Stop -> triggers workflow_cancel
    fireEvent.click(stopBtn);
    await waitFor(() => {
      expect(mockCall).toHaveBeenCalledWith(OP.workflow_cancel, { run_id: runId });
    });
  });
});

describe("Phase C — Unified Artifact & Experiment Lineage Hub", () => {
  it("computes structural and numeric deltas between two artifact payloads", () => {
    const diffs = computeArtifactDiff(
      { loss: 2.5, model: "a", removed_key: true },
      { loss: 1.75, model: "a", added_key: "ok" },
    );
    expect(diffs).toEqual([
      { path: "added_key", kind: "added", a: undefined, b: "ok" },
      { path: "loss", kind: "changed", a: 2.5, b: 1.75, delta: -0.75 },
      { path: "removed_key", kind: "removed", a: true, b: undefined },
    ]);
  });

  it("renders unified artifacts, supports inspect, A/B compare, and Fork in DAG", async () => {
    mockCall.mockImplementation(async (op: string, args: Record<string, unknown>) => {
      if (op === OP.artifacts_list) {
        return {
          artifacts: [
            {
              id: "art-1",
              uri: "tachibana://artifact/art-1",
              kind: "workflow_output",
              title: "Eval Run Alpha",
              op: OP.workflow_run,
              run_id: "wf-a",
              created_utc: "2026-12-12T10:00:00Z",
              summary: "alpha summary",
            },
            {
              id: "art-2",
              uri: "tachibana://artifact/art-2",
              kind: "workflow_output",
              title: "Eval Run Beta",
              op: OP.workflow_run,
              run_id: "wf-b",
              created_utc: "2026-12-12T10:05:00Z",
              summary: "beta summary",
            },
          ],
        };
      }
      if (op === OP.harness_list) return { runs: [] };
      if (op === OP.artifact_read) {
        return {
          artifact: {
            id: args.id,
            uri: args.id,
            data: args.id === "tachibana://artifact/art-1" ? { ppl: 12.4 } : { ppl: 9.8 },
          },
        };
      }
      return {};
    });

    const qc = createTachibanaQueryClient();
    render(
      <QueryClientProvider client={qc}>
        <ArtifactsView />
      </QueryClientProvider>,
    );

    expect(await screen.findByText("Eval Run Alpha")).toBeTruthy();
    expect(screen.getByText("Eval Run Beta")).toBeTruthy();

    // Pin A and B -> opens Compare A/B diff showing numeric delta
    fireEvent.click(screen.getAllByRole("button", { name: "A" })[0]!);
    await waitFor(() => expect(screen.getByRole("button", { name: /Compare A\/B \(A/ })).toBeTruthy());
    fireEvent.click(screen.getAllByRole("button", { name: "B" })[1]!);
    await waitFor(() => expect(screen.getByText(/-2\.6000/)).toBeTruthy());

    // Fork in DAG opens a new DAG tab wired to artifact_read
    const forkBtns = screen.getAllByRole("button", { name: "Fork DAG" });
    fireEvent.click(forkBtns[0]!);
    expect(drafts.get().dags).toHaveLength(2);
    expect(activeDagTab().doc.name).toContain("Eval Run Alpha");
    expect(activeDagTab().doc.nodes[0]?.op).toBe(OP.artifact_read);
  });
});
