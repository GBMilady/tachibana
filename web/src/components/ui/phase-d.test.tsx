// Phase D tests: hardware-agnostic backend Target Profiles, dynamic active model resolution,
// pluggable extension registries (Views, Lab Result Renderers, 3D Observatory Scenes), and
// dynamic Harness Playbooks launched from saved DAG workflows and TachibanaScript notebooks.

import { QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import * as THREE from "three";
import { afterEach, describe, expect, it, vi } from "vitest";
import type * as BusClient from "../../bus/client";
import { createTachibanaQueryClient } from "../../bus/query";
import { buildObservatoryScene } from "../../explore/scenes";
import type { SceneBuildInput } from "../../explore/scenes";
import { OP } from "../../gen/ids";
import {
  activeModelId,
  findResultRenderer,
  findSectionRenderer,
  getWorkbenchView,
  listCustomObservatoryScenes,
  registerObservatoryScene,
  registerResultRenderer,
  registerWorkbenchView,
  targetProfileOf,
} from "../../sdk";
import { listCustomWebViews } from "../../shell/viewRegistry";
import { models } from "../../store/models";
import type { Shown } from "../../store/lab";
import type { Model } from "../../types/common";
import { HarnessView } from "../../views/HarnessView";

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
});

describe("Phase D — Hardware-Agnostic Target Profiles & Dynamic Active Model", () => {
  it("resolves structured target_profile fields and falls back gracefully without hardcoded hardware labels", () => {
    const customModel = {
      id: "orin-q4",
      display_name: "Orin Q4",
      support: { status: "ok" },
      n64_tps: null,
      rdram_mb: null,
      quant_line: "INT4-AWQ",
      target_profile: {
        target_label: "Jetson Orin",
        host_label: "Workstation",
        memory_unit: "GiB",
        est_tok_s: 84.5,
        memory_mb: 3.2,
        quant_scheme: "INT4-AWQ",
      },
    } as unknown as Model;

    const tp = targetProfileOf(customModel);
    expect(tp).toEqual({
      targetLabel: "Jetson Orin",
      hostLabel: "Workstation",
      memoryUnit: "GiB",
      estTokS: 84.5,
      memoryMb: 3.2,
      quantScheme: "INT4-AWQ",
    });

    const fallback = targetProfileOf({ id: "plain", support: { status: "ok" }, n64_tps: 12, rdram_mb: 4 } as unknown as Model);
    expect(fallback.targetLabel).toBe("Target");
    expect(fallback.hostLabel).toBe("Host");
    expect(fallback.memoryUnit).toBe("MB");
    expect(fallback.estTokS).toBe(12);

    models.set({ root: "/tmp", list: [customModel], current: "" });
    expect(activeModelId()).toBe("orin-q4");
  });
});

describe("Phase D — Pluggable Extension Registries (Views, Result Renderers, 3D Scenes)", () => {
  it("registers and unregisters custom Workbench Views dynamically", () => {
    const CustomPane = () => <div>Plugin Workspace</div>;
    const unregister = registerWorkbenchView({
      id: "custom-telemetry",
      title: "Custom Telemetry",
      shortName: "Telemetry",
      key: "T",
      group: "research",
      kind: "web",
      tipTitle: "Custom Telemetry",
      tipBody: "Plugin view registered at runtime.",
      defaultInfo: "plugin",
      component: CustomPane,
    });

    expect(getWorkbenchView("custom-telemetry")?.component).toBe(CustomPane);
    expect(listCustomWebViews().map((v) => v.id)).toContain("custom-telemetry");

    unregister();
    expect(getWorkbenchView("custom-telemetry")).toBeUndefined();
    expect(listCustomWebViews().map((v) => v.id)).not.toContain("custom-telemetry");
  });

  it("registers custom Lab Result Renderers by section kind and schema/op", () => {
    const offSection = registerResultRenderer({
      id: "custom-waveform",
      sectionKind: "waveform_plot",
      renderSection: () => <div>Waveform</div>,
    });
    const offSchema = registerResultRenderer({
      id: "custom-bench",
      label: "Custom Chart",
      schema: "tachibana/custom-bench/",
      renderResult: () => <div>Bench Chart</div>,
    });

    expect(findSectionRenderer("waveform_plot")?.id).toBe("custom-waveform");
    const fakeShown = {
      n: 1,
      view: { op: OP.bench, result_schema: "tachibana/custom-bench/v1", sections: [], actions: [], result: {}, summary: [], title: "t" },
    } as unknown as Shown;
    expect(findResultRenderer(fakeShown)?.id).toBe("custom-bench");

    offSection();
    offSchema();
    expect(findSectionRenderer("waveform_plot")).toBeUndefined();
    expect(findResultRenderer(fakeShown)).toBeUndefined();
  });

  it("registers and dispatches custom 3D Observatory Scenes through buildObservatoryScene", () => {
    const buildSpy = vi.fn(() => ({
      root: new THREE.Group(),
      animatedMaterials: [],
      pickables: [],
      instanceMeta: new Map(),
      defaultCamera: { pos: new THREE.Vector3(0, 5, 10), target: new THREE.Vector3(0, 0, 0) },
      dispose: () => undefined,
    }));

    const off = registerObservatoryScene({
      id: "hyperbolic-disk",
      label: "Poincaré Disk",
      key: "P",
      description: "Custom hyperbolic latent manifold scene.",
      build: buildSpy,
    });

    expect(listCustomObservatoryScenes().map((s) => s.id)).toContain("hyperbolic-disk");
    const built = buildObservatoryScene({ mode: "hyperbolic-disk" } as unknown as SceneBuildInput);
    expect(buildSpy).toHaveBeenCalledTimes(1);
    expect(built.root).toBeInstanceOf(THREE.Group);

    off();
    expect(listCustomObservatoryScenes().map((s) => s.id)).not.toContain("hyperbolic-disk");
  });
});

describe("Phase D — Dynamic Harness Playbooks from Saved DAGs & Notebooks", () => {
  it("switches Playbook Source to Saved DAG Workflow or Saved Notebook and launches with dynamic active model", async () => {
    models.set({
      root: "/models",
      list: [{ id: "dyn-model-7b", display_name: "Dyn 7B", support: { status: "ok" } } as unknown as Model],
      current: "dyn-model-7b",
    });

    mockCall.mockImplementation(async (op: string) => {
      if (op === OP.harness_list) return { runs: [] };
      if (op === OP.artifacts_list) return { artifacts: [] };
      if (op === OP.workflow_list) {
        return { workflows: [{ id: "tpl-circuit-observatory", name: "Circuit Observatory DAG", builtin: true }] };
      }
      if (op === OP.notebook_list) {
        return { notebooks: [{ id: "nb-circuit-interp", name: "Circuit Interp Notebook", builtin: true }] };
      }
      if (op === OP.harness_run) return { run: { run_id: "hrn-dyn-1" } };
      return {};
    });

    const qc = createTachibanaQueryClient();
    render(
      <QueryClientProvider client={qc}>
        <HarnessView />
      </QueryClientProvider>,
    );

    // Model input dynamically defaults to active selected model (never hardcoded)
    expect((screen.getByLabelText("Model") as HTMLInputElement).value).toBe("dyn-model-7b");

    // Wait for workflow & notebook lists to load, then switch to Saved DAG Workflow
    await waitFor(() => expect(screen.getByText(/Saved DAG Workflow \(1\)/)).toBeTruthy());
    fireEvent.change(screen.getByLabelText("Playbook Source"), { target: { value: "workflow" } });
    fireEvent.click(screen.getByRole("button", { name: /Launch Playbook/ }));

    await waitFor(() => {
      expect(mockCall).toHaveBeenCalledWith(
        OP.harness_run,
        expect.objectContaining({ workflow_id: "tpl-circuit-observatory", model: "dyn-model-7b" }),
      );
    });

    // Switch to Saved Notebook and launch
    fireEvent.change(screen.getByLabelText("Playbook Source"), { target: { value: "notebook" } });
    fireEvent.click(screen.getByRole("button", { name: /Launch Playbook/ }));

    await waitFor(() => {
      expect(mockCall).toHaveBeenCalledWith(
        OP.harness_run,
        expect.objectContaining({ notebook_id: "nb-circuit-interp", model: "dyn-model-7b" }),
      );
    });
  });
});
