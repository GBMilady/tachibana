import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import * as THREE from "three";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { call } from "../bus/client";
import type * as Client from "../bus/client";
import { OP } from "../gen/ids";
import { models } from "../store/models";
import { computeCompare } from "./compare";
import Explorer from "./Explorer";
import { buildObservatoryLabels, createLabelSprite, disposeLabelsGroup } from "./labels3d";
import { readPalette } from "./palette";
import { getCustomObservatoryScene } from "./sceneRegistry";
import { computeObservatoryAnchors } from "./scenes/shared";
import {
  addNeuronEdit,
  addNeuronEdits,
  clearInterventions,
  clearSlot,
  explore,
  exportRecipeJson,
  exportSlotsBundleJson,
  importRecipeJson,
  importSlotsBundleJson,
  loadFromSlot,
  parseUnitIndices,
  patchExplore,
  pinCompare,
  renameSlot,
  saveToSlot,
  SLOT_COUNT,
  toggleExpertIntervention,
} from "./store";
import type { FlowReport } from "./types";

vi.mock("../bus/client", async (original) => ({ ...(await original<typeof Client>()), call: vi.fn(), cancel: vi.fn() }));

const SAMPLE_REPORT: FlowReport = {
  schema: "lain-eval/trace-flow/v1",
  model_id: "tiny-moe",
  quant_label: "FP32",
  exact: true,
  top_k: 2,
  arch: {
    n_layers: 2,
    dim: 8,
    n_heads: 2,
    n_kv_heads: 1,
    hidden_dim: 16,
    shared_hidden_dim: 8,
    moe_hidden_dim: 8,
    n_experts: 4,
    n_experts_active: 2,
    is_moe: true,
    has_anchor: false,
    unet_skips: true,
    x0_residual: true,
    parallel_attn_ffn: false,
    kv_sliding_window: 16,
    kv_global_period: 2,
    vocab_size: 64,
  },
  depths: ["embed", "resid_post.0", "resid_post.1", "final_norm"],
  prompt_len: 2,
  has_edits: true,
  compare_base: true,
  pca: {
    explained: [0.52, 0.28, 0.12],
    total_variance: 4.5,
    mean_norm: 2.1,
    components: [
      [1, 0, 0, 0, 0, 0, 0, 0],
      [0, 1, 0, 0, 0, 0, 0, 0],
      [0, 0, 1, 0, 0, 0, 0, 0],
    ],
    mean: [0, 0, 0, 0, 0, 0, 0, 0],
  },
  cloud: [
    { token: 1, piece: "Wired", class: "merged", pos: [0.5, 0.2, -0.1], norm: 1.2 },
    { token: 2, piece: "Lain", class: "merged", pos: [-0.4, 0.6, 0.3], norm: 1.4 },
  ],
  dose_vectors: [{ site: "resid_post.0", label: "probe", scale: 1.5, norm: 1.0, dir: [0.8, 0.2, 0.1] }],
  base_text: "hello",
  edited_text: "wired",
  first_difference: 0,
  steps: [
    {
      step: 0,
      is_generated: false,
      token: 1,
      piece: "The",
      entropy: 1.2,
      top_logits: [{ id: 2, piece: " Wired", prob: 0.72, logprob: -0.32 }],
      base_token: 1,
      base_piece: "The",
      kl_from_base: 0.14,
      diverged: false,
      trajectory: [[0, 0, 0], [0.4, 0.1, 0.2], [0.8, 0.5, 0.1], [0.9, 0.6, 0.2]],
      base_trajectory: [[0, 0, 0], [0.2, 0.1, 0.1], [0.5, 0.3, 0.0], [0.6, 0.4, 0.1]],
      depth_norms: [1.0, 1.4, 1.8, 1.9],
      depth_deltas: [0, 0.22, 0.35, 0.38],
      depth_cos_x0: [1.0, 0.7, 0.5, 0.45],
      depth_lens: [
        [{ id: 2, piece: " Wired", prob: 0.2, logprob: -1.6 }],
        [{ id: 2, piece: " Wired", prob: 0.45, logprob: -0.8 }],
        [{ id: 2, piece: " Wired", prob: 0.72, logprob: -0.32 }],
        [{ id: 2, piece: " Wired", prob: 0.72, logprob: -0.32 }],
      ],
      depth_entropy: [2.4, 1.9, 1.2, 1.2],
      layers: [
        {
          layer: 0,
          attn_norm: 0.5,
          ffn_norm: 0.7,
          resid_norm: 1.4,
          attn_delta: 0.01,
          ffn_delta: 0.2,
          sparsity: 0.65,
          max_act: 2.3,
          mean_act: 0.4,
          bins: [0.2, 1.5, 0.1, 2.3],
          base_bins: [0.2, 1.0, 0.1, 1.8],
          top_neurons: [{ index: 3, target: "ffn", expert: 0, value: 2.3, base_value: 1.8 }],
          router: { selected: [0, 2], weights: [0.6, 0.4], logits: [1.2, 0.1, 0.8, -0.3] },
          attn_edges: [{ head: 0, from: 0, weight: 1.0 }],
          head_entropy: [0.0, 0.0],
        },
        {
          layer: 1,
          attn_norm: 0.6,
          ffn_norm: 0.8,
          resid_norm: 1.8,
          attn_delta: 0.08,
          ffn_delta: 0.24,
          sparsity: 0.7,
          max_act: 1.9,
          mean_act: 0.3,
          bins: [0.4, 0.9, 1.9, 0.2],
          base_bins: [0.4, 0.8, 1.5, 0.2],
          top_neurons: [{ index: 5, target: "shared", value: 1.9, base_value: 1.5 }],
          router: { selected: [1, 3], weights: [0.55, 0.45], logits: [0.1, 1.1, 0.2, 0.9] },
          attn_edges: [{ head: 1, from: 0, weight: 1.0 }],
          head_entropy: [0.0, 0.0],
        },
      ],
    },
    {
      step: 1,
      is_generated: true,
      token: 2,
      piece: "wired",
      logprob: -0.32,
      entropy: 0.9,
      top_logits: [{ id: 3, piece: ".", prob: 0.81, logprob: -0.21 }],
      base_token: 4,
      base_piece: "hello",
      kl_from_base: 0.85,
      diverged: true,
      trajectory: [[0.1, 0.2, 0], [0.5, 0.3, 0.2], [1.1, 0.7, 0.4], [1.2, 0.8, 0.5]],
      base_trajectory: [[0.1, 0.2, 0], [0.3, 0.2, 0.1], [0.6, 0.4, 0.1], [0.7, 0.4, 0.1]],
      depth_norms: [1.1, 1.5, 2.0, 2.1],
      depth_deltas: [0, 0.31, 0.62, 0.68],
      depth_cos_x0: [1.0, 0.6, 0.4, 0.35],
      depth_lens: [
        [{ id: 3, piece: ".", prob: 0.25, logprob: -1.4 }],
        [{ id: 3, piece: ".", prob: 0.55, logprob: -0.6 }],
        [{ id: 3, piece: ".", prob: 0.81, logprob: -0.21 }],
        [{ id: 3, piece: ".", prob: 0.81, logprob: -0.21 }],
      ],
      depth_entropy: [2.1, 1.5, 0.9, 0.9],
      layers: [
        {
          layer: 0,
          attn_norm: 0.55,
          ffn_norm: 0.72,
          resid_norm: 1.5,
          attn_delta: 0.04,
          ffn_delta: 0.25,
          sparsity: 0.62,
          max_act: 2.5,
          mean_act: 0.42,
          bins: [0.3, 2.5, 0.2, 1.9],
          top_neurons: [{ index: 1, target: "ffn", expert: 0, value: 2.5 }],
          router: { selected: [0, 2], weights: [0.65, 0.35], logits: [1.4, 0.0, 0.7, -0.2] },
          attn_edges: [{ head: 0, from: 0, weight: 0.7 }, { head: 0, from: 1, weight: 0.3 }],
          head_entropy: [0.61, 0.44],
        },
        {
          layer: 1,
          attn_norm: 0.64,
          ffn_norm: 0.88,
          resid_norm: 2.0,
          attn_delta: 0.11,
          ffn_delta: 0.32,
          sparsity: 0.68,
          max_act: 2.1,
          mean_act: 0.36,
          bins: [0.5, 1.1, 2.1, 0.4],
          top_neurons: [{ index: 2, target: "shared", value: 2.1 }],
          router: { selected: [1, 3], weights: [0.5, 0.5], logits: [0.2, 1.0, 0.1, 1.0] },
          attn_edges: [{ head: 1, from: 0, weight: 0.55 }, { head: 1, from: 1, weight: 0.45 }],
          head_entropy: [0.68, 0.69],
        },
      ],
    },
  ],
};

beforeEach(() => {
  localStorage.clear();
  clearInterventions();
  for (let i = 0; i < SLOT_COUNT; i++) clearSlot(i);
  patchExplore({
    model: "tiny-moe",
    report: null,
    snapshots: [],
    step: 0,
    depthIndex: -1,
    traverseT: 1.0,
    mode: "lattice",
    speed: 0.2,
    followCam: false,
    showLabels: true,
    bloomStrength: 0.65,
    cameraPreset: "iso",
    cameraSignal: 0,
    compareA: null,
    compareB: null,
    playing: false,
  });
  models.set({
    root: "tests/fixtures/root_tiny",
    current: "tiny-moe",
    list: [
      { id: "tiny-moe", display_name: "tiny-moe", arch: "MoE", is_moe: true, n_experts: 4, support: { status: "ok" }, rdram_mb: 1, n64_tps: 30 } as never,
    ],
  });
  vi.mocked(call).mockReset();
  vi.mocked(call).mockImplementation(async (op: string) => {
    if (op === OP.prompts) return { prompts: [] } as never;
    if (op === OP.trace_flow) return { report: SAMPLE_REPORT } as never;
    return {} as never;
  });
});

afterEach(() => {
  cleanup();
});

describe("3D Observatory", () => {
  it("always renders the 3D scene palette on an obsidian-black void background", () => {
    const p = readPalette();
    expect(p.light).toBe(false);
    const lum = p.surface.r * 0.2126 + p.surface.g * 0.7152 + p.surface.b * 0.0722;
    expect(lum).toBeLessThan(0.05);
  });

  it("enforces native N64-QAT precision and disables FP32 on QAT-only checkpoints", () => {
    models.set({
      root: "/tmp/models",
      current: "qat-sf-moe",
      list: [
        {
          id: "qat-sf-moe",
          display_name: "ScaleFree MoE",
          arch: "MoE",
          tag: "MoE",
          family: "MoE",
          stage: "phase2",
          geometry: "10L d320",
          quant_line: "T3 scale-free, BF8 act",
          notes: "",
          dir: "/tmp/models/qat-sf-moe",
          params: 16_000_000,
          n64_tps: 45,
          rdram_mb: 4.9,
          val_ce: 3.08,
          seq_len: 512,
          is_moe: true,
          n_experts: 10,
          native_top_k: 4,
          support: { status: "ok" },
          precision: {
            native_quant: "n64",
            quant_scheme: "T3-SF + BF8 + KV8",
            is_qat_trained: true,
            is_scalefree_ternary: true,
            supports_fp32: false,
            supports_n64: true,
            supported_precisions: ["n64"],
            can_compare_fp32_same_model: false,
            note: "QAT-only checkpoint",
          },
        },
      ],
    });
    patchExplore({ model: "", quant: "fp32" });
    render(<Explorer />);
    expect(explore.get().quant).toBe("n64");
    const fpBtn = screen.getByRole("button", { name: "FP32" }) as HTMLButtonElement;
    expect(fpBtn.disabled).toBe(true);
    expect(screen.getByText(/QAT-only checkpoint/i)).toBeTruthy();
  });

  it("parses multi-unit lists and ranges and stages batch neuron surgery", () => {
    expect(parseUnitIndices("12, 45, 60..62")).toEqual([12, 45, 60, 61, 62]);
    expect(parseUnitIndices("5-3, 5")).toEqual([3, 4, 5]);
    expect(parseUnitIndices("bad")).toEqual([]);
    addNeuronEdits("ablate", 1, "ffn", [10, 11, 12], 0);
    const iv = explore.get().interventions[0];
    expect(iv?.kind).toBe("ablate");
    expect(iv && "indices" in iv ? iv.indices : []).toEqual([10, 11, 12]);
  });

  it("stages neuron surgery, MoE overrides, and round-trips recipes cleanly", () => {
    addNeuronEdit("ablate", 0, "ffn", 12, 1);
    addNeuronEdit("boost", 1, "shared", 4, undefined, 3.0);
    toggleExpertIntervention("force_experts", 0, 2);
    const json = exportRecipeJson();
    clearInterventions();
    expect(explore.get().interventions).toHaveLength(0);
    expect(importRecipeJson(json)).toBe(true);
    expect(explore.get().interventions).toHaveLength(3);
  });

  it("runs trace_flow in default Holo Lattice mode, switches all 6 3D modes, and renders Steered vs Base telemetry", async () => {
    render(<Explorer />);
    expect(explore.get().mode).toBe("lattice");
    expect(explore.get().speed).toBe(0.2);

    fireEvent.click(screen.getByRole("button", { name: /Run Trace/i }));

    await waitFor(() => {
      expect(explore.get().report?.model_id).toBe("tiny-moe");
    });

    expect(screen.getByText("Steered vs Base")).toBeTruthy();
    expect(screen.getAllByText("wired").length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText("hello")).toBeTruthy();

    // Toggle 3rd-person chase camera
    fireEvent.click(screen.getByRole("button", { name: /3rd-Person/i }));
    expect(explore.get().followCam).toBe(true);

    for (const name of [/Cathedral/, /Stream/, /Neurons/, /Cascade/, /Galaxy/, /Holo Lattice/]) {
      fireEvent.click(screen.getByRole("button", { name }));
    }
    expect(explore.get().mode).toBe("lattice");
  });

  it("saves, loads, renames, bundles across 12 slots, and computes A/B interpretability comparisons", async () => {
    // Build a second modified report for Run B with shifted activations and a diverged token
    const reportB: FlowReport = JSON.parse(JSON.stringify(SAMPLE_REPORT)) as FlowReport;
    reportB.quant_label = "N64-QAT";
    reportB.steps[1]!.token = 9;
    reportB.steps[1]!.piece = "navi";
    reportB.steps[1]!.layers[0]!.top_neurons[0]!.value = 5.4;
    reportB.steps[1]!.layers[0]!.router!.selected = [1, 3];

    patchExplore({ report: SAMPLE_REPORT, quant: "fp32", step: 1 });
    saveToSlot(0, "FP32 Baseline");
    patchExplore({ report: reportB, quant: "n64", step: 1 });
    saveToSlot(1, "N64 Quantized");
    renameSlot(1, "N64-QAT Run");

    expect(explore.get().slots[0]?.name).toBe("FP32 Baseline");
    expect(explore.get().slots[1]?.name).toBe("N64-QAT Run");

    // Bundle JSON roundtrip
    const bundle = exportSlotsBundleJson();
    clearSlot(0);
    expect(explore.get().slots[0]).toBeNull();
    expect(importSlotsBundleJson(bundle)).toBe(true);
    expect(explore.get().slots[0]?.name).toBe("FP32 Baseline");

    // Re-hydrate slot 0 report and test load + A/B compare engine
    patchExplore({ report: SAMPLE_REPORT, quant: "fp32" });
    saveToSlot(0, "FP32 Baseline");
    loadFromSlot(0);
    expect(explore.get().quant).toBe("fp32");

    const cmp = computeCompare(SAMPLE_REPORT, "S01 FP32", reportB, "S02 N64", 1);
    expect(cmp.firstTokenDiff).toBe(1);
    expect(cmp.perLayer[1]?.routerJaccard).toBe(0);
    expect(cmp.topNeuronShifts[0]?.delta).toBeCloseTo(2.9, 2);

    // Pin A & B and verify Compare A/B tab renders quantitative diff
    pinCompare("A", 0);
    pinCompare("B", 1);
    render(<Explorer />);
    fireEvent.click(screen.getByRole("button", { name: /Compare A\/B/i }));
    expect(screen.getByText("Divergence Summary")).toBeTruthy();
    expect(screen.getByText("Layer Residual Drift & Router")).toBeTruthy();
    expect(screen.getByText(/Top Neuron Shifts/)).toBeTruthy();
  });

  it("handles labels3d safely in jsdom when 2D canvas context is unavailable and builds hi-DPI sprites when available", () => {
    const palette = readPalette();

    // jsdom has no native 2D canvas backend -> must guard cleanly with zero errors
    const getCtxSpy = vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null);
    try {
      expect(createLabelSprite("L0", "Wired 45%", palette)).toBeNull();
      const emptyLattice = buildObservatoryLabels(SAMPLE_REPORT, 0, "lattice", palette);
      expect(emptyLattice).toBeInstanceOf(THREE.Group);
      expect(emptyLattice.children).toHaveLength(0);

      const emptyCathedral = buildObservatoryLabels(SAMPLE_REPORT, 1, "cathedral", palette);
      expect(emptyCathedral).toBeInstanceOf(THREE.Group);
      expect(emptyCathedral.children).toHaveLength(0);

      const emptyNull = buildObservatoryLabels(null, 0, "lattice", palette);
      expect(emptyNull.children).toHaveLength(0);
    } finally {
      getCtxSpy.mockRestore();
    }

    // Verify exact shared anchor alignment for lattice & cathedral
    const latticeAnchors = computeObservatoryAnchors(SAMPLE_REPORT, 0, "lattice");
    expect(latticeAnchors.layers.map((l) => l.tag)).toEqual(["embed", "L0", "L1", "final"]);
    expect(latticeAnchors.cometCallout?.text).toContain("The");
    expect(latticeAnchors.cometCallout?.subtext).toContain("Wired");

    const cathedralAnchors = computeObservatoryAnchors(SAMPLE_REPORT, 1, "cathedral");
    expect(cathedralAnchors.layers.map((l) => l.tag)).toEqual(["embed", "L0", "L1", "final"]);
    expect(cathedralAnchors.cometCallout?.text).toContain("wired");

    // Verify hi-DPI sprite generation + disposal tracking when a 2D context is available
    const mockGrad = { addColorStop: vi.fn() };
    const mockCtx = {
      font: "",
      fillStyle: "",
      strokeStyle: "",
      lineWidth: 1,
      textAlign: "center",
      textBaseline: "middle",
      measureText: vi.fn(() => ({ width: 54 })),
      setTransform: vi.fn(),
      clearRect: vi.fn(),
      createLinearGradient: vi.fn(() => mockGrad),
      beginPath: vi.fn(),
      moveTo: vi.fn(),
      lineTo: vi.fn(),
      quadraticCurveTo: vi.fn(),
      closePath: vi.fn(),
      fill: vi.fn(),
      stroke: vi.fn(),
      save: vi.fn(),
      restore: vi.fn(),
      clip: vi.fn(),
      fillRect: vi.fn(),
      fillText: vi.fn(),
    } as unknown as CanvasRenderingContext2D;

    const mockSpy = vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(mockCtx);
    try {
      const group = buildObservatoryLabels(SAMPLE_REPORT, 0, "lattice", palette, { anisotropy: 4 });
      // 4 layer plane tags (embed, L0, L1, final) + 1 comet head callout
      expect(group.children).toHaveLength(5);
      const first = group.children[0] as THREE.Sprite;
      expect(first).toBeInstanceOf(THREE.Sprite);
      expect(first.renderOrder).toBe(10);
      expect(first.material.depthTest).toBe(false);
      expect(first.material.map?.colorSpace).toBe(THREE.SRGBColorSpace);
      expect(first.material.map?.anisotropy).toBe(4);

      const texDispose = vi.spyOn(first.material.map!, "dispose");
      const matDispose = vi.spyOn(first.material, "dispose");
      disposeLabelsGroup(group);
      expect(texDispose).toHaveBeenCalledTimes(1);
      expect(matDispose).toHaveBeenCalledTimes(1);
      expect(group.children).toHaveLength(0);
    } finally {
      mockSpy.mockRestore();
    }
  });

  it("toggles 3D Labels and Bloom intensity pills live from the Viewport3D HUD", () => {
    render(<Explorer />);

    const labelsBtn = screen.getByRole("button", { name: "Labels" });
    expect(labelsBtn.getAttribute("aria-pressed")).toBe("true");
    expect(explore.get().showLabels).toBe(true);

    fireEvent.click(labelsBtn);
    expect(explore.get().showLabels).toBe(false);
    expect(labelsBtn.getAttribute("aria-pressed")).toBe("false");

    // Keyboard shortcut L also toggles Labels back on
    fireEvent.keyDown(window, { key: "l" });
    expect(explore.get().showLabels).toBe(true);

    // Bloom Off / Low / High intensity pills
    const offBtn = screen.getByRole("button", { name: "Off" });
    const lowBtn = screen.getByRole("button", { name: "Low" });
    const highBtn = screen.getByRole("button", { name: "High" });
    expect(lowBtn.getAttribute("aria-pressed")).toBe("true");

    fireEvent.click(offBtn);
    expect(explore.get().bloomStrength).toBe(0);
    expect(offBtn.getAttribute("aria-pressed")).toBe("true");

    fireEvent.click(highBtn);
    expect(explore.get().bloomStrength).toBeGreaterThan(0.9);
    expect(highBtn.getAttribute("aria-pressed")).toBe("true");

    fireEvent.click(lowBtn);
    expect(explore.get().bloomStrength).toBeGreaterThan(0);
    expect(explore.get().bloomStrength).toBeLessThan(0.8);
  });

  it("triggers smooth camera presets when clicking X, Y, Z, and Origin on the 3D Axis Orientation Gizmo", () => {
    render(<Explorer />);

    const sig0 = explore.get().cameraSignal;
    fireEvent.click(screen.getByRole("button", { name: /Side view \(X axis\)/i }));
    expect(explore.get().cameraPreset).toBe("side");
    expect(explore.get().cameraSignal).toBe(sig0 + 1);

    fireEvent.click(screen.getByRole("button", { name: /Top view \(Y axis\)/i }));
    expect(explore.get().cameraPreset).toBe("top");
    expect(explore.get().cameraSignal).toBe(sig0 + 2);

    fireEvent.click(screen.getByRole("button", { name: /Front view \(Z axis\)/i }));
    expect(explore.get().cameraPreset).toBe("front");
    expect(explore.get().cameraSignal).toBe(sig0 + 3);

    fireEvent.click(screen.getByRole("button", { name: /Reset camera to Isometric view/i }));
    expect(explore.get().cameraPreset).toBe("iso");
    expect(explore.get().cameraSignal).toBe(sig0 + 4);
  });

  it("registers the Hybrid Anatomy 3D scene (key 7) and switches mode via HUD button and shortcut", () => {
    const entry = getCustomObservatoryScene("hybrid");
    expect(entry).toBeDefined();
    expect(entry?.key).toBe("7");
    expect(entry?.label).toBe("Hybrid");

    render(<Explorer />);
    const hybridModeBtn = screen.getByRole("button", { name: /7\s*Hybrid/i });
    expect(hybridModeBtn).toBeTruthy();

    // Switch via keyboard shortcut 7
    fireEvent.keyDown(window, { key: "7" });
    expect(explore.get().mode).toBe("hybrid");

    // Switch back and verify HUD button also activates hybrid
    fireEvent.keyDown(window, { key: "1" });
    expect(explore.get().mode).toBe("lattice");
    fireEvent.click(hybridModeBtn);
    expect(explore.get().mode).toBe("hybrid");
  });

  it("switches Observatory deck tabs cleanly (Trace Timeline -> Flight Recorder -> Hybrid Anatomy -> Telemetry Stream) with zero console errors or inline styles", () => {
    const errSpy = vi.spyOn(console, "error").mockImplementation(() => {});
    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => {});

    try {
      const { container } = render(<Explorer />);

      // Filter out the expected jsdom WebGL context unavailable log from THREE.WebGLRenderer on mount
      const nonWebglMountErrors = errSpy.mock.calls.filter(
        (args) => !String(args[0] ?? "").includes("THREE.WebGLRenderer: Error creating WebGL context"),
      );
      expect(nonWebglMountErrors).toHaveLength(0);
      errSpy.mockClear();

      const timelineTab = screen.getByRole("tab", { name: "Trace Timeline" });
      const flightTab = screen.getByRole("tab", { name: "Flight Recorder" });
      const hybridTab = screen.getByRole("tab", { name: "Hybrid Anatomy" });
      const telemetryTab = screen.getByRole("tab", { name: "Telemetry Stream" });

      // Default tab is Trace Timeline
      expect(timelineTab.getAttribute("aria-selected")).toBe("true");
      expect(screen.getByLabelText("Replay and layer traversal controls")).toBeTruthy();

      // Switch to Flight Recorder
      fireEvent.click(flightTab);
      expect(flightTab.getAttribute("aria-selected")).toBe("true");
      expect(timelineTab.getAttribute("aria-selected")).toBe("false");
      expect(screen.getByLabelText("Flight recorder replay timeline")).toBeTruthy();
      expect(screen.getByRole("button", { name: "Load Demo / Refresh" })).toBeTruthy();
      expect(container.querySelector(".x3d-deck")?.querySelectorAll("[style]").length).toBe(0);

      // Switch to Hybrid Anatomy and click a layer to highlight in 3D
      fireEvent.click(hybridTab);
      expect(hybridTab.getAttribute("aria-selected")).toBe("true");
      expect(screen.getByLabelText("Hybrid architecture anatomy inspector")).toBeTruthy();
      expect(screen.getByText(/GDN\/SSM: 30/)).toBeTruthy();
      fireEvent.click(screen.getByRole("option", { name: "L3 QSA" }));
      expect(explore.get().depthIndex).toBe(4);
      expect(container.querySelector(".x3d-deck")?.querySelectorAll("[style]").length).toBe(0);

      // Switch to Telemetry Stream (HeatTokenStream + non-output LayerDiffStrip with KL guard)
      fireEvent.click(telemetryTab);
      expect(telemetryTab.getAttribute("aria-selected")).toBe("true");
      expect(screen.getByLabelText("Heat-shaded token stream")).toBeTruthy();
      expect(screen.getByText("NON-OUTPUT PROJECTION")).toBeTruthy();
      expect(screen.getByTestId("lds-kl-badge-L_early")).toBeTruthy();
      expect(container.querySelector(".x3d-deck")?.querySelectorAll("[style]").length).toBe(0);

      // Return to Trace Timeline
      fireEvent.click(timelineTab);
      expect(timelineTab.getAttribute("aria-selected")).toBe("true");
      expect(screen.getByLabelText("Replay and layer traversal controls")).toBeTruthy();

      expect(errSpy).not.toHaveBeenCalled();
      expect(warnSpy).not.toHaveBeenCalled();
    } finally {
      errSpy.mockRestore();
      warnSpy.mockRestore();
    }
  });
});
