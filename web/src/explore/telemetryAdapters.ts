// Pure adapters converting Observatory FlowReport traces (or calibrated idle previews)
// into props for HeatTokenStream and non-output LayerDiffStrip.

import type { HeatToken } from "../components/ui/HeatTokenStream";
import type {
  LayerDivergenceEvent,
  LayerProjection,
} from "../components/ui/LayerDiffStrip";
import type { FlowReport, LayerActivity } from "./types";

const PREVIEW_HEAT_TOKENS: readonly HeatToken[] = [
  {
    id: "preview-0",
    text: "<think>",
    n_gen: 1,
    turn_id: 1,
    in_think: true,
    valence: 0.032,
    turbulence: 0.18,
    confidence: 0.84,
    suppression_gap: 0.09,
    top_concept: "planning-frame",
  },
  {
    id: "preview-1",
    text: "Checking",
    n_gen: 2,
    turn_id: 1,
    in_think: true,
    valence: 0.048,
    turbulence: 0.24,
    confidence: 0.78,
    suppression_gap: 0.14,
    top_concept: "verification",
  },
  {
    id: "preview-2",
    text: " residual",
    n_gen: 3,
    turn_id: 1,
    in_think: true,
    valence: -0.068,
    turbulence: 0.52,
    confidence: 0.34,
    suppression_gap: 0.38,
    top_concept: "basis-shift",
  },
  {
    id: "preview-3",
    text: " drift.",
    n_gen: 4,
    turn_id: 1,
    in_think: true,
    valence: -0.135,
    turbulence: 0.71,
    confidence: 0.22,
    suppression_gap: 0.56,
    top_concept: "suppression-brake",
  },
  {
    id: "preview-4",
    text: "</think>",
    n_gen: 5,
    turn_id: 1,
    in_think: false,
    valence: 0.015,
    turbulence: 0.11,
    confidence: 0.92,
    suppression_gap: 0.06,
    top_concept: "boundary-close",
  },
  {
    id: "preview-5",
    text: " Telemetry",
    n_gen: 1,
    turn_id: 2,
    in_think: false,
    valence: 0.088,
    turbulence: 0.09,
    confidence: 0.91,
    suppression_gap: 0.05,
    top_concept: "status-report",
  },
  {
    id: "preview-6",
    text: " steady.",
    n_gen: 2,
    turn_id: 2,
    in_think: false,
    valence: 0.142,
    turbulence: 0.06,
    confidence: 0.96,
    suppression_gap: 0.03,
    top_concept: "consensus",
  },
];

const PREVIEW_LAYER_PROJECTIONS: readonly LayerProjection[] = [
  {
    depth: "L_early",
    layer_index: 2,
    label: "Early Residual",
    top_concepts: [
      { concept: "lexical-anchor", score: 0.64 },
      { concept: "context-frame", score: 0.41 },
    ],
    valence: 0.094,
    arousal: 0.58,
    suppression_gap: 0.41,
    basis_rotated: true,
    kl_divergence: 3.42,
  },
  {
    depth: "L_mid",
    layer_index: 16,
    label: "Mid Concept Basin",
    top_concepts: [
      { concept: "routing-consensus", score: 0.72 },
      { concept: "precision-gate", score: 0.53 },
    ],
    valence: 0.041,
    arousal: 0.46,
    suppression_gap: 0.22,
    kl_divergence: 1.18,
  },
  {
    depth: "L_surface",
    layer_index: 39,
    label: "Surface Logit Head",
    top_concepts: [
      { concept: "readout-calibration", score: 0.88 },
      { concept: "entropy-lock", score: 0.69 },
    ],
    valence: -0.028,
    arousal: 0.31,
    suppression_gap: 0.08,
    kl_divergence: 0.24,
  },
];

const PREVIEW_DIVERGENCE_EVENTS: readonly LayerDivergenceEvent[] = [
  {
    id: "preview-div-0",
    n_gen: 4,
    from_depth: "L_early",
    to_depth: "L_surface",
    gap: 0.33,
    delta_v: -0.122,
    brake_units: ["L16.u408", "L24.u091"],
    silent_units: ["L32.u112"],
  },
];

function clamp01(v: number): number {
  if (!Number.isFinite(v)) return 0;
  return Math.max(0, Math.min(1, v));
}

function structuralConceptsForLayer(layer: LayerActivity, depth: "L_early" | "L_mid" | "L_surface") {
  const concepts: Array<{ concept: string; score: number }> = [];
  if (depth === "L_early") {
    concepts.push({ concept: "input-projection", score: clamp01(layer.resid_norm / 3) });
  } else if (depth === "L_mid") {
    concepts.push({
      concept: layer.router ? "moe-routing-basin" : "residual-mixing",
      score: clamp01(layer.ffn_norm / Math.max(0.5, layer.resid_norm)),
    });
  } else {
    concepts.push({ concept: "surface-readout", score: clamp01(1 - layer.sparsity * 0.4) });
  }
  concepts.push({
    concept: layer.sparsity >= 0.6 ? "sparse-gating" : "dense-activation",
    score: clamp01(layer.sparsity),
  });
  return concepts;
}

/** Build live HeatTokenStream tokens from an active Observatory trace report, or calibrated preview tokens when idle. */
export function buildHeatTokensFromReport(report: FlowReport | null): readonly HeatToken[] {
  if (!report || report.steps.length === 0) {
    return PREVIEW_HEAT_TOKENS;
  }
  return report.steps.map((st, idx) => {
    const topProb = clamp01(st.top_logits[0]?.prob ?? 0.5);
    const kl = Math.max(0, st.kl_from_base ?? 0);
    const earlyProb = st.depth_lens[0]?.[0]?.prob ?? topProb;
    const suppressionGap = clamp01(st.diverged ? Math.max(kl, Math.abs(topProb - earlyProb)) : Math.abs(topProb - earlyProb));
    const turbulence = clamp01((st.entropy / 4) * 0.65 + Math.min(1, kl) * 0.35);
    const rawValence = (topProb - 0.5) * 0.32 - (st.diverged ? 0.085 : 0);
    const valence = Number(Math.max(-1, Math.min(1, rawValence)).toFixed(3));
    return {
      id: `step-${st.step}`,
      text: st.piece,
      n_gen: idx + 1,
      turn_id: 1,
      in_think: false,
      valence,
      turbulence: Number(turbulence.toFixed(3)),
      confidence: Number(topProb.toFixed(3)),
      suppression_gap: Number(suppressionGap.toFixed(3)),
      top_concept: st.diverged
        ? "steered-divergence"
        : st.is_generated
          ? "generated-readout"
          : "prompt-context",
    };
  });
}

/**
 * Build pure non-output hidden-layer divergence projections (`L_early -> L_mid -> L_surface`)
 * from an active FlowReport step, or calibrated preview projections when idle.
 */
export function buildLayerDiffFromReport(
  report: FlowReport | null,
  stepIndex: number,
): {
  layers: readonly LayerProjection[];
  events: readonly LayerDivergenceEvent[];
} {
  if (!report || report.steps.length === 0) {
    return {
      layers: PREVIEW_LAYER_PROJECTIONS,
      events: PREVIEW_DIVERGENCE_EVENTS,
    };
  }

  const clampedStep = Math.max(0, Math.min(stepIndex, report.steps.length - 1));
  const st = report.steps[clampedStep];
  if (!st || st.layers.length === 0) {
    return {
      layers: PREVIEW_LAYER_PROJECTIONS,
      events: PREVIEW_DIVERGENCE_EVENTS,
    };
  }

  const nLayers = st.layers.length;
  const earlyIdx = 0;
  const midIdx = Math.floor((nLayers - 1) / 2);
  const surfaceIdx = nLayers - 1;

  const pickEntries: Array<{ depth: "L_early" | "L_mid" | "L_surface"; layer: LayerActivity; depthSlot: number }> = [
    { depth: "L_early", layer: st.layers[earlyIdx]!, depthSlot: 1 },
    { depth: "L_mid", layer: st.layers[midIdx]!, depthSlot: Math.min(st.depth_entropy.length - 1, midIdx + 1) },
    { depth: "L_surface", layer: st.layers[surfaceIdx]!, depthSlot: Math.max(0, st.depth_entropy.length - 1) },
  ];

  const surfaceEnt = st.depth_entropy[st.depth_entropy.length - 1] ?? st.entropy;
  const layers: LayerProjection[] = pickEntries.map(({ depth, layer, depthSlot }) => {
    const ent = st.depth_entropy[depthSlot] ?? st.entropy;
    const delta = st.depth_deltas[depthSlot] ?? layer.ffn_delta;
    const cosX0 = st.depth_cos_x0[depthSlot] ?? 0.5;
    const klEstimate = Math.max(0, Math.abs(ent - surfaceEnt) + (depth === "L_early" ? 1.45 : 0));
    const valence = Number(Math.max(-1, Math.min(1, (0.5 - layer.sparsity) * 0.4 + (depth === "L_surface" && st.diverged ? -0.09 : 0.04))).toFixed(3));
    const arousal = Number(clamp01(layer.max_act / 4).toFixed(3));
    const suppressionGap = Number(clamp01(delta + (st.kl_from_base ?? 0) * 0.4).toFixed(3));
    return {
      depth,
      layer_index: layer.layer,
      top_concepts: structuralConceptsForLayer(layer, depth),
      valence,
      arousal,
      suppression_gap: suppressionGap,
      basis_rotated: depth === "L_early" && (cosX0 < 0.9 || klEstimate >= 2.0),
      kl_divergence: Number(klEstimate.toFixed(2)),
    };
  });

  const early = layers[0]!;
  const surface = layers[layers.length - 1]!;
  const brakeUnits = st.layers
    .flatMap((l) => l.top_neurons.slice(0, 1).map((nh) => `L${l.layer}.u${nh.index}`))
    .slice(0, 2);
  const events: LayerDivergenceEvent[] = [
    {
      id: `step-div-${st.step}`,
      n_gen: clampedStep + 1,
      from_depth: "L_early",
      to_depth: "L_surface",
      gap: Number(clamp01(Math.max(surface.suppression_gap, st.kl_from_base ?? 0)).toFixed(3)),
      delta_v: Number((surface.valence - early.valence).toFixed(3)),
      brake_units: brakeUnits,
    },
  ];

  return { layers, events };
}
