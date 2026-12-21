// Pure, scientifically honest adapters converting Observatory FlowReport traces
// (plus optional real Tuned Lens diagnose outputs, or clearly-labeled idle previews)
// into props for HeatTokenStream and non-output LayerDiffStrip.
//
// Honesty rule: never fabricate KL divergence, valence, arousal, suppression_gap,
// concept labels, or brake units from unrelated metrics when a real trace is present.
// Any unmeasured field stays `undefined` so the UI renders "—".

import type { HeatToken } from "../components/ui/HeatTokenStream";
import type {
  LayerDivergenceEvent,
  LayerProjection,
} from "../components/ui/LayerDiffStrip";
import type { FlowReport, LayerActivity } from "./types";

export type LayerBasisState =
  | "basis_rotated_noise"
  | "emergent_precursor"
  | "aligned_surface";

export interface LayerBasisMetric {
  depth_index: number;
  layer: number | null;
  site: string;
  mean_kl_to_final: number;
  max_kl_to_final: number;
  top1_match_rate: number;
  top5_match_rate: number;
  state: LayerBasisState;
}

export interface BasisRotationDiagnostic {
  layers: LayerBasisMetric[];
  first_reliable_layer: number | null;
  first_aligned_layer: number | null;
  rotated_noise_fraction: number;
  warnings: string[];
}

export const PREVIEW_SAMPLE_BADGE = "No trace yet — Preview Sample" as const;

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
    label: "Early Residual (Preview)",
    top_concepts: [
      { concept: "lexical-anchor", score: 0.64 },
      { concept: "context-frame", score: 0.41 },
    ],
    valence: 0.094,
    arousal: 0.58,
    suppression_gap: 0.41,
    basis_rotated: true,
    basis_state: "basis_rotated_noise",
    kl_divergence: 3.42,
  },
  {
    depth: "L_mid",
    layer_index: 16,
    label: "Mid Concept Basin (Preview)",
    top_concepts: [
      { concept: "routing-consensus", score: 0.72 },
      { concept: "precision-gate", score: 0.53 },
    ],
    valence: 0.041,
    arousal: 0.46,
    suppression_gap: 0.22,
    basis_state: "emergent_precursor",
    kl_divergence: 1.18,
  },
  {
    depth: "L_surface",
    layer_index: 39,
    label: "Surface Logit Head (Preview)",
    top_concepts: [
      { concept: "readout-calibration", score: 0.88 },
      { concept: "entropy-lock", score: 0.69 },
    ],
    valence: -0.028,
    arousal: 0.31,
    suppression_gap: 0.08,
    basis_state: "aligned_surface",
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

function formatPredPiece(piece: string | undefined): string | undefined {
  if (piece === undefined) return undefined;
  return piece.replace(/\r?\n/g, "↵").replace(/\t/g, "⇥") || "∅";
}

function meanDepthEntropy(report: FlowReport, depthSlot: number): number | undefined {
  let sum = 0;
  let count = 0;
  for (const st of report.steps) {
    const h = st.depth_entropy[depthSlot];
    if (h !== undefined && Number.isFinite(h)) {
      sum += h;
      count += 1;
    }
  }
  return count > 0 ? Number((sum / count).toFixed(3)) : undefined;
}

function matchDiagnosticLayer(
  diagnostic: BasisRotationDiagnostic | null | undefined,
  depth: "L_early" | "L_mid" | "L_surface",
  layerIndex: number,
  depthSite: string | undefined,
): LayerBasisMetric | null {
  if (!diagnostic || diagnostic.layers.length === 0) return null;
  if (depthSite) {
    const bySite = diagnostic.layers.find((m) => m.site === depthSite);
    if (bySite) return bySite;
  }
  const byLayer = diagnostic.layers.find((m) => m.layer === layerIndex);
  if (byLayer) return byLayer;
  if (depth === "L_surface") {
    return diagnostic.layers[diagnostic.layers.length - 1] ?? null;
  }
  return null;
}

/**
 * Build HeatTokenStream tokens from a real Observatory `trace_flow` report, or return the
 * preview sample when idle (`report === null`).
 *
 * When a real report is present, ONLY measured fields are emitted:
 * - `text`, `n_gen`
 * - `confidence`: real top-1 probability or `exp(logprob)`
 * - `turbulence`: normalized token entropy `H / ln(vocab_size)`
 * Unmeasured fields (`valence`, `suppression_gap`, `top_concept`) stay `undefined` ("—").
 */
export function buildHeatTokensFromReport(report: FlowReport | null): readonly HeatToken[] {
  if (!report || report.steps.length === 0) {
    return PREVIEW_HEAT_TOKENS;
  }
  const maxEntropy = Math.log(Math.max(2, report.arch.vocab_size || 2));
  return report.steps.map((st, idx) => {
    const rawProb =
      st.top_logits[0]?.prob !== undefined && Number.isFinite(st.top_logits[0].prob)
        ? clamp01(st.top_logits[0].prob)
        : st.logprob !== undefined && Number.isFinite(st.logprob)
          ? clamp01(Math.exp(st.logprob))
          : undefined;
    const normEntropy =
      Number.isFinite(st.entropy) && maxEntropy > 0
        ? Number(clamp01(st.entropy / maxEntropy).toFixed(3))
        : undefined;
    return {
      id: `step-${st.step}`,
      text: st.piece,
      n_gen: idx + 1,
      turn_id: 1,
      in_think: false,
      confidence: rawProb !== undefined ? Number(rawProb.toFixed(3)) : undefined,
      turbulence: normEntropy,
      valence: undefined,
      suppression_gap: undefined,
      top_concept: undefined,
    };
  });
}

/**
 * Build non-output hidden-layer depth cards (`L_early -> L_mid -> L_surface`) from a real
 * FlowReport step + optional real `OP.tuned_lens` (`mode: "diagnose"`) diagnostic, or return
 * preview projections when idle.
 *
 * When a real report is present:
 * - Shows real depth site names from `report.depths`, real mean entropy, top-1 prediction, and top-1 prob.
 * - Leaves unmeasured probe fields (`valence`, `arousal`, `suppression_gap`, `top_concepts`) empty/`undefined`.
 * - ONLY populates `kl_divergence` / `basis_rotated` / `kl_warning` when a real `BasisRotationDiagnostic`
 *   from `OP.tuned_lens` (`mode: "diagnose"`) is supplied.
 * - Never fabricates `brake_units` or fake divergence events from `top_neurons`.
 */
export function buildLayerDiffFromReport(
  report: FlowReport | null,
  stepIndex: number,
  diagnostic?: BasisRotationDiagnostic | null,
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
      layers: [],
      events: [],
    };
  }

  const nLayers = st.layers.length;
  const maxDepthSlot = Math.max(0, Math.max(report.depths.length, st.depth_entropy.length) - 1);
  const earlyIdx = 0;
  const midIdx = Math.floor((nLayers - 1) / 2);
  const surfaceIdx = nLayers - 1;

  const pickEntries: Array<{
    depth: "L_early" | "L_mid" | "L_surface";
    layer: LayerActivity;
    depthSlot: number;
  }> = [
    {
      depth: "L_early",
      layer: st.layers[earlyIdx]!,
      depthSlot: Math.min(1, maxDepthSlot),
    },
    {
      depth: "L_mid",
      layer: st.layers[midIdx]!,
      depthSlot: Math.min(midIdx + 1, maxDepthSlot),
    },
    {
      depth: "L_surface",
      layer: st.layers[surfaceIdx]!,
      depthSlot: maxDepthSlot,
    },
  ];

  const layers: LayerProjection[] = pickEntries.map(({ depth, layer, depthSlot }) => {
    const depthSite = report.depths[depthSlot];
    const meanEnt = meanDepthEntropy(report, depthSlot);
    const lensTop = st.depth_lens[depthSlot]?.[0];
    const topPred = formatPredPiece(lensTop?.piece);
    const topProb =
      lensTop && Number.isFinite(lensTop.prob) ? Number(clamp01(lensTop.prob).toFixed(3)) : undefined;

    const diagMatch = matchDiagnosticLayer(diagnostic, depth, layer.layer, depthSite);
    const klDivergence =
      diagMatch && Number.isFinite(diagMatch.mean_kl_to_final)
        ? Number(diagMatch.mean_kl_to_final.toFixed(2))
        : undefined;
    const isRotated = diagMatch ? diagMatch.state === "basis_rotated_noise" : undefined;

    return {
      depth,
      layer_index: layer.layer,
      label: depthSite ?? `resid_post.${layer.layer}`,
      top_concepts: [],
      valence: undefined,
      arousal: undefined,
      suppression_gap: undefined,
      mean_entropy: meanEnt,
      top_prediction: topPred,
      top_prob: topProb,
      kl_divergence: klDivergence,
      basis_rotated: isRotated,
      kl_warning: isRotated,
      basis_state: diagMatch?.state,
    };
  });

  return { layers, events: [] };
}
