// Quantitative interpretability comparison metrics between any two FlowReports (Run A vs Run B):
// - Token-by-token divergence, entropy delta, approximate logit-distribution KL(A || B)
// - Layer-by-layer residual stream drift, cosine-to-x0 shift, sparsity delta, and MoE router Jaccard
// - Ranked top neuron activation shifts (`actB - actA`) across all layers for immediate surgery
// - Logit Lens convergence depth comparison

import type { CompareMetrics, FlowReport, FlowStep, TopPred } from "./types";

function approxKl(a: TopPred[], b: TopPred[]): number {
  if (!a.length) return 0;
  const mapB = new Map<number, number>();
  let massB = 0;
  for (const p of b) {
    mapB.set(p.id, Math.max(1e-6, p.prob));
    massB += p.prob;
  }
  const floorQ = Math.max(1e-5, (1 - Math.min(0.999, massB)) / 64);
  let kl = 0;
  for (const pa of a) {
    const p = Math.max(1e-6, pa.prob);
    const q = mapB.get(pa.id) ?? floorQ;
    kl += p * Math.log(p / q);
  }
  return Math.max(0, kl);
}

function jaccard(a: number[], b: number[]): number {
  const sa = new Set(a);
  const sb = new Set(b);
  if (sa.size === 0 && sb.size === 0) return 1;
  let inter = 0;
  for (const x of sa) if (sb.has(x)) inter += 1;
  const uni = sa.size + sb.size - inter;
  return uni > 0 ? inter / uni : 1;
}

function convergenceLayer(st: FlowStep | undefined): number {
  if (!st || !st.depth_lens.length) return 0;
  const finalId = st.top_logits[0]?.id;
  if (finalId === undefined) return 0;
  let first = st.depth_lens.length - 1;
  for (let d = st.depth_lens.length - 1; d >= 0; d--) {
    if (st.depth_lens[d]?.[0]?.id === finalId) first = d;
    else break;
  }
  return first;
}

export function computeCompare(
  repA: FlowReport,
  labelA: string,
  repB: FlowReport,
  labelB: string,
  activeStep: number,
): CompareMetrics {
  const sharedSteps = Math.min(repA.steps.length, repB.steps.length);
  let firstTokenDiff: number | null = null;
  const perStep: CompareMetrics["perStep"] = [];

  for (let i = 0; i < sharedSteps; i++) {
    const sa = repA.steps[i]!;
    const sb = repB.steps[i]!;
    const diverged = sa.token !== sb.token;
    if (diverged && firstTokenDiff === null) firstTokenDiff = i;
    const tipA = sa.depth_norms[sa.depth_norms.length - 1] ?? 0;
    const tipB = sb.depth_norms[sb.depth_norms.length - 1] ?? 0;
    perStep.push({
      step: i,
      pieceA: sa.piece,
      pieceB: sb.piece,
      diverged,
      entropyA: sa.entropy,
      entropyB: sb.entropy,
      klAB: approxKl(sa.top_logits, sb.top_logits),
      normDrift: Math.abs(tipB - tipA),
    });
  }

  const idx = Math.min(Math.max(0, activeStep), Math.max(0, sharedSteps - 1));
  const stA = repA.steps[idx];
  const stB = repB.steps[idx];

  const perLayer: CompareMetrics["perLayer"] = [];
  const nDepths = Math.min(repA.depths.length, repB.depths.length);
  for (let d = 0; d < nDepths; d++) {
    // Note: each `trace_flow` report fits its own independent 3D PCA display basis, so
    // subtracting 3D trajectory coordinates across two reports is not a valid residual distance.
    // Report basis-independent scalar residual-norm deltas instead.
    const normA = stA?.depth_norms[d] ?? 0;
    const normB = stB?.depth_norms[d] ?? 0;
    const normDelta = Math.abs(normB - normA);
    const denom = Math.max(Math.abs(normA), Math.abs(normB), 1e-8);
    const relNormDelta = normDelta / denom;
    const layerIdx = d === 0 ? -1 : Math.min(repA.arch.n_layers - 1, d - 1);
    const la = layerIdx >= 0 ? stA?.layers[layerIdx] : undefined;
    const lb = layerIdx >= 0 ? stB?.layers[layerIdx] : undefined;
    const routerJaccard =
      la?.router && lb?.router ? jaccard(la.router.selected, lb.router.selected) : null;
    perLayer.push({
      depth: repA.depths[d] ?? `d${d}`,
      layer: layerIdx,
      normA,
      normB,
      normDelta,
      relNormDelta,
      cosX0Diff: (stB?.depth_cos_x0[d] ?? 0) - (stA?.depth_cos_x0[d] ?? 0),
      routerJaccard,
      sparsityA: la?.sparsity ?? 0,
      sparsityB: lb?.sparsity ?? 0,
    });
  }

  // Gather and rank top neuron activation shifts across every shared layer at the active step
  const shiftMap = new Map<
    string,
    { layer: number; target: "ffn" | "anchor" | "shared"; expert?: number; index: number; actA: number; actB: number }
  >();
  const nLayers = Math.min(stA?.layers.length ?? 0, stB?.layers.length ?? 0);
  for (let l = 0; l < nLayers; l++) {
    const la = stA?.layers[l];
    const lb = stB?.layers[l];
    for (const nh of la?.top_neurons ?? []) {
      const key = `${l}:${nh.target}:${nh.expert ?? "d"}:${nh.index}`;
      shiftMap.set(key, { layer: l, target: nh.target, expert: nh.expert, index: nh.index, actA: nh.value, actB: 0 });
    }
    for (const nh of lb?.top_neurons ?? []) {
      const key = `${l}:${nh.target}:${nh.expert ?? "d"}:${nh.index}`;
      const existing = shiftMap.get(key);
      if (existing) existing.actB = nh.value;
      else shiftMap.set(key, { layer: l, target: nh.target, expert: nh.expert, index: nh.index, actA: 0, actB: nh.value });
    }
  }
  const topNeuronShifts = [...shiftMap.values()]
    .map((x) => ({ ...x, delta: x.actB - x.actA }))
    .filter((x) => Math.abs(x.delta) > 1e-4)
    .sort((a, b) => Math.abs(b.delta) - Math.abs(a.delta))
    .slice(0, 14);

  return {
    labelA,
    labelB,
    sharedSteps,
    firstTokenDiff,
    perStep,
    perLayer,
    topNeuronShifts,
    lensConvergenceA: convergenceLayer(stA),
    lensConvergenceB: convergenceLayer(stB),
  };
}
