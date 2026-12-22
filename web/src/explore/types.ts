// Types for the 3D Observatory (`trace_flow` report, live SSE frames, interventions,
// steering doses, 3D scene selection, and replay snapshots).

export type BuiltinExploreMode = "lattice" | "cathedral" | "stream" | "neurons" | "cascade" | "galaxy";
export type ExploreMode = BuiltinExploreMode | (string & {});

export type CameraPreset = "follow" | "iso" | "top" | "front" | "side" | "focus";

export type PlayStyle = "glide" | "token";

export interface ArchInfo {
  n_layers: number;
  dim: number;
  n_heads: number;
  n_kv_heads: number;
  hidden_dim: number;
  shared_hidden_dim: number;
  moe_hidden_dim: number;
  n_experts: number;
  n_experts_active: number;
  is_moe: boolean;
  has_anchor: boolean;
  unet_skips: boolean;
  x0_residual: boolean;
  parallel_attn_ffn: boolean;
  kv_sliding_window: number;
  kv_global_period: number;
  vocab_size: number;
}

export interface TopPred {
  id: number;
  piece: string;
  prob: number;
  logprob: number;
}

export interface NeuronHit {
  index: number;
  target: "ffn" | "anchor" | "shared";
  expert?: number;
  value: number;
  base_value?: number;
}

export interface RouterStep {
  selected: number[];
  weights: number[];
  logits: number[];
  base_selected?: number[];
  base_weights?: number[];
}

export interface AttnEdge {
  head: number;
  from: number;
  weight: number;
}

export interface LayerActivity {
  layer: number;
  attn_norm: number;
  ffn_norm: number;
  resid_norm: number;
  attn_delta: number;
  ffn_delta: number;
  sparsity: number;
  max_act: number;
  mean_act: number;
  bins: number[];
  base_bins?: number[];
  top_neurons: NeuronHit[];
  router?: RouterStep;
  attn_edges?: AttnEdge[];
  head_entropy?: number[];
}

export interface FlowStep {
  step: number;
  is_generated: boolean;
  token: number;
  piece: string;
  logprob?: number;
  entropy: number;
  top_logits: TopPred[];
  base_token?: number;
  base_piece?: string;
  base_top_logits?: TopPred[];
  kl_from_base?: number;
  diverged: boolean;
  trajectory: [number, number, number][];
  base_trajectory?: [number, number, number][];
  depth_norms: number[];
  depth_deltas: number[];
  depth_cos_x0: number[];
  depth_lens: TopPred[][];
  depth_entropy: number[];
  layers: LayerActivity[];
}

export interface FlowLiveFrame {
  kind: "flow_step";
  step: number;
  total_est: number;
  is_generated: boolean;
  token: number;
  piece: string;
  entropy: number;
  kl_from_base?: number | null;
  diverged: boolean;
  depth_norms: number[];
  depth_deltas: number[];
  top_pred?: TopPred | null;
  layer_max_act: number[];
  layer_sparsity: number[];
  router_selected: number[][];
}

export interface PcaBasis {
  explained: [number, number, number];
  total_variance: number;
  mean_norm: number;
  components: number[][];
  mean: number[];
}

export interface CloudPoint {
  token: number;
  piece: string;
  class: string;
  pos: [number, number, number];
  norm: number;
}

export interface DoseVec3d {
  site: string;
  label: string;
  scale: number;
  norm: number;
  dir: [number, number, number];
}

export interface FlowReport {
  schema: string;
  model_id: string;
  quant_label: string;
  exact: boolean;
  top_k?: number | null;
  arch: ArchInfo;
  depths: string[];
  prompt_len: number;
  has_edits: boolean;
  compare_base: boolean;
  pca: PcaBasis;
  cloud: CloudPoint[];
  dose_vectors: DoseVec3d[];
  base_text: string;
  edited_text: string;
  first_difference?: number | null;
  steps: FlowStep[];
}

export type InterventionDraft =
  | {
      id: string;
      enabled: boolean;
      kind: "ablate";
      layer: number;
      target: "ffn" | "anchor" | "shared";
      expert?: number;
      indices: number[];
      note?: string;
    }
  | {
      id: string;
      enabled: boolean;
      kind: "boost";
      layer: number;
      target: "ffn" | "anchor" | "shared";
      expert?: number;
      indices: number[];
      factor: number;
      note?: string;
    }
  | {
      id: string;
      enabled: boolean;
      kind: "clamp";
      layer: number;
      target: "ffn" | "anchor" | "shared";
      expert?: number;
      indices: number[];
      value: number;
      note?: string;
    }
  | {
      id: string;
      enabled: boolean;
      kind: "force_experts";
      layer: number;
      experts: number[];
      note?: string;
    }
  | {
      id: string;
      enabled: boolean;
      kind: "ban_experts";
      layer: number;
      experts: number[];
      note?: string;
    };

export interface DoseDraft {
  id: string;
  enabled: boolean;
  label: string;
  site: string;
  scale: number;
  include_prompt: boolean;
  vector: number[];
  norm: number;
  source?: string;
}

export interface DoseSweepRow {
  scale: number;
  kl: number;
  top1: string;
  sample: string;
}

export interface DiscoveredNeuron {
  site: string;
  layer: number;
  target: "ffn" | "anchor" | "shared";
  expert?: number;
  index: number;
  selectivity?: number;
  mean_in?: number;
  mean_out?: number;
  max: number;
}

export type SelectionTarget =
  | { kind: "layer"; layer: number; depthIndex: number }
  | { kind: "neuron"; layer: number; target: "ffn" | "anchor" | "shared"; expert?: number; index: number; value: number; baseValue?: number }
  | { kind: "expert"; layer: number; expert: number; weight: number; selected: boolean; logit?: number }
  | { kind: "head"; layer: number; head: number; entropy: number }
  | { kind: "token"; step: number; token: number; piece: string }
  | { kind: "cloud"; token: number; piece: string; class: string; pos: [number, number, number]; norm: number };

export interface HoverInfo {
  title: string;
  subtitle: string;
  metrics: { k: string; v: string }[];
  x: number;
  y: number;
}

export interface NeighborLink {
  token: number;
  piece: string;
  score: number;
  pos?: [number, number, number];
}

export interface SnapshotRecord {
  id: string;
  at: string;
  label: string;
  model: string;
  quant: "fp32" | "n64";
  prompt: string;
  report: FlowReport;
  interventions: InterventionDraft[];
  doses: DoseDraft[];
}

export interface SaveSlotSummary {
  steps: number;
  layers: number;
  peakKl: number;
  meanEntropy: number;
  firstDiff: number | null;
  pcaTotal: number;
  editedPreview: string;
}

export interface SaveSlot {
  /** Slot index 0..11 (`S01`..`S12`). */
  slot: number;
  name: string;
  savedAt: string;
  model: string;
  quant: "fp32" | "n64";
  topK: number | null;
  prompt: string;
  maxTokens: number;
  temperature: number;
  topP: number;
  seed: number;
  compareBase: boolean;
  interventions: InterventionDraft[];
  doses: DoseDraft[];
  summary: SaveSlotSummary;
  /** Full 3D report kept in-session (re-runnable in one click after cold reload). */
  report?: FlowReport;
}

export interface CompareMetrics {
  labelA: string;
  labelB: string;
  sharedSteps: number;
  firstTokenDiff: number | null;
  perStep: {
    step: number;
    pieceA: string;
    pieceB: string;
    diverged: boolean;
    entropyA: number;
    entropyB: number;
    klAB: number;
    normDrift: number;
  }[];
  perLayer: {
    depth: string;
    layer: number;
    normA: number;
    normB: number;
    /** Basis-independent absolute residual-norm delta `|‖h_B‖ - ‖h_A‖|`. */
    normDelta: number;
    /** Basis-independent relative residual-norm delta `|‖h_B‖ - ‖h_A‖| / max(‖h_A‖, ‖h_B‖)`. */
    relNormDelta: number;
    cosX0Diff: number;
    routerJaccard: number | null;
    sparsityA: number;
    sparsityB: number;
  }[];
  topNeuronShifts: {
    layer: number;
    target: "ffn" | "anchor" | "shared";
    expert?: number;
    index: number;
    actA: number;
    actB: number;
    delta: number;
  }[];
  lensConvergenceA: number;
  lensConvergenceB: number;
}

export interface ExternalLatentCloud {
  title: string;
  site: string;
  explained: [number, number, number];
  points: {
    row: number;
    token: number;
    class: string;
    doc: number;
    pos: number;
    coords: [number, number, number];
  }[];
}
