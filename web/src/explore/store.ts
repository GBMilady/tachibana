// State & operations store for the 3D Observatory: drives `trace_flow` (with live SSE
// streaming via `call:<call_id>`), interactive neuron interventions (ablate / boost / clamp /
// MoE force & ban), contrastive steering vector fitting (`steer_fit`), dose sweeping,
// selective neuron discovery (`neuron_find`), embedding neighbors (`latent_neighbors`),
// replay playback, and snapshot history.

import { call, cancel, clientId } from "../bus/client";
import { errorText } from "../bus/errors";
import { listen } from "../bus/events";
import { OP } from "../gen/ids";
import { modelNativeQuant, models, modelSupportsFp32 } from "../store/models";
import { createStore, status } from "../store/store";
import { TOPIC } from "../types/events";
import type {
  CameraPreset,
  DiscoveredNeuron,
  DoseDraft,
  DoseSweepRow,
  ExploreMode,
  ExternalLatentCloud,
  FlowLiveFrame,
  FlowReport,
  HoverInfo,
  InterventionDraft,
  NeighborLink,
  PlayStyle,
  SaveSlot,
  SelectionTarget,
  SnapshotRecord,
} from "./types";

export const EXPLORE_SCOPE = "explore";
export const SLOT_COUNT = 12;
const SLOTS_STORAGE_KEY = "tachibana.explore.slots.v1";

/** In-memory cache of full FlowReports for saved slots (too large for localStorage quota). */
const slotReportCache = new Map<number, FlowReport>();

function loadPersistedSlots(): (SaveSlot | null)[] {
  const empty: (SaveSlot | null)[] = Array.from({ length: SLOT_COUNT }, () => null);
  try {
    const raw = localStorage.getItem(SLOTS_STORAGE_KEY);
    if (!raw) return empty;
    const parsed = JSON.parse(raw) as unknown;
    if (!Array.isArray(parsed)) return empty;
    for (let i = 0; i < SLOT_COUNT; i++) {
      const item = parsed[i] as SaveSlot | null | undefined;
      if (item && typeof item === "object" && typeof item.model === "string") {
        empty[i] = { ...item, slot: i, report: slotReportCache.get(i) };
      }
    }
  } catch {
    // ignore storage errors
  }
  return empty;
}

function persistSlots(slots: (SaveSlot | null)[]): void {
  try {
    const stripped = slots.map((sl) => {
      if (!sl) return null;
      const copy = { ...sl };
      delete copy.report;
      return copy;
    });
    localStorage.setItem(SLOTS_STORAGE_KEY, JSON.stringify(stripped));
  } catch {
    // ignore quota errors
  }
}

export interface ExploreState {
  // Run configuration
  model: string;
  quant: "fp32" | "n64";
  topK: number | null;
  prompt: string;
  maxTokens: number;
  temperature: number;
  topP: number;
  seed: number;
  compareBase: boolean;
  includeAttention: boolean;
  lensTopK: number;

  // Interventions & steering vector doses
  interventions: InterventionDraft[];
  doses: DoseDraft[];
  editsDirty: boolean;
  autoRerunOnDose: boolean;
  doseSweep: DoseSweepRow[];
  sweeping: boolean;
  fittingDose: boolean;
  discovering: boolean;
  discoveredNeurons: DiscoveredNeuron[];

  // Live run & streaming frames
  running: boolean;
  callId: string;
  progress: { done: number; total: number; label: string } | null;
  liveFrames: FlowLiveFrame[];
  error: string;

  // Completed report, snapshots, 12-slot experiment bank & A/B comparison
  report: FlowReport | null;
  snapshots: SnapshotRecord[];
  activeSnapshotId: string;
  slots: (SaveSlot | null)[];
  compareA: number | "live" | null;
  compareB: number | "live" | null;
  externalCloud: ExternalLatentCloud | null;
  neighbors: NeighborLink[];
  neighborOrigin: number | null;

  // 3D viewport, holographic bloom, cinematic 3rd-person follow & replay playback
  mode: ExploreMode;
  step: number;
  /** -1 = show all layers / full trajectory; 0..depths-1 = highlight & slice to that depth. */
  depthIndex: number;
  /** Continuous front-to-back traversal progress (0 = embed front, 1 = final_norm rear). */
  traverseT: number;
  playStyle: PlayStyle;
  playing: boolean;
  speed: number;
  loop: boolean;
  cameraPreset: CameraPreset;
  cameraSignal: number;
  followCam: boolean;
  autoOrbit: boolean;
  bloomStrength: number;
  showGhost: boolean;
  showAlternates: boolean;
  showSkips: boolean;
  showLabels: boolean;
  attnThreshold: number;
  classFilter: string | null;

  // Interactive selection & hover
  selected: SelectionTarget | null;
  hovered: HoverInfo | null;
}

const INITIAL: ExploreState = {
  model: "",
  quant: "fp32",
  topK: null,
  prompt: "Explain how residual streams carry information across transformer layers.",
  maxTokens: 16,
  temperature: 0.7,
  topP: 0.9,
  seed: 42,
  compareBase: true,
  includeAttention: true,
  lensTopK: 4,

  interventions: [],
  doses: [],
  editsDirty: false,
  autoRerunOnDose: false,
  doseSweep: [],
  sweeping: false,
  fittingDose: false,
  discovering: false,
  discoveredNeurons: [],

  running: false,
  callId: "",
  progress: null,
  liveFrames: [],
  error: "",

  report: null,
  snapshots: [],
  activeSnapshotId: "",
  slots: loadPersistedSlots(),
  compareA: null,
  compareB: null,
  externalCloud: null,
  neighbors: [],
  neighborOrigin: null,

  mode: "lattice",
  step: 0,
  depthIndex: -1,
  traverseT: 1.0,
  playStyle: "glide",
  playing: false,
  speed: 0.2,
  loop: true,
  cameraPreset: "iso",
  cameraSignal: 0,
  followCam: false,
  autoOrbit: false,
  bloomStrength: 0.65,
  showGhost: true,
  showAlternates: true,
  showSkips: true,
  showLabels: true,
  attnThreshold: 0.08,
  classFilter: null,

  selected: null,
  hovered: null,
};

export const explore = createStore<ExploreState>(INITIAL);

let seqId = 1;
function uid(prefix: string): string {
  seqId += 1;
  return `${prefix}-${seqId}`;
}

export function patchExplore(part: Partial<ExploreState>): void {
  explore.set((s) => ({ ...s, ...part }));
}

export function ensureExploreModel(): string {
  const s = explore.get();
  const m = models.get();
  if (s.model) {
    const found = m.list.find((e) => e.id === s.model);
    if (found && s.quant === "fp32" && !modelSupportsFp32(found)) {
      patchExplore({ quant: "n64" });
    }
    return s.model;
  }
  const picked = m.list.find((e) => e.id === m.current) ?? m.list.find((e) => e.support.status !== "unsupported") ?? m.list[0];
  if (picked) {
    patchExplore({ model: picked.id, quant: modelNativeQuant(picked) });
    return picked.id;
  }
  return "";
}

// Subscribe once to live `call:` events so `trace_flow` animates in real time!
let wired = false;
export function followExplore(): void {
  if (wired) return;
  wired = true;
  listen(TOPIC.call, (ev) => {
    const s = explore.get();
    if (!s.running || !s.callId) return;
    if (ev.topic !== `${TOPIC.call}${s.callId}`) return;
    if (ev.kind === "progress") {
      const d = ev.data as { done?: number; total?: number; label?: string };
      patchExplore({ progress: { done: d.done ?? 0, total: d.total ?? 0, label: d.label ?? "" } });
    } else if (ev.kind === "item") {
      const frame = ev.data as Partial<FlowLiveFrame>;
      if (frame && frame.kind === "flow_step" && typeof frame.step === "number") {
        explore.set((last) => {
          const next = [...last.liveFrames, frame as FlowLiveFrame];
          return { ...last, liveFrames: next, step: next.length - 1 };
        });
      }
    }
  });
}

function quantPlanOf(quant: "fp32" | "n64"): Record<string, boolean> {
  if (quant === "fp32") return {};
  return { emb: true, attn: true, ffn: true, router: true, act_bf8: true, kv_int8: true };
}

function activeInterventions(list: InterventionDraft[]): Record<string, unknown>[] {
  return list
    .filter((iv) => iv.enabled)
    .map((iv) => {
      if (iv.kind === "ablate") {
        return { kind: "ablate", layer: iv.layer, target: iv.target, ...(iv.expert !== undefined ? { expert: iv.expert } : {}), indices: iv.indices };
      }
      if (iv.kind === "boost") {
        return { kind: "boost", layer: iv.layer, target: iv.target, ...(iv.expert !== undefined ? { expert: iv.expert } : {}), indices: iv.indices, factor: iv.factor };
      }
      if (iv.kind === "clamp") {
        return { kind: "clamp", layer: iv.layer, target: iv.target, ...(iv.expert !== undefined ? { expert: iv.expert } : {}), indices: iv.indices, value: iv.value };
      }
      if (iv.kind === "force_experts") {
        return { kind: "force_experts", layer: iv.layer, experts: iv.experts };
      }
      return { kind: "ban_experts", layer: iv.layer, experts: iv.experts };
    });
}

function activeDoses(list: DoseDraft[]): Record<string, unknown>[] {
  return list
    .filter((d) => d.enabled && d.vector.length > 0)
    .map((d) => ({
      site: d.site,
      vector: d.vector,
      scale: d.scale,
      include_prompt: d.include_prompt,
      label: d.label,
    }));
}

/** Run `trace_flow` with live SSE streaming and store the resulting 3D report + snapshot. */
export async function runFlow(): Promise<void> {
  followExplore();
  const model = ensureExploreModel();
  const s = explore.get();
  if (!model) {
    status("Observatory: pick a model first", "warn");
    return;
  }
  if (!s.prompt.trim()) {
    status("Observatory: enter a prompt first", "warn");
    return;
  }
  if (s.running && s.callId) {
    void cancel(s.callId);
  }
  const callId = `${clientId}#explore-${Date.now()}-${seqId++}`;
  patchExplore({
    running: true,
    callId,
    liveFrames: [],
    progress: { done: 0, total: Math.max(1, s.maxTokens), label: "tracing" },
    error: "",
    playing: false,
    neighbors: [],
    neighborOrigin: null,
  });

  const interventions = activeInterventions(s.interventions);
  const doses = activeDoses(s.doses);
  const spec: Record<string, unknown> = {
    quant: quantPlanOf(s.quant),
    ...(s.topK ? { top_k: s.topK } : {}),
    ...(s.maxTokens > 0
      ? {
          generate: {
            max_tokens: s.maxTokens,
            temperature: s.temperature,
            top_p: s.topP,
            seed: s.seed,
          },
        }
      : { generate: null }),
    interventions,
    doses,
    compare_base: s.compareBase,
    include_attention: s.includeAttention,
    lens_top_k: s.lensTopK,
    top_neurons: 24,
    neuron_bins: 48,
    embed_cloud: 256,
  };

  status(`Observatory: tracing ${model} (${s.quant.toUpperCase()})${interventions.length + doses.length ? ` with ${interventions.length + doses.length} edit(s)` : ""}…`);
  try {
    const answer = (await call(
      OP.trace_flow,
      { model, text: s.prompt, spec } as never,
      { callId, scope: EXPLORE_SCOPE },
    )) as unknown as { report: FlowReport };
    const report = answer.report;
    const snapId = uid("snap");
    const editTag = interventions.length + doses.length > 0 ? ` · ${interventions.length}iv/${doses.length}dose` : "";
    const snap: SnapshotRecord = {
      id: snapId,
      at: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }),
      label: `${model} ${s.quant.toUpperCase()}${editTag}`,
      model,
      quant: s.quant,
      prompt: s.prompt,
      report,
      interventions: JSON.parse(JSON.stringify(s.interventions)) as InterventionDraft[],
      doses: JSON.parse(JSON.stringify(s.doses)) as DoseDraft[],
    };
    explore.set((last) => {
      const snaps = [snap, ...last.snapshots].slice(0, 12);
      const step = Math.max(0, report.steps.length - 1);
      return {
        ...last,
        running: false,
        callId: "",
        progress: null,
        report,
        snapshots: snaps,
        activeSnapshotId: snapId,
        step,
        editsDirty: false,
        error: "",
      };
    });
    const klPeak = report.steps.reduce((m, st) => Math.max(m, st.kl_from_base ?? 0), 0);
    status(
      `3D trace ready: ${report.steps.length} steps × ${report.arch.n_layers}L` +
        (report.compare_base ? ` · peak KL ${klPeak.toFixed(3)}` : "") +
        ` · PCA ${(report.pca.explained.reduce((a, b) => a + b, 0) * 100).toFixed(1)}% var`,
    );
  } catch (e) {
    const msg = errorText(e);
    patchExplore({ running: false, callId: "", progress: null, error: msg });
    status(`Observatory: ${msg}`, "error");
  }
}

export function stopFlow(): void {
  const s = explore.get();
  if (s.running && s.callId) {
    void cancel(s.callId);
    patchExplore({ running: false, callId: "", progress: null });
    status("Observatory: trace cancelled");
  }
}

// ---- Interventions (Neuron Ablate / Boost / Clamp + MoE Force / Ban) ----------------------------

let autoRerunTimer: ReturnType<typeof setTimeout> | null = null;
function markEditsDirty(triggerAuto = true): void {
  patchExplore({ editsDirty: true });
  if (!triggerAuto) return;
  const s = explore.get();
  if (!s.autoRerunOnDose || !s.report) return;
  if (autoRerunTimer) clearTimeout(autoRerunTimer);
  autoRerunTimer = setTimeout(() => {
    autoRerunTimer = null;
    if (!explore.get().running) void runFlow();
  }, 420);
}

/** Parse comma/whitespace-separated unit indices and inclusive ranges (`"12, 45, 60..64"`). */
export function parseUnitIndices(raw: string): number[] {
  const out = new Set<number>();
  for (const part of raw.split(/[\s,;]+/)) {
    const tok = part.trim();
    if (!tok) continue;
    const range = tok.match(/^(\d+)\s*(?:\.\.|-)\s*(\d+)$/);
    if (range) {
      const a = Number.parseInt(range[1]!, 10);
      const b = Number.parseInt(range[2]!, 10);
      const lo = Math.min(a, b);
      const hi = Math.min(lo + 64, Math.max(a, b));
      for (let i = lo; i <= hi; i++) out.add(i);
    } else if (/^\d+$/.test(tok)) {
      out.add(Number.parseInt(tok, 10));
    }
  }
  return [...out].sort((a, b) => a - b);
}

export function addNeuronEdits(
  kind: "ablate" | "boost" | "clamp",
  layer: number,
  target: "ffn" | "anchor" | "shared",
  indices: number[],
  expert?: number,
  param?: number,
): void {
  const clean = [...new Set(indices.filter((n) => Number.isInteger(n) && n >= 0))].sort((a, b) => a - b);
  if (!clean.length) return;
  explore.set((s) => {
    const filtered = s.interventions.filter(
      (iv) =>
        !(
          (iv.kind === "ablate" || iv.kind === "boost" || iv.kind === "clamp") &&
          iv.layer === layer &&
          iv.target === target &&
          iv.expert === expert &&
          iv.indices.length === clean.length &&
          iv.indices.every((v, i) => v === clean[i])
        ),
    );
    const created: InterventionDraft =
      kind === "ablate"
        ? { id: uid("iv"), enabled: true, kind: "ablate", layer, target, ...(expert !== undefined ? { expert } : {}), indices: clean }
        : kind === "boost"
          ? { id: uid("iv"), enabled: true, kind: "boost", layer, target, ...(expert !== undefined ? { expert } : {}), indices: clean, factor: param ?? 2.5 }
          : { id: uid("iv"), enabled: true, kind: "clamp", layer, target, ...(expert !== undefined ? { expert } : {}), indices: clean, value: param ?? 3.0 };
    return { ...s, interventions: [created, ...filtered] };
  });
  markEditsDirty();
  status(`Queued ${kind} on L${layer} ${target}${expert !== undefined ? `.e${expert}` : ""}[${clean.join(",")}] — press Run Trace to apply`);
}

export function addNeuronEdit(
  kind: "ablate" | "boost" | "clamp",
  layer: number,
  target: "ffn" | "anchor" | "shared",
  index: number,
  expert?: number,
  param?: number,
): void {
  addNeuronEdits(kind, layer, target, [index], expert, param);
}

export function toggleExpertIntervention(kind: "force_experts" | "ban_experts", layer: number, expert: number): void {
  explore.set((s) => {
    const existing = s.interventions.find((iv) => iv.kind === kind && iv.layer === layer) as Extract<InterventionDraft, { kind: "force_experts" | "ban_experts" }> | undefined;
    if (existing) {
      const has = existing.experts.includes(expert);
      const nextExperts = has ? existing.experts.filter((e) => e !== expert) : [...existing.experts, expert].sort((a, b) => a - b);
      if (nextExperts.length === 0) {
        return { ...s, interventions: s.interventions.filter((iv) => iv.id !== existing.id) };
      }
      return {
        ...s,
        interventions: s.interventions.map((iv) => (iv.id === existing.id ? { ...existing, experts: nextExperts, enabled: true } : iv)),
      };
    }
    const created: InterventionDraft = { id: uid("iv"), enabled: true, kind, layer, experts: [expert] };
    return { ...s, interventions: [created, ...s.interventions] };
  });
  markEditsDirty();
}

export function updateIntervention(id: string, change: Partial<InterventionDraft>): void {
  explore.set((s) => ({
    ...s,
    interventions: s.interventions.map((iv) => (iv.id === id ? ({ ...iv, ...change } as InterventionDraft) : iv)),
  }));
  markEditsDirty();
}

export function removeIntervention(id: string): void {
  explore.set((s) => ({ ...s, interventions: s.interventions.filter((iv) => iv.id !== id) }));
  markEditsDirty();
}

export function clearInterventions(): void {
  patchExplore({ interventions: [], doses: [], doseSweep: [], editsDirty: true });
  status("Cleared all neuron interventions and steering doses.");
}

/** Discover selective hidden units via `neuron_find` (contrastive or single-set). */
export async function discoverSelectiveNeurons(posText: string, contrastText: string, layer?: number): Promise<void> {
  const model = ensureExploreModel();
  if (!model) return status("Pick a model before finding selective neurons.", "warn");
  if (!posText.trim()) return status("Enter target text for neuron discovery.", "warn");
  patchExplore({ discovering: true });
  status("Scanning hidden units for selective neurons…");
  try {
    const res = (await call(
      OP.neuron_find,
      {
        model,
        texts: [posText],
        ...(contrastText.trim() ? { contrast_texts: [contrastText] } : {}),
        spec: {
          quant: explore.get().quant,
          ...(layer !== undefined ? { layers: [layer] } : {}),
          top_units: 12,
          top_examples: 0,
        },
      } as never,
      { scope: EXPLORE_SCOPE },
    )) as unknown as { report: { units: DiscoveredNeuron[] } };
    const units = res.report?.units ?? [];
    patchExplore({ discovering: false, discoveredNeurons: units });
    status(`Found ${units.length} top selective neuron(s) — click 0 / ×2.5 / = to stage surgery.`);
  } catch (e) {
    patchExplore({ discovering: false });
    status(`neuron_find: ${errorText(e)}`, "error");
  }
}

// ---- Steering Vector Dosing (`steer_fit`, `steer_sweep`, PCA direction) -------------------------

export async function fitContrastDose(site: string, posText: string, negText: string, label: string): Promise<void> {
  const model = ensureExploreModel();
  if (!model) return status("Pick a model before fitting a steering vector.", "warn");
  if (!posText.trim() || !negText.trim()) return status("Provide both positive and negative contrast texts.", "warn");
  patchExplore({ fittingDose: true });
  status(`Fitting contrastive steering vector at ${site}...`);
  try {
    const res = (await call(
      OP.steer_fit,
      {
        model,
        pos_texts: [posText],
        neg_texts: [negText],
        spec: { site, quant: explore.get().quant, positions: { kind: "last" } },
      } as never,
      { scope: EXPLORE_SCOPE },
    )) as unknown as { report: { site: string; vector: number[]; norm: number } };
    const vec = res.report.vector;
    const norm = res.report.norm;
    const draft: DoseDraft = {
      id: uid("dose"),
      enabled: true,
      label: label.trim() || `${site} contrast`,
      site: res.report.site,
      scale: 1.0,
      include_prompt: true,
      vector: vec,
      norm,
      source: OP.steer_fit,
    };
    explore.set((s) => ({ ...s, fittingDose: false, doses: [draft, ...s.doses] }));
    markEditsDirty();
    status(`Fitted steering vector at ${site} (‖v‖=${norm.toFixed(3)}) — adjust dose & Run Trace!`);
  } catch (e) {
    patchExplore({ fittingDose: false });
    status(`steer_fit: ${errorText(e)}`, "error");
  }
}

/** Add a steering dose directly along PC1, PC2, or PC3 of the active 3D PCA manifold! */
export function addPcaDose(pcIndex: 0 | 1 | 2, site: string): void {
  const rep = explore.get().report;
  const vec = rep?.pca.components[pcIndex];
  if (!vec || !vec.length) return status("Run a 3D trace first to extract principal directions.", "warn");
  const norm = Math.sqrt(vec.reduce((a, x) => a + x * x, 0));
  const draft: DoseDraft = {
    id: uid("dose"),
    enabled: true,
    label: `PC${pcIndex + 1} @ ${site}`,
    site,
    scale: Math.max(0.5, Number((rep.pca.mean_norm * 0.25).toFixed(2))),
    include_prompt: true,
    vector: vec,
    norm,
    source: `pca-${pcIndex + 1}`,
  };
  explore.set((s) => ({ ...s, doses: [draft, ...s.doses] }));
  markEditsDirty();
  status(`Added PC${pcIndex + 1} steering dose at ${site}.`);
}

export function updateDose(id: string, change: Partial<DoseDraft>): void {
  explore.set((s) => ({
    ...s,
    doses: s.doses.map((d) => (d.id === id ? { ...d, ...change } : d)),
  }));
  markEditsDirty();
}

export function removeDose(id: string): void {
  explore.set((s) => ({ ...s, doses: s.doses.filter((d) => d.id !== id) }));
  markEditsDirty();
}

/** Quick multi-scale dose sweep across [-2, -1, 0, +1, +2] × current scale using `trace_flow`. */
export async function runDoseSweep(doseId: string): Promise<void> {
  const s = explore.get();
  const dose = s.doses.find((d) => d.id === doseId);
  const model = ensureExploreModel();
  if (!dose || !model) return;
  patchExplore({ sweeping: true, doseSweep: [] });
  const scales = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0].map((m) => Number((m * (Math.abs(dose.scale) || 1.0)).toFixed(2)));
  const rows: DoseSweepRow[] = [];
  status(`Sweeping ${dose.label} across ${scales.length} doses...`);
  try {
    for (const sc of scales) {
      const answer = (await call(
        OP.trace_flow,
        {
          model,
          text: s.prompt,
          spec: {
            quant: quantPlanOf(s.quant),
            generate: { max_tokens: Math.min(8, Math.max(4, s.maxTokens)), temperature: 0, top_p: 1, seed: s.seed },
            doses: sc === 0 ? [] : [{ site: dose.site, vector: dose.vector, scale: sc, include_prompt: dose.include_prompt, label: dose.label }],
            compare_base: sc !== 0,
            include_attention: false,
            lens_top_k: 0,
            top_neurons: 4,
            neuron_bins: 8,
            embed_cloud: 0,
          },
        } as never,
        { scope: EXPLORE_SCOPE },
      )) as unknown as { report: FlowReport };
      const rep = answer.report;
      const lastPrompt = rep.steps[Math.max(0, rep.prompt_len - 1)];
      const kl = lastPrompt?.kl_from_base ?? 0;
      const top1 = lastPrompt?.top_logits[0]?.piece ?? "";
      rows.push({ scale: sc, kl, top1, sample: rep.edited_text.replace(/\s+/g, " ").trim().slice(0, 36) });
      patchExplore({ doseSweep: [...rows] });
    }
    patchExplore({ sweeping: false });
    status(`Dose sweep complete (${rows.length} scales).`);
  } catch (e) {
    patchExplore({ sweeping: false });
    status(`Dose sweep failed: ${errorText(e)}`, "error");
  }
}

/** Query nearest embedding neighbors for any clicked token in Latent Galaxy (`latent_neighbors`). */
export async function queryTokenNeighbors(token: number): Promise<void> {
  const model = ensureExploreModel();
  if (!model) return;
  try {
    const res = (await call(
      OP.latent_neighbors,
      {
        model,
        spec: { space: "embedding", projected: true, query: "token", token, k: 10, metric: "cosine", exclude_query: true },
      } as never,
      { scope: EXPLORE_SCOPE },
    )) as unknown as { report: { neighbors: { index: number; score: number }[] } };
    const rep = explore.get().report;
    const cloudByToken = new Map(rep?.cloud.map((c) => [c.token, c]) ?? []);
    const links: NeighborLink[] = res.report.neighbors.map((n) => {
      const hit = cloudByToken.get(n.index);
      return {
        token: n.index,
        piece: hit?.piece ?? `#${n.index}`,
        score: n.score,
        pos: hit?.pos,
      };
    });
    patchExplore({ neighbors: links, neighborOrigin: token });
  } catch (e) {
    status(`latent_neighbors: ${errorText(e)}`, "error");
  }
}

/** Load an external `latent_project` result straight into the 3D Latent Galaxy! */
export function loadExternalLatentCloud(result: Record<string, unknown>): void {
  const report = (result.report ?? result) as {
    site?: string;
    model_id?: string;
    explained?: number[];
    points?: { row: number; x: number; y: number; z?: number; token: number; class: string; doc: number; pos: number }[];
  };
  if (!Array.isArray(report.points) || !report.points.length) return;
  const ex = report.explained ?? [];
  patchExplore({
    mode: "galaxy",
    externalCloud: {
      title: `${report.model_id ?? "store"} · ${report.site ?? "site"}`,
      site: report.site ?? "",
      explained: [ex[0] ?? 0, ex[1] ?? 0, ex[2] ?? 0],
      points: report.points.map((p) => ({
        row: p.row,
        token: p.token,
        class: p.class,
        doc: p.doc,
        pos: p.pos,
        coords: [p.x, p.y, p.z ?? 0],
      })),
    },
  });
  status(`Loaded ${report.points.length} 3D latent points from ${report.site ?? "store"} into Latent Galaxy.`);
}

export function loadSnapshot(id: string): void {
  const snap = explore.get().snapshots.find((x) => x.id === id);
  if (!snap) return;
  patchExplore({
    activeSnapshotId: snap.id,
    model: snap.model,
    quant: snap.quant,
    prompt: snap.prompt,
    report: snap.report,
    interventions: JSON.parse(JSON.stringify(snap.interventions)) as InterventionDraft[],
    doses: JSON.parse(JSON.stringify(snap.doses)) as DoseDraft[],
    step: Math.max(0, snap.report.steps.length - 1),
    playing: false,
    selected: null,
  });
  status(`Restored snapshot: ${snap.label}`);
}

export function triggerCameraPreset(preset: CameraPreset): void {
  explore.set((s) => ({
    ...s,
    cameraPreset: preset,
    followCam: preset === "follow",
    cameraSignal: s.cameraSignal + 1,
  }));
}

// ---- 12-Slot Experiment Save / Load Bank & A/B Comparison Pinning -------------------------------

function summarizeReport(rep: FlowReport | null): SaveSlot["summary"] {
  if (!rep) {
    return { steps: 0, layers: 0, peakKl: 0, meanEntropy: 0, firstDiff: null, pcaTotal: 0, editedPreview: "" };
  }
  const peakKl = rep.steps.reduce((m, st) => Math.max(m, st.kl_from_base ?? 0), 0);
  const meanEntropy = rep.steps.length
    ? rep.steps.reduce((a, st) => a + st.entropy, 0) / rep.steps.length
    : 0;
  const pcaTotal = rep.pca.explained.reduce((a, b) => a + b, 0);
  return {
    steps: rep.steps.length,
    layers: rep.arch.n_layers,
    peakKl,
    meanEntropy,
    firstDiff: rep.first_difference ?? null,
    pcaTotal,
    editedPreview: (rep.edited_text || "").replace(/\s+/g, " ").trim().slice(0, 64),
  };
}

/** Save the current Observatory setup + active 3D trace into slot `0..11`. */
export function saveToSlot(slot: number, customName?: string): void {
  if (slot < 0 || slot >= SLOT_COUNT) return;
  const s = explore.get();
  const model = s.model || ensureExploreModel();
  const editCount = s.interventions.filter((i) => i.enabled).length + s.doses.filter((d) => d.enabled).length;
  const defaultName = `${model || "trace"} ${s.quant.toUpperCase()}${editCount ? ` (${editCount}ed)` : ""}`;
  const existing = s.slots[slot];
  const name = (customName ?? existing?.name ?? defaultName).trim() || defaultName;
  const entry: SaveSlot = {
    slot,
    name,
    savedAt: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }),
    model,
    quant: s.quant,
    topK: s.topK,
    prompt: s.prompt,
    maxTokens: s.maxTokens,
    temperature: s.temperature,
    topP: s.topP,
    seed: s.seed,
    compareBase: s.compareBase,
    interventions: JSON.parse(JSON.stringify(s.interventions)) as InterventionDraft[],
    doses: JSON.parse(JSON.stringify(s.doses)) as DoseDraft[],
    summary: summarizeReport(s.report),
    report: s.report ?? undefined,
  };
  if (s.report) slotReportCache.set(slot, s.report);
  else slotReportCache.delete(slot);

  explore.set((cur) => {
    const next = [...cur.slots];
    next[slot] = entry;
    persistSlots(next);
    return { ...cur, slots: next };
  });
  status(`Saved slot S${String(slot + 1).padStart(2, "0")}: ${name}`);
}

/** Load slot `0..11` into the Observatory (restores recipe + full 3D report if cached, else re-runs if requested). */
export function loadFromSlot(slot: number, autoRunIfUnloaded = false): void {
  const sl = explore.get().slots[slot];
  if (!sl) return;
  const rep = sl.report ?? slotReportCache.get(slot) ?? null;
  patchExplore({
    model: sl.model,
    quant: sl.quant,
    topK: sl.topK,
    prompt: sl.prompt,
    maxTokens: sl.maxTokens,
    temperature: sl.temperature,
    topP: sl.topP,
    seed: sl.seed,
    compareBase: sl.compareBase,
    interventions: JSON.parse(JSON.stringify(sl.interventions)) as InterventionDraft[],
    doses: JSON.parse(JSON.stringify(sl.doses)) as DoseDraft[],
    ...(rep ? { report: rep, step: Math.max(0, rep.steps.length - 1), traverseT: 1.0 } : {}),
    playing: false,
    selected: null,
  });
  status(
    rep
      ? `Loaded slot S${String(slot + 1).padStart(2, "0")}: ${sl.name}`
      : `Loaded recipe from S${String(slot + 1).padStart(2, "0")} — press Run Trace to re-hydrate 3D data.`,
  );
  if (!rep && autoRunIfUnloaded) {
    void runFlow();
  }
}

export function renameSlot(slot: number, name: string): void {
  const trimmed = name.trim();
  if (!trimmed) return;
  explore.set((cur) => {
    const sl = cur.slots[slot];
    if (!sl) return cur;
    const next = [...cur.slots];
    next[slot] = { ...sl, name: trimmed };
    persistSlots(next);
    return { ...cur, slots: next };
  });
}

export function clearSlot(slot: number): void {
  slotReportCache.delete(slot);
  explore.set((cur) => {
    const next = [...cur.slots];
    next[slot] = null;
    persistSlots(next);
    return {
      ...cur,
      slots: next,
      compareA: cur.compareA === slot ? null : cur.compareA,
      compareB: cur.compareB === slot ? null : cur.compareB,
    };
  });
  status(`Cleared slot S${String(slot + 1).padStart(2, "0")}.`);
}

export function pinCompare(which: "A" | "B", ref: number | "live" | null): void {
  if (which === "A") patchExplore({ compareA: ref });
  else patchExplore({ compareB: ref });
}

/** Resolve the FlowReport & label for a pinned compare reference (`"live"` or slot `0..11`). */
export function resolveCompareRef(
  s: ExploreState,
  ref: number | "live" | null,
): { report: FlowReport; label: string } | null {
  if (ref === null) return null;
  if (ref === "live") {
    return s.report ? { report: s.report, label: `Live (${s.report.model_id} ${s.report.quant_label})` } : null;
  }
  const sl = s.slots[ref];
  const rep = sl?.report ?? slotReportCache.get(ref);
  if (!sl || !rep) return null;
  return { report: rep, label: `S${String(ref + 1).padStart(2, "0")} ${sl.name}` };
}

export function exportSlotsBundleJson(): string {
  const s = explore.get();
  const nonNull = s.slots.map((sl) => {
    if (!sl) return null;
    const copy = { ...sl };
    delete copy.report;
    return copy;
  });
  return JSON.stringify({ schema: "tachibana/explore-slots/v1", slots: nonNull }, null, 2);
}

export function importSlotsBundleJson(raw: string): boolean {
  try {
    const parsed = JSON.parse(raw) as { slots?: (SaveSlot | null)[] };
    if (!Array.isArray(parsed.slots)) {
      status("Slot bundle must contain a `slots` array.", "error");
      return false;
    }
    const next: (SaveSlot | null)[] = Array.from({ length: SLOT_COUNT }, (_, i) => {
      const item = parsed.slots?.[i];
      if (!item || typeof item !== "object" || typeof item.model !== "string") return null;
      return { ...item, slot: i, report: slotReportCache.get(i) };
    });
    persistSlots(next);
    patchExplore({ slots: next });
    const count = next.filter(Boolean).length;
    status(`Imported ${count} experiment slot(s) into bank.`);
    return true;
  } catch (e) {
    status(`Slot bundle JSON error: ${errorText(e)}`, "error");
    return false;
  }
}

export function exportRecipeJson(): string {
  const s = explore.get();
  return JSON.stringify(
    {
      model: s.model,
      quant: s.quant,
      interventions: activeInterventions(s.interventions),
      doses: activeDoses(s.doses),
    },
    null,
    2,
  );
}

export function importRecipeJson(raw: string): boolean {
  try {
    const parsed = JSON.parse(raw) as { interventions?: Record<string, unknown>[]; doses?: Record<string, unknown>[] };
    const nextIv: InterventionDraft[] = [];
    for (const iv of parsed.interventions ?? []) {
      const kind = String(iv.kind ?? "");
      if (kind === "ablate" || kind === "boost" || kind === "clamp") {
        nextIv.push({
          id: uid("iv"),
          enabled: true,
          kind,
          layer: Number(iv.layer ?? 0),
          target: (iv.target as "ffn" | "anchor" | "shared") ?? "ffn",
          ...(iv.expert !== undefined ? { expert: Number(iv.expert) } : {}),
          indices: Array.isArray(iv.indices) ? iv.indices.map(Number) : [0],
          ...(kind === "boost" ? { factor: Number(iv.factor ?? 2) } : {}),
          ...(kind === "clamp" ? { value: Number(iv.value ?? 1) } : {}),
        } as InterventionDraft);
      } else if (kind === "force_experts" || kind === "ban_experts") {
        nextIv.push({
          id: uid("iv"),
          enabled: true,
          kind,
          layer: Number(iv.layer ?? 0),
          experts: Array.isArray(iv.experts) ? iv.experts.map(Number) : [],
        });
      }
    }
    const nextDoses: DoseDraft[] = (parsed.doses ?? []).map((d, i) => {
      const vec = Array.isArray(d.vector) ? d.vector.map(Number) : [];
      return {
        id: uid("dose"),
        enabled: true,
        label: String(d.label ?? `imported dose ${i + 1}`),
        site: String(d.site ?? "resid_post.0"),
        scale: Number(d.scale ?? 1),
        include_prompt: d.include_prompt !== false,
        vector: vec,
        norm: Math.sqrt(vec.reduce((a, x) => a + x * x, 0)),
        source: "import",
      };
    });
    patchExplore({ interventions: nextIv, doses: nextDoses });
    status(`Imported ${nextIv.length} intervention(s) and ${nextDoses.length} dose(s).`);
    return true;
  } catch (e) {
    status(`Recipe JSON error: ${errorText(e)}`, "error");
    return false;
  }
}
