// Persistence, IndexedDB FlowReport caching, summary statistics, and JSON bundle/recipe
// serialization helpers for the 3D Observatory 12-slot experiment bank.

import { idbDelete, idbGet, idbPut } from "../store/idb";
import type { DoseDraft, FlowReport, InterventionDraft, SaveSlot } from "./types";

export const SLOT_COUNT = 12;
const SLOTS_STORAGE_KEY = "tachibana.explore.slots.v1";
const slotIdbKey = (slot: number) => `explore:slot-report:${slot}`;

/** In-memory cache of full FlowReports for saved slots, backed by IndexedDB across reloads. */
export const slotReportCache = new Map<number, FlowReport>();

export function cacheSlotReport(slot: number, report: FlowReport | null | undefined): void {
  if (report) {
    slotReportCache.set(slot, report);
    void idbPut(slotIdbKey(slot), report);
  } else {
    slotReportCache.delete(slot);
    void idbDelete(slotIdbKey(slot));
  }
}

export async function hydrateSlotReports(): Promise<Map<number, FlowReport>> {
  const hydrated = new Map<number, FlowReport>();
  await Promise.all(
    Array.from({ length: SLOT_COUNT }, async (_, i) => {
      const rep = await idbGet<FlowReport>(slotIdbKey(i));
      if (rep && typeof rep === "object" && Array.isArray(rep.steps)) {
        slotReportCache.set(i, rep);
        hydrated.set(i, rep);
      }
    }),
  );
  return hydrated;
}

export function loadPersistedSlots(): (SaveSlot | null)[] {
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

export function persistSlots(slots: (SaveSlot | null)[]): void {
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

export function summarizeReport(rep: FlowReport | null): SaveSlot["summary"] {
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

export function serializeSlotsBundle(slots: (SaveSlot | null)[]): string {
  const nonNull = slots.map((sl) => {
    if (!sl) return null;
    const copy = { ...sl };
    delete copy.report;
    return copy;
  });
  return JSON.stringify({ schema: "tachibana/explore-slots/v1", slots: nonNull }, null, 2);
}

export function parseSlotsBundle(raw: string): (SaveSlot | null)[] {
  const parsed = JSON.parse(raw) as { slots?: (SaveSlot | null)[] };
  if (!Array.isArray(parsed.slots)) {
    throw new Error("Slot bundle must contain a `slots` array.");
  }
  return Array.from({ length: SLOT_COUNT }, (_, i) => {
    const item = parsed.slots?.[i];
    if (!item || typeof item !== "object" || typeof item.model !== "string") return null;
    return { ...item, slot: i, report: slotReportCache.get(i) };
  });
}

export function parseRecipeDrafts(
  raw: string,
  nextId: (prefix: string) => string,
): { interventions: InterventionDraft[]; doses: DoseDraft[] } {
  const parsed = JSON.parse(raw) as { interventions?: Record<string, unknown>[]; doses?: Record<string, unknown>[] };
  const interventions: InterventionDraft[] = [];
  for (const iv of parsed.interventions ?? []) {
    const kind = String(iv.kind ?? "");
    if (kind === "ablate" || kind === "boost" || kind === "clamp") {
      interventions.push({
        id: nextId("iv"),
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
      interventions.push({
        id: nextId("iv"),
        enabled: true,
        kind,
        layer: Number(iv.layer ?? 0),
        experts: Array.isArray(iv.experts) ? iv.experts.map(Number) : [],
      });
    }
  }
  const doses: DoseDraft[] = (parsed.doses ?? []).map((d, i) => {
    const vec = Array.isArray(d.vector) ? d.vector.map(Number) : [];
    return {
      id: nextId("dose"),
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
  return { interventions, doses };
}
