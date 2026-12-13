// The models under the models root, as `models` lists them, and the one that is
// highlighted: the model the Model menu, Run and the pick column mean.

import { call } from "../bus/client";
import { listen, listenGap } from "../bus/events";
import { OP } from "../gen/ids";
import type { Model } from "../types/common";
import { TOPIC } from "../types/events";
import { createStore } from "./store";

export interface ModelsState {
  root: string;
  list: Model[];
  /** The id of the highlighted model; empty when there is none. */
  current: string;
}

export const models = createStore<ModelsState>({ root: "", list: [], current: "" });

/** Reads the list (the op rescans the root). The highlight stays on its model, or goes to
    the first one that can run. */
export async function loadModels(): Promise<void> {
  const got = await call(OP.models, {});
  models.set((last) => {
    const kept = got.models.some((m) => m.id === last.current) ? last.current : "";
    const first = got.models.find(runnable) ?? got.models[0];
    return { root: got.root, list: got.models, current: kept || (first?.id ?? "") };
  });
}

export function runnable(m: Model): boolean {
  return m.support.status === "ok";
}

export function modelSupportsFp32(m: Model | undefined): boolean {
  return m?.precision ? m.precision.supports_fp32 : true;
}

export function modelNativeQuant(m: Model | undefined): "fp32" | "n64" {
  if (!m?.precision) return "fp32";
  return m.precision.native_quant === "n64" ? "n64" : "fp32";
}

export function modelCanCompareSameModel(m: Model | undefined): boolean {
  return m?.precision ? m.precision.can_compare_fp32_same_model : true;
}

export interface ResolvedTargetProfile {
  targetLabel: string;
  hostLabel: string;
  memoryUnit: string;
  estTokS: number | null;
  memoryMb: number | null;
  quantScheme: string;
}

/** Normalized deployment target telemetry derived from the backend `target_profile`. */
export function targetProfileOf(m: Model | undefined): ResolvedTargetProfile {
  const tp = m?.target_profile;
  return {
    targetLabel: tp?.target_label || "Target",
    hostLabel: tp?.host_label || "Host",
    memoryUnit: tp?.memory_unit || "MB",
    estTokS: tp?.est_tok_s ?? m?.n64_tps ?? null,
    memoryMb: tp?.memory_mb ?? m?.rdram_mb ?? null,
    quantScheme: tp?.quant_scheme || m?.precision?.quant_scheme || m?.quant_line || "FP32",
  };
}

/** Dynamic active model ID resolved from the highlighted model or first runnable checkpoint. */
export function activeModelId(state: ModelsState = models.get()): string {
  return state.current || state.list.find(runnable)?.id || state.list[0]?.id || "";
}

export function currentModel(state: ModelsState = models.get()): Model | undefined {
  return state.list.find((m) => m.id === state.current);
}

export function highlight(id: string): void {
  models.set((last) => (last.list.some((m) => m.id === id) ? { ...last, current: id } : last));
}

/** Moves the highlight by `by` rows and stops at the ends. */
export function moveHighlight(by: number): void {
  models.set((last) => {
    const at = last.list.findIndex((m) => m.id === last.current);
    const next = last.list[Math.max(0, Math.min(last.list.length - 1, at + by))];
    return next ? { ...last, current: next.id } : last;
  });
}

/** Reads the list again when the root was rescanned, here or in another window. */
export function followModels(): () => void {
  const reload = () => void loadModels().catch(() => undefined);
  const stops = [listen(TOPIC.models, reload), listenGap(reload)];
  return () => stops.forEach((stop) => stop());
}
