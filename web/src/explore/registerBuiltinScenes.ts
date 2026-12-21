// Registers built-in pluggable 3D Observatory scenes into the scene registry.
// Imported at Observatory startup so keyboard shortcuts, deep-links, and the
// Viewport3D HUD mode bar automatically include every built-in scene plugin.

import { useSyncExternalStore } from "react";
import { getCustomObservatoryScene, registerObservatoryScene } from "./sceneRegistry";
import { buildHybridAnatomyScene } from "./scenes/hybrid";
import type { HybridArchitectureMap } from "./scenes/hybrid";
import type { SceneBuildInput } from "./scenes/shared";

let activeHybridStream: number | null = null;
let activeHybridAnatomy: HybridArchitectureMap | null = null;
let hybridAnatomyVersion = 0;
const anatomyListeners = new Set<() => void>();

function emitAnatomyChange(): void {
  hybridAnatomyVersion += 1;
  for (const fn of anatomyListeners) fn();
}

function subscribeHybridAnatomy(listener: () => void): () => void {
  anatomyListeners.add(listener);
  return () => {
    anatomyListeners.delete(listener);
  };
}

function getHybridAnatomyVersion(): number {
  return hybridAnatomyVersion;
}

/** Reactive hook notifying Viewport3D when loaded hybrid model anatomy changes. */
export function useHybridAnatomyVersion(): number {
  return useSyncExternalStore(
    subscribeHybridAnatomy,
    getHybridAnatomyVersion,
    getHybridAnatomyVersion,
  );
}

/** Update the active Hyper-Connection stream filter used by the 3D Hybrid scene. */
export function setHybridStreamFilter(stream: number | null): void {
  activeHybridStream = stream;
}

/** Read the currently selected Hyper-Connection stream filter (`null` = all streams). */
export function getHybridStreamFilter(): number | null {
  return activeHybridStream;
}

/** Provide real model hybrid anatomy (from `OP.hybrid_anatomy`) to the 3D Hybrid scene. */
export function setHybridAnatomyData(anatomy: HybridArchitectureMap | null): void {
  if (activeHybridAnatomy === anatomy) return;
  activeHybridAnatomy = anatomy;
  emitAnatomyChange();
}

/** Read the currently loaded hybrid anatomy map, if any. */
export function getHybridAnatomyData(): HybridArchitectureMap | null {
  return activeHybridAnatomy;
}

/** Idempotently register built-in Observatory scenes (e.g. key `7` Hybrid Anatomy). */
export function registerBuiltinScenes(): void {
  if (getCustomObservatoryScene("hybrid")) return;
  registerObservatoryScene({
    id: "hybrid",
    key: "7",
    label: "Hybrid",
    description:
      "Hybrid Architecture Anatomy (GDN/SSM, SparseAttn/QSA, PLE, HC streams, Shared+Routed MoE)",
    build: (input: SceneBuildInput) =>
      buildHybridAnatomyScene({
        ...input,
        anatomy: activeHybridAnatomy ?? undefined,
        selectedLayer: input.depthIndex >= 1 ? input.depthIndex - 1 : -1,
        activeStream: activeHybridStream,
      }),
  });
}

registerBuiltinScenes();
