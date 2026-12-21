// Registers built-in pluggable 3D Observatory scenes into the scene registry.
// Imported at Observatory startup so keyboard shortcuts, deep-links, and the
// Viewport3D HUD mode bar automatically include every built-in scene plugin.

import { getCustomObservatoryScene, registerObservatoryScene } from "./sceneRegistry";
import { buildHybridAnatomyScene } from "./scenes/hybrid";
import type { SceneBuildInput } from "./scenes/shared";

let activeHybridStream: number | null = null;

/** Update the active Hyper-Connection stream filter used by the 3D Hybrid scene. */
export function setHybridStreamFilter(stream: number | null): void {
  activeHybridStream = stream;
}

/** Read the currently selected Hyper-Connection stream filter (`null` = all streams). */
export function getHybridStreamFilter(): number | null {
  return activeHybridStream;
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
        selectedLayer: input.depthIndex >= 1 ? input.depthIndex - 1 : -1,
        activeStream: activeHybridStream,
      }),
  });
}

registerBuiltinScenes();
