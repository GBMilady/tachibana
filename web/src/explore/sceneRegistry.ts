// Pluggable 3D Observatory Scene Registry: allows Superlab plugins to register custom
// Three.js scene builders that automatically appear in the Observatory HUD mode selector
// and deep-link router (`#/explore?mode=<id>`).

import { useSyncExternalStore } from "react";
import type { BuiltScene, SceneBuildInput } from "./scenes/shared";

export interface ObservatorySceneEntry {
  id: string;
  label: string;
  key: string;
  description?: string;
  build: (input: SceneBuildInput) => BuiltScene;
}

const scenes = new Map<string, ObservatorySceneEntry>();
const listeners = new Set<() => void>();
let snapshot: ObservatorySceneEntry[] = [];

function emit(): void {
  snapshot = [...scenes.values()];
  for (const fn of listeners) fn();
}

/** Register a custom 3D Observatory visualization scene; returns an unregister callback. */
export function registerObservatoryScene(entry: ObservatorySceneEntry): () => void {
  scenes.set(entry.id, entry);
  emit();
  return () => {
    scenes.delete(entry.id);
    emit();
  };
}

export function getCustomObservatoryScene(id: string): ObservatorySceneEntry | undefined {
  return scenes.get(id);
}

export function listCustomObservatoryScenes(): ObservatorySceneEntry[] {
  return snapshot;
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => void listeners.delete(listener);
}

export function useCustomObservatoryScenes(): ObservatorySceneEntry[] {
  return useSyncExternalStore(subscribe, listCustomObservatoryScenes, listCustomObservatoryScenes);
}
