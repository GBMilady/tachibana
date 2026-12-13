// Pluggable Lab Result Renderer Registry: allows Superlab plugins to register custom
// React renderers for any `Section.kind`, `result_schema`, or `op` name without editing
// `web/src/lab/Result.tsx`.

import { useSyncExternalStore } from "react";
import type { ReactNode } from "react";
import type { Shown } from "../store/lab";
import type { Section } from "../types/lab";

export interface ResultRendererEntry {
  id: string;
  /** Optional display label when rendered as a custom result tab. */
  label?: string;
  /** Match a `result_view` section by its `kind` string. */
  sectionKind?: string;
  /** Match a whole Lab result by `shown.view.result_schema` (prefix or exact). */
  schema?: string;
  /** Match a whole Lab result by operation name (`shown.view.op`). */
  op?: string;
  renderSection?: (section: Section, shown: Shown) => ReactNode;
  renderResult?: (shown: Shown) => ReactNode;
}

const entries = new Map<string, ResultRendererEntry>();
const listeners = new Set<() => void>();
let snapshot: ResultRendererEntry[] = [];

function emit(): void {
  snapshot = [...entries.values()];
  for (const fn of listeners) fn();
}

/** Register a custom Lab result or section renderer; returns an unregister callback. */
export function registerResultRenderer(entry: ResultRendererEntry): () => void {
  entries.set(entry.id, entry);
  emit();
  return () => {
    entries.delete(entry.id);
    emit();
  };
}

export function listResultRenderers(): ResultRendererEntry[] {
  return snapshot;
}

export function findSectionRenderer(kind: string): ResultRendererEntry | undefined {
  for (const e of snapshot) {
    if (e.sectionKind === kind && e.renderSection) return e;
  }
  return undefined;
}

export function findResultRenderer(shown: Shown): ResultRendererEntry | undefined {
  const schema = (shown.view as { result_schema?: string }).result_schema ?? "";
  const op = shown.view.op ?? "";
  for (const e of snapshot) {
    if (!e.renderResult) continue;
    if (e.schema && (schema === e.schema || schema.startsWith(e.schema))) return e;
    if (e.op && op === e.op) return e;
  }
  return undefined;
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => void listeners.delete(listener);
}

export function useResultRenderers(): ResultRendererEntry[] {
  return useSyncExternalStore(subscribe, listResultRenderers, listResultRenderers);
}
