// What the bands read to draw themselves: the tables, the settings, the memory guard, the
// view in front and what it reports. Null until the tables have arrived.

import { useMemo } from "react";
import { resources } from "../store/resources";
import { settings } from "../store/settings";
import { ui, useStore, viewShells } from "../store/store";
import { tables } from "../store/tables";
import type { Sources } from "./readout";

export function useSources(): Sources | null {
  const describe = useStore(tables);
  const set = useStore(settings);
  const res = useStore(resources);
  const view = useStore(ui, (u) => u.view);
  const shell = useStore(viewShells, (v) => v[view]);
  return useMemo(() => (describe ? { describe, settings: set, resources: res, view, shell } : null), [describe, set, res, view, shell]);
}

/** The same, read once outside a component (a key handler). */
export function sourcesNow(): Sources | null {
  const describe = tables.get();
  if (!describe) return null;
  const view = ui.get().view;
  return { describe, settings: settings.get(), resources: resources.get(), view, shell: viewShells.get()[view] };
}
