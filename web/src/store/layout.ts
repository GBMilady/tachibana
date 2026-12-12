// Layout mode & dock persistence store (Zustand).
// Supports two first-class workbench shells switchable at any time:
//   - "studio": modern research workbench (collapsible icon App Rail, slim Studio Bar,
//     Cmd+K Command Palette, resizable/collapsible docks)
//   - "classic": original TUI-mirror 5-band layout (MenuBar, Tabs, Body, Strip, StatusLine)

import { create } from "zustand";

export type LayoutMode = "studio" | "classic";

export interface DockLayout {
  left?: number;
  right?: number;
  leftCollapsed?: boolean;
  rightCollapsed?: boolean;
  focusCenter?: boolean;
}

interface PersistedLayout {
  mode: LayoutMode;
  railCollapsed: boolean;
  docks: Record<string, DockLayout>;
}

const STORAGE_KEY = "tachibana.layout.v1";

function loadPersisted(): PersistedLayout {
  try {
    const raw = typeof localStorage !== "undefined" ? localStorage.getItem(STORAGE_KEY) : null;
    if (!raw) return { mode: "studio", railCollapsed: false, docks: {} };
    const parsed = JSON.parse(raw) as Partial<PersistedLayout>;
    return {
      mode: parsed.mode === "classic" ? "classic" : "studio",
      railCollapsed: Boolean(parsed.railCollapsed),
      docks: parsed.docks && typeof parsed.docks === "object" ? parsed.docks : {},
    };
  } catch {
    return { mode: "studio", railCollapsed: false, docks: {} };
  }
}

function savePersisted(state: PersistedLayout): void {
  try {
    if (typeof localStorage !== "undefined") {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
    }
  } catch {
    // ignore storage quota / private-mode errors
  }
}

export interface LayoutStoreState extends PersistedLayout {
  commandOpen: boolean;
  commandQuery: string;
  setMode: (mode: LayoutMode) => void;
  toggleMode: () => void;
  setRailCollapsed: (collapsed: boolean) => void;
  toggleRail: () => void;
  openCommand: (initialQuery?: string) => void;
  closeCommand: () => void;
  toggleCommand: () => void;
  setCommandQuery: (q: string) => void;
  setDock: (dockId: string, patch: Partial<DockLayout>) => void;
  resetDock: (dockId: string) => void;
  resetAll: (mode?: LayoutMode) => void;
}

const initial = loadPersisted();

export const useLayoutStore = create<LayoutStoreState>((set, get) => ({
  mode: initial.mode,
  railCollapsed: initial.railCollapsed,
  docks: initial.docks,
  commandOpen: false,
  commandQuery: "",

  setMode: (mode) => {
    set({ mode });
    const s = get();
    savePersisted({ mode: s.mode, railCollapsed: s.railCollapsed, docks: s.docks });
  },

  toggleMode: () => {
    const next: LayoutMode = get().mode === "studio" ? "classic" : "studio";
    get().setMode(next);
  },

  setRailCollapsed: (railCollapsed) => {
    set({ railCollapsed });
    const s = get();
    savePersisted({ mode: s.mode, railCollapsed: s.railCollapsed, docks: s.docks });
  },

  toggleRail: () => {
    get().setRailCollapsed(!get().railCollapsed);
  },

  openCommand: (initialQuery = "") => set({ commandOpen: true, commandQuery: initialQuery }),
  closeCommand: () => set({ commandOpen: false, commandQuery: "" }),
  toggleCommand: () => set((s) => ({ commandOpen: !s.commandOpen, commandQuery: s.commandOpen ? "" : s.commandQuery })),
  setCommandQuery: (commandQuery) => set({ commandQuery }),

  setDock: (dockId, patch) => {
    const nextDocks = {
      ...get().docks,
      [dockId]: { ...(get().docks[dockId] ?? {}), ...patch },
    };
    set({ docks: nextDocks });
    const s = get();
    savePersisted({ mode: s.mode, railCollapsed: s.railCollapsed, docks: s.docks });
  },

  resetDock: (dockId) => {
    const nextDocks = { ...get().docks };
    delete nextDocks[dockId];
    set({ docks: nextDocks });
    const s = get();
    savePersisted({ mode: s.mode, railCollapsed: s.railCollapsed, docks: s.docks });
  },

  resetAll: (mode = "studio") => {
    set({ mode, railCollapsed: false, docks: {}, commandOpen: false, commandQuery: "" });
  },
}));

export function setLayoutMode(mode: LayoutMode): void {
  useLayoutStore.getState().setMode(mode);
}
