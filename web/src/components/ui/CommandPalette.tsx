// Global Cmd+K / Ctrl+K Command Palette (available in both Studio and Classic layouts).
// Fuzzy-searches views, registered Lab operations, loaded models (with precision capability badges),
// 3D Observatory modes, layout switching, and all 18 themes.

import { Fragment, useEffect, useMemo, useRef, useState } from "react";
import type { KeyboardEvent as ReactKeyboardEvent } from "react";
import * as Dialog from "@radix-ui/react-dialog";
import { Box, Cpu, FlaskConical, LayoutDashboard, Palette, Search, Terminal } from "lucide-react";
import { openExplore, openWebTab, setView } from "../../actions/effects";
import { call } from "../../bus/client";
import { useCustomObservatoryScenes } from "../../explore/sceneRegistry";
import type { ExploreMode } from "../../explore/types";
import { OP, SETTING, VIEW } from "../../gen/ids";
import type { ViewId } from "../../gen/ids";
import { iconForView, iconForWebView } from "../../shell/viewIcons";
import { getWorkbenchView, listCustomWebViews, useWorkbenchViews } from "../../shell/viewRegistry";
import { selectOp } from "../../store/lab";
import { useLayoutStore } from "../../store/layout";
import { models } from "../../store/models";
import { patch, status, useStore } from "../../store/store";
import { tables } from "../../store/tables";

interface PaletteItem {
  id: string;
  group: "Views" | "Models" | "3D Modes" | "Lab Ops" | "Layout & Theme";
  title: string;
  subtitle: string;
  badge?: string;
  keywords: string;
  run: () => void;
}

const MODES_3D: { id: ExploreMode; title: string; subtitle: string }[] = [
  { id: "lattice", title: "3D: Holo Lattice", subtitle: "Horizontal luminous layer grids & golden residual stream" },
  { id: "cathedral", title: "3D: Residual Cathedral", subtitle: "Layer norm pillars & activation manifolds" },
  { id: "stream", title: "3D: Flow Stream", subtitle: "Token-by-token residual trajectory ribbons" },
  { id: "neurons", title: "3D: Neuron Cloud", subtitle: "Interactive MLP & MoE neuron activations for surgical edits" },
  { id: "cascade", title: "3D: MoE Cascade", subtitle: "Expert routing flow & dual-gear upshift bands" },
  { id: "galaxy", title: "3D: Embedding Galaxy", subtitle: "3D PCA token & latent-space constellation" },
];

const VIEW_SUBTITLE: Record<ViewId, string> = {
  [VIEW.playground]: "One model, one prompt, token by token",
  [VIEW.arena]: "Models side by side, in lockstep",
  [VIEW.chat]: "Multi-turn, with memory and state",
  [VIEW.eval]: "Cross-entropy and perplexity suite",
  [VIEW.lab]: "Every operation: form, DAG, notebook, schedules",
  [VIEW.settings]: "Defaults, profiles, themes",
};

/** Keeps the cursor row in sight as the arrows walk past the edge of the list. */
function keepInSight(el: HTMLElement | null): void {
  el?.scrollIntoView?.({ block: "nearest" });
}

function scoreMatch(item: PaletteItem, rawQuery: string): number {
  const q = rawQuery.trim().toLowerCase();
  if (!q) return 1;
  const tokens = q.split(/\s+/).filter(Boolean);
  const hay = `${item.title} ${item.subtitle} ${item.keywords} ${item.group}`.toLowerCase();
  let score = 0;
  for (const tok of tokens) {
    const idx = hay.indexOf(tok);
    if (idx === -1) return 0;
    score += item.title.toLowerCase().startsWith(tok) ? 10 : item.title.toLowerCase().includes(tok) ? 5 : 2;
  }
  return score;
}

export function CommandPalette() {
  const open = useLayoutStore((s) => s.commandOpen);
  const query = useLayoutStore((s) => s.commandQuery);
  const mode = useLayoutStore((s) => s.mode);
  const closeCommand = useLayoutStore((s) => s.closeCommand);
  const setCommandQuery = useLayoutStore((s) => s.setCommandQuery);
  const toggleMode = useLayoutStore((s) => s.toggleMode);
  const toggleRail = useLayoutStore((s) => s.toggleRail);

  const describe = useStore(tables);
  const modelState = useStore(models);
  const [cursor, setCursor] = useState(0);
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (open) {
      setCursor(0);
      requestAnimationFrame(() => inputRef.current?.focus());
    }
  }, [open]);

  const allViews = useWorkbenchViews();
  const customViews = useMemo(() => {
    void allViews;
    return listCustomWebViews();
  }, [allViews]);
  const customScenes = useCustomObservatoryScenes();

  const allItems = useMemo<PaletteItem[]>(() => {
    const items: PaletteItem[] = [];
    if (describe) {
      for (const v of describe.views) {
        items.push({
          id: `view:${v.id}`,
          group: "Views",
          title: v.name,
          subtitle: VIEW_SUBTITLE[v.id],
          badge: v.key,
          keywords: `${v.id} ${v.name} view tab`,
          run: () => setView(v.id),
        });
      }
    }
    items.push(
      {
        id: "web:explore",
        group: "Views",
        title: "3D Observatory",
        subtitle: "Residual stream, neuron surgery, A/B slots",
        badge: getWorkbenchView("explore")?.key,
        keywords: "3d observatory explorer webgl steering latent",
        run: () => openExplore(),
      },
      {
        id: "web:artifacts",
        group: "Views",
        title: "Artifacts & Lineage",
        subtitle: "Captured results, slots and A/B diff",
        badge: getWorkbenchView("artifacts")?.key,
        keywords: "artifacts lineage diff compare fork dag export training",
        run: () => openWebTab("artifacts"),
      },
      {
        id: "web:cluster",
        group: "Views",
        title: "Cluster",
        subtitle: "Nodes, routing, broadcast",
        badge: getWorkbenchView("cluster")?.key,
        keywords: "cluster nodes peers remote mesh",
        run: () => openWebTab("cluster"),
      },
      {
        id: "web:harness",
        group: "Views",
        title: "Agent Harness",
        subtitle: "Playbooks, approval gates, MCP",
        badge: getWorkbenchView("harness")?.key,
        keywords: "agent harness autonomous playbooks approval mcp",
        run: () => openWebTab("harness"),
      },
      {
        id: "web:security",
        group: "Views",
        title: "Security & Access",
        subtitle: "Users, API keys, audit log",
        badge: getWorkbenchView("security")?.key,
        keywords: "security rbac auth keys audit users",
        run: () => openWebTab("security"),
      },
      ...customViews.map((cv) => ({
        id: `web:${cv.id}`,
        group: "Views" as const,
        title: cv.title,
        subtitle: cv.tipBody,
        badge: cv.key || "plugin",
        keywords: `${cv.id} ${cv.title} ${cv.shortName} plugin extension`,
        run: () => openWebTab(cv.id),
      })),
    );

    for (const cs of customScenes) {
      items.push({
        id: `3d:${cs.id}`,
        group: "3D Modes",
        title: `3D: ${cs.label}`,
        subtitle: cs.description || `Custom Observatory scene (${cs.id})`,
        badge: cs.key || "plugin",
        keywords: `3d observatory scene plugin ${cs.id} ${cs.label}`,
        run: () => {
          openExplore();
          void import("../../explore/store").then(({ patchExplore }) => patchExplore({ mode: cs.id as ExploreMode }));
        },
      });
    }

    items.push({
      id: "layout:switch",
      group: "Layout & Theme",
      title: mode === "studio" ? "Switch to Classic Layout" : "Switch to Studio Layout",
      subtitle: mode === "studio" ? "The terminal app's menus, tabs and strip" : "App rail and resizable docks",
      keywords: "layout mode studio classic tui modern workbench switch",
      run: () => {
        toggleMode();
        status(`Switched to ${mode === "studio" ? "Classic" : "Studio"} layout.`);
      },
    });
    if (mode === "studio") {
      items.push({
        id: "layout:rail",
        group: "Layout & Theme",
        title: "Toggle App Rail",
        subtitle: "Collapse or expand the navigation",
        keywords: "sidebar rail collapse expand studio",
        run: () => toggleRail(),
      });
    }

    for (const m of modelState.list) {
      const scheme = m.precision?.quant_scheme ?? (m.is_moe ? "MoE" : "Dense");
      const qatOnly = m.precision ? !m.precision.supports_fp32 : false;
      const paramsM = `${(m.params / 1e6).toFixed(1)}M`;
      items.push({
        id: `model:${m.id}`,
        group: "Models",
        title: m.id,
        subtitle: `${m.arch} · ${paramsM} · ${m.geometry}${qatOnly ? " · QAT-only" : ""}`,
        badge: scheme,
        keywords: `model ${m.id} ${m.display_name} ${m.arch} ${scheme} ${m.is_moe ? "moe" : "dense"}`,
        run: () => {
          patch(models, { current: m.id });
          void import("../../explore/store").then((mod) => mod.patchExplore({ model: m.id }));
          status(`Selected model ${m.id} (${scheme}).`);
        },
      });
    }

    for (const m3 of MODES_3D) {
      items.push({
        id: `3d:${m3.id}`,
        group: "3D Modes",
        title: m3.title,
        subtitle: m3.subtitle,
        keywords: `3d observatory ${m3.id} ${m3.title}`,
        run: () => {
          void import("../../explore/store").then((mod) => mod.patchExplore({ mode: m3.id }));
          openExplore();
        },
      });
    }

    if (describe) {
      for (const op of describe.ops) {
        const gName = describe.groups[op.group] ?? "Lab";
        items.push({
          id: `op:${op.name}`,
          group: "Lab Ops",
          title: op.name,
          subtitle: op.summary || `Open ${op.name} in Lab`,
          badge: gName,
          keywords: `op lab ${op.name} ${gName} ${op.summary}`,
          run: () => {
            setView(VIEW.lab);
            void selectOp(op.name);
          },
        });
      }
      for (const theme of describe.themes.themes) {
        items.push({
          id: `theme:${theme.name}`,
          group: "Layout & Theme",
          title: `Theme: ${theme.label}`,
          subtitle: `${theme.kind} · ${theme.description}`,
          keywords: `theme color dark light ${theme.name} ${theme.label}`,
          run: () => {
            document.documentElement.dataset.theme = theme.name;
            void call(OP.settings_set, { values: { [SETTING.display_theme]: theme.name }, scope: "session" });
            status(`Theme set to ${theme.label}.`);
          },
        });
      }
    }
    return items;
  }, [customViews, customScenes, describe, modelState.list, mode, toggleMode, toggleRail]);

  const filtered = useMemo(() => {
    const q = query.trim();
    if (!q) {
      // Show compact curated defaults before typing: Views, Layout, 3D modes, top models
      return allItems.filter((it) => it.group !== "Lab Ops" && !it.id.startsWith("theme:")).slice(0, 24);
    }
    return allItems
      .map((item) => ({ item, score: scoreMatch(item, q) }))
      .filter((x) => x.score > 0)
      .sort((a, b) => b.score - a.score)
      .slice(0, 40)
      .map((x) => x.item);
  }, [allItems, query]);

  const safeCursor = Math.max(0, Math.min(filtered.length - 1, cursor));

  if (!open) return null;

  const execute = (item: PaletteItem | undefined) => {
    if (!item) return;
    closeCommand();
    item.run();
  };

  const onKeyDown = (e: ReactKeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      closeCommand();
    } else if (e.key === "ArrowDown") {
      e.preventDefault();
      setCursor((c) => Math.min(filtered.length - 1, c + 1));
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setCursor((c) => Math.max(0, c - 1));
    } else if (e.key === "Enter") {
      e.preventDefault();
      execute(filtered[safeCursor]);
    }
  };

  const iconFor = ({ group, id }: PaletteItem) => {
    switch (group) {
      case "Views":
        return describe?.views.some((v) => id.endsWith(`:${v.id}`))
          ? iconForView(id.slice(id.indexOf(":") + 1) as ViewId, 14)
          : iconForWebView(id.slice(id.indexOf(":") + 1), 14);
      case "Models":
        return <Cpu size={14} />;
      case "3D Modes":
        return <Box size={14} />;
      case "Lab Ops":
        return <FlaskConical size={14} />;
      case "Layout & Theme":
        return mode === "studio" ? <Terminal size={14} /> : <LayoutDashboard size={14} />;
    }
  };

  return (
    <Dialog.Root
      open={open}
      modal={false}
      onOpenChange={(nextOpen) => {
        if (!nextOpen) closeCommand();
      }}
    >
      <Dialog.Portal>
        {open ? <div className="cmdk-backdrop" aria-hidden="true" onClick={closeCommand} /> : null}
        <Dialog.Content
          className="cmdk-card cmdk-portal-card"
          aria-label="Command palette"
          onPointerDownOutside={closeCommand}
          onInteractOutside={closeCommand}
          onOpenAutoFocus={(e) => {
            e.preventDefault();
            inputRef.current?.focus();
          }}
        >
          <Dialog.Title className="sr-only">Command Palette</Dialog.Title>
          <Dialog.Description className="sr-only">
            Search views, models, {describe?.ops.length ? `${describe.ops.length} ` : ""}Lab operations, 3D Observatory modes, layouts, and themes.
          </Dialog.Description>
          <div className="cmdk-search">
            <Search size={15} className="cmdk-search-icon" aria-hidden="true" />
            <input
              ref={inputRef}
              type="text"
              className="cmdk-input"
              placeholder="View, model, op, 3D mode, theme…"
              aria-label="Command search"
              value={query}
              onChange={(e) => {
                setCommandQuery(e.target.value);
                setCursor(0);
              }}
              onKeyDown={onKeyDown}
            />
            <kbd className="cmdk-esc">Esc</kbd>
          </div>

          <div className="cmdk-list" role="listbox" aria-label="Commands">
            {filtered.length === 0 ? (
              <div className="cmdk-empty">No matching views, models, ops, or themes.</div>
            ) : (
              filtered.map((item, idx) => (
                <Fragment key={item.id}>
                {!query.trim() && item.group !== filtered[idx - 1]?.group ? (
                  <div className="cmdk-group" role="presentation">
                    {item.group}
                  </div>
                ) : null}
                <button
                  ref={idx === safeCursor ? keepInSight : undefined}
                  type="button"
                  role="option"
                  aria-selected={idx === safeCursor}
                  className={`cmdk-item ${idx === safeCursor ? "active" : ""}`}
                  onMouseMove={() => setCursor(idx)}
                  onClick={() => execute(item)}
                >
                  <span className="cmdk-item-icon" aria-hidden="true">
                    {item.id.startsWith("theme:") ? <Palette size={14} /> : iconFor(item)}
                  </span>
                  <span className="cmdk-item-text">
                    <span className="cmdk-item-title">{item.title}</span>
                    <span className="cmdk-item-sub">{item.subtitle}</span>
                  </span>
                  {item.badge ? <span className="cmdk-item-badge mono">{item.badge}</span> : null}
                </button>
                </Fragment>
              ))
            )}
          </div>

          <div className="cmdk-foot">
            <span>
              <kbd>↑↓</kbd> navigate
            </span>
            <span>
              <kbd>Enter</kbd> run
            </span>
            <span className="spacer" />
            <span className="muted mono">{filtered.length} of {allItems.length}</span>
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
