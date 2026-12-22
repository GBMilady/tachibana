// Modern "Studio" research workbench shell:
//   - Collapsible left App Rail grouped into Core / Research / Platform with crisp icons
//   - Slim top Studio Bar with active model + precision capability badge, Cmd+K Command Palette,
//     cluster route pill, Menu popover trigger, Layout switcher (Studio | Classic), and RunButton
//   - Preserves full keyboard shortcuts, ARIA tablist/tabpanel semantics, Strip, and StatusLine

import { useEffect, useState } from "react";
import type { ReactNode } from "react";
import {
  Cpu,
  LayoutDashboard,
  Link2,
  LogOut,
  Menu as MenuIcon,
  PanelLeftClose,
  PanelLeftOpen,
  Search,
  Terminal,
} from "lucide-react";
import { closeFloats, openExplore, openWebTab, perform, setView } from "../actions/effects";
import { authState, signOut } from "../bus/auth";
import { ActivityCenter } from "../components/ui/ActivityCenter";
import { ClusterPill } from "../components/ui/ClusterPill";
import { StudioTip, ThemeDropdown } from "../components/ui/ThemeDropdown";
import { tip } from "../controls/tip";
import { vars } from "../controls/vars";
import { ACTION, VIEW } from "../gen/ids";
import { useLayoutStore } from "../store/layout";
import { models } from "../store/models";
import { memoryReadout } from "../store/resources";
import { status, ui, useStore, viewShells } from "../store/store";
import type { WebTab } from "../store/store";
import { actionOf } from "../store/tables";
import { openMenuList } from "./menus";
import type { Sources } from "./readout";
import { buildShareableUrl, parseDeepLink } from "./router";
import { iconForView, iconForWebView } from "./viewIcons";
import { activeWebTabOf, listCustomWebViews, listWebViews, useWorkbenchViews } from "./viewRegistry";
import type { WorkbenchViewEntry } from "./viewRegistry";
import { RunButton } from "./RunButton";
import { StatusLine } from "./StatusLine";
import { Strip } from "./Strip";

export function StudioShell({
  sources,
  activeAreaLabel,
  children,
}: {
  sources: Sources;
  activeAreaLabel: string;
  children: ReactNode;
}) {
  const shells = useStore(viewShells);
  const webTab = useStore(ui, activeWebTabOf);
  useWorkbenchViews();
  const customWebViews = listCustomWebViews();
  const builtinWebViews = listWebViews().filter((v) => !customWebViews.includes(v));
  const menuOpen = useStore(ui, (u) => u.menu !== null);
  const auth = useStore(authState);
  const modelState = useStore(models);

  const storedCollapsed = useLayoutStore((s) => s.railCollapsed);
  const toggleRail = useLayoutStore((s) => s.toggleRail);
  const setMode = useLayoutStore((s) => s.setMode);
  const openCommand = useLayoutStore((s) => s.openCommand);

  const [narrow, setNarrow] = useState(() =>
    typeof window !== "undefined" && typeof window.matchMedia === "function"
      ? window.matchMedia("(max-width: 1080px)").matches
      : false,
  );
  const [narrowExpanded, setNarrowExpanded] = useState(false);

  useEffect(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") return;
    const mq = window.matchMedia("(max-width: 1080px)");
    const onChange = () => {
      setNarrow(mq.matches);
      if (!mq.matches) setNarrowExpanded(false);
    };
    onChange();
    mq.addEventListener?.("change", onChange);
    return () => mq.removeEventListener?.("change", onChange);
  }, []);

  const railCollapsed = narrow ? !narrowExpanded : storedCollapsed;
  const onToggleRail = () => {
    if (narrow) setNarrowExpanded((v) => !v);
    else toggleRail();
  };

  const { describe, view } = sources;
  const guard = actionOf(describe, ACTION.tools_memory_guard, view);
  const memory = memoryReadout(sources.resources);
  const running = sources.shell.running;

  const activeModel = modelState.list.find((m) => m.id === modelState.current) ?? modelState.list[0];
  const scheme = activeModel?.precision?.quant_scheme;
  const qatOnly = Boolean(activeModel?.precision && !activeModel.precision.supports_fp32);

  const memTotal = sources.resources?.status.system.total_bytes ?? 0;
  const memAvail = sources.resources?.status.system.available_bytes ?? 0;
  const memFrac = memTotal > 0 ? Math.max(0, Math.min(1, (memTotal - memAvail) / memTotal)) : 0;

  const coreViews = describe.views.filter((v) => v.id === VIEW.playground || v.id === VIEW.arena || v.id === VIEW.chat || v.id === VIEW.eval);
  const labView = describe.views.find((v) => v.id === VIEW.lab);
  const settingsView = describe.views.find((v) => v.id === VIEW.settings);

  // one row of the rail: the icon, the name, and at its end the key it answers to. What the view
  // reports takes the key's place while it runs, and under the pointer.
  const railRow = (icon: ReactNode, name: string, key: string, info?: string, busy = false) => (
    <>
      <span className="rail-icon" aria-hidden="true">
        {icon}
      </span>
      {!railCollapsed ? (
        <span className="rail-copy" data-info={info ? "true" : undefined} data-busy={busy ? "true" : undefined}>
          {key ? <span className="digit">{key}</span> : null}
          <span className="name">{name}</span>
          {info ? (
            <span className="info" data-busy={String(busy)}>
              {info}
            </span>
          ) : null}
        </span>
      ) : busy ? (
        <span className="rail-busy-dot" aria-hidden="true" />
      ) : null}
    </>
  );

  const renderViewBtn = (v: (typeof describe.views)[number]) => {
    const selected = !webTab && v.id === view;
    return (
      <button
        key={v.id}
        type="button"
        className={`tab rail-item ${selected ? "active" : ""}`}
        role="tab"
        tabIndex={selected ? 0 : -1}
        aria-selected={selected}
        aria-label={railCollapsed ? v.name : undefined}
        data-tip={tip.view(v.id)}
        onClick={() => setView(v.id)}
      >
        {railRow(iconForView(v.id), v.name, v.key, shells[v.id].info, shells[v.id].running)}
      </button>
    );
  };

  const renderWebBtn = (entry: WorkbenchViewEntry) => (
    <button
      key={entry.id}
      type="button"
      className={`rail-item ${webTab === entry.id ? "active" : ""}`}
      aria-pressed={webTab === entry.id}
      aria-label={railCollapsed ? entry.title : undefined}
      data-tip={tip.text(entry.tipTitle, entry.tipBody)}
      onClick={() => (entry.id === "explore" ? openExplore() : openWebTab(entry.id as WebTab))}
    >
      {railRow(iconForWebView(entry.id), entry.id === "explore" ? entry.title : entry.shortName, entry.key)}
    </button>
  );

  const groupLabel = (name: string) => (railCollapsed ? <div className="rail-group-rule" aria-hidden="true" /> : <div className="rail-group-label">{name}</div>);

  return (
    <div className={`app-studio ${railCollapsed ? "rail-collapsed" : ""}`}>
      <aside className="studio-rail" aria-label="Workspace navigation">
        <div className="rail-head">
          <span className="lamp" data-on={String(running)} role="img" aria-label={running ? "running" : "idle"} />
          {!railCollapsed ? <span className="rail-brand">TACHIBANA</span> : null}
          <button
            type="button"
            className="rail-collapse-btn"
            aria-label={railCollapsed ? "Expand navigation rail" : "Collapse navigation rail"}
            onClick={onToggleRail}
          >
            {railCollapsed ? <PanelLeftOpen size={14} /> : <PanelLeftClose size={14} />}
          </button>
        </div>

        <nav className="studio-nav" role="tablist" aria-label="Views">
          {groupLabel("Core")}
          {coreViews.map(renderViewBtn)}
          {groupLabel("Research")}
          {labView ? renderViewBtn(labView) : null}
          {builtinWebViews.filter((v) => v.group === "research").map(renderWebBtn)}
          {groupLabel("Platform")}
          {builtinWebViews.filter((v) => v.group === "platform").map(renderWebBtn)}
          {settingsView ? renderViewBtn(settingsView) : null}
          {customWebViews.length > 0 ? (
            <>
              {groupLabel("Extensions")}
              {customWebViews.map(renderWebBtn)}
            </>
          ) : null}
        </nav>

        <div className="rail-foot">
          <button
            type="button"
            className="rail-memory"
            data-tip={tip.action(ACTION.tools_memory_guard)}
            aria-label={`Memory guard (${memory.policy}): ${memory.figures}`}
            onClick={() => guard && void perform(guard, 1)}
          >
            <span className="rail-mem-row">
              <span className="rail-mem-lbl">{railCollapsed ? "MEM" : "Memory guard"}</span>
              {!railCollapsed ? <span className="rail-mem-policy">{memory.policy}</span> : null}
            </span>
            <span className="rail-mem-bar" aria-hidden="true">
              <span className="rail-mem-fill" style={vars({ "--v": memFrac })} />
            </span>
            {!railCollapsed ? <span className="rail-mem-fig mono">{memory.figures}</span> : null}
          </button>

          {auth.mode === "auth" && auth.principal ? (
            <div className="rail-auth">
              {!railCollapsed ? (
                <span className="rail-auth-id cut" title={`${auth.principal.name} (${auth.principal.role})`}>
                  {auth.principal.role && auth.principal.role !== auth.principal.name
                    ? `${auth.principal.name} · ${auth.principal.role}`
                    : auth.principal.name}
                </span>
              ) : null}
              <button type="button" className="rail-signout" title="Sign out" aria-label="Sign out" onClick={() => void signOut()}>
                <LogOut size={13} />
              </button>
            </div>
          ) : null}
        </div>
      </aside>

      <div className="studio-main">
        <header className="studio-bar">
          <div className="studio-bar-left">
            <span className="studio-crumb">{activeAreaLabel}</span>
            {activeModel ? (
              <button
                type="button"
                className="studio-model-pill"
                title="Switch active model (⌘K)"
                onClick={() => openCommand("model ")}
              >
                <Cpu size={13} aria-hidden="true" />
                <span className="mono cut">{activeModel.id}</span>
                {scheme ? (
                  <span className={`studio-prec-badge mono ${qatOnly ? "n64" : "fp32"}`}>{scheme}</span>
                ) : null}
              </button>
            ) : null}
            <ClusterPill />
            {!webTab && sources.shell.readout ? <span className="readout studio-readout">{sources.shell.readout}</span> : null}
          </div>

          <div className="studio-bar-right">
            <button
              type="button"
              className="studio-cmdk-btn"
              onClick={() => openCommand("")}
              aria-label="Open command palette"
            >
              <Search size={13} aria-hidden="true" />
              <span className="studio-cmdk-lbl">Jump to op, model, view…</span>
              <kbd>⌘K</kbd>
            </button>

            <div className="layout-switch" role="group" aria-label="Layout mode">
              <button
                type="button"
                className="layout-switch-btn active"
                aria-pressed={true}
                title="Studio layout"
                onClick={() => setMode("studio")}
              >
                <LayoutDashboard size={12} aria-hidden="true" />
                <span>Studio</span>
              </button>
              <button
                type="button"
                className="layout-switch-btn"
                aria-pressed={false}
                title="Classic layout: the terminal's"
                onClick={() => setMode("classic")}
              >
                <Terminal size={12} aria-hidden="true" />
                <span>Classic</span>
              </button>
            </div>

            <ActivityCenter />

            <ThemeDropdown />

            <StudioTip label="Copy link to this view">
              <button
                type="button"
                className="studio-icon-btn"
                aria-label="Copy deep link"
                onClick={() => {
                  const cur = typeof location !== "undefined" ? parseDeepLink(location.hash) : { route: webTab ?? view, params: {} };
                  const route = webTab ?? view;
                  const params: Record<string, string | undefined> = { ...cur.params };
                  if (route === "explore" && activeModel?.id) params.model = activeModel.id;
                  const url = buildShareableUrl(route, params);
                  void navigator.clipboard?.writeText(url).catch(() => undefined);
                  status(`Copied link: ${url}`);
                }}
              >
                <Link2 size={14} aria-hidden="true" />
              </button>
            </StudioTip>

            <StudioTip label="Menus (F1)">
              <button
                type="button"
                className="studio-icon-btn"
                aria-label="Menus"
                aria-haspopup="true"
                aria-expanded={menuOpen}
                data-menu="fold"
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => (menuOpen ? closeFloats() : openMenuList())}
              >
                <MenuIcon size={14} />
              </button>
            </StudioTip>

            <RunButton sources={sources} />
          </div>
        </header>

        <main
          className="body"
          role="tabpanel"
          aria-label={activeAreaLabel}
          data-view={webTab ?? view}
          data-web-view={webTab ? "true" : undefined}
          data-inspect={String(!webTab && sources.shell.inspect)}
        >
          {children}
        </main>

        {!webTab ? <Strip sources={sources} /> : null}
        <StatusLine sources={sources} />
      </div>
    </div>
  );
}
