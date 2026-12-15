// Modern "Studio" research workbench shell:
//   - Collapsible left App Rail grouped into Core / Research / Platform with crisp icons
//   - Slim top Studio Bar with active model + precision capability badge, Cmd+K Command Palette,
//     cluster route pill, Menu popover trigger, Layout switcher (Studio | Classic), and RunButton
//   - Preserves full keyboard shortcuts, ARIA tablist/tabpanel semantics, Strip, and StatusLine

import { useEffect, useState } from "react";
import type { ReactNode } from "react";
import {
  Archive,
  BarChart3,
  Bot,
  Box,
  Cpu,
  FlaskConical,
  LayoutDashboard,
  Link2,
  LogOut,
  Menu as MenuIcon,
  MessageSquare,
  Network,
  PanelLeftClose,
  PanelLeftOpen,
  Search,
  Shield,
  SlidersHorizontal,
  Sparkles,
  Swords,
  Terminal,
} from "lucide-react";
import { openExplore, openWebTab, perform, setView } from "../actions/effects";
import { authState, signOut } from "../bus/auth";
import { ActivityCenter } from "../components/ui/ActivityCenter";
import { ClusterPill } from "../components/ui/ClusterPill";
import { StudioTip, ThemeDropdown } from "../components/ui/ThemeDropdown";
import { tip } from "../controls/tip";
import { vars } from "../controls/vars";
import { ACTION, VIEW } from "../gen/ids";
import type { ViewId } from "../gen/ids";
import { useLayoutStore } from "../store/layout";
import { models } from "../store/models";
import { memoryReadout } from "../store/resources";
import { status, ui, useStore, viewShells } from "../store/store";
import { actionOf } from "../store/tables";
import { openMenuList } from "./menus";
import type { Sources } from "./readout";
import { buildShareableUrl, parseDeepLink } from "./router";
import { activeWebTabOf, listCustomWebViews, useWorkbenchViews } from "./viewRegistry";
import { RunButton } from "./RunButton";
import { StatusLine } from "./StatusLine";
import { Strip } from "./Strip";

function iconForView(id: ViewId) {
  switch (id) {
    case VIEW.playground:
      return <Sparkles size={15} />;
    case VIEW.arena:
      return <Swords size={15} />;
    case VIEW.chat:
      return <MessageSquare size={15} />;
    case VIEW.eval:
      return <BarChart3 size={15} />;
    case VIEW.lab:
      return <FlaskConical size={15} />;
    case VIEW.settings:
      return <SlidersHorizontal size={15} />;
  }
}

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

  const renderViewBtn = (v: (typeof describe.views)[number]) => {
    const selected = !webTab && v.id === view;
    const busy = shells[v.id].running;
    return (
      <button
        key={v.id}
        type="button"
        className={`tab rail-item ${selected ? "active" : ""}`}
        role="tab"
        tabIndex={selected ? 0 : -1}
        aria-selected={selected}
        data-tip={tip.view(v.id)}
        title={railCollapsed ? `${v.name} (${v.key})` : undefined}
        onClick={() => setView(v.id)}
      >
        <span className="rail-icon" aria-hidden="true">
          {iconForView(v.id)}
        </span>
        {!railCollapsed ? (
          <span className="rail-copy">
            <span className="rail-row">
              <span className="digit">{v.key}</span>
              <span className="name">{v.name}</span>
            </span>
            <span className="info" data-busy={String(busy)}>
              {shells[v.id].info}
            </span>
          </span>
        ) : busy ? (
          <span className="rail-busy-dot" aria-hidden="true" />
        ) : null}
      </button>
    );
  };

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
            title={railCollapsed ? "Expand rail" : "Collapse rail"}
            onClick={onToggleRail}
          >
            {railCollapsed ? <PanelLeftOpen size={14} /> : <PanelLeftClose size={14} />}
          </button>
        </div>

        <nav className="studio-nav" role="tablist" aria-label="Views">
          {!railCollapsed ? <div className="rail-group-label">Core</div> : null}
          {coreViews.map(renderViewBtn)}

          {!railCollapsed ? <div className="rail-group-label">Research</div> : null}
          {labView ? renderViewBtn(labView) : null}
          <button
            type="button"
            className={`rail-item ${webTab === "explore" ? "active" : ""}`}
            aria-pressed={webTab === "explore"}
            data-tip={tip.text("Observatory", "3D explorer of a trace: layers, neurons and steering, with save slots and A/B compare (7).")}
            title={railCollapsed ? "3D Observatory (7)" : undefined}
            onClick={openExplore}
          >
            <span className="rail-icon" aria-hidden="true">
              <Box size={15} />
            </span>
            {!railCollapsed ? (
              <span className="rail-copy">
                <span className="rail-row">
                  <span className="name">Observatory</span>
                  <span className="digit">7</span>
                </span>
                <span className="info">3D latent &amp; surgery</span>
              </span>
            ) : null}
          </button>
          <button
            type="button"
            className={`rail-item ${webTab === "artifacts" ? "active" : ""}`}
            aria-pressed={webTab === "artifacts"}
            data-tip={tip.text("Artifacts & Lineage", "Unified hub across tachibana://artifact/*, workflows, playbooks, and Observatory save slots.")}
            title={railCollapsed ? "Artifacts & Lineage" : undefined}
            onClick={() => openWebTab("artifacts")}
          >
            <span className="rail-icon" aria-hidden="true">
              <Archive size={15} />
            </span>
            {!railCollapsed ? (
              <span className="rail-copy">
                <span className="rail-row">
                  <span className="name">Artifacts</span>
                  <span className="digit">A</span>
                </span>
                <span className="info">lineage &amp; diff</span>
              </span>
            ) : null}
          </button>

          {!railCollapsed ? <div className="rail-group-label">Platform</div> : null}
          <button
            type="button"
            className={`rail-item ${webTab === "cluster" ? "active" : ""}`}
            aria-pressed={webTab === "cluster"}
            data-tip={tip.text("Cluster", "Cluster nodes, call routing and parallel broadcast (8).")}
            title={railCollapsed ? "Cluster (8)" : undefined}
            onClick={() => openWebTab("cluster")}
          >
            <span className="rail-icon" aria-hidden="true">
              <Network size={15} />
            </span>
            {!railCollapsed ? (
              <span className="rail-copy">
                <span className="rail-row">
                  <span className="name">Cluster</span>
                  <span className="digit">8</span>
                </span>
                <span className="info">{auth.targetNode || "local"}</span>
              </span>
            ) : null}
          </button>
          <button
            type="button"
            className={`rail-item ${webTab === "harness" ? "active" : ""}`}
            aria-pressed={webTab === "harness"}
            data-tip={tip.text("Agent Harness", "Autonomous research playbooks with approval gates and MCP setup (9).")}
            title={railCollapsed ? "Agent Harness (9)" : undefined}
            onClick={() => openWebTab("harness")}
          >
            <span className="rail-icon" aria-hidden="true">
              <Bot size={15} />
            </span>
            {!railCollapsed ? (
              <span className="rail-copy">
                <span className="rail-row">
                  <span className="name">Harness</span>
                  <span className="digit">9</span>
                </span>
                <span className="info">agents &amp; gates</span>
              </span>
            ) : null}
          </button>
          <button
            type="button"
            className={`rail-item ${webTab === "security" ? "active" : ""}`}
            aria-pressed={webTab === "security"}
            data-tip={tip.text("Security & Access", "Users, scoped API keys, budgets and audit log (0).")}
            title={railCollapsed ? "Security (0)" : undefined}
            onClick={() => openWebTab("security")}
          >
            <span className="rail-icon" aria-hidden="true">
              <Shield size={15} />
            </span>
            {!railCollapsed ? (
              <span className="rail-copy">
                <span className="rail-row">
                  <span className="name">Security</span>
                  <span className="digit">0</span>
                </span>
                <span className="info">{auth.principal?.role ?? "local"}</span>
              </span>
            ) : null}
          </button>
          {settingsView ? renderViewBtn(settingsView) : null}
          {customWebViews.length > 0 ? (
            <>
              {!railCollapsed ? <div className="rail-group-label">Extensions</div> : null}
              {customWebViews.map((cv) => (
                <button
                  key={cv.id}
                  type="button"
                  className={`rail-item ${webTab === cv.id ? "active" : ""}`}
                  aria-pressed={webTab === cv.id}
                  data-tip={tip.text(cv.tipTitle, cv.tipBody)}
                  title={railCollapsed ? cv.title : undefined}
                  onClick={() => openWebTab(cv.id as never)}
                >
                  <span className="rail-icon" aria-hidden="true">
                    <Sparkles size={15} />
                  </span>
                  {!railCollapsed ? (
                    <span className="rail-copy">
                      <span className="rail-row">
                        <span className="name">{cv.shortName}</span>
                        {cv.key ? <span className="digit">{cv.key}</span> : null}
                      </span>
                      <span className="info">{cv.defaultInfo}</span>
                    </span>
                  ) : null}
                </button>
              ))}
            </>
          ) : null}
        </nav>

        <div className="rail-foot">
          <button
            type="button"
            className="rail-memory"
            data-tip={tip.action(ACTION.tools_memory_guard)}
            title={`Memory guard (${memory.policy}): ${memory.figures}`}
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
            {sources.shell.readout ? <span className="readout studio-readout">{sources.shell.readout}</span> : null}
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
                title="Modern Studio workbench layout"
                onClick={() => setMode("studio")}
              >
                <LayoutDashboard size={12} aria-hidden="true" />
                <span>Studio</span>
              </button>
              <button
                type="button"
                className="layout-switch-btn"
                aria-pressed={false}
                title="Switch to Classic TUI-mirror layout"
                onClick={() => setMode("classic")}
              >
                <Terminal size={12} aria-hidden="true" />
                <span>Classic</span>
              </button>
            </div>

            <ActivityCenter />

            <ThemeDropdown />

            <StudioTip label="Copy shareable deep-link URL">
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

            <StudioTip label="Open classic menus (F1)">
              <button
                type="button"
                className="studio-icon-btn"
                aria-label="Menus"
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => openMenuList()}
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
