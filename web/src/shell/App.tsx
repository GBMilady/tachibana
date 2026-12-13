// The page: five bands (menu bar, tabs, body, strip, status line) and, above them, what
// floats (menu, balloon, dialog). It opens the window's one event stream, reads the tables,
// the settings, the models, the memory guard's books and the jobs, and then draws
// everything from them. Keys are the action table's; the address carries the view.

import { lazy, Suspense, useEffect } from "react";
import type { ComponentType } from "react";
import * as Tooltip from "@radix-ui/react-tooltip";
import { QueryClientProvider } from "@tanstack/react-query";
import { closeFloats, explain, openExplore, openWebTab, perform, setView } from "../actions/effects";
import { focusFirstPane, isControl, isShown, isTextBox, paneId, paneOf } from "../actions/focus";
import { bindingOf, isClaimed, isTextEditing, isTyped, keyOf, platform } from "../actions/keys";
import { authState, checkAuth } from "../bus/auth";
import { clientId } from "../bus/client";
import { errorText } from "../bus/errors";
import { startStream } from "../bus/events";
import { followQueryCache, queryClient } from "../bus/query";
import { parseDeepLink } from "./router";
import { activeRouteOf, activeWebTabOf, getWorkbenchView, isWebRoute, useWorkbenchViews } from "./viewRegistry";
import { SETTING, VIEW } from "../gen/ids";
import type { ViewId } from "../gen/ids";
import { hydrateExploreSlotsFromIdb } from "../explore/store";
import { hydrateDraftsFromIdb, installBeforeUnloadGuard } from "../store/drafts";
import { followJobs, loadJobs } from "../store/jobs";
import { followModels, loadModels } from "../store/models";
import { followResources, loadResources } from "../store/resources";
import { followSettings, loadSettings, rowOf, settings } from "../store/settings";
import { patch, status, ui, useStore, viewModule, viewShells } from "../store/store";
import type { WebTab } from "../store/store";
import { loadTables, viewDef } from "../store/tables";
import type { Describe, SettingsGet } from "../types/common";
import { TOPIC } from "../types/events";
import { Arena } from "../views/Arena";
import { ArtifactsView } from "../views/ArtifactsView";
import { Chat } from "../views/Chat";
import { ClusterView } from "../views/ClusterView";
import { Eval } from "../views/Eval";
import { HarnessView } from "../views/HarnessView";
import { Lab } from "../views/Lab";
import { Playground } from "../views/Playground";
import { SecurityView } from "../views/SecurityView";
import { Settings } from "../views/Settings";
import { Balloon } from "./Balloon";
import { CommandPalette } from "../components/ui/CommandPalette";
import { ErrorBoundary } from "../components/ui/ErrorBoundary";
import { ToastStack } from "../components/ui/ToastStack";
import { Dialog } from "./Dialog";
import { LoginGate } from "./LoginGate";
import { Menu } from "./Menu";
import { MenuBar } from "./MenuBar";
import { entriesOf, menuKey, openMenu, openMenuList } from "./menus";
import { StatusLine } from "./StatusLine";
import { Strip } from "./Strip";
import { StudioShell } from "./StudioShell";
import { Tabs } from "./Tabs";
import { sourcesNow, useSources } from "./useSources";
import { useLayoutStore } from "../store/layout";
import { problemsOf } from "../types/settings";
import "../styles/views-platform.css";
import "../styles/views-studio.css";
import "../styles/views-workbench.css";
import "../styles/views-affordance.css";

const LazyExplorer = lazy(() => import("../explore/Explorer"));

/** The six views, each in the file of the package that owns it. */
const VIEWS: Record<ViewId, ComponentType> = {
  [VIEW.playground]: Playground,
  [VIEW.arena]: Arena,
  [VIEW.chat]: Chat,
  [VIEW.eval]: Eval,
  [VIEW.lab]: Lab,
  [VIEW.settings]: Settings,
};

/** Every topic the window reads, on its one stream: its own calls, every run, chat and
    job (a slice keeps what is its own), and the three that concern every window. */
export function topics(): string[] {
  return [`${TOPIC.call}${clientId}#`, TOPIC.run, TOPIC.chat, TOPIC.job, TOPIC.workflow, TOPIC.resources, TOPIC.settings, TOPIC.models];
}

/** The view an address names (`#/arena`, `#/lab?tab=compositor`), if it names one. */
export function viewOfAddress(hash: string, d: Describe): ViewId | undefined {
  const { route } = parseDeepLink(hash);
  return d.views.find((v) => v.id === route)?.id;
}

/** The view the page opens on: the address's, else the last one used when the setting
    asks for that, else the first. */
export function startView(hash: string, d: Describe, got: SettingsGet): ViewId {
  const named = viewOfAddress(hash, d);
  if (named) return named;
  const last = got.state?.last_view;
  if (rowOf(got, SETTING.display_start_view)?.value === "last" && last) {
    const kept = d.views.find((v) => v.id === last);
    if (kept) return kept.id;
  }
  return d.views[0]?.id ?? VIEW.playground;
}

function webTabOfAddress(hash: string): WebTab | null {
  const { route } = parseDeepLink(hash);
  return isWebRoute(route) ? route : null;
}

async function boot(): Promise<void> {
  const [describe, got] = await Promise.all([loadTables(), loadSettings(), loadModels(), loadResources(), loadJobs()]);
  const wt = webTabOfAddress(location.hash);
  patch(ui, { view: startView(location.hash, describe, got), exploreOpen: wt === "explore", webTab: wt, ready: true });
  const problems = problemsOf(got);
  if (problems.length) status(problems.join("; "), "warn");
}

// ---- keys ---------------------------------------------------------------------------------------

/** Before any pane sees a key: the keys the page claims everywhere never reach the
    browser's own commands, and an open menu has the keyboard to itself. */
function onKeyFirst(e: KeyboardEvent): void {
  if ((e.metaKey || e.ctrlKey) && !e.altKey && e.key.toLowerCase() === "k") {
    e.preventDefault();
    e.stopPropagation();
    useLayoutStore.getState().toggleCommand();
    return;
  }
  if (useLayoutStore.getState().commandOpen) return;
  const state = ui.get();
  const s = sourcesNow();
  const key = keyOf(e);
  if (!key) return;
  if (isClaimed(key)) e.preventDefault();
  if (!state.ready || !s || !state.menu || state.dialog) return;
  e.stopPropagation();
  if (menuKey(key, entriesOf(state.menu, s), viewDef(s.describe, s.view).menus.length)) e.preventDefault();
}

/** After the pane and the control under the keyboard had their say: the action table. */
function onKey(e: KeyboardEvent): void {
  if (useLayoutStore.getState().commandOpen) return;
  const state = ui.get();
  const s = sourcesNow();
  if (!state.ready || !s) return;
  const key = keyOf(e);
  if (!key) return;
  // a dialog has the keyboard to itself and handles its own keys
  if (state.dialog || state.menu) return;
  const typing = isTextBox(e.target);
  const module = viewModule(state.view);
  if (key === "F9") {
    e.preventDefault();
    explain();
    return;
  }
  if (key === "F1" || key === "F10") {
    e.preventDefault();
    // the menus: the view's own first; one list of names where the bar is folded
    if (isShown(document.querySelector(".menus"))) openMenu(3);
    else openMenuList();
    return;
  }
  if (key !== "?" && state.balloon) patch(ui, { balloon: null });
  if (key === "Esc") {
    // closes a float, leaves a text box, stops what runs: in that order
    if (state.balloon) return;
    if (typing) {
      const pane = paneOf(e.target as Element);
      if (pane && pane !== e.target) pane.focus();
      else (e.target as HTMLElement).blur();
      e.preventDefault();
      return;
    }
    if (module.onKey?.(key, e)) e.preventDefault();
    else if (viewShells.get()[state.view].running) module.stop?.();
    return;
  }
  // in a text box, what types and the box's own undo stay the box's
  if (typing && (isTyped(key) || isTextEditing(key))) return;
  if (key === "7") {
    e.preventDefault();
    openExplore();
    return;
  }
  if (key === "8") {
    e.preventDefault();
    openWebTab("cluster");
    return;
  }
  if (key === "9") {
    e.preventDefault();
    openWebTab("harness");
    return;
  }
  if (key === "0") {
    e.preventDefault();
    openWebTab("security");
    return;
  }
  if (state.exploreOpen || state.webTab) {
    // Allow switching back to views 1-6 from any web-only console
    const boundView = bindingOf(s.describe, state.view, key, platform());
    if (boundView?.action.id.startsWith("view.")) {
      e.preventDefault();
      void perform(boundView.action, boundView.dir);
    }
    return;
  }
  if (module.onKey?.(key, e)) {
    e.preventDefault();
    return;
  }
  // Enter and Space on a control are the control's own
  if ((key === "Enter" || key === "Space") && isControl(e.target)) return;
  const bound = bindingOf(s.describe, state.view, key, platform());
  if (!bound) return;
  e.preventDefault();
  void perform(bound.action, bound.dir);
}

// ---- balloons on hover ---------------------------------------------------------------------------

function useHoverBalloons(): void {
  useEffect(() => {
    let timer: ReturnType<typeof setTimeout> | undefined;
    let over: Element | null = null;
    const setting = (key: typeof SETTING.mouse_balloons | typeof SETTING.mouse_dwell_ms) => rowOf(settings.get(), key)?.value;
    const move = (e: MouseEvent) => {
      const target = e.target instanceof Element ? e.target.closest("[data-tip]") : null;
      if (target === over) return;
      over = target;
      clearTimeout(timer);
      const state = ui.get();
      if (state.balloon) patch(ui, { balloon: null });
      if (!(target instanceof HTMLElement) || state.menu || state.dialog || setting(SETTING.mouse_balloons) !== "hover") return;
      const dwell = setting(SETTING.mouse_dwell_ms);
      timer = setTimeout(() => {
        const spec = target.dataset.tip;
        if (spec && target.isConnected && !ui.get().menu && !ui.get().dialog) patch(ui, { balloon: { tip: spec, at: target.getBoundingClientRect() } });
      }, typeof dwell === "number" ? dwell : 400);
    };
    const down = (e: MouseEvent) => {
      clearTimeout(timer);
      const state = ui.get();
      if (state.balloon) patch(ui, { balloon: null });
      // a click outside an open menu closes it
      const at = e.target instanceof Element ? e.target : null;
      if (state.menu && !at?.closest(".menu") && !at?.closest(".menu-name")) closeFloats();
    };
    const resize = () => {
      if (ui.get().balloon) patch(ui, { balloon: null });
    };
    document.addEventListener("mouseover", move);
    document.addEventListener("mousedown", down);
    window.addEventListener("resize", resize);
    return () => {
      clearTimeout(timer);
      document.removeEventListener("mouseover", move);
      document.removeEventListener("mousedown", down);
      window.removeEventListener("resize", resize);
    };
  }, []);
}

// ---- the page -------------------------------------------------------------------------------------

export function App() {
  const auth = useStore(authState);
  const ready = useStore(ui, (u) => u.ready);
  const failed = useStore(ui, (u) => u.failed);
  const view = useStore(ui, (u) => u.view);
  const webTab = useStore(ui, activeWebTabOf);
  const activeRoute = useStore(ui, activeRouteOf);
  useWorkbenchViews();
  const layoutMode = useLayoutStore((s) => s.mode);
  const sources = useSources();

  useEffect(() => {
    void checkAuth(clientId);
    void hydrateDraftsFromIdb();
    void hydrateExploreSlotsFromIdb();
    return installBeforeUnloadGuard();
  }, []);

  useEffect(() => {
    if (!auth.checked || !auth.authenticated) return;
    // the stream first, so that nothing that happens while the state is read is missed
    const stream = startStream(topics());
    const stops = [followSettings(), followModels(), followResources(), followJobs(), followQueryCache()];
    boot().catch((e: unknown) => patch(ui, { failed: errorText(e) }));
    return () => {
      stream.close();
      stops.forEach((stop) => stop());
    };
  }, [auth.checked, auth.authenticated]);

  useEffect(() => {
    const d = sources?.describe;
    if (!d) return;
    const hash = () => {
      const wt = webTabOfAddress(location.hash);
      if (wt) {
        openWebTab(wt);
        return;
      }
      const named = viewOfAddress(location.hash, d);
      if (named && (named !== ui.get().view || ui.get().exploreOpen || ui.get().webTab)) setView(named);
    };
    const focus = (e: FocusEvent) => {
      const pane = paneId(e.target instanceof Element ? e.target : null);
      if (pane && pane !== ui.get().pane) patch(ui, { pane });
    };
    document.addEventListener("keydown", onKeyFirst, true);
    document.addEventListener("keydown", onKey);
    document.addEventListener("focusin", focus);
    window.addEventListener("hashchange", hash);
    return () => {
      document.removeEventListener("keydown", onKeyFirst, true);
      document.removeEventListener("keydown", onKey);
      document.removeEventListener("focusin", focus);
      window.removeEventListener("hashchange", hash);
    };
  }, [sources?.describe]);

  useHoverBalloons();

  // the keyboard starts in the view's first pane
  useEffect(() => {
    if (ready && !webTab) focusFirstPane();
  }, [ready, view, webTab]);

  if (auth.checked && !auth.authenticated) {
    return (
      <LoginGate
        onSuccess={() => {
          patch(ui, { ready: false, failed: "" });
        }}
      />
    );
  }

  if (!ready || !sources) {
    return (
      <div className="app">
        <p className={failed ? "empty error" : "empty"} role="status">
          {failed ? `× Tachibana could not start this page: ${failed}` : "Tachibana: reading the server's tables"}
        </p>
      </div>
    );
  }

  const View = VIEWS[view];
  const activeAreaLabel = getWorkbenchView(activeRoute)?.title ?? view;

  const customEntry = webTab ? getWorkbenchView(webTab) : undefined;
  const CustomComponent = customEntry?.component;

  const rawViewContent =
    webTab === "explore" ? (
      <Suspense fallback={<p className="empty">Loading Observatory…</p>}>
        <LazyExplorer />
      </Suspense>
    ) : webTab === "artifacts" ? (
      <ArtifactsView />
    ) : webTab === "cluster" ? (
      <ClusterView />
    ) : webTab === "harness" ? (
      <HarnessView />
    ) : webTab === "security" ? (
      <SecurityView />
    ) : CustomComponent ? (
      <CustomComponent />
    ) : (
      <View />
    );

  const viewContent = (
    <ErrorBoundary
      label={activeAreaLabel}
      resetKey={activeRoute}
      onHome={activeRoute !== VIEW.playground ? () => setView(VIEW.playground) : undefined}
    >
      {rawViewContent}
    </ErrorBoundary>
  );

  return (
    <QueryClientProvider client={queryClient}>
      <Tooltip.Provider delayDuration={260}>
        {layoutMode === "studio" ? (
          <StudioShell sources={sources} activeAreaLabel={activeAreaLabel}>
            {viewContent}
          </StudioShell>
        ) : (
          <div className="app">
            <MenuBar sources={sources} />
            <Tabs sources={sources} />
            <main className="body" role="tabpanel" aria-label={activeAreaLabel} data-view={webTab ?? view} data-web-view={webTab ? "true" : undefined} data-inspect={String(!webTab && sources.shell.inspect)}>
              {viewContent}
            </main>
            {!webTab ? <Strip sources={sources} /> : null}
            <StatusLine sources={sources} />
          </div>
        )}
        <div className="layer">
          <Menu sources={sources} />
          <Balloon sources={sources} />
          <Dialog sources={sources} />
          <CommandPalette />
          <ToastStack />
        </div>
      </Tooltip.Provider>
    </QueryClientProvider>
  );
}
