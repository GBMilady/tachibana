// The 3D Observatory view (web-only): composes the Surgery Dock, Three.js 3D Stage,
// Telemetry Inspector, and Bottom Replay/Traversal Bar. Lazy-loaded in its own Vite chunk
// so the core app stays lean.

import { useEffect } from "react";
import { isTextBox } from "../actions/focus";
import { ErrorBoundary } from "../components/ui/ErrorBoundary";
import { ResizableSplit } from "../components/ui/ResizableSplit";
import { parseDeepLink, replaceDeepLink } from "../shell/router";
import { loadPresets } from "../store/runs";
import { useStore, webTabRunner } from "../store/store";
import "../styles/views-explore.css";
import { ensureExploreModel, explore, followExplore, patchExplore, runFlow, stopFlow, triggerCameraPreset } from "./store";
import { SurgeryDock } from "./SurgeryDock";
import { TelemetryInspector } from "./TelemetryInspector";
import { TimelineBar } from "./TimelineBar";
import type { ExploreMode } from "./types";
import { Viewport3D } from "./Viewport3D";

const MODE_KEYS: Record<string, ExploreMode> = {
  "1": "lattice",
  "2": "cathedral",
  "3": "stream",
  "4": "neurons",
  "5": "cascade",
  "6": "galaxy",
};

const VALID_MODES = new Set<ExploreMode>(["lattice", "cathedral", "stream", "neurons", "cascade", "galaxy"]);

export default function Explorer() {
  const s = useStore(explore);

  useEffect(() => {
    followExplore();
    ensureExploreModel();
    void loadPresets();
    if (typeof location !== "undefined") {
      const { route, params } = parseDeepLink(location.hash);
      if (route === "explore") {
        const next: Partial<typeof s> = {};
        if (params.mode && VALID_MODES.has(params.mode as ExploreMode)) {
          next.mode = params.mode as ExploreMode;
        }
        if (params.model) {
          next.model = params.model;
        }
        if (params.step) {
          const parsedStep = Number.parseInt(params.step, 10);
          if (Number.isFinite(parsedStep) && parsedStep >= 0) next.step = parsedStep;
        }
        if (Object.keys(next).length > 0) patchExplore(next);
      }
    }
  }, []);

  // Keep Observatory deep-link hash params synced so copied URLs restore model + 3D mode
  useEffect(() => {
    if (typeof location === "undefined") return;
    if (parseDeepLink(location.hash).route !== "explore") return;
    replaceDeepLink("explore", {
      model: s.model || undefined,
      mode: s.mode === "lattice" ? undefined : s.mode,
    });
  }, [s.model, s.mode]);

  const hasReport = !!s.report;

  // Wire top menubar Run button to Observatory trace execution while this tab is active
  useEffect(() => {
    webTabRunner.set({
      running: s.running,
      label: s.editsDirty && hasReport ? "Re-trace" : "Run Trace",
      stopLabel: "Stop",
      run: () => void runFlow(),
      stop: stopFlow,
    });
    return () => {
      webTabRunner.set(null);
    };
  }, [s.running, s.editsDirty, hasReport]);

  // Observatory keyboard shortcuts (ignored while typing inside an input/textarea)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (isTextBox(e.target) || e.metaKey || e.ctrlKey || e.altKey) return;
      const cur = explore.get();
      const mode = MODE_KEYS[e.key];
      if (mode) {
        e.preventDefault();
        e.stopPropagation();
        patchExplore({ mode });
        return;
      }
      if (e.key === " ") {
        const total = cur.report?.steps.length ?? cur.liveFrames.length;
        if (total >= 1) {
          e.preventDefault();
          e.stopPropagation();
          if (!cur.playing && cur.playStyle === "glide" && cur.traverseT >= 0.98) {
            patchExplore({ playing: true, traverseT: 0 });
          } else {
            patchExplore({ playing: !cur.playing });
          }
        }
        return;
      }
      if (e.key === "c" || e.key === "C") {
        e.preventDefault();
        e.stopPropagation();
        const next = !cur.followCam;
        patchExplore({
          followCam: next,
          cameraPreset: next ? "follow" : "iso",
          ...(next && cur.traverseT >= 0.98 ? { traverseT: 0.02 } : {}),
        });
        return;
      }
      if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
        const total = cur.report?.steps.length ?? cur.liveFrames.length;
        if (total > 1) {
          e.preventDefault();
          e.stopPropagation();
          const dir = e.key === "ArrowRight" ? 1 : -1;
          patchExplore({ step: Math.max(0, Math.min(total - 1, cur.step + dir)), playing: false });
        }
        return;
      }
      if (e.key === "ArrowUp" || e.key === "ArrowDown") {
        const maxD = (cur.report?.depths.length ?? 0) - 1;
        if (maxD >= 0) {
          e.preventDefault();
          e.stopPropagation();
          const dir = e.key === "ArrowUp" ? 1 : -1;
          const next = Math.max(-1, Math.min(maxD, cur.depthIndex + dir));
          patchExplore({ depthIndex: next });
        }
        return;
      }
      if (e.key === "r" || e.key === "R") {
        e.preventDefault();
        e.stopPropagation();
        if (cur.running) stopFlow();
        else void runFlow();
        return;
      }
      if (e.key === "g" || e.key === "G") {
        e.preventDefault();
        e.stopPropagation();
        patchExplore({ showGhost: !cur.showGhost });
        return;
      }
      if (e.key === "o" || e.key === "O") {
        e.preventDefault();
        e.stopPropagation();
        patchExplore({ autoOrbit: !cur.autoOrbit });
        return;
      }
      if (e.key === "l" || e.key === "L") {
        e.preventDefault();
        e.stopPropagation();
        patchExplore({ showLabels: !cur.showLabels });
        return;
      }
      if (e.key === "0") {
        e.preventDefault();
        e.stopPropagation();
        triggerCameraPreset("iso");
      }
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, []);

  return (
    <ResizableSplit
      dockId="observatory"
      className="x3d-shell"
      dataMode={s.mode}
      defaultLeft={312}
      defaultRight={316}
      minLeft={240}
      maxLeft={480}
      minRight={240}
      maxRight={500}
      leftLabel="Surgery dock"
      rightLabel="Telemetry inspector"
      left={<SurgeryDock />}
      center={
        <div className="col x3d-center">
          <ErrorBoundary label="3D Observatory Viewport" resetKey={s.mode}>
            <Viewport3D />
          </ErrorBoundary>
          <TimelineBar />
        </div>
      }
      right={<TelemetryInspector />}
    />
  );
}
