// The 3D Observatory view (web-only): composes the Surgery Dock, Three.js 3D Stage,
// Telemetry Inspector, and Bottom Observatory Deck (Trace Timeline, Flight Recorder,
// Hybrid Anatomy, Telemetry Stream). Lazy-loaded in its own Vite chunk so the core app stays lean.

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { isTextBox } from "../actions/focus";
import { ErrorBoundary } from "../components/ui/ErrorBoundary";
import { HeatTokenStream } from "../components/ui/HeatTokenStream";
import { LayerDiffStrip } from "../components/ui/LayerDiffStrip";
import { ResizableSplit } from "../components/ui/ResizableSplit";
import { TextButton } from "../controls/TextButton";
import { parseDeepLink, replaceDeepLink } from "../shell/router";
import { loadPresets } from "../store/runs";
import { useStore, webTabRunner } from "../store/store";
import "../styles/views-explore.css";
import "../styles/views-replay.css";
import "../styles/views-telemetry.css";
import {
  buildSyntheticDemoSession,
  FlightRecorderBar,
  type FlightSession,
} from "./FlightRecorderBar";
import { HybridAnatomyPanel } from "./HybridAnatomyPanel";
import { registerBuiltinScenes, setHybridStreamFilter } from "./registerBuiltinScenes";
import { ensureExploreModel, explore, followExplore, patchExplore, runFlow, stopFlow, triggerCameraPreset } from "./store";
import { SurgeryDock } from "./SurgeryDock";
import { buildHeatTokensFromReport, buildLayerDiffFromReport } from "./telemetryAdapters";
import { TelemetryInspector } from "./TelemetryInspector";
import { TimelineBar } from "./TimelineBar";
import type { ExploreMode } from "./types";
import { Viewport3D } from "./Viewport3D";

registerBuiltinScenes();

const MODE_KEYS: Record<string, ExploreMode> = {
  "1": "lattice",
  "2": "cathedral",
  "3": "stream",
  "4": "neurons",
  "5": "cascade",
  "6": "galaxy",
  "7": "hybrid",
};

const VALID_MODES = new Set<ExploreMode>([
  "lattice",
  "cathedral",
  "stream",
  "neurons",
  "cascade",
  "galaxy",
  "hybrid",
]);

type ObservatoryDeckTab = "timeline" | "flight" | "hybrid" | "telemetry";

const DECK_TABS: ReadonlyArray<{ id: ObservatoryDeckTab; label: string }> = [
  { id: "timeline", label: "Trace Timeline" },
  { id: "flight", label: "Flight Recorder" },
  { id: "hybrid", label: "Hybrid Anatomy" },
  { id: "telemetry", label: "Telemetry Stream" },
];

export default function Explorer() {
  const s = useStore(explore);
  const [deckTab, setDeckTab] = useState<ObservatoryDeckTab>("timeline");
  const deckTabRef = useRef<ObservatoryDeckTab>(deckTab);
  const [flightSession, setFlightSession] = useState<FlightSession>(() => buildSyntheticDemoSession());
  const [flightEpoch, setFlightEpoch] = useState<number>(0);
  const [hybridLayer, setHybridLayer] = useState<number>(0);
  const [hybridStream, setHybridStream] = useState<number | null>(null);

  useEffect(() => {
    deckTabRef.current = deckTab;
  }, [deckTab]);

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

  const heatTokens = useMemo(() => buildHeatTokensFromReport(s.report), [s.report]);
  const layerDiff = useMemo(() => buildLayerDiffFromReport(s.report, s.step), [s.report, s.step]);

  const handleLoadDemoFlight = useCallback(() => {
    setFlightSession(buildSyntheticDemoSession());
    setFlightEpoch((n) => n + 1);
  }, []);

  const handleFlightSeek = useCallback((frameIdx: number) => {
    const rep = explore.get().report;
    if (rep && rep.steps.length > 0) {
      patchExplore({
        step: Math.max(0, Math.min(frameIdx, rep.steps.length - 1)),
        playing: false,
      });
    }
  }, []);

  const handleSelectHybridLayer = useCallback((layer: number) => {
    setHybridLayer(layer);
    patchExplore({
      depthIndex: layer + 1,
      selected: { kind: "layer", layer, depthIndex: layer + 1 },
    });
  }, []);

  const handleSelectHybridStream = useCallback((stream: number | null) => {
    setHybridStream(stream);
    setHybridStreamFilter(stream);
  }, []);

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
        if (deckTabRef.current === "flight") return;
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
        if (deckTabRef.current === "flight") return;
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

  const activeHybridLayer = s.depthIndex >= 1 ? s.depthIndex - 1 : hybridLayer;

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
          <section className="x3d-deck" aria-label="Observatory bottom deck">
            <div className="x3d-deck-bar">
              <div className="x3d-deck-tabs" role="tablist" aria-label="Observatory deck views">
                {DECK_TABS.map((t) => (
                  <button
                    key={t.id}
                    type="button"
                    role="tab"
                    id={`x3d-deck-tab-${t.id}`}
                    aria-selected={deckTab === t.id}
                    aria-controls={`x3d-deck-panel-${t.id}`}
                    className="x3d-deck-tab"
                    onClick={() => setDeckTab(t.id)}
                  >
                    {t.label}
                  </button>
                ))}
              </div>
              <div className="x3d-deck-actions">
                {deckTab === "flight" ? (
                  <TextButton className="small" onPress={handleLoadDemoFlight}>
                    Load Demo / Refresh
                  </TextButton>
                ) : null}
                {deckTab === "hybrid" && s.mode !== "hybrid" ? (
                  <TextButton className="small" onPress={() => patchExplore({ mode: "hybrid" })}>
                    Open 3D Hybrid
                  </TextButton>
                ) : null}
              </div>
            </div>

            {deckTab === "timeline" ? (
              <div
                id="x3d-deck-panel-timeline"
                role="tabpanel"
                aria-labelledby="x3d-deck-tab-timeline"
              >
                <TimelineBar />
              </div>
            ) : null}

            {deckTab === "flight" ? (
              <div
                id="x3d-deck-panel-flight"
                role="tabpanel"
                aria-labelledby="x3d-deck-tab-flight"
                className="x3d-deck-panel"
              >
                <FlightRecorderBar
                  key={flightEpoch}
                  session={flightSession}
                  onSeek={handleFlightSeek}
                  onLoadDemo={handleLoadDemoFlight}
                />
              </div>
            ) : null}

            {deckTab === "hybrid" ? (
              <div
                id="x3d-deck-panel-hybrid"
                role="tabpanel"
                aria-labelledby="x3d-deck-tab-hybrid"
                className="x3d-deck-panel x3d-deck-hybrid"
              >
                <HybridAnatomyPanel
                  selectedLayer={activeHybridLayer}
                  onSelectLayer={handleSelectHybridLayer}
                  activeStream={hybridStream}
                  onSelectStream={handleSelectHybridStream}
                />
              </div>
            ) : null}

            {deckTab === "telemetry" ? (
              <div
                id="x3d-deck-panel-telemetry"
                role="tabpanel"
                aria-labelledby="x3d-deck-tab-telemetry"
                className="x3d-deck-panel"
              >
                <div className="x3d-telemetry-grid">
                  <HeatTokenStream
                    tokens={heatTokens}
                    selectedIndex={s.report ? s.step : undefined}
                    onSelectToken={(_, idx) => {
                      if (s.report && idx < s.report.steps.length) {
                        patchExplore({ step: idx, playing: false });
                      }
                    }}
                    title={s.report ? `Live Token Heat Stream · ${s.report.model_id}` : "Token Heat Stream (Preview)"}
                  />
                  <LayerDiffStrip
                    layers={layerDiff.layers}
                    events={layerDiff.events}
                    title={s.report ? `Non-Output Layer Diff · Step ${s.step + 1}` : "Non-Output Layer Diff (Preview)"}
                  />
                </div>
              </div>
            ) : null}
          </section>
        </div>
      }
      right={<TelemetryInspector />}
    />
  );
}
