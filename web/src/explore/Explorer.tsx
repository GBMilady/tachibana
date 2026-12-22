// The 3D Observatory view (web-only): composes the Surgery Dock, Three.js 3D Stage,
// Telemetry Inspector, and Bottom Observatory Deck (Trace Timeline, Flight Recorder,
// Hybrid Anatomy, Telemetry Stream). Lazy-loaded in its own Vite chunk so the core app stays lean.

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { isControl, isTextBox } from "../actions/focus";
import { call } from "../bus/client";
import { errorText } from "../bus/errors";
import { ErrorBoundary } from "../components/ui/ErrorBoundary";
import { HeatTokenStream } from "../components/ui/HeatTokenStream";
import { LayerDiffStrip } from "../components/ui/LayerDiffStrip";
import { ResizableSplit } from "../components/ui/ResizableSplit";
import { TextButton } from "../controls/TextButton";
import { OP } from "../gen/ids";
import { parseDeepLink, replaceDeepLink } from "../shell/router";
import { loadPresets } from "../store/runs";
import { status, useStore, webTabRunner } from "../store/store";
import "../styles/views-explore.css";
import "../styles/views-replay.css";
import "../styles/views-telemetry.css";
import {
  buildSyntheticDemoSession,
  FlightRecorderBar,
  isSyntheticDemoSession,
  type FlightSession,
} from "./FlightRecorderBar";
import { HybridAnatomyPanel, type HybridArchitectureMap } from "./HybridAnatomyPanel";
import { LoraXrayPanel } from "./LoraXrayPanel";
import {
  registerBuiltinScenes,
  setHybridAnatomyData,
  setHybridStreamFilter,
} from "./registerBuiltinScenes";
import {
  ensureExploreModel,
  explore,
  EXPLORE_SCOPE,
  followExplore,
  patchExplore,
  runFlow,
  stopFlow,
  triggerCameraPreset,
} from "./store";
import { SurgeryDock } from "./SurgeryDock";
import {
  buildHeatTokensFromReport,
  buildLayerDiffFromReport,
  PREVIEW_SAMPLE_BADGE,
  type BasisRotationDiagnostic,
} from "./telemetryAdapters";
import { TelemetryInspector } from "./TelemetryInspector";
import { TimelineBar } from "./TimelineBar";
import type { ExploreMode, FlowReport } from "./types";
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

type ObservatoryDeckTab = "timeline" | "flight" | "hybrid" | "telemetry" | "xray";

const DECK_TABS: ReadonlyArray<{ id: ObservatoryDeckTab; label: string }> = [
  { id: "timeline", label: "Trace Timeline" },
  { id: "flight", label: "Flight Recorder" },
  { id: "hybrid", label: "Hybrid Anatomy" },
  { id: "telemetry", label: "Telemetry Stream" },
  { id: "xray", label: "LoRA X-Ray" },
];

function reportPromptOf(report: FlowReport | null): string {
  if (!report) return "";
  const explicit = (report as FlowReport & { prompt?: string }).prompt;
  return typeof explicit === "string" ? explicit.trim() : "";
}

function tracedPromptOf(cur: ReturnType<typeof explore.get>): string {
  const fromReport = reportPromptOf(cur.report);
  if (fromReport) return fromReport;
  if (cur.report) {
    const activeSnap =
      cur.snapshots.find((snap) => snap.id === cur.activeSnapshotId && snap.report === cur.report) ??
      cur.snapshots.find((snap) => snap.report === cur.report);
    if (activeSnap?.prompt?.trim()) {
      return activeSnap.prompt.trim();
    }
  }
  return cur.prompt.trim();
}

function isInteractiveControl(target: EventTarget | null): boolean {
  if (isControl(target)) return true;
  if (!(target instanceof HTMLElement)) return false;
  return (
    target.closest(
      'button, .ctl, select, summary, [role="button"], [role="tab"], [role="option"], [role="slider"], [role="checkbox"], [role="switch"]',
    ) !== null
  );
}

export default function Explorer() {
  const s = useStore(explore);
  const [deckTab, setDeckTab] = useState<ObservatoryDeckTab>("timeline");
  const deckTabRef = useRef<ObservatoryDeckTab>(deckTab);

  // Flight Recorder state (starts with clearly-labeled synthetic demo; server op loads real archives)
  const [flightSession, setFlightSession] = useState<FlightSession>(() => buildSyntheticDemoSession());
  const flightSessionRef = useRef<FlightSession>(flightSession);
  flightSessionRef.current = flightSession;
  const [flightEpoch, setFlightEpoch] = useState<number>(0);
  const [flightDir, setFlightDir] = useState<string>("");
  const [flightLoading, setFlightLoading] = useState<boolean>(false);

  // Real Hybrid Anatomy state fetched via OP.hybrid_anatomy for the active model
  const [hybridAnatomy, setHybridAnatomy] = useState<HybridArchitectureMap | null>(null);
  const [hybridIsDemo, setHybridIsDemo] = useState<boolean>(true);
  const [hybridLoading, setHybridLoading] = useState<boolean>(false);
  const [hybridForceDemo, setHybridForceDemo] = useState<boolean>(false);
  const [hybridLayer, setHybridLayer] = useState<number>(0);
  const [hybridStream, setHybridStream] = useState<number | null>(null);

  // Real Tuned Lens basis-rotation diagnostic fetched via OP.tuned_lens (mode: "diagnose")
  const [lensDiagnostic, setLensDiagnostic] = useState<BasisRotationDiagnostic | null>(null);
  const [lensDiagLoading, setLensDiagLoading] = useState<boolean>(false);
  const diagnoseSeqRef = useRef<number>(0);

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

  // Reset forced demo override and invalidate any in-flight/stale lens diagnostic on model change
  useEffect(() => {
    diagnoseSeqRef.current += 1;
    setHybridForceDemo(false);
    setLensDiagnostic(null);
    setLensDiagLoading(false);
  }, [s.model]);

  // Invalidate stale or in-flight tuned-lens diagnostic when the trace report is replaced
  useEffect(() => {
    diagnoseSeqRef.current += 1;
    setLensDiagnostic(null);
    setLensDiagLoading(false);
  }, [s.report]);

  // Fetch real model hybrid anatomy when Hybrid Anatomy tab or 3D Hybrid mode is open
  useEffect(() => {
    if (deckTab !== "hybrid" && s.mode !== "hybrid") return;
    if (!s.model || hybridForceDemo) {
      setHybridAnatomy(null);
      setHybridIsDemo(true);
      setHybridLoading(false);
      setHybridAnatomyData(null);
      return;
    }

    let cancelled = false;
    setHybridLoading(true);
    void (async () => {
      try {
        const res = (await call(
          OP.hybrid_anatomy,
          { model: s.model } as never,
          { scope: EXPLORE_SCOPE },
        )) as unknown as { source?: string; anatomy?: HybridArchitectureMap };
        if (cancelled) return;
        if (res?.anatomy && Array.isArray(res.anatomy.layers) && res.anatomy.layers.length > 0) {
          setHybridAnatomy(res.anatomy);
          setHybridIsDemo(res.source === "demo");
          setHybridAnatomyData(res.anatomy);
        } else {
          setHybridAnatomy(null);
          setHybridIsDemo(true);
          setHybridAnatomyData(null);
        }
      } catch (e) {
        if (cancelled) return;
        setHybridAnatomy(null);
        setHybridIsDemo(true);
        setHybridAnatomyData(null);
        status(`Hybrid anatomy: ${errorText(e)}`, "warn");
      } finally {
        if (!cancelled) setHybridLoading(false);
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [deckTab, s.mode, s.model, hybridForceDemo]);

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
  const layerDiff = useMemo(
    () => buildLayerDiffFromReport(s.report, s.step, lensDiagnostic),
    [s.report, s.step, lensDiagnostic],
  );

  const lensDiagnosticSummary = useMemo(() => {
    if (!lensDiagnostic) return undefined;
    const reliable =
      lensDiagnostic.first_reliable_layer !== null
        ? `first reliable layer: L${lensDiagnostic.first_reliable_layer}`
        : "no aligned intermediate layer detected";
    const rotatedPct = `${Math.round((lensDiagnostic.rotated_noise_fraction || 0) * 100)}% rotated`;
    const firstWarn = lensDiagnostic.warnings[0];
    return firstWarn
      ? `Tuned Lens Diagnose · ${reliable} (${rotatedPct}) — ${firstWarn}`
      : `Tuned Lens Diagnose · ${reliable} (${rotatedPct})`;
  }, [lensDiagnostic]);

  const handleLoadDemoFlight = useCallback(() => {
    setFlightSession(buildSyntheticDemoSession());
    setFlightEpoch((n) => n + 1);
  }, []);

  const handleFetchServerFlight = useCallback(async () => {
    setFlightLoading(true);
    try {
      const dir = flightDir.trim();
      const args = dir ? { action: "load", dir } : { action: "demo" };
      const res = (await call(
        OP.flight_recorder,
        args as never,
        { scope: EXPLORE_SCOPE },
      )) as unknown as { action?: string; session?: FlightSession };
      if (res?.session && Array.isArray(res.session.frames)) {
        const sess =
          res.action === "demo"
            ? {
                ...res.session,
                manifest: {
                  ...res.session.manifest,
                  metadata: { ...res.session.manifest.metadata, synthetic: "true" },
                },
              }
            : res.session;
        setFlightSession(sess);
        setFlightEpoch((n) => n + 1);
        status(`Flight recorder loaded: ${sess.manifest.session_id} (${sess.frames.length} frames)`);
      } else {
        setFlightSession(buildSyntheticDemoSession());
        setFlightEpoch((n) => n + 1);
      }
    } catch (e) {
      status(`Flight recorder: ${errorText(e)}`, "error");
    } finally {
      setFlightLoading(false);
    }
  }, [flightDir]);

  const handleRunTunedLensDiagnose = useCallback(async () => {
    const cur = explore.get();
    const model = cur.report?.model_id || cur.model || ensureExploreModel();
    const text = tracedPromptOf(cur) || cur.report?.base_text?.trim() || "";
    if (!model) {
      status("Tuned Lens Diagnose: pick a model first", "warn");
      return;
    }
    if (!text) {
      status("Tuned Lens Diagnose: enter a prompt first", "warn");
      return;
    }
    const seq = ++diagnoseSeqRef.current;
    const reportAtStart = cur.report;
    setLensDiagLoading(true);
    try {
      const res = (await call(
        OP.tuned_lens,
        { model, mode: "diagnose", text, quant: cur.quant } as never,
        { scope: EXPLORE_SCOPE },
      )) as unknown as { diagnostic?: BasisRotationDiagnostic };
      const latest = explore.get();
      const latestModel = latest.report?.model_id || latest.model;
      if (
        seq !== diagnoseSeqRef.current ||
        latestModel !== model ||
        latest.report !== reportAtStart
      ) {
        return;
      }
      if (res?.diagnostic && Array.isArray(res.diagnostic.layers)) {
        setLensDiagnostic(res.diagnostic);
        status(`Tuned Lens Diagnose complete (${res.diagnostic.layers.length} depths)`);
      }
    } catch (e) {
      if (seq !== diagnoseSeqRef.current) return;
      status(`Tuned Lens Diagnose: ${errorText(e)}`, "error");
    } finally {
      if (seq === diagnoseSeqRef.current) {
        setLensDiagLoading(false);
      }
    }
  }, []);

  const handleFlightSeek = useCallback((frameIdx: number) => {
    const cur = explore.get();
    const rep = cur.report;
    const sess = flightSessionRef.current;
    const sessPrompt = sess.manifest.prompt?.trim() ?? "";
    const repPrompt = tracedPromptOf(cur);
    const promptMatches = !sessPrompt || !repPrompt || sessPrompt === repPrompt;
    // Never let a synthetic demo or mismatched model/prompt session hijack a real trace's step.
    if (
      rep &&
      rep.steps.length > 0 &&
      !isSyntheticDemoSession(sess) &&
      sess.manifest.model_id === rep.model_id &&
      promptMatches
    ) {
      patchExplore({
        step: Math.max(0, Math.min(frameIdx, rep.steps.length - 1)),
        playing: false,
      });
    }
  }, []);

  const handleSelectHybridLayer = useCallback((layer: number) => {
    const cleanLayer = Math.max(0, layer);
    setHybridLayer(cleanLayer);
    const rep = explore.get().report;
    if (rep && rep.depths.length > 0) {
      const maxDepthIdx = rep.depths.length - 1;
      const clampedDepth = Math.max(0, Math.min(cleanLayer + 1, maxDepthIdx));
      const clampedLayer = Math.min(cleanLayer, Math.max(0, rep.arch.n_layers - 1));
      patchExplore({
        depthIndex: clampedDepth,
        selected: { kind: "layer", layer: clampedLayer, depthIndex: clampedDepth },
      });
    } else {
      patchExplore({
        depthIndex: cleanLayer + 1,
        selected: { kind: "layer", layer: cleanLayer, depthIndex: cleanLayer + 1 },
      });
    }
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

  // Observatory keyboard shortcuts (ignored while typing inside an input/textarea or activating a control)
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
        if (isInteractiveControl(e.target)) return;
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

  const previewBadge = hasReport ? undefined : PREVIEW_SAMPLE_BADGE;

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
            <Viewport3D hybridIsDemo={hybridIsDemo} />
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
                  <>
                    <input
                      type="text"
                      className="x3d-num-input x3d-unit-input x3d-archive-input"
                      aria-label="Flight recorder archive directory"
                      placeholder="archive directory"
                      value={flightDir}
                      onChange={(e) => setFlightDir(e.target.value)}
                    />
                    <TextButton
                      className="small"
                      disabled={flightLoading}
                      onPress={() => void handleFetchServerFlight()}
                    >
                      {flightLoading ? "Fetching…" : "Fetch from Server"}
                    </TextButton>
                    <TextButton className="small" onPress={handleLoadDemoFlight}>
                      Load Demo
                    </TextButton>
                  </>
                ) : null}
                {deckTab === "hybrid" ? (
                  <>
                    {s.model && hybridIsDemo ? (
                      <TextButton
                        className="small"
                        onPress={() => setHybridForceDemo(false)}
                      >
                        Load Model Anatomy
                      </TextButton>
                    ) : (
                      <TextButton
                        className="small"
                        onPress={() => setHybridForceDemo(true)}
                      >
                        Load 40L Demo
                      </TextButton>
                    )}
                    {s.mode !== "hybrid" ? (
                      <TextButton className="small" onPress={() => patchExplore({ mode: "hybrid" })}>
                        Open 3D Hybrid
                      </TextButton>
                    ) : null}
                  </>
                ) : null}
                {deckTab === "telemetry" ? (
                  <TextButton
                    className="small"
                    disabled={lensDiagLoading || !(s.report?.model_id || s.model)}
                    onPress={() => void handleRunTunedLensDiagnose()}
                  >
                    {lensDiagLoading ? "Diagnosing…" : "Run Tuned Lens Diagnose"}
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
                  isDemo={isSyntheticDemoSession(flightSession)}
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
                  anatomy={hybridAnatomy ?? undefined}
                  isDemo={hybridIsDemo}
                  loading={hybridLoading}
                  selectedLayer={hybridLayer}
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
                    mode={hasReport ? "confidence" : "valence"}
                    selectedIndex={s.report ? s.step : undefined}
                    onSelectToken={(_, idx) => {
                      if (s.report && idx < s.report.steps.length) {
                        patchExplore({ step: idx, playing: false });
                      }
                    }}
                    title="Token heat"
                    previewBadge={previewBadge}
                  />
                  <LayerDiffStrip
                    layers={layerDiff.layers}
                    events={layerDiff.events}
                    title="Layer diff"
                    previewBadge={previewBadge}
                    diagnosticSummary={lensDiagnosticSummary}
                  />
                </div>
              </div>
            ) : null}

            {deckTab === "xray" ? (
              <div
                id="x3d-deck-panel-xray"
                role="tabpanel"
                aria-labelledby="x3d-deck-tab-xray"
                className="x3d-deck-panel"
              >
                <LoraXrayPanel modelId={s.report?.model_id || s.model || undefined} />
              </div>
            ) : null}
          </section>
        </div>
      }
      right={<TelemetryInspector />}
    />
  );
}
