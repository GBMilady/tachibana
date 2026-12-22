// Interactive Multi-Track DAW / Flight-Recorder Replay Timeline:
// - Transport controls: Play/Pause (Space), Step Token (←/→, Shift+←/→ ±10),
//   Speed pills (0.25×, 0.5×, 1×, 2×, 4×), Jump-to-Event buttons (Steering, Relief, Tool, Suppression),
//   and an interactive <input type="range"> playhead scrubber.
// - Synchronized 4-lane SVG multi-track overview:
//     1. Neural VA / Turbulence sparklines + <think> shading
//     2. Event pin markers (click-to-seek)
//     3. Tool / Action cadence lane
//     4. Optional Offline Lens enrichment markers & emergence badge
// - Strictly CSP-safe: pure text rendering, zero inline styles, zero external markup tags.

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { MouseEvent } from "react";
import { isControl } from "../actions/focus";
import { ScrollCue } from "../components/ui/ScrollCue";
import { TextButton } from "../controls/TextButton";

export const FLIGHT_RECORDER_SCHEMA = "tachibana/flight-recorder/v1" as const;

export type EventKind =
  | "steering"
  | "relief_alarm"
  | "tool_call"
  | "suppression_spike"
  | "checkpoint";

export interface SessionManifest {
  schema: string;
  session_id: string;
  model_id: string;
  created_utc: string;
  quant_label?: string;
  prompt?: string;
  total_frames: number;
  total_events: number;
  duration_s: number;
  has_offline_lens: boolean;
  lens_type?: string;
  metadata?: Record<string, string>;
}

export interface NeuralFrame {
  t_mono_s: number;
  ts_utc: string;
  n_gen: number;
  turn_id: number;
  token: string;
  in_think: boolean;
  valence?: number | null;
  arousal?: number | null;
  turbulence?: number | null;
  suppression_gap?: number | null;
  layer_metrics: Record<string, number | null | undefined>;
}

export interface EventPin {
  t_mono_s: number;
  n_gen: number;
  turn_id?: number;
  kind: EventKind;
  label: string;
  severity: number;
  detail: string;
}

export interface LensCandidate {
  tok: string;
  p: number;
}

export interface OfflineLensFrame {
  t_mono_s: number;
  n_gen: number;
  turn_id?: number;
  spoken_token: string;
  lens_type: string;
  layers: Record<string, LensCandidate[]>;
}

export interface FlightSession {
  manifest: SessionManifest;
  frames: NeuralFrame[];
  events: EventPin[];
  offline_lens?: Record<number, OfflineLensFrame>;
  warnings?: number;
  warning_messages?: string[];
}

export interface FlightRecorderBarProps {
  session?: FlightSession | null;
  isDemo?: boolean;
  initialIndex?: number;
  initialPlaying?: boolean;
  onSeek?: (frameIndex: number, frame: NeuralFrame) => void;
  onLoadDemo?: () => void;
}

/** Returns true when a FlightSession is a built-in synthetic demo rather than a real captured run. */
export function isSyntheticDemoSession(session: FlightSession | null | undefined): boolean {
  if (!session) return false;
  if (session.manifest.metadata?.synthetic === "true") return true;
  if (session.manifest.session_id.startsWith("demo-")) return true;
  return false;
}

export const REPLAY_SPEEDS = [
  { v: 0.25, label: "0.25×" },
  { v: 0.5, label: "0.5×" },
  { v: 1, label: "1×" },
  { v: 2, label: "2×" },
  { v: 4, label: "4×" },
] as const;

const JUMP_CATEGORIES: ReadonlyArray<{ kind: EventKind; label: string }> = [
  { kind: "steering", label: "Steering" },
  { kind: "relief_alarm", label: "Relief" },
  { kind: "tool_call", label: "Tool" },
  { kind: "suppression_spike", label: "Suppression" },
];

const BASE_STEP_MS = 320;
const SVG_W = 1000;
const SVG_H = 136;

// Lane vertical geometry in SVG user space (4 synchronized tracks).
const LANE_NEURAL = { top: 4, height: 48 };
const LANE_EVENTS = { top: 58, height: 22 };
const LANE_TOOLS = { top: 86, height: 22 };
const LANE_LENS = { top: 114, height: 18 };

export const MAX_NGEN_JOIN_DELTA_S = 1.0;

function sanitizeFinite(v: number): number {
  return Number.isFinite(v) ? v : 0;
}

export function frameIndexForEvent(frames: readonly NeuralFrame[], ev: EventPin): number {
  if (frames.length === 0) return 0;
  const queryT = sanitizeFinite(ev.t_mono_s);
  const hasEvTurn = ev.turn_id !== undefined && ev.turn_id !== null;
  const turnMatches = (fr: NeuralFrame): boolean => {
    if (!hasEvTurn) return true;
    if (fr.turn_id === undefined || fr.turn_id === null) return true;
    return fr.turn_id === ev.turn_id;
  };

  if (ev.n_gen > 0) {
    let bestIdx = -1;
    let bestDt = Number.POSITIVE_INFINITY;
    for (let i = 0; i < frames.length; i++) {
      const fr = frames[i];
      if (!fr || fr.n_gen !== ev.n_gen || !turnMatches(fr)) continue;
      const dt = Math.abs(sanitizeFinite(fr.t_mono_s) - queryT);
      if (dt <= MAX_NGEN_JOIN_DELTA_S && dt < bestDt) {
        bestDt = dt;
        bestIdx = i;
      }
    }
    if (bestIdx >= 0) return bestIdx;
  }

  let bestTurnIdx = -1;
  let bestTurnDt = Number.POSITIVE_INFINITY;
  let bestAnyIdx = 0;
  let bestAnyDt = Number.POSITIVE_INFINITY;
  for (let i = 0; i < frames.length; i++) {
    const fr = frames[i];
    if (!fr) continue;
    const dt = Math.abs(sanitizeFinite(fr.t_mono_s) - queryT);
    if (turnMatches(fr) && dt < bestTurnDt) {
      bestTurnDt = dt;
      bestTurnIdx = i;
    }
    if (dt < bestAnyDt) {
      bestAnyDt = dt;
      bestAnyIdx = i;
    }
  }
  return bestTurnIdx >= 0 ? bestTurnIdx : bestAnyIdx;
}

export function jumpNextEvent(
  frames: readonly NeuralFrame[],
  events: readonly EventPin[],
  currentIdx: number,
  kind?: EventKind,
): number | null {
  if (frames.length === 0) return null;
  let best: number | null = null;
  for (const ev of events) {
    if (kind && ev.kind !== kind) continue;
    const idx = frameIndexForEvent(frames, ev);
    if (idx > currentIdx && (best === null || idx < best)) {
      best = idx;
    }
  }
  return best;
}

export function jumpPrevEvent(
  frames: readonly NeuralFrame[],
  events: readonly EventPin[],
  currentIdx: number,
  kind?: EventKind,
): number | null {
  if (frames.length === 0) return null;
  let best: number | null = null;
  for (const ev of events) {
    if (kind && ev.kind !== kind) continue;
    const idx = frameIndexForEvent(frames, ev);
    if (idx < currentIdx && (best === null || idx > best)) {
      best = idx;
    }
  }
  return best;
}

function firstEventIndex(
  frames: readonly NeuralFrame[],
  events: readonly EventPin[],
  kind?: EventKind,
): number | null {
  if (frames.length === 0) return null;
  let best: number | null = null;
  for (const ev of events) {
    if (kind && ev.kind !== kind) continue;
    const idx = frameIndexForEvent(frames, ev);
    if (best === null || idx < best) best = idx;
  }
  return best;
}

function lastEventIndex(
  frames: readonly NeuralFrame[],
  events: readonly EventPin[],
  kind?: EventKind,
): number | null {
  if (frames.length === 0) return null;
  let best: number | null = null;
  for (const ev of events) {
    if (kind && ev.kind !== kind) continue;
    const idx = frameIndexForEvent(frames, ev);
    if (best === null || idx > best) best = idx;
  }
  return best;
}

function xForFrame(idx: number, count: number): number {
  if (count <= 1) return 0;
  return (idx / (count - 1)) * SVG_W;
}

function sortLayerKeys(keys: string[]): string[] {
  return [...keys].sort((a, b) => {
    const na = Number(a.replace(/^[Ll]/, ""));
    const nb = Number(b.replace(/^[Ll]/, ""));
    const aNum = Number.isFinite(na);
    const bNum = Number.isFinite(nb);
    if (aNum && bNum && na !== nb) return na - nb;
    if (aNum !== bNum) return aNum ? -1 : 1;
    return a.localeCompare(b);
  });
}

function findEmergenceLayer(lens: OfflineLensFrame): { layer: string; prob: number } | null {
  const ordered = sortLayerKeys(Object.keys(lens.layers));
  const target = lens.spoken_token.trim();
  for (const layer of ordered) {
    const top = lens.layers[layer]?.[0];
    if (!top) continue;
    if (top.tok === lens.spoken_token || (target.length > 0 && top.tok.trim() === target)) {
      return { layer, prob: top.p };
    }
  }
  return null;
}

function formatToken(token: string): string {
  return token.replace(/\n/g, "↵") || "·";
}

function isEditableTarget(target: EventTarget | null): boolean {
  if (!target || !(target instanceof HTMLElement)) return false;
  const tag = target.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return true;
  if (target.isContentEditable) return true;
  return false;
}

function isInteractiveControl(target: EventTarget | null): boolean {
  if (isControl(target)) return true;
  if (!target || !(target instanceof HTMLElement)) return false;
  return (
    target.closest(
      'button, .ctl, select, summary, [role="button"], [role="tab"], [role="option"], [role="slider"], [role="checkbox"], [role="switch"]',
    ) !== null
  );
}

export function buildSyntheticDemoSession(): FlightSession {
  const script: ReadonlyArray<readonly [string, boolean, number]> = [
    ["<think>", true, 1],
    ["Inspecting", true, 1],
    [" tool", true, 1],
    [" scope", true, 1],
    [" and", true, 1],
    [" steering", true, 1],
    [" norm.", true, 1],
    [" Checking", true, 1],
    [" relief", true, 1],
    [" ceiling.", true, 1],
    ["</think>", false, 1],
    ["\n", false, 1],
    ["Diagnostics", false, 1],
    [" steady:", false, 1],
    [" workspace", false, 1],
    [" verified", false, 1],
    [" under", false, 1],
    [" active", false, 2],
    [" steering", false, 2],
    [" and", false, 2],
    [" relief", false, 2],
    [" step-down.", false, 2],
    [" Checkpoint", false, 2],
    [" synced.", false, 2],
  ];

  const frames: NeuralFrame[] = script.map(([token, in_think, turn_id], i) => {
    const t_mono_s = Number((i * 0.08).toFixed(3));
    const phase = i * 0.35;
    const steered = i >= 5 && i <= 19;
    const spike = i >= 7 && i <= 9;
    return {
      t_mono_s,
      ts_utc: `2026-01-15T12:00:${t_mono_s.toFixed(2).padStart(5, "0")}Z`,
      n_gen: i + 1,
      turn_id,
      token,
      in_think,
      valence: Number(Math.max(-1, Math.min(1, 0.2 * Math.sin(phase) + (steered ? 0.25 : 0))).toFixed(3)),
      arousal: Number(Math.max(0, Math.min(1, 0.4 + 0.18 * Math.cos(phase) + (in_think ? 0.15 : -0.05))).toFixed(3)),
      turbulence: Number(Math.max(0, Math.min(1, 0.16 + (spike ? 0.45 : steered ? 0.14 : 0.04))).toFixed(3)),
      suppression_gap: Number(Math.max(0, Math.min(1, 0.05 + (spike ? 0.31 : 0.03))).toFixed(3)),
      layer_metrics: {
        L0_norm: Number((1.1 + 0.08 * Math.sin(phase)).toFixed(3)),
        L12_entropy: Number((0.9 + (spike ? 0.45 : 0.12)).toFixed(3)),
      },
    };
  });

  const at = (i: number) => frames[i]!;
  const events: EventPin[] = [
    {
      t_mono_s: at(5).t_mono_s,
      n_gen: at(5).n_gen,
      turn_id: at(5).turn_id,
      kind: "steering",
      label: "STEER α=0.10",
      severity: 1,
      detail: "Engaged precision vector on L12",
    },
    {
      t_mono_s: at(8).t_mono_s,
      n_gen: at(8).n_gen,
      turn_id: at(8).turn_id,
      kind: "suppression_spike",
      label: "GAP 0.36",
      severity: 2,
      detail: "Peak suppression gap during reasoning",
    },
    {
      t_mono_s: at(14).t_mono_s,
      n_gen: at(14).n_gen,
      turn_id: at(14).turn_id,
      kind: "tool_call",
      label: "read_status",
      severity: 0,
      detail: "Read-only diagnostic check dispatched",
    },
    {
      t_mono_s: at(19).t_mono_s,
      n_gen: at(19).n_gen,
      turn_id: at(19).turn_id,
      kind: "relief_alarm",
      label: "RELIEF T2",
      severity: 2,
      detail: "Stepped alpha down from 0.10 to 0.05",
    },
    {
      t_mono_s: at(22).t_mono_s,
      n_gen: at(22).n_gen,
      turn_id: at(22).turn_id,
      kind: "checkpoint",
      label: "CKPT #1",
      severity: 0,
      detail: "Committed turn 2 snapshot",
    },
  ];

  const offline_lens: Record<number, OfflineLensFrame> = {};
  for (const idx of [5, 8, 14, 19]) {
    const fr = at(idx);
    offline_lens[idx] = {
      t_mono_s: fr.t_mono_s,
      n_gen: fr.n_gen,
      spoken_token: fr.token,
      lens_type: "tuned_lens_v1",
      layers: {
        L4: [
          { tok: " the", p: 0.28 },
          { tok: fr.token, p: 0.12 },
        ],
        L12: [
          { tok: fr.token, p: 0.54 },
          { tok: " check", p: 0.19 },
        ],
        L24: [
          { tok: fr.token, p: 0.91 },
          { tok: " ok", p: 0.04 },
        ],
      },
    };
  }

  return {
    manifest: {
      schema: FLIGHT_RECORDER_SCHEMA,
      session_id: "demo-flight-001",
      model_id: "demo-lab-tiny",
      created_utc: "2026-01-15T12:00:00.00Z",
      quant_label: "FP32",
      prompt: "Run workspace diagnostics and summarize status.",
      total_frames: frames.length,
      total_events: events.length,
      duration_s: frames[frames.length - 1]?.t_mono_s ?? 0,
      has_offline_lens: true,
      lens_type: "tuned_lens_v1",
      metadata: { synthetic: "true" },
    },
    frames,
    events,
    offline_lens,
    warnings: 0,
  };
}

export function FlightRecorderBar({
  session,
  isDemo,
  initialIndex = 0,
  initialPlaying = false,
  onSeek,
  onLoadDemo,
}: FlightRecorderBarProps) {
  const [internalDemo, setInternalDemo] = useState<FlightSession | null>(null);
  const activeSession = session ?? internalDemo;
  const showDemoBadge = isDemo ?? isSyntheticDemoSession(activeSession);
  const frames = useMemo(() => activeSession?.frames ?? [], [activeSession]);
  const events = useMemo(() => activeSession?.events ?? [], [activeSession]);
  const offlineLens = useMemo(() => activeSession?.offline_lens ?? {}, [activeSession]);

  const [index, setIndex] = useState<number>(initialIndex);
  const [playing, setPlaying] = useState<boolean>(initialPlaying);
  const [speed, setSpeed] = useState<number>(1);
  const svgRef = useRef<SVGSVGElement | null>(null);

  const clampedIndex = frames.length > 0 ? Math.max(0, Math.min(index, frames.length - 1)) : 0;
  const currentFrame = frames[clampedIndex] ?? null;

  // Refs keep playback stepping and callbacks completely outside React state updaters.
  const indexRef = useRef<number>(clampedIndex);
  indexRef.current = clampedIndex;
  const playingRef = useRef<boolean>(playing);
  playingRef.current = playing;
  const onSeekRef = useRef(onSeek);
  onSeekRef.current = onSeek;

  const seekTo = useCallback(
    (nextIdx: number, pause = true) => {
      if (frames.length === 0) return;
      const clamped = Math.max(0, Math.min(nextIdx, frames.length - 1));
      indexRef.current = clamped;
      setIndex(clamped);
      if (pause) {
        playingRef.current = false;
        setPlaying(false);
      }
      const fr = frames[clamped];
      if (fr && onSeekRef.current) onSeekRef.current(clamped, fr);
    },
    [frames],
  );

  const stepBy = useCallback(
    (delta: number) => {
      seekTo(indexRef.current + delta, true);
    },
    [seekTo],
  );

  const togglePlay = useCallback(() => {
    if (frames.length === 0) return;
    const wasPlaying = playingRef.current;
    if (!wasPlaying && indexRef.current >= frames.length - 1) {
      indexRef.current = 0;
      setIndex(0);
      const first = frames[0];
      if (first && onSeekRef.current) onSeekRef.current(0, first);
    }
    const nextPlaying = !wasPlaying;
    playingRef.current = nextPlaying;
    setPlaying(nextPlaying);
  }, [frames]);

  // Playback timer driven by speed multiplier (never invokes onSeek inside a state updater).
  useEffect(() => {
    if (!playing || frames.length <= 1) return;
    const intervalMs = Math.max(40, Math.round(BASE_STEP_MS / Math.max(0.25, speed)));
    const id = window.setInterval(() => {
      const next = indexRef.current + 1;
      if (next >= frames.length) {
        const lastIdx = frames.length - 1;
        indexRef.current = lastIdx;
        playingRef.current = false;
        setIndex(lastIdx);
        setPlaying(false);
        return;
      }
      indexRef.current = next;
      setIndex(next);
      const fr = frames[next];
      if (fr && onSeekRef.current) onSeekRef.current(next, fr);
    }, intervalMs);
    return () => window.clearInterval(id);
  }, [playing, speed, frames]);

  // Keyboard shortcuts (Space, ←/→, Shift+←/→), safely ignoring focused inputs and controls.
  useEffect(() => {
    if (frames.length === 0) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if (isEditableTarget(e.target)) return;
      if (e.key === " " || e.code === "Space") {
        if (isInteractiveControl(e.target)) return;
        e.preventDefault();
        togglePlay();
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        stepBy(e.shiftKey ? -10 : -1);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        stepBy(e.shiftKey ? 10 : 1);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [frames.length, stepBy, togglePlay]);

  // Precompute synchronized lane geometry.
  const indexedEvents = useMemo(
    () =>
      events.map((ev, idx) => ({
        id: idx,
        ev,
        frameIdx: frameIndexForEvent(frames, ev),
      })),
    [events, frames],
  );

  const eventCounts = useMemo(() => {
    const counts: Record<EventKind, number> = {
      steering: 0,
      relief_alarm: 0,
      tool_call: 0,
      suppression_spike: 0,
      checkpoint: 0,
    };
    for (const item of indexedEvents) {
      counts[item.ev.kind] += 1;
    }
    return counts;
  }, [indexedEvents]);

  const thinkBands = useMemo(() => {
    const bands: Array<{ start: number; end: number }> = [];
    let open: number | null = null;
    for (let i = 0; i < frames.length; i++) {
      const fr = frames[i];
      if (fr?.in_think && open === null) {
        open = i;
      } else if (!fr?.in_think && open !== null) {
        bands.push({ start: open, end: i - 1 });
        open = null;
      }
    }
    if (open !== null) {
      bands.push({ start: open, end: frames.length - 1 });
    }
    return bands;
  }, [frames]);

  const sparklines = useMemo(() => {
    if (frames.length === 0) {
      return { valence: "", arousal: "", turbulence: "" };
    }
    const valPts: string[] = [];
    const aroPts: string[] = [];
    const turbPts: string[] = [];
    const yBottom = LANE_NEURAL.top + LANE_NEURAL.height - 3;
    const usableH = LANE_NEURAL.height - 6;

    for (let i = 0; i < frames.length; i++) {
      const fr = frames[i]!;
      const x = xForFrame(i, frames.length).toFixed(1);
      if (typeof fr.valence === "number" && Number.isFinite(fr.valence)) {
        const vNorm = (Math.max(-1, Math.min(1, fr.valence)) + 1) * 0.5;
        valPts.push(`${x},${(yBottom - vNorm * usableH).toFixed(1)}`);
      }
      if (typeof fr.arousal === "number" && Number.isFinite(fr.arousal)) {
        const aNorm = Math.max(0, Math.min(1, fr.arousal));
        aroPts.push(`${x},${(yBottom - aNorm * usableH).toFixed(1)}`);
      }
      if (typeof fr.turbulence === "number" && Number.isFinite(fr.turbulence)) {
        const tNorm = Math.max(0, Math.min(1, fr.turbulence));
        turbPts.push(`${x},${(yBottom - tNorm * usableH).toFixed(1)}`);
      }
    }
    return {
      valence: valPts.join(" "),
      arousal: aroPts.join(" "),
      turbulence: turbPts.join(" "),
    };
  }, [frames]);

  const lensIndices = useMemo(
    () =>
      Object.keys(offlineLens)
        .map((k) => Number(k))
        .filter((n) => Number.isInteger(n) && n >= 0 && n < frames.length)
        .sort((a, b) => a - b),
    [offlineLens, frames.length],
  );

  const currentPins = useMemo(
    () => indexedEvents.filter((item) => item.frameIdx === clampedIndex),
    [indexedEvents, clampedIndex],
  );

  const currentLens: OfflineLensFrame | null = offlineLens[clampedIndex] ?? null;
  const emergence = useMemo(
    () => (currentLens ? findEmergenceLayer(currentLens) : null),
    [currentLens],
  );
  const currentLensLayers = useMemo(
    () => (currentLens ? sortLayerKeys(Object.keys(currentLens.layers)) : []),
    [currentLens],
  );

  const jumpByKind = useCallback(
    (kind?: EventKind, reverse = false) => {
      if (frames.length === 0) return;
      const target = reverse
        ? (jumpPrevEvent(frames, events, clampedIndex, kind) ?? lastEventIndex(frames, events, kind))
        : (jumpNextEvent(frames, events, clampedIndex, kind) ?? firstEventIndex(frames, events, kind));
      if (target !== null) {
        seekTo(target, true);
      }
    },
    [clampedIndex, events, frames, seekTo],
  );

  const handleTrackClick = useCallback(
    (e: MouseEvent<SVGSVGElement>) => {
      if (frames.length === 0 || !svgRef.current) return;
      const rect = svgRef.current.getBoundingClientRect();
      if (rect.width <= 0) return;
      const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      const targetIdx = Math.round(ratio * Math.max(0, frames.length - 1));
      seekTo(targetIdx, true);
    },
    [frames.length, seekTo],
  );

  const toolAndActionPins = useMemo(
    () =>
      indexedEvents.filter(
        (item) =>
          item.ev.kind === "tool_call" ||
          item.ev.kind === "checkpoint" ||
          item.ev.kind === "steering",
      ),
    [indexedEvents],
  );

  if (!activeSession || frames.length === 0) {
    return (
      <section className="fr-bar fr-empty" aria-label="Flight recorder replay timeline">
        <span className="muted fr-empty-msg">No flight-recorder archive loaded.</span>
        <TextButton
          className="small"
          onPress={() => {
            if (onLoadDemo) {
              onLoadDemo();
            } else {
              setInternalDemo(buildSyntheticDemoSession());
              setIndex(0);
              setPlaying(false);
            }
          }}
        >
          Load Demo Session
        </TextButton>
      </section>
    );
  }

  const startMono = frames[0]?.t_mono_s ?? 0;
  const endMono = frames[frames.length - 1]?.t_mono_s ?? startMono;
  const elapsedS = Math.max(0, (currentFrame?.t_mono_s ?? startMono) - startMono);
  const durationS = Math.max(activeSession.manifest.duration_s || 0, endMono - startMono);
  const playheadX = xForFrame(clampedIndex, frames.length);

  return (
    <section className="fr-bar" aria-label="Flight recorder replay timeline">
      {/* Row 1: Single-line DAW Transport, Speed Pills, Jump-to-Event Buttons, Playhead Readout */}
      <ScrollCue
        className="fr-transport-shell"
        trackClassName="fr-transport"
        surface="raised"
        role="toolbar"
        ariaLabel="Flight recorder transport"
      >
        <div className="fr-group" role="group" aria-label="Playback transport">
          <TextButton
            className="small mono"
            label="Step back 10 tokens"
            tip="Step back 10 tokens (Shift+←)"
            disabled={clampedIndex <= 0}
            onPress={() => stepBy(-10)}
          >
            «
          </TextButton>
          <TextButton
            className="small mono"
            label="Step back 1 token"
            tip="Previous token (←)"
            disabled={clampedIndex <= 0}
            onPress={() => stepBy(-1)}
          >
            ◂
          </TextButton>
          <TextButton
            className="small fr-play-btn"
            label={playing ? "Pause replay" : "Play replay"}
            tip="Play / Pause (Space)"
            pressed={playing}
            onPress={togglePlay}
          >
            {playing ? "Pause" : "Play"}
          </TextButton>
          <TextButton
            className="small mono"
            label="Step forward 1 token"
            tip="Next token (→)"
            disabled={clampedIndex >= frames.length - 1}
            onPress={() => stepBy(1)}
          >
            ▸
          </TextButton>
          <TextButton
            className="small mono"
            label="Step forward 10 tokens"
            tip="Step forward 10 tokens (Shift+→)"
            disabled={clampedIndex >= frames.length - 1}
            onPress={() => stepBy(10)}
          >
            »
          </TextButton>
        </div>

        <span className="fr-sep" aria-hidden="true" />

        <div className="fr-group fr-speeds" role="group" aria-label="Playback speed">
          {REPLAY_SPEEDS.map((sp) => (
            <TextButton
              key={sp.v}
              className="small mono"
              pressed={speed === sp.v}
              onPress={() => setSpeed(sp.v)}
            >
              {sp.label}
            </TextButton>
          ))}
        </div>

        <span className="fr-sep" aria-hidden="true" />

        <div className="fr-group fr-jumps" role="group" aria-label="Jump to event pins">
          <TextButton
            className="small mono"
            label="Previous event pin"
            tip="Jump to previous event pin"
            disabled={events.length === 0}
            onPress={() => jumpByKind(undefined, true)}
          >
            Prev Pin
          </TextButton>
          <TextButton
            className="small mono"
            label="Next event pin"
            tip="Jump to next event pin"
            disabled={events.length === 0}
            onPress={() => jumpByKind(undefined, false)}
          >
            Next Pin
          </TextButton>
          {JUMP_CATEGORIES.map((cat) => {
            const count = eventCounts[cat.kind];
            return (
              <TextButton
                key={cat.kind}
                className={`small fr-jump-pill fr-kind-${cat.kind}`}
                label={`Jump to ${cat.label} event (${count})`}
                disabled={count === 0}
                onPress={() => jumpByKind(cat.kind, false)}
              >
                <span>{cat.label}</span>
                <span className="mono fr-badge-count">{count}</span>
              </TextButton>
            );
          })}
        </div>

        <span className="spacer" />

        <div className="fr-readout mono">
          {showDemoBadge ? (
            <span
              className="fr-warn-pill"
              data-testid="fr-demo-badge"
              title="Built-in synthetic demo replay session"
            >
              DEMO
            </span>
          ) : null}
          <span className="fr-session-tag">{activeSession.manifest.session_id || "session"}</span>
          <span className="muted">
            frame {clampedIndex + 1}/{frames.length}
          </span>
          {(activeSession.warnings ?? 0) > 0 && (
            <span className="fr-warn-pill" title="Corrupt JSONL lines skipped safely">
              {activeSession.warnings} skipped
            </span>
          )}
        </div>
      </ScrollCue>

      {/* Row 2: CSP-Safe Interactive Range Scrubber */}
      <div className="fr-scrubber-row">
        <span className="fr-scrubber-lbl mono muted">PLAYHEAD</span>
        <input
          type="range"
          className="fr-scrubber-input"
          aria-label="Flight recorder playhead"
          min={0}
          max={Math.max(0, frames.length - 1)}
          step={1}
          value={clampedIndex}
          onChange={(e) => seekTo(Number(e.target.value), true)}
        />
        <span className="fr-scrubber-time mono muted">
          {elapsedS.toFixed(2)}s / {durationS.toFixed(2)}s
        </span>
      </div>

      {/* Row 3: Synchronized 4-Lane Multi-Track DAW Overview */}
      <div className="fr-tracks-grid">
        <div className="fr-lane-labels mono">
          <div className="fr-lane-lbl fr-lane-lbl-neural">
            <span>Neural VA/T</span>
            <span className="fr-legend-row">
              <span className="fr-leg-v">V</span>
              <span className="fr-leg-a">A</span>
              <span className="fr-leg-t">T</span>
            </span>
          </div>
          <div className="fr-lane-lbl fr-lane-lbl-events">Event Pins</div>
          <div className="fr-lane-lbl fr-lane-lbl-tools">Tool / Action</div>
          <div className="fr-lane-lbl fr-lane-lbl-lens">
            {lensIndices.length > 0 ? activeSession.manifest.lens_type || "Offline Lens" : "Offline Lens"}
          </div>
        </div>

        <div className="fr-svg-wrap">
          <svg
            ref={svgRef}
            className="fr-tracks-svg"
            viewBox={`0 0 ${SVG_W} ${SVG_H}`}
            preserveAspectRatio="none"
            role="img"
            aria-label="Multi-track neural telemetry, event pins, tool actions, and offline lens overview"
            onClick={handleTrackClick}
          >
            {/* Lane backgrounds & horizontal dividers */}
            <rect className="fr-lane-bg" x={0} y={LANE_NEURAL.top} width={SVG_W} height={LANE_NEURAL.height} />
            <rect className="fr-lane-bg" x={0} y={LANE_EVENTS.top} width={SVG_W} height={LANE_EVENTS.height} />
            <rect className="fr-lane-bg" x={0} y={LANE_TOOLS.top} width={SVG_W} height={LANE_TOOLS.height} />
            <rect className="fr-lane-bg" x={0} y={LANE_LENS.top} width={SVG_W} height={LANE_LENS.height} />

            {/* Lane 1: <think> shading bands */}
            {thinkBands.map((band, idx) => {
              const x1 = xForFrame(band.start, frames.length);
              const x2 = xForFrame(Math.min(frames.length - 1, band.end + 1), frames.length);
              const w = Math.max(6, x2 - x1);
              return (
                <rect
                  key={`think-${idx}`}
                  className="fr-think-band"
                  x={x1}
                  y={LANE_NEURAL.top}
                  width={w}
                  height={LANE_NEURAL.height}
                />
              );
            })}

            {/* Lane 1: Baseline + VA & Turbulence sparklines */}
            <line
              className="fr-baseline"
              x1={0}
              y1={LANE_NEURAL.top + LANE_NEURAL.height / 2}
              x2={SVG_W}
              y2={LANE_NEURAL.top + LANE_NEURAL.height / 2}
            />
            {sparklines.valence && (
              <polyline className="fr-line-valence" fill="none" points={sparklines.valence} />
            )}
            {sparklines.arousal && (
              <polyline className="fr-line-arousal" fill="none" points={sparklines.arousal} />
            )}
            {sparklines.turbulence && (
              <polyline className="fr-line-turbulence" fill="none" points={sparklines.turbulence} />
            )}

            {/* Lane 2: Event Pin markers */}
            {indexedEvents.map((item) => {
              const cx = xForFrame(item.frameIdx, frames.length);
              const cy = LANE_EVENTS.top + LANE_EVENTS.height / 2;
              const active = item.frameIdx === clampedIndex;
              return (
                <g
                  key={`pin-${item.id}`}
                  className={`fr-pin-marker fr-pin-${item.ev.kind}${active ? " is-active" : ""}`}
                  onClick={(e) => {
                    e.stopPropagation();
                    seekTo(item.frameIdx, true);
                  }}
                >
                  <title>{`${item.ev.label} (${item.ev.kind}) — ${item.ev.detail}`}</title>
                  <line x1={cx} y1={LANE_EVENTS.top + 2} x2={cx} y2={LANE_EVENTS.top + LANE_EVENTS.height - 2} />
                  <circle cx={cx} cy={cy} r={active ? 5 : 3.6} />
                </g>
              );
            })}

            {/* Lane 3: Tool / Action blocks */}
            {toolAndActionPins.map((item) => {
              const x = xForFrame(item.frameIdx, frames.length);
              const active = item.frameIdx === clampedIndex;
              const blockW = item.ev.kind === "tool_call" ? 18 : 10;
              return (
                <rect
                  key={`act-${item.id}`}
                  className={`fr-action-block fr-action-${item.ev.kind}${active ? " is-active" : ""}`}
                  x={Math.max(0, x - blockW / 2)}
                  y={LANE_TOOLS.top + 4}
                  width={blockW}
                  height={LANE_TOOLS.height - 8}
                  rx={0}
                  onClick={(e) => {
                    e.stopPropagation();
                    seekTo(item.frameIdx, true);
                  }}
                >
                  <title>{`${item.ev.label}: ${item.ev.detail}`}</title>
                </rect>
              );
            })}

            {/* Lane 4: Offline Lens markers */}
            {lensIndices.map((idx) => {
              const x = xForFrame(idx, frames.length);
              const active = idx === clampedIndex;
              return (
                <rect
                  key={`lens-${idx}`}
                  className={`fr-lens-tick${active ? " is-active" : ""}`}
                  x={Math.max(0, x - 4)}
                  y={LANE_LENS.top + 3}
                  width={8}
                  height={LANE_LENS.height - 6}
                  rx={0}
                  onClick={(e) => {
                    e.stopPropagation();
                    seekTo(idx, true);
                  }}
                >
                  <title>{`Offline lens @ frame ${idx + 1}`}</title>
                </rect>
              );
            })}

            {/* Synchronized Playhead Cursor across all 4 lanes */}
            <line className="fr-playhead" x1={playheadX} y1={0} x2={playheadX} y2={SVG_H} />
          </svg>
        </div>
      </div>

      {/* Row 4: Current-Frame Inspector Strip + Optional Offline Lens Emergence Badge */}
      {currentFrame && (
        <div className="fr-inspector" aria-label="Current frame telemetry">
          <div className="fr-insp-metrics mono">
            <span className={`fr-mode-pill ${currentFrame.in_think ? "is-think" : "is-spoken"}`}>
              {currentFrame.in_think ? "<think>" : "spoken"}
            </span>
            <span className="fr-tok-chip" title={`Token #${currentFrame.n_gen}`}>
              {formatToken(currentFrame.token)}
            </span>
            <span className="muted">turn {currentFrame.turn_id}</span>
            <span className="muted">n={currentFrame.n_gen}</span>
            <span className="fr-kv-v">V {typeof currentFrame.valence === "number" && Number.isFinite(currentFrame.valence) ? currentFrame.valence.toFixed(2) : "—"}</span>
            <span className="fr-kv-a">A {typeof currentFrame.arousal === "number" && Number.isFinite(currentFrame.arousal) ? currentFrame.arousal.toFixed(2) : "—"}</span>
            <span className="fr-kv-t">T {typeof currentFrame.turbulence === "number" && Number.isFinite(currentFrame.turbulence) ? currentFrame.turbulence.toFixed(2) : "—"}</span>
            <span className="fr-kv-g">gap {typeof currentFrame.suppression_gap === "number" && Number.isFinite(currentFrame.suppression_gap) ? currentFrame.suppression_gap.toFixed(2) : "—"}</span>
            {Object.entries(currentFrame.layer_metrics).map(([k, v]) => (
              <span key={k} className="fr-metric-chip muted">
                {k}={typeof v === "number" && Number.isFinite(v) ? v.toFixed(2) : "—"}
              </span>
            ))}
          </div>

          {currentPins.length > 0 && (
            <div className="fr-insp-pins">
              {currentPins.map((item) => (
                <span key={item.id} className={`fr-pin-badge fr-kind-${item.ev.kind}`}>
                  <strong className="mono">{item.ev.label}</strong>
                  {item.ev.detail && <span className="muted">{item.ev.detail}</span>}
                </span>
              ))}
            </div>
          )}

          {currentLens && (
            <div className="fr-lens-strip" aria-label="Offline lens emergence">
              <span className="fr-lens-badge mono">
                {currentLens.lens_type || "offline_lens"}
                {emergence
                  ? ` · emerges @ ${emergence.layer} (${Math.round(emergence.prob * 100)}%)`
                  : " · top-1 late"}
              </span>
              <div className="fr-lens-layers mono">
                {currentLensLayers.map((layer) => {
                  const top = currentLens.layers[layer]?.[0];
                  if (!top) return null;
                  return (
                    <span key={layer} className="fr-lens-chip">
                      <span className="muted">{layer}</span>
                      <span>{formatToken(top.tok)}</span>
                      <span className="faint">{Math.round(top.p * 100)}%</span>
                    </span>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      )}
    </section>
  );
}
