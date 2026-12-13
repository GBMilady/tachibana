// The events of the bus as the page's one stream carries them, and their data per topic.
// Events are deltas; the state operations (`run_state`, `chat_state`, `job_status`,
// `settings_get`, `resources`) are the truth, and a slice re-reads them after a gap.

import type { JobState } from "./common";

/** One event of the stream (`GET /api/events`). */
export interface BusEvent<D = Record<string, unknown>> {
  /** Grows by one per event of the server's bus; the stream resumes after it. */
  seq: number;
  topic: string;
  kind: string;
  at_ms: number;
  data: D;
}

/** The topics. One that ends in a colon is followed by an id and matches by prefix. */
export const TOPIC = {
  /** A call's own events: `call:<call id>`; a window's call ids start with its client id. */
  call: "call:",
  run: "run:",
  chat: "chat:",
  job: "job:",
  workflow: "workflow:",
  resources: "resources",
  settings: "settings",
  models: "models",
  /** The stream itself: a reader that fell behind gets one `gap` here. */
  bus: "bus",
} as const;

/** The kind of the event that says events were lost: re-read state. */
export const GAP = "gap";

export interface GapData { from: number; to: number }

// ---- settings, resources, models ---------------------------------------------------------

export interface SettingsChanged { keys: string[]; scope: "session" | "saved" }
export interface ResourcesChanged { reserved_bytes: number; available_bytes: number | null; effective_policy: string; effective_scope: string }
export interface ResourcesWarning { message: string; assessment?: unknown }
export interface ModelsRescanned { count: number }

// ---- jobs and calls ----------------------------------------------------------------------

export interface JobStateEvent { state: JobState; waiting_on?: string; error?: string }
export interface Progress { done: number; total: number; label: string }
export interface JobPartial { index: number; item: Record<string, unknown> }
export interface Loading { model_id: string }
export interface CallStarted { op: string }
export interface CallFinished { ok: boolean; error?: string }

// ---- runs (topic `run:<run_id>`) -----------------------------------------------------------

export interface PieceOfPrefix { text: string; special: boolean }
export interface RunPrimed { side: number; prompt_tokens: number; dropped: number; seconds?: number; prefix: PieceOfPrefix[] }
export interface TokenData { index: number; id: number; piece: string; special: boolean; logprob: number; entropy: number; rank: number; gen_seconds?: number; mac_tps?: number }
export interface RunToken extends TokenData { side: number }
export interface RunMarker { side: number; text: string; variant?: unknown }
export interface RunDone { side: number; reason: string; generated: number; gen_seconds?: number }
export interface RunStateEvent { state: "running" | "finished" | "stopped" | "failed"; error?: string }
export interface RunFlag { side?: number; label?: string; winner?: number; flag_ids: string[] }

// ---- chat (topic `chat:<session_id>`) ------------------------------------------------------

export interface ChatPrime { done: number; total: number; reused: number }
export interface ChatPrimed { reused: number; fed: number; seconds?: number }
/** Right behind each `token`: what showing it did to the visible reply. */
export interface ChatText { index: number; visible: string; tags?: unknown; mood?: string; changed?: unknown }
export interface ChatShift { shifts: number }
export interface ChatDone { stop: string; generated: number; ctx_used: number; gen_seconds?: number; turn?: number; shifts?: number; visible?: string; raw?: string }
/** An edit, a flag, a new turn: another window re-reads `chat_state`. */
export interface ChatChanged { what: string; turn?: number; open?: boolean; raw?: string; visible?: string }

/** Whether an event is on a topic (`resources`) or under a family of topics (`run:`). */
export function onTopic(event: BusEvent, topic: string): boolean {
  return topic.endsWith(":") ? event.topic.startsWith(topic) : event.topic === topic;
}

/** The id a topic of a family ends in: `run:run-1-ab12` is `run-1-ab12`. */
export function topicId(topic: string): string {
  return topic.slice(topic.indexOf(":") + 1);
}
