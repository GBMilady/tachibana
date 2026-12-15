// What the page reads of the chat operations (`chat_open`, `chat_send`, `chat_state`,
// `chat_edit`, `chat_flag`). Written by hand and held against the recorded answers in
// `chat.check.ts`. Figures that measure time are optional: the recordings are scrubbed of
// them.

import type { Envelope } from "./common";
import type { FlagReceipt, Variant } from "./run";

/** A conversation's own values of the Chat settings. */
export interface ChatConfig {
  ctx_cap: number;
  kv_mode: string;
  history: string | number;
  reply_cap: number;
  /** What a reply can be at most, when the context leaves less than the cap. */
  reply_budget: number;
  stop: string;
  card: string;
  episodes: boolean;
  heuristics: boolean;
  exec_tags: boolean;
  sim_tools: boolean;
  auto_episode: boolean;
  prefill: string;
  system: string;
}

export interface TurnStats {
  ctx_used: number;
  ctx_cap: number;
  prompt_tokens: number;
  reused: number;
  fed: number;
  generated: number;
  shifts: number;
  gen_tps?: number;
  seed: number;
  turns_in_context: number;
  turns_dropped: number;
  card_dropped: boolean;
  tags: number;
  role_tokens: number;
  mood_first: boolean;
  mean_logprob: number;
  mean_entropy: number;
}

/** One turn: what the user said and what came back, as shown and as generated. */
export interface ChatTurn {
  /** Counted from 1 (the answer of `chat_send`); the place in `transcript` counts from 0. */
  index: number;
  user: string;
  visible: string;
  raw: string;
  mood: string | null;
  card: string;
  /** Why the reply ended; `null` while it is being generated. */
  stop: string | null;
  scripted: boolean;
  stats: TurnStats;
  events: string[];
  /** A turn the composer refused says why here, in place of a reply. */
  notice?: string;
  n64_est?: { ttft_s?: number; reply_s?: number };
}

export interface ChatOpen extends Envelope {
  session_id: string;
  model_id: string;
  variant: Variant;
  config: ChatConfig;
  seq_len: number;
  beyond_seq_len: boolean;
}

export interface MemoryEntry {
  index: number;
  kind: string;
  key: string;
  text: string;
  importance: number;
  valence: number;
  pinned: boolean;
  model: boolean;
  locked: boolean;
}

export interface Episode {
  turn_id: number;
  boot: number;
  valence: number;
  model_emitted: boolean;
  summary: string;
}

/** What the State panel shows beyond the state itself (`include: ["panel"]`). */
export interface Panel {
  tier_score: number;
  mood_index: number;
  moods_total: number;
  /** The card the next turn would carry for the draft. */
  card: string;
  /** `null` before the first turn. */
  ctx?: { used: number; cap: number; filled: number } | null;
  last_turn?: {
    turn: number;
    prompt_tokens: number;
    reused: number;
    fed: number;
    generated: number;
    shifts: number;
    turns_in_context: number;
    turns_dropped: number;
    card_dropped: boolean;
    scripted: boolean;
    open: boolean;
    mean_logprob?: number;
    mean_entropy?: number;
    folded?: { sinks: number; kept_tail: number; cut: number };
    n64_est?: { ttft_s?: number; reply_s?: number };
  } | null;
  n64_kv_bytes_now?: number | null;
  n64_kv_bytes_at_cap?: number | null;
  reserved_bytes: number;
  n64_tps: number | null;
  pace: boolean;
  last_seed?: number | null;
  role_tokens: number;
  caps: { memory: number; episodes: number };
  specials: { id: number; text: string; emitted: number; in_last_prompt: number }[];
  /** The turns the latest prompt held (places in `transcript`). */
  window: number[];
  flags: { turn: number; label: string }[];
  /** A reply that "Send as assistant" replaced and that can still be recorded as a pair. */
  replaced?: { turn: number };
  /** The reply in flight: its call (what Stop cancels), its priming, what is queued. */
  reply?: { turn: number; seed: number; call_id: string; pace: boolean; prime?: { done: number; total: number; reused: number } | null; queued: number; mac_tps?: number };
}

export interface ChatState extends Envelope {
  session_id: string;
  model_id: string;
  variant: Variant;
  temperature: number;
  top_p: number;
  /** The same seed every turn, or `null`: one drawn per turn. */
  seed: number | null;
  config: ChatConfig;
  seq_len: number;
  beyond_seq_len: boolean;
  user_name: string;
  user_nick: string;
  bond: { tier: string; affinity: number; trust: number; playfulness: number; wired_sync: number };
  mood: string;
  boot: number;
  memory: MemoryEntry[];
  episodes: Episode[];
  tools: { key: string; value: string }[];
  tools_note: string;
  next_card: string;
  turns: number;
  transcript_tokens: number;
  mood_first_rate: number | null;
  transcript?: ChatTurn[];
  panel?: Panel;
  last_prompt?: { ids: number[]; text: string };
  log?: string[];
}

/** `chat_edit`: the state after the edit, and what the edit itself answers. */
export interface ChatEdit extends ChatState {
  /** `undo`: the message of the turn that was taken back. */
  undone?: { user: string };
  /** `script_reply`: the turn whose reply was replaced. */
  replaced?: { turn: number };
  /** `regenerate` and `script_reply`: the turn they made. */
  turn?: ChatTurn;
}

export interface ChatFlagResult extends Envelope {
  flag_ids?: string[];
  report: FlagReceipt;
}

declare module "./common" {
  interface OpResults {
    chat_open: ChatOpen;
    chat_send: ChatTurn & Envelope;
    chat_state: ChatState;
    chat_edit: ChatEdit;
    chat_flag: ChatFlagResult;
    flags_export: Envelope & { report?: unknown };
  }
}
