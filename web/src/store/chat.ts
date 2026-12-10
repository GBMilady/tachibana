// The chat as the page mirrors it: the conversation the core holds (`chat_state` with its
// panel and transcript) and, while a reply is being written, the events of its topic
// (`chat:<session_id>`). Nothing is figured out here. The visible reply is the sum of what
// `text` events carry (only the core can strip and run tags), the State panel's rows are
// the `panel` block, and whether a reply is in flight is what the stream and the state
// say: the reply may have been started by a call this slice never saw (an entry of the
// action table, another window).
//
// On load the slice reads the conversation it kept the id of; after a gap, after every
// `changed` and when a reply ends it reads it again. One read at a time, and once more
// after.

import { call, cancel, nextCallId } from "../bus/client";
import { isBusError } from "../bus/errors";
import { listen, listenGap } from "../bus/events";
import { OP } from "../gen/ids";
import type { OpArgs } from "../gen/ops";
import type { ChatEdit, ChatOpen, ChatState, ChatTurn } from "../types/chat";
import { TOPIC, topicId } from "../types/events";
import type { BusEvent, ChatChanged, ChatDone, ChatPrime, ChatText, TokenData } from "../types/events";
import { createStore } from "./store";

/** The reply in flight, as the events build it. */
export interface OpenReply {
  /** Its place in the transcript. */
  turn: number;
  raw: string;
  visible: string;
  /** The `[mood]` the reply opened with, once its tag ran. */
  mood: string;
  /** Tokens shown. */
  tokens: number;
  prime: ChatPrime | null;
  macTps: number | null;
  /** The slice saw the reply begin, so the sum of the events is the whole of it. A reply
      met half-way (a reloaded page) is read from the state instead. */
  whole: boolean;
}

export interface ChatMirror {
  /** The conversation's id; empty when none is open. */
  sessionId: string;
  /** `opening`: `chat_open` has not answered; `failed`: it did not open, `error` says why. */
  phase: "none" | "opening" | "ready" | "failed";
  state: ChatState | null;
  /** The message of a send that has not shown up in the state yet. */
  sending: string;
  reply: OpenReply | null;
  /** A reply is being written (the run button reads Stop). */
  running: boolean;
  error: string;
}

export const NO_CHAT: ChatMirror = { sessionId: "", phase: "none", state: null, sending: "", reply: null, running: false, error: "" };

export const chat = createStore<ChatMirror>(NO_CHAT);

const SESSION_KEY = "tachibana.chat.session";
const DRAFT_KEY = "tachibana.draft.message";

function keep(key: string, value: string): void {
  try {
    if (value) sessionStorage.setItem(key, value);
    else sessionStorage.removeItem(key);
  } catch {
    // a browser without storage opens a new conversation after a reload
  }
}

function kept(key: string): string {
  try {
    return sessionStorage.getItem(key) ?? "";
  } catch {
    return "";
  }
}

/** The message being written: the State panel's card is the one the next turn would carry
    for it, so the state is read with it. */
export const message = createStore<string>(kept(DRAFT_KEY));

export function setMessage(text: string): void {
  keep(DRAFT_KEY, text);
  message.set(text);
}

/** What is read with the state besides the panel and the transcript (the log, while its
    section is open). */
const include = { log: false };

export function includeLog(on: boolean): void {
  if (include.log === on) return;
  include.log = on;
  if (on) void reload();
}

// ---- events -------------------------------------------------------------------------------------

/** What an event of the conversation does to the mirror. `reread`: the state has to be
    read again (an edit, a turn that began or ended, a tag that changed the state). */
export function applyChatEvent(m: ChatMirror, event: BusEvent): { next: ChatMirror; reread: boolean } {
  const same = { next: m, reread: false };
  switch (event.kind) {
    case "changed": {
      const d = event.data as unknown as ChatChanged;
      if (d.what === "turn" && d.open === true) {
        const reply: OpenReply = { turn: d.turn ?? 0, raw: d.raw ?? "", visible: d.visible ?? "", mood: "", tokens: 0, prime: null, macTps: null, whole: true };
        return { next: { ...m, running: true, reply }, reread: true };
      }
      return { next: m, reread: true };
    }
    case "prime": {
      if (!m.reply) return same;
      return { next: { ...m, reply: { ...m.reply, prime: event.data as unknown as ChatPrime } }, reread: false };
    }
    case "primed":
      return m.reply?.prime ? { next: { ...m, reply: { ...m.reply, prime: null } }, reread: false } : same;
    case "token": {
      const d = event.data as unknown as TokenData;
      const r = m.reply;
      // a reply met half-way is not summed: the state says what it holds
      if (!r) return { next: { ...m, running: true }, reread: true };
      if (!r.whole) return { next: m, reread: true };
      if (d.index < r.tokens) return same;
      return { next: { ...m, reply: { ...r, raw: r.raw + d.piece, tokens: d.index + 1, prime: null, macTps: typeof d.mac_tps === "number" ? d.mac_tps : r.macTps } }, reread: false };
    }
    case "text": {
      const d = event.data as unknown as ChatText;
      const r = m.reply;
      if (!r?.whole) return same;
      // (a `text` follows its `token`: one that the reply already holds is a late copy)
      if (d.index + 1 < r.tokens) return same;
      return { next: { ...m, reply: { ...r, visible: r.visible + (d.visible ?? ""), mood: typeof d.mood === "string" ? d.mood : r.mood } }, reread: d.changed !== undefined && d.changed !== null && d.changed !== false };
    }
    case "done": {
      const d = event.data as unknown as ChatDone;
      const r = m.reply;
      // what closing the turn added: a tag left open is shown as text, the tail of a split character
      const closed = r?.whole ? { ...r, raw: r.raw + (d.raw ?? ""), visible: r.visible + (d.visible ?? ""), prime: null } : r;
      return { next: { ...m, running: false, reply: closed }, reread: true };
    }
    default:
      return same;
  }
}

/** Grows whenever a reply begins or ends (and when a message is sent): a read of the state
    that was under way meanwhile is too old to say whether a reply is in flight. */
let turnSeq = 0;

function onEvent(event: BusEvent): void {
  const m = chat.get();
  if (!m.sessionId || topicId(event.topic) !== m.sessionId) return;
  const { next, reread } = applyChatEvent(m, event);
  if (next.running !== m.running || next.reply?.turn !== m.reply?.turn) turnSeq += 1;
  if (next !== m) chat.set(next);
  if (reread) void reload();
}

// ---- reading the state ----------------------------------------------------------------------------

let reading: Promise<void> | null = null;
let readAgain = false;

/** What the state says of the reply in flight, brought into the mirror. */
function withState(m: ChatMirror, state: ChatState): ChatMirror {
  const live = state.panel?.reply;
  const turns = state.transcript ?? [];
  if (!live) {
    // no reply is in flight: what the events built is in the transcript now
    return { ...m, state, running: false, reply: null, sending: "" };
  }
  const at = turns[live.turn];
  const whole = m.reply?.whole === true && m.reply.turn === live.turn;
  const reply: OpenReply = whole && m.reply ? m.reply : { turn: live.turn, raw: at?.raw ?? "", visible: at?.visible ?? "", mood: at?.mood ?? "", tokens: 0, prime: live.prime ?? null, macTps: live.mac_tps ?? null, whole: false };
  return { ...m, state, running: true, reply, sending: "" };
}

/** Reads the conversation again (`chat_state` with the panel, the transcript and the card
    for the draft). */
export function reload(): Promise<void> {
  if (reading) {
    readAgain = true;
    return reading;
  }
  const id = chat.get().sessionId;
  if (!id) return Promise.resolve();
  const at = turnSeq;
  reading = call(OP.chat_state, { session_id: id, include: include.log ? ["panel", "transcript", "log"] : ["panel", "transcript"], draft: message.get() })
    .then((state) => {
      const m = chat.get();
      if (m.sessionId !== id || typeof state.session_id !== "string") return;
      // a reply began or ended while this was read: the read after it says which
      if (at !== turnSeq) {
        readAgain = true;
        chat.set({ ...m, state });
      } else chat.set(withState(m, state));
    })
    .catch((e: unknown) => {
      // the conversation is gone: the server is another one, or this window was away too long
      if (chat.get().sessionId !== id || !isBusError(e) || e.status !== null) return;
      keep(SESSION_KEY, "");
      chat.set({ ...NO_CHAT, phase: "failed", error: e.message });
    })
    .finally(() => {
      reading = null;
      if (readAgain) {
        readAgain = false;
        void reload();
      }
    });
  return reading;
}

// ---- the conversation ------------------------------------------------------------------------------

let opening: Promise<boolean> | null = null;

/** Opens a conversation, or finds the one this window kept. True when one is open. A
    refusal of the memory guard is rejected to the caller with its numbers. */
export function openChat(args: () => OpArgs["chat_open"] | null, force = false): Promise<boolean> {
  const m = chat.get();
  if (m.sessionId) return Promise.resolve(true);
  if (opening) return opening;
  const run = async (): Promise<boolean> => {
    const before = kept(SESSION_KEY);
    if (before) {
      // a reloaded page: the conversation it had
      chat.set({ ...NO_CHAT, sessionId: before, phase: "ready" });
      await reload();
      if (chat.get().sessionId === before && chat.get().state) return true;
      keep(SESSION_KEY, "");
    }
    const open = args();
    if (!open) {
      chat.set({ ...NO_CHAT, phase: "failed", error: "there is no model to talk to" });
      return false;
    }
    chat.set({ ...NO_CHAT, phase: "opening" });
    try {
      const opened: ChatOpen = await call(OP.chat_open, force ? { ...open, mem_guard: "off" } : open);
      if (typeof opened.session_id !== "string") {
        chat.set({ ...NO_CHAT, phase: "failed", error: "the server opened no conversation" });
        return false;
      }
      keep(SESSION_KEY, opened.session_id);
      chat.set({ ...NO_CHAT, sessionId: opened.session_id, phase: "ready" });
      await reload();
      return true;
    } catch (e) {
      chat.set({ ...NO_CHAT, phase: "failed", error: e instanceof Error ? e.message : String(e) });
      throw e;
    }
  };
  opening = run().finally(() => {
    opening = null;
  });
  return opening;
}

let sendCall = "";

/** Sends a message: the reply is written by the events while the call waits. Resolves to
    the turn when the reply has been shown (or was stopped); rejects with the `BusError`. */
export async function send(user: string, pace: boolean, force = false): Promise<ChatTurn | null> {
  const id = chat.get().sessionId;
  if (!id) return null;
  const callId = nextCallId();
  sendCall = callId;
  turnSeq += 1;
  chat.set({ ...chat.get(), sending: user, running: true });
  try {
    return await call(OP.chat_send, { session_id: id, user, pace, ...(force ? { mem_guard: "off" as const } : {}) }, { callId });
  } catch (e) {
    const m = chat.get();
    turnSeq += 1;
    if (m.sessionId === id) chat.set({ ...m, sending: "", running: !!m.state?.panel?.reply });
    throw e;
  } finally {
    if (sendCall === callId) sendCall = "";
    void reload();
  }
}

/** Stops the reply in flight: the cancel of its call. The call may be this slice's own
    send, or one the state names (a regenerate of the action table, another window's). */
export async function stopReply(): Promise<boolean> {
  const callId = sendCall || chat.get().state?.panel?.reply?.call_id || "";
  if (!callId) {
    // the reply began a moment ago and the state has not named its call yet
    await reload();
    const named = chat.get().state?.panel?.reply?.call_id;
    return named ? cancel(named).catch(() => false) : false;
  }
  return cancel(callId).catch(() => false);
}

/** One edit of the conversation (`chat_edit`); the state is read again after it. */
export async function edit(op: OpArgs["chat_edit"]["op"], args?: OpArgs["chat_edit"]["args"], force = false): Promise<ChatEdit | null> {
  const id = chat.get().sessionId;
  if (!id) return null;
  try {
    return await call(OP.chat_edit, { session_id: id, op, ...(args ? { args } : {}), ...(force ? { mem_guard: "off" as const } : {}) });
  } finally {
    void reload();
  }
}

/** Starts listening to the stream; returns the way to stop. */
export function followChat(): () => void {
  const stops = [listen(TOPIC.chat, onEvent), listenGap(() => void reload())];
  return () => stops.forEach((stop) => stop());
}

/** One event of the stream (a test hands the slice a recording). */
export function chatEvent(event: BusEvent): void {
  onEvent(event);
}

/** Back to no conversation, nothing kept (tests). */
export function resetChat(): void {
  keep(SESSION_KEY, "");
  keep(DRAFT_KEY, "");
  message.set("");
  include.log = false;
  sendCall = "";
  turnSeq = 0;
  opening = null;
  chat.set(NO_CHAT);
}

/** The turns the transcript shows: the state's, with the reply in flight as the events
    have it so far, and a message that was sent a moment ago and is not in the state yet. */
export interface ShownTurn {
  /** The turn as the state has it; none for one that is not in the state yet. */
  turn: ChatTurn | null;
  user: string;
  raw: string;
  visible: string;
  mood: string;
  /** Its reply is being written. */
  open: boolean;
  /** Its place in the transcript. */
  place: number;
}

export function shownTurns(m: ChatMirror): ShownTurn[] {
  const turns = m.state?.transcript ?? [];
  const out = turns.map((t, i): ShownTurn => {
    const live = m.reply && m.reply.turn === i && (m.running || t.stop === null) ? m.reply : null;
    return live
      ? { turn: t, user: t.user, raw: live.raw, visible: live.visible, mood: live.mood || (t.mood ?? ""), open: m.running, place: i }
      : { turn: t, user: t.user, raw: t.raw, visible: t.visible, mood: t.mood ?? "", open: t.stop === null && m.running, place: i };
  });
  if (m.reply && m.reply.turn >= turns.length) out.push({ turn: null, user: m.sending, raw: m.reply.raw, visible: m.reply.visible, mood: m.reply.mood, open: true, place: m.reply.turn });
  else if (m.sending && !m.reply) out.push({ turn: null, user: m.sending, raw: "", visible: "", mood: "", open: true, place: turns.length });
  return out;
}
