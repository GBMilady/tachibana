// The event stream: `GET /api/events`, read with the fetch API (not EventSource, which
// cannot send the token header). One stream per window, with every topic the page needs.
// It reconnects from the last sequence number it saw; when the server says events were
// lost (`gap`), the stores re-read their state with the state operations.

import { GAP, TOPIC } from "../types/events";
import type { BusEvent } from "../types/events";
import { headers, link, refusal } from "./client";

export interface StreamHandlers {
  onEvent(event: BusEvent): void;
  /** Events were lost (the ring was overrun, or the server is another one): re-read state. */
  onGap(): void;
}

/** The complete events of what was read so far, and what is left of an event still coming.
    An event is `id: <seq>`, `event: <kind>`, `data: {topic, at_ms, data}` and a blank line;
    a line that starts with a colon is the server's keep-alive. */
export function parseEvents(buffer: string): { events: BusEvent[]; rest: string } {
  const events: BusEvent[] = [];
  const blocks = buffer.split("\n\n");
  const rest = blocks.pop() ?? "";
  for (const block of blocks) {
    let seq = Number.NaN;
    let kind = "";
    let data = "";
    for (const line of block.split("\n")) {
      if (line.startsWith("id:")) seq = Number(line.slice(3).trim());
      else if (line.startsWith("event:")) kind = line.slice(6).trim();
      else if (line.startsWith("data:")) data += line.slice(5).trim();
    }
    if (!kind || !data || Number.isNaN(seq)) continue;
    try {
      const body = JSON.parse(data) as { topic: string; at_ms: number; data: Record<string, unknown> };
      events.push({ seq, kind, topic: body.topic, at_ms: body.at_ms, data: body.data });
    } catch {
      // a line that is not JSON is not an event
    }
  }
  return { events, rest };
}

const FIRST_WAIT = 400;
const LONGEST_WAIT = 5000;

/** Opens the stream on `topics` (a topic that ends in a colon matches every id under it)
    and keeps it open until `close()`. Events arrive in order, each once. */
export function openStream(topics: string[], handlers: StreamHandlers): { close(): void } {
  const stop = new AbortController();
  let after: number | null = null;
  let wait = FIRST_WAIT;

  const deliver = (event: BusEvent) => {
    after = event.seq;
    if (event.kind === GAP && event.topic === TOPIC.bus) handlers.onGap();
    else handlers.onEvent(event);
  };

  const read = async (): Promise<"again" | "over"> => {
    const query = `topics=${encodeURIComponent(topics.join(","))}${after === null ? "" : `&after=${after}`}`;
    const reply = await fetch(`/api/events?${query}`, { headers: headers(false), cache: "no-store", signal: stop.signal });
    if (!reply.ok || !reply.body) {
      link.set({ online: reply.status !== 403, reason: refusal(reply.status) });
      return reply.status === 403 ? "over" : "again";
    }
    link.set({ online: true, reason: "" });
    wait = FIRST_WAIT;
    const reader = reply.body.getReader();
    const text = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { done, value } = await reader.read();
      if (done) return "again";
      buffer += text.decode(value, { stream: true });
      const parsed = parseEvents(buffer);
      buffer = parsed.rest;
      parsed.events.forEach(deliver);
    }
  };

  void (async () => {
    let reconnected = false;
    while (!stop.signal.aborted) {
      let next: "again" | "over" = "again";
      try {
        // a stream opened again without a sequence number missed what happened meanwhile
        if (reconnected && after === null) handlers.onGap();
        next = await read();
      } catch {
        if (stop.signal.aborted) return;
        link.set({ online: false, reason: "the server does not answer: tachibana web was stopped, or this page lost it" });
      }
      if (next === "over" || stop.signal.aborted) return;
      reconnected = true;
      await new Promise((r) => setTimeout(r, wait));
      wait = Math.min(LONGEST_WAIT, wait * 2);
    }
  })();

  return { close: () => stop.abort() };
}

// ---- one stream for the window, and who listens to it ---------------------------------------

type Listener = (event: BusEvent) => void;
const listeners = new Map<string, Set<Listener>>();
const gapListeners = new Set<() => void>();

/** Hears every event on a topic (`resources`) or under a family (`run:`). Returns the way
    to stop listening. The topic must be one of those the window's stream was opened on. */
export function listen(topic: string, listener: Listener): () => void {
  let set = listeners.get(topic);
  if (!set) listeners.set(topic, (set = new Set()));
  set.add(listener);
  return () => void set.delete(listener);
}

/** Hears that events were lost: the listener re-reads its state from the core. */
export function listenGap(listener: () => void): () => void {
  gapListeners.add(listener);
  return () => void gapListeners.delete(listener);
}

/** Hands an event to its listeners (the stream does; a test may). */
export function dispatch(event: BusEvent): void {
  for (const [topic, set] of listeners) {
    const hit = topic.endsWith(":") ? event.topic.startsWith(topic) : event.topic === topic;
    if (hit) for (const listener of [...set]) listener(event);
  }
}

export function dispatchGap(): void {
  for (const listener of [...gapListeners]) listener();
}

/** Opens the window's one stream on every topic the page reads. */
export function startStream(topics: string[]): { close(): void } {
  return openStream(topics, { onEvent: dispatch, onGap: dispatchGap });
}
