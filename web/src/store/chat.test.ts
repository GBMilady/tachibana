import { beforeEach, describe, expect, it, vi } from "vitest";
import { call, cancel } from "../bus/client";
import type * as Client from "../bus/client";
import { BusError } from "../bus/errors";
import { fakeServer } from "../bus/fake";
import type { FakeServer } from "../bus/fake";
import chatJson from "../fixtures/chat.json";
import { OP } from "../gen/ids";
import type { ChatOpen, ChatState, ChatTurn } from "../types/chat";
import type { BusEvent } from "../types/events";
import { applyChatEvent, chat, chatEvent, edit, message, NO_CHAT, openChat, reload, resetChat, send, setMessage, shownTurns, stopReply } from "./chat";
import type { ChatMirror } from "./chat";

vi.mock("../bus/client", async (original) => ({ ...(await original<typeof Client>()), call: vi.fn(), cancel: vi.fn(async () => true) }));

const fixture = chatJson as unknown as { open: ChatOpen; send: ChatTurn; state: ChatState; events: Omit<BusEvent, "seq" | "at_ms">[] };
const id = fixture.open.session_id;

let seq = 0;
function delivered(e: Omit<BusEvent, "seq" | "at_ms">): BusEvent {
  seq += 1;
  return { ...structuredClone(e), seq, at_ms: seq } as BusEvent;
}

/** The state before the recorded turn: an open conversation with nothing said. */
function before(): ChatState {
  const s = structuredClone(fixture.state);
  return { ...s, turns: 0, transcript: [], episodes: [], panel: s.panel ? { ...s.panel, last_turn: null, ctx: null, flags: [], window: [] } : undefined };
}

/** The state while the recorded reply is being written. */
function during(shown: string): ChatState {
  const s = structuredClone(fixture.state);
  const turn = { ...(s.transcript?.[0] as ChatTurn), stop: null, raw: shown, visible: shown };
  return { ...s, transcript: [turn], panel: s.panel ? { ...s.panel, reply: { turn: 0, seed: 4, call_id: "w1#a.7", pace: false, prime: null, queued: 0 } } : undefined };
}

let server: FakeServer;
let state: ChatState;

beforeEach(() => {
  server = fakeServer();
  vi.mocked(call).mockImplementation(server.answer as never);
  vi.mocked(cancel).mockClear();
  sessionStorage.clear();
  resetChat();
  state = before();
  server.more[OP.chat_open] = () => fixture.open;
  server.more[OP.chat_state] = () => state;
  server.more[OP.chat_send] = () => fixture.send;
  server.more[OP.chat_edit] = () => state;
});

const open = () => openChat(() => ({ model: "tiny-dense" }));
const quiet = () => vi.waitFor(() => expect(server.calls.filter((c) => c.op === OP.chat_state).length).toBeGreaterThan(0));

describe("the chat's mirror", () => {
  it("opens a conversation, keeps its id, and reads the panel and the transcript", async () => {
    expect(await open()).toBe(true);
    expect(chat.get()).toMatchObject({ sessionId: id, phase: "ready", running: false });
    expect(sessionStorage.getItem("tachibana.chat.session")).toBe(id);
    expect(server.calls.find((c) => c.op === OP.chat_state)?.arguments).toEqual({ session_id: id, include: ["panel", "transcript"], draft: "" });
    // a second opening finds it
    expect(await open()).toBe(true);
    expect(server.calls.filter((c) => c.op === OP.chat_open).length).toBe(1);
  });

  it("fed the recorded stream of a turn ends in the turn the state shows", async () => {
    await open();
    const sending = send("hello", false);
    expect(chat.get()).toMatchObject({ sending: "hello", running: true });
    const events = fixture.events.map(delivered);
    const end = events.findIndex((e) => e.kind === "done");
    state = during("");
    for (const e of events.slice(0, end)) chatEvent(e);
    // while it is written: the reply is the sum of what the events carried
    const live = chat.get();
    expect(live.running).toBe(true);
    expect(live.reply?.tokens).toBe(32);
    expect(live.reply?.visible).toBe(fixture.send.visible);
    expect(live.reply?.raw).toBe(fixture.send.raw);
    expect(shownTurns(live).at(-1)).toMatchObject({ user: "hello", visible: fixture.send.visible, open: true });

    state = structuredClone(fixture.state);
    chatEvent(events[end] as BusEvent);
    expect(chat.get().running).toBe(false);
    await sending;
    await vi.waitFor(() => expect(chat.get().reply).toBeNull());
    const done = chat.get();
    expect(done.state?.transcript).toEqual(fixture.state.transcript);
    expect(shownTurns(done)).toEqual([{ turn: fixture.state.transcript?.[0], user: "hello", raw: fixture.send.raw, visible: fixture.send.visible, mood: "", open: false, place: 0 }]);
    expect(server.calls.find((c) => c.op === OP.chat_send)?.arguments).toEqual({ session_id: id, user: "hello", pace: false });
  });

  it("sums what the events carry: the prefill, each piece, the mood, what closing the turn added", () => {
    const event = (kind: string, data: Record<string, unknown>): BusEvent => ({ seq: 1, at_ms: 1, topic: `chat:${id}`, kind, data });
    let m: ChatMirror = { ...NO_CHAT, sessionId: id, phase: "ready" };
    const step = (kind: string, data: Record<string, unknown>) => {
      const r = applyChatEvent(m, event(kind, data));
      m = r.next;
      return r.reread;
    };
    expect(step("changed", { what: "turn", turn: 2, open: true, raw: "<mood:", visible: "" })).toBe(true);
    expect(m).toMatchObject({ running: true, reply: { turn: 2, raw: "<mood:", visible: "", whole: true } });
    step("prime", { done: 4, total: 9, reused: 3 });
    expect(m.reply?.prime).toEqual({ done: 4, total: 9, reused: 3 });
    step("primed", { reused: 3, fed: 6 });
    step("token", { index: 0, id: 5, piece: "smile>", special: true, logprob: -1, entropy: 1, rank: 0, mac_tps: 700 });
    // the tag ran when its last token was shown: the mood, and the state changed
    expect(step("text", { index: 0, visible: "", tags: 1, mood: "smile", changed: ["mood"] })).toBe(true);
    step("token", { index: 1, id: 6, piece: "hi", special: false, logprob: -1, entropy: 1, rank: 0 });
    expect(step("text", { index: 1, visible: "hi", tags: 0 })).toBe(false);
    // a late copy changes nothing
    step("token", { index: 0, id: 5, piece: "smile>", special: true, logprob: -1, entropy: 1, rank: 0 });
    expect(m.reply).toMatchObject({ raw: "<mood:smile>hi", visible: "hi", mood: "smile", tokens: 2, prime: null, macTps: 700 });
    expect(step("done", { turn: 2, stop: "end of turn", generated: 2, ctx_used: 20, raw: "!", visible: "!" })).toBe(true);
    expect(m).toMatchObject({ running: false, reply: { raw: "<mood:smile>hi!", visible: "hi!" } });
    // an edit by anybody: the state is read again, the mirror is as it was
    const edited = applyChatEvent(m, event("changed", { what: "set_name" }));
    expect(edited).toEqual({ next: m, reread: true });
  });

  it("reads a reply it met half-way from the state, and stops it by the call the state names", async () => {
    sessionStorage.setItem("tachibana.chat.session", id);
    state = during("so far");
    expect(await open()).toBe(true);
    // a reloaded page: no `chat_open`, the reply in flight is the state's
    expect(server.calls.some((c) => c.op === OP.chat_open)).toBe(false);
    expect(chat.get()).toMatchObject({ running: true, reply: { whole: false, visible: "so far" } });
    // a token of it is not summed onto what the state said: the state is read again
    state = during("so far, and more");
    chatEvent(delivered({ topic: `chat:${id}`, kind: "token", data: { index: 9, id: 1, piece: "x", special: false, logprob: -1, entropy: 1, rank: 0 } }));
    await vi.waitFor(() => expect(chat.get().reply?.visible).toBe("so far, and more"));
    await stopReply();
    expect(vi.mocked(cancel)).toHaveBeenCalledWith("w1#a.7");
  });

  it("stops its own send by its own call, before the state has named it", async () => {
    await open();
    let answer: (turn: ChatTurn) => void = () => undefined;
    server.more[OP.chat_send] = () => new Promise<ChatTurn>((resolve) => (answer = resolve));
    const sending = send("hello", true);
    await stopReply();
    expect(vi.mocked(cancel)).toHaveBeenCalledTimes(1);
    expect(String(vi.mocked(cancel).mock.calls[0]?.[0])).toMatch(/#/);
    answer({ ...fixture.send, stop: "stopped" });
    expect((await sending)?.stop).toBe("stopped");
  });

  it("gives a refused send back to the view, with nothing left as sent", async () => {
    await open();
    server.more[OP.chat_send] = () => {
      throw new BusError("resource_refused", "no room for the KV cache", { needed_bytes: 5 });
    };
    await expect(send("hello", false)).rejects.toMatchObject({ kind: "resource_refused" });
    expect(chat.get()).toMatchObject({ sending: "", running: false });
  });

  it("reads the state again after an edit, after a gap, and with the draft for its card", async () => {
    await open();
    const reads = () => server.calls.filter((c) => c.op === OP.chat_state);
    const had = reads().length;
    await edit("set_name", { name: "Alice" });
    expect(server.calls.find((c) => c.op === OP.chat_edit)?.arguments).toEqual({ session_id: id, op: "set_name", args: { name: "Alice" } });
    await vi.waitFor(() => expect(reads().length).toBe(had + 1));
    setMessage("my name is Alice");
    await reload();
    expect(reads().at(-1)?.arguments.draft).toBe("my name is Alice");
    expect(message.get()).toBe("my name is Alice");
    // an event of another conversation is not this one's
    const count = reads().length;
    chatEvent(delivered({ topic: "chat:chat-of-another-window", kind: "changed", data: { what: "turn" } }));
    await quiet();
    expect(reads().length).toBe(count);
  });

  it("starts over when the conversation it kept is gone", async () => {
    sessionStorage.setItem("tachibana.chat.session", "chat-gone");
    let first = true;
    server.more[OP.chat_state] = (args) => {
      if (args.session_id === "chat-gone" && first) {
        first = false;
        throw new BusError("failed", "no such chat session");
      }
      return state;
    };
    expect(await open()).toBe(true);
    expect(chat.get().sessionId).toBe(id);
    expect(server.calls.filter((c) => c.op === OP.chat_open).length).toBe(1);
  });
});
