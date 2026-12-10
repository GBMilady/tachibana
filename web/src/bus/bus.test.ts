import { afterEach, describe, expect, it, vi } from "vitest";
import { OP } from "../gen/ids";
import type { BusEvent } from "../types/events";
import { TOPIC } from "../types/events";
import { call, cancel, clientId, link, nextCallId } from "./client";
import { BusError } from "./errors";
import { dispatch, dispatchGap, listen, listenGap, openStream, parseEvents } from "./events";

function reply(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

afterEach(() => {
  vi.unstubAllGlobals();
  document.head.replaceChildren();
  link.set({ online: true, reason: "" });
});

describe("call", () => {
  it("posts the op, its arguments, a call id of this window and the two headers", async () => {
    const meta = document.createElement("meta");
    meta.setAttribute("name", "tachibana-token");
    meta.setAttribute("content", "the-token");
    document.head.append(meta);
    const sent = vi.fn(async (_url: string, _init: RequestInit) => reply({ ok: true, result: { models: [], root: "r" } }));
    vi.stubGlobal("fetch", sent);

    const result = await call(OP.models, { rescan: true }, { scope: "arena" });
    expect(result).toEqual({ models: [], root: "r" });
    const [url, init] = sent.mock.calls[0]!;
    expect(url).toBe("/api/call");
    expect(init.method).toBe("POST");
    const headers = init.headers as Record<string, string>;
    expect(headers["X-Tachibana-Token"]).toBe("the-token");
    expect(headers["X-Tachibana-Client"]).toBe(clientId);
    expect(headers["Content-Type"]).toBe("application/json");
    const body = JSON.parse(init.body as string) as Record<string, unknown>;
    expect(body.op).toBe(OP.models);
    expect(body.arguments).toEqual({ rescan: true });
    expect(body.scope).toBe("arena");
    expect(String(body.call_id).startsWith(`${clientId}#`)).toBe(true);
  });

  it("makes call ids that never repeat and start with the client id", () => {
    const a = nextCallId();
    const b = nextCallId();
    expect(a).not.toBe(b);
    expect(clientId).toMatch(/^[A-Za-z0-9._-]{1,64}$/);
    expect(a.startsWith(`${clientId}#`)).toBe(true);
  });

  it("rejects with the core's kind, message and assessment", async () => {
    for (const kind of ["bad_args", "resource_refused", "cancelled", "failed"] as const) {
      vi.stubGlobal("fetch", vi.fn(async () => reply({ ok: false, error: { kind, message: `it was ${kind}`, assessment: { needed_bytes: 1 } } })));
      const error = await call(OP.resources, {}).catch((e: unknown) => e);
      expect(error).toBeInstanceOf(BusError);
      expect((error as BusError).kind).toBe(kind);
      expect((error as BusError).message).toBe(`it was ${kind}`);
      expect((error as BusError).assessment).toEqual({ needed_bytes: 1 });
    }
  });

  it("says so when the server refuses the request or is not there", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => reply("no", 403)));
    const refused = (await call(OP.resources, {}).catch((e: unknown) => e)) as BusError;
    expect(refused.kind).toBe("failed");
    expect(refused.status).toBe(403);
    expect(link.get().online).toBe(false);

    vi.stubGlobal("fetch", vi.fn(async () => Promise.reject(new TypeError("network"))));
    const gone = (await call(OP.resources, {}).catch((e: unknown) => e)) as BusError;
    expect(gone.status).toBe(0);
    expect(gone.message).toContain("does not answer");
  });

  it("cancels the call on the server when its signal is aborted", async () => {
    const paths: string[] = [];
    let release: (r: Response) => void = () => undefined;
    vi.stubGlobal("fetch", vi.fn(async (url: string, init: RequestInit) => {
      paths.push(`${url} ${init.body as string}`);
      if (url === "/api/cancel") return reply({ ok: true, cancelled: true });
      return new Promise<Response>((resolve) => (release = resolve));
    }));
    const stop = new AbortController();
    const pending = call(OP.generate, { prompt: "x" }, { signal: stop.signal, callId: "w#1.9" }).catch((e: unknown) => e);
    stop.abort();
    await vi.waitFor(() => expect(paths.some((p) => p.startsWith("/api/cancel"))).toBe(true));
    expect(paths.find((p) => p.startsWith("/api/cancel"))).toContain("w#1.9");
    release(reply({ ok: false, error: { kind: "cancelled", message: "cancelled" } }));
    expect(((await pending) as BusError).kind).toBe("cancelled");
    expect(await cancel("w#1.9")).toBe(true);
  });
});

describe("the event stream", () => {
  const block = (seq: number, kind: string, topic: string, data: unknown) => `id: ${seq}\nevent: ${kind}\ndata: ${JSON.stringify({ topic, at_ms: 5, data })}\n\n`;

  it("reads whole events and keeps what is still coming", () => {
    const text = `: keep\n\n${block(7, "changed", "settings", { keys: ["a"], scope: "session" })}${block(8, "token", "run:r1", { piece: "<b>" })}id: 9\nevent: tok`;
    const { events, rest } = parseEvents(text);
    expect(events.map((e) => [e.seq, e.kind, e.topic])).toEqual([[7, "changed", "settings"], [8, "token", "run:r1"]]);
    expect(events[1]?.data).toEqual({ piece: "<b>" });
    expect(rest).toBe("id: 9\nevent: tok");
  });

  it("hands an event to the listeners of its topic, a family by prefix", () => {
    const got: string[] = [];
    const stops = [listen(TOPIC.run, (e) => got.push(`run ${e.topic}`)), listen(TOPIC.settings, (e) => got.push(`settings ${e.kind}`)), listenGap(() => got.push("gap"))];
    const event = (topic: string, kind: string): BusEvent => ({ seq: 1, topic, kind, at_ms: 0, data: {} });
    dispatch(event("run:r1", "token"));
    dispatch(event("settings", "changed"));
    dispatch(event("settings_other", "changed"));
    dispatchGap();
    stops.forEach((stop) => stop());
    dispatch(event("run:r1", "token"));
    expect(got).toEqual(["run run:r1", "settings changed", "gap"]);
  });

  it("opens with the topics and the headers, and goes on after the last event it saw", async () => {
    const urls: string[] = [];
    const bodies = [block(41, "state", "run:r1", { state: "running" }) + block(42, "gap", "bus", { from: 1, to: 40 }), block(43, "done", "run:r1", {})];
    vi.stubGlobal("fetch", vi.fn(async (url: string, init: RequestInit) => {
      urls.push(url);
      expect((init.headers as Record<string, string>)["X-Tachibana-Client"]).toBe(clientId);
      const text = bodies.shift();
      if (text === undefined) return new Promise<Response>(() => undefined);
      const body = new ReadableStream<Uint8Array>({
        start(c) {
          c.enqueue(new TextEncoder().encode(text));
          c.close();
        },
      });
      return { ok: true, status: 200, body } as unknown as Response;
    }));
    vi.useFakeTimers();
    try {
      const seen: string[] = [];
      const stream = openStream(["run:", "settings"], { onEvent: (e) => seen.push(`${e.seq} ${e.kind}`), onGap: () => seen.push("gap") });
      await vi.waitFor(() => expect(seen).toEqual(["41 state", "gap"]));
      await vi.advanceTimersByTimeAsync(500);
      await vi.waitFor(() => expect(seen).toEqual(["41 state", "gap", "43 done"]));
      stream.close();
      expect(urls[0]).toBe(`/api/events?topics=${encodeURIComponent("run:,settings")}`);
      expect(urls[1]).toBe(`/api/events?topics=${encodeURIComponent("run:,settings")}&after=42`);
    } finally {
      vi.useRealTimers();
    }
  });
});
