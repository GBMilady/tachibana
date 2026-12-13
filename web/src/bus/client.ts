// The bus, from a browser: `call` and `cancel` over `POST /api/call` and `/api/cancel`.
// The only module (with `events.ts`) that talks to the network; the server's
// Content-Security-Policy allows no other host anyway.
//
// Every request carries the session's request token (from the `<meta>` the server writes
// into the page) and this window's client id. A call blocks until the operation returns,
// so a job is called without `wait_ms` and followed on its `job:` topic instead: a browser
// allows about six connections to one host, shared by every window of the page.

import type { OpArgs, OpName } from "../gen/ops";
import { createStore } from "../store/store";
import type { OpResult } from "../types/common";
import { authState, clearAuthenticated } from "./auth";
import { BusError } from "./errors";
import type { ErrorKind } from "./errors";

const CLIENT_KEY = "tachibana.client";

function hex(bytes: number): string {
  const b = new Uint8Array(bytes);
  crypto.getRandomValues(b);
  return Array.from(b, (x) => x.toString(16).padStart(2, "0")).join("");
}

function stored(key: string, make: () => string): string {
  try {
    const kept = sessionStorage.getItem(key);
    if (kept) return kept;
    const made = make();
    sessionStorage.setItem(key, made);
    return made;
  } catch {
    return make();
  }
}

/** This window: kept for the life of the tab, so that a reload finds its runs again. */
export const clientId: string = stored(CLIENT_KEY, () => `w${hex(8)}`);
/** This load of the page: call ids of a reloaded or duplicated tab never repeat. */
const load = hex(3);
let calls = 0;

/** `<client>#<load>.<n>`: a call's own events are on `call:<call id>`. */
export function nextCallId(): string {
  calls += 1;
  return `${clientId}#${load}.${calls}`;
}

/** The request token the server wrote into this page (or returned on login). */
export function requestToken(): string {
  return authState.get().csrfToken || (document.querySelector('meta[name="tachibana-token"]')?.getAttribute("content") ?? "");
}

export function headers(json: boolean): Record<string, string> {
  const h: Record<string, string> = { "X-Tachibana-Token": requestToken(), "X-Tachibana-Client": clientId };
  if (json) h["Content-Type"] = "application/json";
  return h;
}

/** Whether the server answers, and if not, why. */
export const link = createStore<{ online: boolean; reason: string }>({ online: true, reason: "" });

const GONE = "the server does not answer: tachibana web was stopped, or this page lost it";
const ENDED = "this page's session has ended: open the address tachibana web prints";

export function refusal(status: number): string {
  if (status === 403) return ENDED;
  if (status === 503) return "the server has too many connections open: close a window of this page";
  return `the server refused the request (${status})`;
}

async function post(path: string, body: unknown): Promise<unknown> {
  let reply: Response;
  try {
    reply = await fetch(path, { method: "POST", headers: headers(true), body: JSON.stringify(body), cache: "no-store" });
  } catch {
    link.set({ online: false, reason: GONE });
    throw new BusError("failed", GONE, undefined, 0);
  }
  if (!reply.ok) {
    if (reply.status === 401) {
      clearAuthenticated();
      throw new BusError("forbidden", "authentication required — please sign in", undefined, 401);
    }
    if (reply.status === 403) {
      const bodyJson = (await reply.json().catch(() => null)) as { error?: { kind?: string; message?: string } } | null;
      if (bodyJson?.error?.kind === "forbidden") {
        throw new BusError("forbidden", bodyJson.error.message ?? "forbidden", undefined, 403);
      }
      link.set({ online: false, reason: ENDED });
    }
    throw new BusError("failed", refusal(reply.status), undefined, reply.status);
  }
  link.set({ online: true, reason: "" });
  return (await reply.json()) as unknown;
}

export interface CallOptions {
  /** The memory-guard scope the call is made in (`arena`, `lab`); left out: the window's own. */
  scope?: string;
  /** Target cluster node name or `"auto"`; omitted uses `authState.targetNode` (local when empty). */
  node?: string;
  /** Aborting it cancels the call on the server. */
  signal?: AbortSignal;
  /** The call's id, when the caller wants its events (`call:<id>`) or to cancel it by hand. */
  callId?: string;
}

type Reply = { ok: true; result: unknown } | { ok: false; error: { kind: ErrorKind; message: string; assessment?: unknown } };

/** Calls an operation and resolves to its result: exactly the object the op returned. A
    job op resolves to its `job_status` at once. Rejects with a `BusError`. */
export async function call<K extends OpName>(op: K, args: OpArgs[K], options: CallOptions = {}): Promise<OpResult<K>> {
  const callId = options.callId ?? nextCallId();
  const body: Record<string, unknown> = { op, arguments: args, call_id: callId };
  if (options.scope) body.scope = options.scope;
  const targetNode = options.node ?? authState.get().targetNode;
  if (targetNode) body.node = targetNode;
  const onAbort = () => void cancel(callId).catch(() => undefined);
  if (options.signal?.aborted) onAbort();
  options.signal?.addEventListener("abort", onAbort, { once: true });
  try {
    const answer = (await post("/api/call", body)) as Reply;
    if (answer.ok) return answer.result as OpResult<K>;
    throw new BusError(answer.error.kind, answer.error.message, answer.error.assessment);
  } finally {
    options.signal?.removeEventListener("abort", onAbort);
  }
}

/** Cancels a call in flight (a job is cancelled with the op `job_cancel`). True when the
    server had the call. */
export async function cancel(callId: string): Promise<boolean> {
  const answer = (await post("/api/cancel", { call_id: callId })) as { cancelled?: boolean };
  return answer.cancelled === true;
}

/** Stops the server: calls in flight and jobs are cancelled, then it exits. */
export async function quit(): Promise<void> {
  await post("/api/quit", {});
  link.set({ online: false, reason: "the server was stopped: start it again with tachibana web" });
}
