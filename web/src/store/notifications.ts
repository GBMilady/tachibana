// Bounded notification history & live Toast queue fed automatically by `status(...)`.
// Warn and error notices surface as auto-dismissing toasts; all non-empty messages are
// logged in history for the Studio Bar Activity & Approvals Center.

import { createStore, setStatusSink } from "./store";
import type { MessageKind } from "./store";

export interface Notice {
  id: string;
  text: string;
  kind: MessageKind;
  at: number;
}

export interface NotificationState {
  toasts: Notice[];
  history: Notice[];
}

const MAX_HISTORY = 40;
const MAX_TOASTS = 3;
const TOAST_MS = 4800;

let seq = 0;
const timers = new Map<string, ReturnType<typeof setTimeout>>();

export const notifications = createStore<NotificationState>({ toasts: [], history: [] });

export function dismissToast(id: string): void {
  const t = timers.get(id);
  if (t) {
    clearTimeout(t);
    timers.delete(id);
  }
  notifications.set((cur) => ({
    ...cur,
    toasts: cur.toasts.filter((n) => n.id !== id),
  }));
}

export function clearNotificationHistory(): void {
  notifications.set((cur) => ({ ...cur, history: [] }));
}

export function recordStatus(text: string, kind: MessageKind = "", forceToast = false): void {
  const trimmed = text.trim();
  if (!trimmed) return;
  const notice: Notice = {
    id: `n_${++seq}`,
    text: trimmed,
    kind,
    at: Date.now(),
  };
  const showToast = forceToast || kind === "warn" || kind === "error";
  notifications.set((cur) => {
    const history = [notice, ...cur.history].slice(0, MAX_HISTORY);
    if (!showToast) return { ...cur, history };
    // Avoid stacking duplicate identical active toasts
    const dedup = cur.toasts.filter((t) => !(t.text === notice.text && t.kind === notice.kind));
    const toasts = [...dedup, notice].slice(-MAX_TOASTS);
    return { history, toasts };
  });
  if (showToast && typeof setTimeout !== "undefined") {
    const handle = setTimeout(() => dismissToast(notice.id), TOAST_MS);
    timers.set(notice.id, handle);
  }
}

setStatusSink((text, kind) => recordStatus(text, kind));
