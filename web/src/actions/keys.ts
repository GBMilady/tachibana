// Keys. A key of the action table is text (`q`, `Q`, `Ctrl-R`, `Shift-Tab`, `F5`, `Left`);
// this file turns a keyboard event into that text and finds the row it means. Nothing is
// bound here: which key does what is the table's `keys`, `back` and `web`.
//
// The rule of the design: the page takes every key of the table that the browser hands
// over, and leaves the browser its own. Anything with Command or the Windows key, F11 and
// F12 are never touched; on Windows and Linux neither are the five chords the browser
// keeps, which is why the table gives them a twin (`web.other`). Tab is the browser's too:
// the panes are its tab stops.

import { LOCAL } from "../gen/ids";
import type { ViewId } from "../gen/ids";
import { appliesTo } from "../store/tables";
import type { Action, Describe } from "../types/common";

export type Platform = "mac" | "other";

export function platformOf(name: string): Platform {
  return /mac|iphone|ipad/i.test(name) ? "mac" : "other";
}

/** The platform of this browser: a Mac's own shortcuts use Command, so every Control chord
    of the table is free there. */
export function platform(): Platform {
  const nav = navigator as Navigator & { userAgentData?: { platform?: string } };
  return platformOf(nav.userAgentData?.platform || nav.platform || nav.userAgent || "");
}

const NAMES: Record<string, string> = {
  Escape: "Esc",
  " ": "Space",
  Delete: "Del",
  ArrowLeft: "Left",
  ArrowRight: "Right",
  ArrowUp: "Up",
  ArrowDown: "Down",
  PageUp: "PgUp",
  PageDown: "PgDn",
};

export interface KeyLike {
  key: string;
  code?: string;
  ctrlKey?: boolean;
  altKey?: boolean;
  shiftKey?: boolean;
  metaKey?: boolean;
}

/** A keyboard event in the table's notation, or "" for one that is not a key of it (a
    modifier alone, anything with Command or the Windows key). */
export function keyOf(e: KeyLike): string {
  if (e.metaKey) return "";
  const letter = e.code && /^Key[A-Z]$/.test(e.code) ? e.code.slice(3) : "";
  // (Alt changes the character a key types, so the chord is read from the key's place)
  if (e.altKey && !e.ctrlKey) return letter ? `Alt-${letter}` : "";
  if (e.ctrlKey) {
    if (letter) return `Ctrl-${letter}`;
    return e.key.length === 1 ? `Ctrl-${e.key.toUpperCase()}` : "";
  }
  if (e.key === "Tab") return e.shiftKey ? "Shift-Tab" : "Tab";
  const named = NAMES[e.key];
  if (named) return named;
  if (e.key.length === 1) return e.key;
  if (/^(Enter|Home|End|F\d{1,2})$/.test(e.key)) return e.key;
  return "";
}

const BROWSER_EVERYWHERE = ["F11", "F12", "Tab", "Shift-Tab"];
const BROWSER_OTHER = ["Ctrl-R", "Ctrl-L", "Ctrl-T", "Ctrl-W", "Ctrl-N"];

/** Whether a key stays the browser's own on this platform. */
export function isBrowsers(key: string, on: Platform): boolean {
  return key === "" || BROWSER_EVERYWHERE.includes(key) || (on === "other" && BROWSER_OTHER.includes(key));
}

const CLAIMED = ["F1", "F3", "F7", "F8", "F9", "F10", "Ctrl-S", "Ctrl-O", "Ctrl-P", "Ctrl-E", "Ctrl-G", "Ctrl-Y"];

/** Whether a key is the page's in every view and every pane, whether or not the view in
    front has a use for it: the browser never shows its own Save, Open or Print for it. */
export function isClaimed(key: string): boolean {
  return CLAIMED.includes(key);
}

/** Whether a chord is the text box's own while the keyboard is in one (undo). */
export function isTextEditing(key: string): boolean {
  return key === "Ctrl-Z";
}

/** Whether a key types into a text box (and so is not taken from one). */
export function isTyped(key: string): boolean {
  return key.length === 1 || ["Space", "Del", "Home", "End", "Left", "Right", "Up", "Down", "Enter", "PgUp", "PgDn"].includes(key);
}

/** The keys that do an action in a browser on a platform: the table's `web` where it
    names the platform, else the terminal's own. `less` are the keys of the other direction. */
export function keysOf(action: Action, on: Platform): { more: string[]; less: string[] } {
  if (action.web?.none) return { more: [], less: [] };
  const more = action.web?.[on] ?? action.keys;
  return { more: more.filter((k) => !isBrowsers(k, on)), less: (action.back ?? []).filter((k) => !isBrowsers(k, on)) };
}

/** The keys of an action as the page shows them: the terminal's, or the browser's twin. */
export function shownKeys(action: Action, on: Platform): string {
  if (action.web?.none) return "";
  const twin = action.web?.[on];
  if (!twin) return action.shown;
  return twin.join(" ");
}

export interface Binding {
  action: Action;
  dir: 1 | -1;
}

/** A row that only names a key of its pane (a hint, a line of the key reference): the
    pane handles the key itself. */
function isOnlyAHint(action: Action): boolean {
  return action.effect.kind === "local" && (action.effect.name === LOCAL.none || action.effect.name === LOCAL.key);
}

/** The action a key means in a view: the first row of the table, in table order, that
    applies to the view and has the key. */
export function bindingOf(d: Describe, view: ViewId, key: string, on: Platform): Binding | null {
  if (isBrowsers(key, on)) return null;
  for (const action of d.actions) {
    if (!appliesTo(action, view) || isOnlyAHint(action)) continue;
    const { more, less } = keysOf(action, on);
    if (more.includes(key)) return { action, dir: 1 };
    if (less.includes(key)) return { action, dir: -1 };
  }
  return null;
}
