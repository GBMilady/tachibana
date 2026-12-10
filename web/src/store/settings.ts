// The settings as `settings_get` gives them: every definition, the value in force and
// where it comes from. A change is a call to `settings_set`; the rows are read again when
// the core says they changed (the `settings` topic), in this window or another.
//
// What the page itself draws differently for a setting (the theme, the density, the
// measure of the output, ..) is applied to the root element here, as data attributes and
// custom properties that `app.css` reads.

import { call } from "../bus/client";
import { errorText } from "../bus/errors";
import { listen, listenGap } from "../bus/events";
import { OP, SETTING } from "../gen/ids";
import type { SettingKey, ViewId } from "../gen/ids";
import type { SettingRow, SettingsGet, SettingsSet, SettingValue } from "../types/common";
import { TOPIC } from "../types/events";
import { createStore, status } from "./store";

export const settings = createStore<SettingsGet | null>(null);

export async function loadSettings(): Promise<SettingsGet> {
  const got = await call(OP.settings_get, {});
  settings.set(got);
  applyDisplay(got);
  return got;
}

export function rowOf(get: SettingsGet | null, key: string): SettingRow | undefined {
  return get?.settings.find((r) => r.key === key);
}

/** The value in force of a setting, as the core sent it. */
export function valueOf(key: SettingKey): SettingValue | undefined {
  return rowOf(settings.get(), key)?.value;
}

function number(x: number): string {
  if (Number.isInteger(x)) return String(x);
  return x.toFixed(2).replace(/0+$/, "").replace(/\.$/, "");
}

/** A value of a setting as a person reads it: `on`, `0.7`, `N64-QAT`. The value in force
    is the core's own text (`shown`). Another value of the same setting (a choice of its
    list, the value one step away) is shown by its label where the row has one, else plainly. */
export function shownValue(row: SettingRow, value: SettingValue = row.value): string {
  if (sameValue(value, row.value)) return row.shown;
  if (typeof value === "boolean") return value ? "on" : "off";
  if (typeof value === "number") return number(value);
  if (value === null) return row.default_place ?? "none";
  if (Array.isArray(value)) return value.length ? value.join(", ") : "none";
  const at = row.choices?.indexOf(value) ?? -1;
  if (at >= 0 && row.labels?.[at]) return row.labels[at];
  return value === "" ? "empty" : value;
}

/** The value one step away (`dir` 1: more, the next; -1: less, the one before), by the
    setting's own definition: a switch flips, a choice goes round, a number steps and stops
    at its ends. A value that cannot step is returned as it is. */
export function stepped(row: SettingRow, dir: 1 | -1, from: SettingValue = row.value): SettingValue {
  const up = dir > 0;
  const { minimum: min = Number.NEGATIVE_INFINITY, maximum: max = Number.POSITIVE_INFINITY } = row;
  const clamp = (x: number) => Math.min(max, Math.max(min, x));
  switch (row.type) {
    case "boolean":
      return from !== true;
    case "number": {
      const step = typeof row.step === "number" ? row.step : 1;
      const x = typeof from === "number" ? from : min;
      // on the step's grid, without the dust of repeated adding
      return Math.round(clamp((Math.round(x / step) + (up ? 1 : -1)) * step) * 1e6) / 1e6;
    }
    case "integer": {
      const n = typeof from === "number" ? from : min;
      if (row.step === "double") return clamp(up ? n * 2 : Math.floor(n / 2));
      const step = typeof row.step === "number" ? row.step : 1;
      return clamp(up ? n + step : n - step);
    }
    case "choice": {
      const choices = row.choices ?? [];
      if (!choices.length) return from;
      const at = Math.max(0, choices.indexOf(String(from)));
      return choices[(at + (up ? 1 : choices.length - 1)) % choices.length] ?? from;
    }
    case "word_or_integer": {
      // the words first, then the numbers, as one line that stops at both ends
      const words = row.words ?? [];
      const only = row.only ?? [];
      const step = typeof row.step === "number" ? row.step : 1;
      const first = only.length ? (only[0] ?? min) : min;
      if (typeof from === "string") {
        const at = words.indexOf(from);
        if (at < 0) return row.default;
        if (up) return words[at + 1] ?? first;
        return words[Math.max(0, at - 1)] ?? from;
      }
      if (typeof from !== "number") return row.default;
      let next: number | undefined;
      if (only.length) next = only[only.indexOf(from) + (up ? 1 : -1)];
      else if (from + (up ? step : -step) >= min && from + (up ? step : -step) <= max) next = from + (up ? step : -step);
      if (next !== undefined && (only.length === 0 || only.includes(from))) return next;
      if (!up && words.length && from === first) return words[words.length - 1] ?? from;
      return from;
    }
    default:
      return from;
  }
}

/** Whether two values of a setting are the same value. */
export function sameValue(a: SettingValue | undefined, b: SettingValue | undefined): boolean {
  if (Array.isArray(a) && Array.isArray(b)) return a.length === b.length && a.every((x, i) => x === b[i]);
  return a === b;
}

/** What the answer of a save says, for the status line: where it went, or why it did not. */
export function savedText(answer: SettingsSet): string {
  if (answer.not_saved) return `not saved: ${answer.not_saved}`;
  if (answer.saved) return answer.saved.written ? `saved to ${answer.saved.path}` : "unchanged";
  return "";
}

/** Sets values for the session or saves them, and reads the rows again. */
export async function setSettings(values: Partial<Record<SettingKey, SettingValue>>, scope: "session" | "saved"): Promise<SettingsSet> {
  const answer = await call(OP.settings_set, { values, scope });
  await loadSettings();
  return answer;
}

/** Remembers what the app keeps between runs (the last view); written only when a setting
    asks for it, which the core decides. */
export function remember(state: { last_view?: ViewId }): void {
  call(OP.settings_set, { state }).catch(() => undefined);
}

// ---- what a setting changes on the page itself ---------------------------------------------

const THEME_KEY = "tachibana.theme";

/** "Theme in this browser": one theme kept by this browser alone, or nothing (follow the
    setting). The one value the page keeps for itself. */
export function browserTheme(): string | null {
  try {
    return localStorage.getItem(THEME_KEY);
  } catch {
    return null;
  }
}

export function setBrowserTheme(name: string | null): void {
  try {
    if (name === null) localStorage.removeItem(THEME_KEY);
    else localStorage.setItem(THEME_KEY, name);
  } catch {
    // a browser without storage follows the setting
  }
  const got = settings.get();
  if (got) applyDisplay(got);
}

/** Shows a theme without keeping it (the theme list previews as it is walked). */
export function showTheme(name: string): void {
  document.documentElement.dataset.theme = name;
}

/** The theme in force here: this browser's own if it has one, else the setting. */
export function themeInForce(get: SettingsGet | null): string | null {
  const own = browserTheme();
  const names = rowOf(get, SETTING.display_theme)?.choices ?? [];
  if (own && names.includes(own)) return own;
  const value = rowOf(get, SETTING.display_theme)?.value;
  return typeof value === "string" ? value : null;
}

/** Puts the display settings on the root element. `display.depth: none` draws without
    colour (the heat steps get their twins); every other depth is full colour. */
export function applyDisplay(get: SettingsGet): void {
  const root = document.documentElement;
  const value = (key: SettingKey) => rowOf(get, key)?.value;
  const theme = themeInForce(get);
  if (theme) root.dataset.theme = theme;
  root.dataset.density = String(value(SETTING.display_density) ?? "auto");
  root.dataset.depth = value(SETTING.display_depth) === "none" ? "none" : "24";
  root.dataset.glyphs = String(value(SETTING.display_glyphs) ?? "full");
  root.dataset.hints = value(SETTING.display_hints) === false ? "off" : "on";
  root.dataset.heat = value(SETTING.tui_heat) === true ? "on" : "off";
  const measure = value(SETTING.display_measure);
  root.style.setProperty("--measure", typeof measure === "number" ? `${measure}ch` : "none");
}

/** Reads the rows again when the core says they changed, here or in another window. */
export function followSettings(): () => void {
  const reload = () => void loadSettings().catch((e: unknown) => status(`settings: ${errorText(e)}`, "error"));
  const stops = [listen(TOPIC.settings, reload), listenGap(reload)];
  return () => stops.forEach((stop) => stop());
}
