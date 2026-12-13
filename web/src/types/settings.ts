// What the Settings view reads of `settings_get` and `settings_profile` beyond the rows the
// shell shares (`types/common.ts`): the profiles, the problems of a settings file, and the
// answer of a profile change. Checked against the fixtures in `types/table.check.ts`.

import type { SettingsGet, SettingValue } from "./common";

/** A profile of the settings file: a named set of overrides. */
export interface Profile {
  name: string;
  /** What a value it does not set falls back to: `shared` (the saved values) or `builtin`. */
  extends: string;
  values: Record<string, SettingValue>;
}

/** Something of the settings file that could not be read as it is written. */
export interface Problem {
  key?: string | null;
  invalid?: unknown;
  message: string;
}

/** The answer of `settings_profile`: as `settings_get`, plus what changed and where it went. */
export interface ProfileAnswer extends SettingsGet {
  change?: { op: string; name: string; to?: string };
  saved?: { path: string; sha256: string | null; written: boolean };
  not_saved?: string;
}

/** The profiles of the settings, as the core lists them. */
export function profilesOf(get: SettingsGet | null): Profile[] {
  const list = (get?.profiles ?? []) as unknown[];
  return list.filter((p): p is Profile => typeof p === "object" && p !== null && typeof (p as Profile).name === "string");
}

/** The problems of the settings file as sentences (the core sends each with its key). */
export function problemsOf(get: SettingsGet | null): string[] {
  const list = (get?.problems ?? []) as unknown[];
  return list.map((p) => (typeof p === "string" ? p : typeof p === "object" && p !== null && typeof (p as Problem).message === "string" ? (p as Problem).message : String(p)));
}
