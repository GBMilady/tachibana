// Settings: the groups and the profiles at the left; at the right one list of every
// setting under its group, each row "setting / value / applies to / comes from", and under
// it what the selected setting is. Every row is drawn from its definition in
// `settings_get` (type, range, choices and labels, step, tip, scope, source); a change is
// one `settings_set {scope: "saved"}` and is in force at once, a profile is
// `settings_profile`. There is no Apply and no table of settings in the page.
//
// One row is the page's own: "Theme in this browser", kept by this browser alone.

import { Fragment, useState } from "react";
import type { KeyboardEvent } from "react";
import { openDialog } from "../actions/effects";
import { isControl } from "../actions/focus";
import { call } from "../bus/client";
import { errorText } from "../bus/errors";
import { Item, List } from "../controls/List";
import { Pane } from "../controls/Pane";
import { Row, Rows, WideRow } from "../controls/Rows";
import { Ruled } from "../controls/Ruled";
import { TextButton } from "../controls/TextButton";
import { tip } from "../controls/tip";
import { Title } from "../controls/Title";
import { ask } from "../dialogs/Ask";
import { browse } from "../dialogs/Browse";
import { ACTION, LOCAL, OP, PANE, SETTING, VIEW } from "../gen/ids";
import type { SettingKey } from "../gen/ids";
import { models } from "../store/models";
import { browserTheme, loadSettings, rowOf, sameValue, setBrowserTheme, settings, shownValue, stepped } from "../store/settings";
import { createStore, patch, registerView, setViewShell, status, ui, useStore } from "../store/store";
import { tables } from "../store/tables";
import type { Describe, SettingRow, SettingsGet, SettingsSet, SettingValue } from "../types/common";
import { problemsOf, profilesOf } from "../types/settings";
import type { Profile, ProfileAnswer } from "../types/settings";
import "../styles/views-table.css";

// ---- the rows ------------------------------------------------------------------------------------

/** The scope of the page's own row: it is in no settings file. */
const BROWSER = "browser";
/** The page's own row: the theme this browser shows, whatever the setting says. */
const BROWSER_THEME = "browser.theme" as SettingKey;
const FOLLOW = "follow";
const ABOUT = "About";

/** "Theme in this browser", as a row like the others: its choices are the themes of the
    Theme setting, with "follow the setting" before them. */
function browserRow(get: SettingsGet): SettingRow | null {
  const theme = rowOf(get, SETTING.display_theme);
  if (!theme?.choices) return null;
  const own = browserTheme();
  const value = own && theme.choices.includes(own) ? own : FOLLOW;
  const labels = ["follow the setting", ...theme.choices.map((c, i) => theme.labels?.[i] ?? c)];
  const choices = [FOLLOW, ...theme.choices];
  return {
    key: BROWSER_THEME,
    name: "Theme in this browser",
    group: theme.group,
    type: "choice",
    tip: "The theme this browser shows, whatever the Theme setting says: a property of the place the app is shown. It is kept by this browser alone and is in no settings file.",
    range: "follow the setting, or one theme",
    default: FOLLOW,
    value,
    scope: BROWSER,
    source: BROWSER,
    from: "this browser",
    read: true,
    settable: true,
    choices,
    labels,
    shown: labels[choices.indexOf(value)] ?? value,
  };
}

/** Every row in the order it is drawn: the core's order, the browser's own row after Theme. */
export function everyRow(get: SettingsGet | null): SettingRow[] {
  if (!get) return [];
  const own = browserRow(get);
  return get.settings.flatMap((row) => (row.key === SETTING.display_theme && own ? [row, own] : [row]));
}

function filtered(get: SettingsGet | null, filter: string): SettingRow[] {
  const q = filter.trim().toLowerCase();
  return everyRow(get).filter((row) => !q || row.name.toLowerCase().includes(q));
}

/** The groups in the order the rows name them. */
function groupsOf(get: SettingsGet | null): string[] {
  const out: string[] = [];
  for (const row of get?.settings ?? []) if (!out.includes(row.group)) out.push(row.group);
  return out;
}

/** Why a setting cannot be changed from a page at all, or "" when it can: two settings are
    about the terminal's own mouse handling. */
function notHere(row: SettingRow): string {
  if (row.key === SETTING.mouse_capture) return "A browser always has the pointer and text selection: this switch is the terminal's.";
  if (row.key === SETTING.mouse_double_ms) return "The double-click time of a page is the system's own: this value is the terminal's.";
  return "";
}

/** Whether Left and Right change a row (the others are typed: Enter edits them). */
function steps(row: SettingRow): boolean {
  return row.type === "boolean" || row.type === "choice" || row.type === "number" || row.type === "integer" || row.type === "word_or_integer" || row.type === "profile_name";
}

const APPLIES: Record<string, string> = { shared: "shared", profile: "profile", app: "this app", [BROWSER]: "this browser" };
const READ_BY: Record<string, string> = {
  shared: "this app; a headless run started with --settings shared, or with a profile",
  profile: "this app; a headless run reads it only from a profile that sets it",
  app: "this app only: a headless run never reads it",
  [BROWSER]: "this browser only: it is not in the settings file",
};

// ---- the view's own state ----------------------------------------------------------------------

interface Local {
  /** The key of the selected setting. */
  at: string;
  filter: string;
  /** The cursor of the groups pane: an index into groups, About, then the profiles. */
  side: number;
  /** The key of the row whose value is being typed. */
  editing: string;
  /** Saves that were written since the page loaded. */
  changed: number;
}

const local = createStore<Local>({ at: "", filter: "", side: 0, editing: "", changed: 0 });

/** Back to a view that has shown nothing (tests). */
export function resetSettingsView(): void {
  local.set({ at: "", filter: "", side: 0, editing: "", changed: 0 });
}

function selectedRow(get: SettingsGet | null, l: Local): SettingRow | undefined {
  const list = filtered(get, l.filter);
  return list.find((row) => row.key === l.at) ?? list[0];
}

interface SideEntry {
  kind: "group" | "about" | "profile";
  /** A group's name; a profile's name, or null for "default" (no profile). */
  name: string | null;
}

function sideEntries(get: SettingsGet | null): SideEntry[] {
  const groups: SideEntry[] = groupsOf(get).map((name) => ({ kind: "group", name }));
  const profiles: SideEntry[] = [{ kind: "profile", name: null }, ...profilesOf(get).map((p): SideEntry => ({ kind: "profile", name: p.name }))];
  return [...groups, { kind: "about", name: ABOUT }, ...profiles];
}

// ---- changing --------------------------------------------------------------------------------------

/** What the status line says after a save: where it went, or why it did not. */
function said(answer: SettingsSet | ProfileAnswer, what: string): void {
  if (answer.not_saved) return status(`not saved: ${answer.not_saved}   (${what}, until the server stops)`, "warn");
  if (answer.saved?.written) {
    patch(local, { changed: local.get().changed + 1 });
    return status(`saved: ${what}`);
  }
  status(answer.saved ? `unchanged: ${what}` : what);
}

async function save(row: SettingRow, value: SettingValue): Promise<void> {
  const why = notHere(row);
  if (why) return status(`${row.name} cannot be changed here. ${why}`);
  if (row.scope === BROWSER) {
    setBrowserTheme(value === FOLLOW || typeof value !== "string" ? null : value);
    settings.set((last) => (last ? { ...last } : last));
    return status(`${row.name} = ${shownValue(row, value)}   (kept by this browser, never in the settings file)`);
  }
  try {
    const answer = await call(OP.settings_set, { values: { [row.key]: value }, scope: "saved" });
    const now = rowOf(await loadSettings(), row.key);
    // what the core kept (it may have written the value its own way), and whether a
    // higher source (the environment, a profile) still holds another
    const stored = answer.set[row.key] ?? value;
    const holds = !now || sameValue(now.value, stored);
    said(answer, `${row.name} = ${holds && now ? now.shown : shownValue(row, stored)}${holds || !now ? "" : `   (${now.from} outranks it: ${now.shown} stays in force)`}`);
  } catch (e) {
    status(`${row.name}: ${errorText(e)}`, "error");
  }
}

/** Left and Right, a click on an arrow: the value one step away, by the row's definition. */
function step(row: SettingRow | undefined, dir: 1 | -1): void {
  if (!row) return;
  if (!steps(row)) return status(`${row.name} is typed: Enter edits it`);
  if (row.type === "profile_name") {
    const names: (string | null)[] = [null, ...profilesOf(settings.get()).map((p) => p.name)];
    const at = Math.max(0, names.indexOf(typeof row.value === "string" ? row.value : null));
    return void putInUse(names[(at + (dir > 0 ? 1 : names.length - 1)) % names.length] ?? null);
  }
  const next = stepped(row, dir);
  if (sameValue(next, row.value)) return status(`${row.name} is at its limit: ${row.shown}`);
  void save(row, next);
}

/** Typed text as a value of the row's type. Whether it is a value the setting takes is the
    core's to say: its sentence is shown when it refuses. */
export function typedValue(row: SettingRow, text: string): SettingValue {
  const t = text.trim();
  switch (row.type) {
    case "number":
    case "integer":
    case "word_or_integer":
      return t !== "" && Number.isFinite(Number(t)) ? Number(t) : t;
    case "boolean":
      return t === "on" || t === "true";
    case "directory":
      return t === "" ? null : t;
    case "profile_name":
      return t === "" || t === "none" ? null : t;
    case "paths":
      return t
        .split(",")
        .map((p) => p.trim())
        .filter(Boolean);
    default:
      return row.type === "text" ? text : t;
  }
}

/** What the field of a row that is typed starts with. */
function editText(row: SettingRow): string {
  if (Array.isArray(row.value)) return row.value.join(", ");
  if (row.value === null) return "";
  return String(row.value);
}

/** Enter, or a click on the value: a switch flips, a choice takes the next, the rest is typed. */
function activate(row: SettingRow | undefined): void {
  if (!row) return;
  const why = notHere(row);
  if (why) return status(`${row.name} cannot be changed here. ${why}`);
  if (row.type === "boolean" || row.type === "choice" || row.type === "profile_name") return step(row, 1);
  patch(local, { at: row.key, editing: row.key });
}

function reset(row: SettingRow | undefined): void {
  if (!row) return;
  if (row.scope === BROWSER) return void save(row, FOLLOW);
  call(OP.settings_set, { values: { [row.key]: null }, scope: "saved" })
    .then(async (answer) => {
      const now = rowOf(await loadSettings(), row.key);
      said(answer, `${row.name} is back to ${now?.from ?? "its default"}: ${now?.shown ?? ""}`);
    })
    .catch((e: unknown) => status(`${row.name}: ${errorText(e)}`, "error"));
}

/** The group the cursor is in: the selected setting's, or the group under the cursor of
    the groups pane when the keyboard is there. */
function groupInFront(): string | undefined {
  const get = settings.get();
  const l = local.get();
  const side = sideEntries(get)[l.side];
  if (ui.get().pane === PANE.normal && side?.kind === "group" && side.name) return side.name;
  return selectedRow(get, l)?.group;
}

function resetGroup(): void {
  const get = settings.get();
  const group = groupInFront();
  if (!get || !group) return;
  const keys = get.settings.filter((row) => row.group === group).map((row) => row.key);
  call(OP.settings_set, { values: Object.fromEntries(keys.map((k) => [k, null])), scope: "saved" })
    .then(async (answer) => {
      await loadSettings();
      said(answer, `${group} is back to its defaults (${keys.length} setting${keys.length === 1 ? "" : "s"})`);
    })
    .catch((e: unknown) => status(`${group}: ${errorText(e)}`, "error"));
}

function browseFor(row: SettingRow | undefined): void {
  if (!row || (row.type !== "directory" && row.type !== "paths")) return status(`Browse picks a path: ${row ? `${row.name} is not a path` : "no setting is selected"}`);
  const files = row.type === "paths";
  const start = typeof row.value === "string" ? row.value : (row.effective ?? undefined);
  browse({
    title: row.name,
    start,
    files,
    done: (path) => void save(row, files ? [...(Array.isArray(row.value) ? row.value.filter((p) => p !== path) : []), path] : path),
  });
}

// ---- profiles -------------------------------------------------------------------------------------

function profileAnswer(answer: unknown, what: string): void {
  void loadSettings().then(() => said(answer as ProfileAnswer, what));
}

/** Puts a profile in use; null: none (the saved values alone). */
async function putInUse(name: string | null): Promise<void> {
  try {
    const answer = name === null ? await call(OP.settings_set, { values: { [SETTING.tui_profile]: null }, scope: "saved" }) : await call(OP.settings_profile, { op: "use", name });
    profileAnswer(answer, `profile ${name ?? "default"} in use`);
  } catch (e) {
    status(`profile ${name ?? "default"}: ${errorText(e)}`, "error");
  }
}

/** The profile the profile actions mean: the one under the cursor of the groups pane, else
    the one in use. */
function profileInFront(): Profile | undefined {
  const get = settings.get();
  const side = sideEntries(get)[local.get().side];
  const name = side?.kind === "profile" ? side.name : (get?.profile ?? null);
  return profilesOf(get).find((p) => p.name === name);
}

function newProfile(): void {
  ask({
    title: "New profile",
    label: "name",
    verb: "Create",
    placeholder: "lower-case letters, digits, hyphens",
    text: "A profile is a named set of overrides. A new one starts from the values in force now.",
    done: (name) =>
      // as the terminal makes one: on top of the saved values, from what is in force
      void call(OP.settings_profile, { op: "create", name, extends: "shared", from: "effective" })
        .then((answer) => profileAnswer(answer, `profile ${name} created. Enter on it in Profiles puts it in use.`))
        .catch((e: unknown) => status(`New profile: ${errorText(e)}`, "error")),
  });
}

function renameProfile(): void {
  const profile = profileInFront();
  if (!profile) return status("default is not a profile: it is the saved values alone, and keeps its name");
  ask({
    title: "Rename profile",
    meta: profile.name,
    label: "name",
    value: profile.name,
    verb: "Rename",
    done: (to) =>
      void call(OP.settings_profile, { op: "rename", name: profile.name, to })
        .then((answer) => profileAnswer(answer, `profile ${profile.name} is now ${to}`))
        .catch((e: unknown) => status(`Rename profile: ${errorText(e)}`, "error")),
  });
}

function deleteProfile(): void {
  const profile = profileInFront();
  if (!profile) return status("default is not a profile: there is nothing to delete");
  const n = Object.keys(profile.values).length;
  const inUse = settings.get()?.profile === profile.name;
  openDialog({
    title: "Delete profile",
    lead: `Delete ${profile.name}?`,
    text: `Its ${n} override${n === 1 ? " is" : "s are"} removed from the settings file. ${inUse ? "It is in use: the app goes back to the saved values alone." : "It is not in use, so nothing changes now."}`,
    cancel: "Cancel",
    choices: [
      {
        key: "1",
        label: `Delete ${profile.name}`,
        run: () =>
          void call(OP.settings_profile, { op: "delete", name: profile.name })
            .then((answer) => profileAnswer(answer, `profile ${profile.name} deleted`))
            .catch((e: unknown) => status(`Delete profile: ${errorText(e)}`, "error")),
      },
    ],
  });
}

function showFile(): void {
  const get = settings.get();
  if (!get) return;
  const problems = problemsOf(get);
  openDialog({
    title: "Settings file",
    meta: get.mode,
    wide: true,
    body: (
      <Rows>
        <Row label="file" mono>
          {get.file ?? "none: this run has no settings file"}
        </Row>
        <Row label="saves go to" mono>
          {get.save_target ?? "nowhere: a change holds until the server stops"}
        </Row>
        <Row label="sha256" mono>
          {get.sha256 ?? "-"}
        </Row>
        <Row label="profile">{get.profile ?? "default (none)"}</Row>
        <Row label="profiles">{profilesOf(get).map((p) => p.name).join(", ") || "none"}</Row>
        {problems.length ? <WideRow className="warn">{`! ${problems.length} problem${problems.length === 1 ? "" : "s"} in the file`}</WideRow> : <Row label="problems">none</Row>}
        {problems.map((p) => (
          <WideRow key={p}>{p}</WideRow>
        ))}
      </Rows>
    ),
  });
}

/** Gives the keyboard to a pane itself (not to a field inside it). */
function focusSection(id: string): void {
  document.querySelector<HTMLElement>(`section[data-pane="${id}"]`)?.focus();
}

// ---- moving -----------------------------------------------------------------------------------------

function select(row: SettingRow): void {
  const side = sideEntries(settings.get()).findIndex((e) => e.kind === "group" && e.name === row.group);
  patch(local, { at: row.key, editing: "", ...(side >= 0 ? { side } : {}) });
}

function move(by: number): void {
  const get = settings.get();
  const list = filtered(get, local.get().filter);
  const now = selectedRow(get, local.get());
  const at = now ? list.findIndex((row) => row.key === now.key) : 0;
  const next = list[Math.max(0, Math.min(list.length - 1, at + by))];
  if (next) select(next);
}

function moveSide(by: number): void {
  const entries = sideEntries(settings.get());
  const side = Math.max(0, Math.min(entries.length - 1, local.get().side + by));
  const entry = entries[side];
  // the list follows a group under the cursor
  const first = entry?.kind === "group" ? filtered(settings.get(), local.get().filter).find((row) => row.group === entry.name) : undefined;
  patch(local, { side, ...(first ? { at: first.key } : {}) });
  if (entry?.kind === "about" || first) showGroup(entry?.name ?? "");
}

/** Brings a group's rule to the top of the list. */
function showGroup(name: string): void {
  const heads = document.querySelectorAll<HTMLElement>(`[data-pane="${PANE.settings}"] [data-group]`);
  for (const head of heads) if (head.dataset.group === name) head.scrollIntoView?.({ block: "start" });
}

function openSide(): void {
  const entry = sideEntries(settings.get())[local.get().side];
  if (!entry) return;
  if (entry.kind === "profile") return void putInUse(entry.name);
  if (entry.name) showGroup(entry.name);
  focusSection(PANE.settings);
}

function setFilter(text: string): void {
  const first = filtered(settings.get(), text)[0];
  patch(local, { filter: text, editing: "", ...(first ? { at: first.key } : {}) });
}

// ---- what the shell is told, and what it acts through ------------------------------------------

function report(): void {
  const get = settings.get();
  if (!get) return;
  setViewShell(VIEW.settings, {
    canRun: false,
    info: local.get().changed ? `${local.get().changed} changed` : (get.profile ?? "default"),
    note: get.save_target ? `saved to ${get.save_target}` : get.save_target === null ? "not saved: this run has no settings file" : "",
  });
}

function onKey(key: string, e: Event): boolean {
  const pane = ui.get().pane;
  const l = local.get();
  if ((key === "Enter" || key === "Space") && isControl(e.target)) return false;
  if (pane === PANE.normal) {
    if (key === "Down" || key === "Up") return (moveSide(key === "Down" ? 1 : -1), true);
    if (key === "Enter") return (openSide(), true);
    if (key === "Del") {
      // (Del is the settings list's "back to the default": here it means a profile, or nothing)
      const entry = sideEntries(settings.get())[l.side];
      if (entry?.kind === "profile") deleteProfile();
      return true;
    }
    if (key === "Esc" && l.filter) return (setFilter(""), true);
    if (/^[a-z]$/i.test(key)) {
      setFilter(l.filter + key.toLowerCase());
      document.querySelector<HTMLElement>(`[data-pane="${PANE.normal}"] input`)?.focus();
      return true;
    }
    return false;
  }
  if (pane === PANE.settings) {
    const row = selectedRow(settings.get(), l);
    if (key === "Down" || key === "Up") return (move(key === "Down" ? 1 : -1), true);
    if (key === "PgDn" || key === "PgUp") return (move(key === "PgDn" ? 10 : -10), true);
    if (key === "Home" || key === "End") return (move(key === "Home" ? -1e6 : 1e6), true);
    if (key === "Right" || key === "Left") return (step(row, key === "Right" ? 1 : -1), true);
    if (key === "Enter" || key === "Space") return (activate(row), true);
    // (below 700 px the groups are a panel: Esc there gives the keyboard back)
    return false;
  }
  return false;
}

registerView(VIEW.settings, {
  locals: {
    [LOCAL.settings_reset]: () => reset(selectedRow(settings.get(), local.get())),
    [LOCAL.settings_browse]: () => browseFor(selectedRow(settings.get(), local.get())),
    [LOCAL.settings_group_reset]: resetGroup,
    [LOCAL.settings_profile_new]: newProfile,
    [LOCAL.settings_profile_rename]: renameProfile,
    [LOCAL.settings_profile_delete]: deleteProfile,
    [LOCAL.settings_file_show]: showFile,
  },
  onKey,
});
settings.subscribe(report);
local.subscribe(report);

// ---- drawing ------------------------------------------------------------------------------------------

function RowStepper({ text, label, onStep }: { text: string; label: boolean; onStep: (dir: 1 | -1) => void }) {
  const arrow = (glyph: string, dir: 1 | -1, name: string) => (
    <button
      type="button"
      className="arrow"
      tabIndex={-1}
      aria-label={name}
      onMouseDown={(e) => e.preventDefault()}
      onClick={(e) => {
        e.stopPropagation();
        onStep(dir);
      }}
    >
      {glyph}
    </button>
  );
  return (
    <span className="stepper">
      {arrow("◂", -1, "less")}
      <span className={label ? "mono as-label" : "mono"}>{text}</span>
      {arrow("▸", 1, "more")}
    </span>
  );
}

function ValueEditor({ row }: { row: SettingRow }) {
  const [text, setText] = useState(() => editText(row));
  const done = () => {
    patch(local, { editing: "" });
    focusSection(PANE.settings);
  };
  const key = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "ArrowDown" && (row.type === "directory" || row.type === "paths")) {
      e.preventDefault();
      e.stopPropagation();
      done();
      return browseFor(row);
    }
    if (e.key !== "Enter" && e.key !== "Escape") return;
    e.preventDefault();
    e.stopPropagation();
    done();
    if (e.key === "Enter") void save(row, typedValue(row, text));
  };
  return (
    <span data-pane={PANE.settings_edit}>
      <input className={row.type === "text" ? "field ui" : "field"} type="text" spellCheck={false} autoFocus onFocus={(e) => e.currentTarget.select()} aria-label={row.name} value={text} onChange={(e) => setText(e.target.value)} onKeyDown={key} onBlur={() => local.get().editing === row.key && patch(local, { editing: "" })} onClick={(e) => e.stopPropagation()} />
    </span>
  );
}

function ValueCell({ row, selected, editing }: { row: SettingRow; selected: boolean; editing: boolean }) {
  const unavailable = notHere(row) !== "";
  const word = row.type === "choice" || row.type === "profile_name" || row.type === "text";
  let value;
  if (editing) value = <ValueEditor row={row} />;
  else if (row.type === "boolean") {
    value = (
      <>
        <span className="mono">{row.value === true ? "● " : "○ "}</span>
        {row.shown}
      </>
    );
  } else if (selected && steps(row) && !unavailable) value = <RowStepper text={row.shown} label={word} onStep={(dir) => step(row, dir)} />;
  else value = <span className={word ? undefined : "mono"}>{row.shown}</span>;
  return (
    <span
      className="value"
      onClick={(e) => {
        if ((e.target as HTMLElement).closest("button, input")) return;
        e.stopPropagation();
        select(row);
        activate(row);
      }}
    >
      {value}
      {selected && !editing && (row.type === "directory" || row.type === "paths") ? (
        <TextButton className="small" tip={tip.action(ACTION.settings_browse)} onPress={() => browseFor(row)}>
          browse
        </TextButton>
      ) : null}
      {row.saved !== undefined && !sameValue(row.saved, row.value) ? <span className="after">{`saved: ${shownValue(row, row.saved)}`}</span> : null}
    </span>
  );
}

/** The keys that change a setting in the views, from the action table. */
function keyLine(d: Describe, row: SettingRow): string {
  const action = d.actions.find((a) => a.setting === row.key && a.shown);
  if (!action) {
    const menu = d.actions.find((a) => a.setting === row.key && a.menu);
    return `none: it is changed here${menu?.menu ? `, or in the ${menu.menu} menu` : ""}`;
  }
  const several = action.shown.includes(" ");
  return `${action.shown.replace(/\s+/, " and ")} change${several ? "" : "s"} it for the session only; this value is what a new session starts with`;
}

/** The order in which the sources of a value outrank each other, for this setting. */
function orderLine(row: SettingRow): string {
  const links = row.fills?.length ? ["the call's argument", "the session"] : ["the session"];
  if (row.flag) links.push("the command line");
  if (row.env?.length) links.push("the environment");
  return [...links, "a profile", "this saved value", "the built-in"].join(", ");
}

function Detail({ d, row, index, count }: { d: Describe; row: SettingRow; index: number; count: number }) {
  const why = notHere(row);
  const isChoice = row.type === "choice" || row.type === "boolean" || row.type === "profile_name";
  const choices = row.type === "boolean" ? "on, off" : row.type === "choice" && row.labels?.length ? row.labels.join(", ") : row.range;
  const own = row.scope === BROWSER;
  return (
    <div className="setting-detail">
      <Ruled sub name={row.name} meta={own ? undefined : <span className="mono">{row.key}</span>} tail={`setting ${index + 1} of ${count}`} />
      <Rows>
        <WideRow className="tip-text">{row.tip}</WideRow>
        {why ? <Row label="here">{`unavailable. ${why}`}</Row> : null}
        <Row label={isChoice ? "choices" : "range"}>{choices}</Row>
        <Row label="built-in default">{`${shownValue(row, row.default)}${row.default === null && row.default_place ? `   (${row.default_place})` : ""}`}</Row>
        {row.effective ? (
          <Row label="in force" mono>
            {row.effective}
          </Row>
        ) : null}
        {own ? <Row label="kept in">this browser&apos;s own storage</Row> : <Row label="key">{keyLine(d, row)}</Row>}
        <Row label="applies to">{READ_BY[row.scope] ?? row.scope}</Row>
        {own ? null : <Row label="order">{orderLine(row)}</Row>}
        {row.env?.length || row.flag ? (
          <Row label="also set by" mono>
            {[...(row.env ?? []), ...(row.flag ? [row.flag] : [])].join("   ")}
          </Row>
        ) : null}
        {row.fills?.length ? (
          <Row label="fills">
            <span className="mono">{row.fills.join(", ")}</span>
            {" of a call that leaves it out; the result lists it under settings.applied"}
          </Row>
        ) : null}
      </Rows>
    </div>
  );
}

function AboutRows({ d, get }: { d: Describe; get: SettingsGet }) {
  const list = useStore(models, (m) => m.list);
  const runnable = list.filter((m) => m.support.status === "ok").length;
  return (
    <div data-group={ABOUT}>
      <Ruled sub name={ABOUT} meta="read only" />
      <Rows>
        <Row label="version">{`${d.about.name} ${d.about.version}`}</Row>
        <Row label="models root" mono>
          {`${d.about.root}   (${d.about.root_source})`}
        </Row>
        <Row label="settings file" mono>
          {get.file ?? "none"}
        </Row>
        <Row label="profile">{get.profile ?? "default"}</Row>
        <Row label="operations">{`${d.about.operations} in the registry`}</Row>
        <Row label="models">{`${list.length} found, ${runnable} can run`}</Row>
        <Row label="strict models root">{d.about.strict_root ? "on" : "off"}</Row>
        <Row label="glyphs" mono>
          ▸ ▾ ▴ ◂ ● ○ ◆ ■ × ! · ¶ … ─ │
        </Row>
      </Rows>
    </div>
  );
}

export function Settings() {
  const get = useStore(settings);
  const d = useStore(tables);
  const l = useStore(local);
  if (!get || !d) return null;

  const all = everyRow(get);
  const list = filtered(get, l.filter);
  const current = selectedRow(get, l);
  const entries = sideEntries(get);
  const filtering = l.filter.trim() !== "";
  const profiles = profilesOf(get);

  const filterKey = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Enter" || e.key === "ArrowDown") {
      e.preventDefault();
      e.stopPropagation();
      focusSection(PANE.settings);
    } else if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      setFilter("");
      e.currentTarget.closest<HTMLElement>("[data-pane]")?.focus();
    }
  };

  let lastGroup = "";
  return (
    <>
      <div className="col pick settings-groups">
        <Pane id={PANE.normal} grow label="Settings" tip={tip.text("Settings", "The groups of settings, and the profiles under them. Type to filter the settings by name. Enter goes to a group's settings, or puts the profile under the cursor in use.")}>
          <Title name="Settings" meta={filtering ? `${list.length} of ${all.length}` : String(get.settings.length)} />
          <div className="filter-row">
            <input className="field ui" type="text" spellCheck={false} placeholder="type to filter" aria-label="Filter the settings by name" value={l.filter} onChange={(e) => setFilter(e.target.value)} onKeyDown={filterKey} />
          </div>
          <div className="scroll">
            <List label="Groups" className="plain">
              {entries.map((entry, i) => {
                if (entry.kind === "profile") return null;
                const n = list.filter((row) => row.group === entry.name).length;
                return (
                  <Item
                    key={entry.name}
                    selected={i === l.side}
                    disabled={entry.kind === "group" && n === 0}
                    onSelect={() => {
                      const first = list.find((row) => row.group === entry.name);
                      patch(local, { side: i, ...(first ? { at: first.key } : {}) });
                      showGroup(entry.name ?? "");
                    }}
                    onOpen={openSide}
                  >
                    <span className="cut">{entry.name}</span>
                    <span className="num muted">{entry.kind === "group" ? String(n) : ""}</span>
                  </Item>
                );
              })}
            </List>
            <Ruled sub name="Profiles" className="profiles-head" />
            <List label="Profiles" className="plain">
              {entries.map((entry, i) => {
                if (entry.kind !== "profile") return null;
                const inUse = (get.profile ?? null) === entry.name;
                const profile = profiles.find((p) => p.name === entry.name);
                const about = profile
                  ? tip.text(profile.name, `A profile: ${Object.keys(profile.values).length} overrides on top of ${profile.extends === "shared" ? "the saved shared values" : "the built-in defaults"}.`)
                  : tip.text("default", "No profile: the saved values alone.");
                return (
                  <Item key={entry.name ?? ""} selected={i === l.side} tip={about} onSelect={() => patch(local, { side: i })} onOpen={() => void putInUse(entry.name)}>
                    <span className="cut">
                      <span className="mono">{inUse ? "● " : "○ "}</span>
                      {entry.name ?? "default"}
                    </span>
                    <span className="muted">{inUse ? "in use" : ""}</span>
                  </Item>
                );
              })}
            </List>
            <p className="pad muted">a profile is a named set of overrides</p>
          </div>
        </Pane>
      </div>
      <div className="col settings-main">
        <Pane id={PANE.settings} first grow label="Settings list">
          <div className="title setting-heads">
            <span className="muted">
              setting
              <TextButton className="only-tiny" onPress={() => focusSection(PANE.normal)}>
                groups
              </TextButton>
            </span>
            <span className="muted">value</span>
            <span className="muted">applies to</span>
            <span className="muted">comes from</span>
          </div>
          <div className="list scroll setting-list" role="listbox" aria-label="Settings">
            {list.map((row) => {
              const head = row.group !== lastGroup;
              lastGroup = row.group;
              const selected = row.key === current?.key;
              const why = notHere(row);
              return (
                <Fragment key={row.key}>
                  {head ? (
                    <div data-group={row.group}>
                      <Ruled sub name={row.group} />
                    </div>
                  ) : null}
                  <Item className={why ? "prop setting faint" : "prop setting"} selected={selected} disabled={why ? true : undefined} tip={row.scope === BROWSER ? tip.text(row.name, row.tip) : tip.setting(row.key)} onSelect={() => select(row)}>
                    <span className="cut">{row.name}</span>
                    <ValueCell row={row} selected={selected} editing={selected && l.editing === row.key} />
                    <span className="muted cut">{APPLIES[row.scope] ?? row.scope}</span>
                    <span className="muted cut">{row.from}</span>
                  </Item>
                </Fragment>
              );
            })}
            {list.length === 0 ? <p className="empty">{`No setting has ${l.filter.trim()} in its name.`}</p> : null}
            {filtering ? null : <AboutRows d={d} get={get} />}
          </div>
          {current ? <Detail d={d} row={current} index={list.findIndex((row) => row.key === current.key)} count={list.length} /> : null}
        </Pane>
      </div>
    </>
  );
}
