// The one interpreter of an action's `effect`. A row of the action table says what it
// does as data; nothing else in the page turns an action into a call:
//
//   op       call the operation, with the placeholders of its arguments filled
//   setting  one step or flip of a setting, by the setting's own definition: `settings_set`
//   cycle    call the operation with one argument set to the next of its values
//   lab      open the Lab on an operation, with fields filled
//   local    the front end's own: the shell's (a view, a pane, a dialog) or the view's
//
// `resolve` is pure (the tests run every row of the table through it); `perform` does it.

import { call } from "../bus/client";
import { errorText } from "../bus/errors";
import { LOCAL, LOCAL_KIND, OP, PLACEHOLDER, SETTING, VIEW } from "../gen/ids";
import type { LocalName, PaneId, SettingKey, ViewId } from "../gen/ids";
import type { OpArgs, OpName } from "../gen/ops";
import { parseDeepLink } from "../shell/router";
import { loadModels, models } from "../store/models";
import { loadResources, resources } from "../store/resources";
import { applyDisplay, loadSettings, remember, rowOf, savedText, sameValue, settings, shownValue, stepped } from "../store/settings";
import { patch, status, ui, viewModule, viewShells } from "../store/store";
import type { BuiltinDialog, DialogSpec, WebTab } from "../store/store";
import { tables, viewDef } from "../store/tables";
import type { Action, Describe, Effect, SettingsGet, SettingsSet, SettingValue } from "../types/common";
import { focusFirstPane, focusPane, movePane, paneOf } from "./focus";

// ---- resolving: what an action means right now ----------------------------------------------

/** What the placeholders of an effect are filled from. */
export interface Context {
  view: ViewId;
  describe: Describe;
  settings: SettingsGet | null;
  /** The highlighted model's id. */
  model?: string;
  /** The run and the session of the view in front, its focused side, its unsent text. */
  run?: string;
  session?: string;
  side?: number;
  text?: string;
  /** The value now of the argument a `cycle` walks (the process's memory-guard policy). */
  cycleNow?: string | null;
}

export type Resolution =
  | { kind: "call"; op: OpName; arguments: Record<string, unknown> }
  | { kind: "setting"; key: SettingKey; scope: "session" | "saved"; value: SettingValue; limit: boolean }
  | { kind: "lab"; op: OpName; fill: Record<string, string> }
  | { kind: "local"; name: LocalName; by: "shell" | "view" }
  | { kind: "unavailable"; why: string };

/** The flag ledger in force: the setting, else its default place. */
export function ledgerOf(get: SettingsGet | null): string | undefined {
  const row = rowOf(get, SETTING.paths_flags);
  return row?.effective ?? (typeof row?.value === "string" ? row.value : undefined);
}

class Unfilled extends Error {}

function fillOne(text: string, ctx: Context, stepValue: SettingValue | undefined): unknown {
  const need = <T>(value: T | undefined, why: string): T => {
    if (value === undefined) throw new Unfilled(why);
    return value;
  };
  if (text === PLACEHOLDER.run) return need(ctx.run, "nothing has been run here yet");
  if (text === PLACEHOLDER.session) return need(ctx.session, "no conversation is open");
  if (text === PLACEHOLDER.model) return need(ctx.model, "no model is highlighted");
  if (text === PLACEHOLDER.side) return need(ctx.side, "no slot has the keyboard");
  if (text === PLACEHOLDER.text) return need(ctx.text, "nothing has been typed");
  if (text === PLACEHOLDER.value) return need(stepValue, "the value has no next step");
  if (text.startsWith(PLACEHOLDER.ledger)) return need(ledgerOf(ctx.settings), "no flag ledger is set") + text.slice(PLACEHOLDER.ledger.length);
  if (text.startsWith(PLACEHOLDER.setting_)) return need(rowOf(ctx.settings, text.slice(PLACEHOLDER.setting_.length))?.value, "the setting is not known");
  return text;
}

/** The arguments of an effect with every `$..` placeholder filled. */
export function fillArguments(value: unknown, ctx: Context, stepValue?: SettingValue): unknown {
  if (typeof value === "string") return value.startsWith("$") ? fillOne(value, ctx, stepValue) : value;
  if (Array.isArray(value)) return value.map((v) => fillArguments(v, ctx, stepValue));
  if (value && typeof value === "object") return Object.fromEntries(Object.entries(value).map(([k, v]) => [k, fillArguments(v, ctx, stepValue)]));
  return value;
}

/** The effects the shell carries out itself. Every other local effect is the view's. */
const SHELL_LOCALS = new Set<LocalName>([
  LOCAL.none,
  LOCAL.key,
  LOCAL.run,
  LOCAL.view_playground,
  LOCAL.view_arena,
  LOCAL.view_chat,
  LOCAL.view_eval,
  LOCAL.view_lab,
  LOCAL.view_settings,
  LOCAL.focus_normal,
  LOCAL.focus_prompt,
  LOCAL.focus_side,
  LOCAL.view_pane_next,
  LOCAL.view_pane_previous,
  LOCAL.view_mouse,
  LOCAL.help_explain,
  LOCAL.help_keys,
  LOCAL.help_about,
  LOCAL.help_quit,
  LOCAL.tools_groups,
  LOCAL.tools_browser,
  LOCAL.model_actions,
  LOCAL.model_run,
  LOCAL.model_chat,
  LOCAL.model_arena,
  LOCAL.retry_without_guard,
  LOCAL.cancel,
]);

export function isShellLocal(name: LocalName): boolean {
  return SHELL_LOCALS.has(name);
}

/** What an effect means in a context, without doing it. `dir` is 1 (more, the next, press)
    or -1 (less, the one before). */
export function resolveEffect(effect: Effect, dir: 1 | -1, ctx: Context, action?: Action): Resolution {
  try {
    switch (effect.kind) {
      case "op": {
        // a control whose value belongs to something else than the settings (the reply cap
        // of a conversation): the stepped value of the row's setting is the argument
        const row = action?.setting ? rowOf(ctx.settings, action.setting) : undefined;
        const next = row ? stepped(row, dir) : undefined;
        return { kind: "call", op: effect.op, arguments: fillArguments(effect.arguments, ctx, next) as Record<string, unknown> };
      }
      case "setting": {
        const row = rowOf(ctx.settings, effect.key);
        if (!row) return { kind: "unavailable", why: "the setting is not known to this server" };
        if (effect.scope === "session" && !row.settable) return { kind: "unavailable", why: `${row.name} cannot be changed for the session` };
        const value = stepped(row, dir);
        return { kind: "setting", key: effect.key, scope: effect.scope, value, limit: sameValue(value, row.value) };
      }
      case "cycle": {
        const at = effect.values.indexOf(ctx.cycleNow ?? effect.values[0] ?? "");
        const next = effect.values[(at + (dir > 0 ? 1 : effect.values.length - 1)) % effect.values.length];
        return { kind: "call", op: effect.op, arguments: { ...(fillArguments(effect.arguments, ctx) as Record<string, unknown>), [effect.arg]: next } };
      }
      case "lab": {
        const fill: Record<string, string> = {};
        for (const field of effect.fill) {
          const value = field === "model" ? ctx.model : field === "ledger" ? ledgerOf(ctx.settings) : undefined;
          if (value !== undefined) fill[field] = value;
        }
        return { kind: "lab", op: effect.op, fill };
      }
      case "local":
        return { kind: "local", name: effect.name, by: isShellLocal(effect.name) ? "shell" : "view" };
    }
  } catch (e) {
    if (e instanceof Unfilled) return { kind: "unavailable", why: e.message };
    throw e;
  }
}

export function resolve(action: Action, dir: 1 | -1, ctx: Context): Resolution {
  return resolveEffect(action.effect, dir, ctx, action);
}

/** The context of this moment, from the stores and the view in front. */
export function context(): Context | null {
  const describe = tables.get();
  if (!describe) return null;
  const view = ui.get().view;
  const filled = viewModule(view).fill?.() ?? {};
  return {
    view,
    describe,
    settings: settings.get(),
    model: models.get().current || undefined,
    cycleNow: resources.get()?.status.policy.process ?? null,
    ...filled,
  };
}

// ---- the shell's own commands ---------------------------------------------------------------

/** Brings a view to the front: the address follows (`#/arena`), the last view is remembered. */
export function setView(view: ViewId): void {
  const cur = ui.get();
  const from = cur.view;
  closeFloats();
  if (from === view && !cur.exploreOpen && !cur.webTab) return;
  viewModule(from).onLeave?.();
  patch(ui, { view, exploreOpen: false, webTab: null, message: "", messageKind: "", pane: null });
  viewModule(view).onEnter?.();
  try {
    if (parseDeepLink(location.hash).route !== view) {
      history.replaceState(null, "", `#/${view}`);
    }
  } catch {
    // an address that cannot be rewritten is not worth a message
  }
  remember({ last_view: view });
}

/** Opens a web-only console workspace (`explore`, `cluster`, `harness`, `security`). */
export function openWebTab(tab: WebTab): void {
  closeFloats();
  patch(ui, { webTab: tab, exploreOpen: tab === "explore", message: "", messageKind: "", pane: null });
  try {
    if (parseDeepLink(location.hash).route !== tab) {
      history.replaceState(null, "", `#/${tab}`);
    }
  } catch {
    // ignore
  }
}

/** Opens the web-only 3D Observatory workspace (`#/explore`). */
export function openExplore(): void {
  openWebTab("explore");
}

/** Closes what floats: the menu, the balloon, the dialog. */
export function closeFloats(): void {
  const { menu, balloon, dialog } = ui.get();
  // a list of choices that was being walked showed each one: what is in force comes back
  const got = settings.get();
  if (menu?.list.kind === "choices" && got) applyDisplay(got);
  if (menu || balloon || dialog) patch(ui, { menu: null, balloon: null, dialog: null });
}

/** Opens a dialog (one at a time; a menu or a balloon that was open closes). */
export function openDialog(dialog: DialogSpec | BuiltinDialog): void {
  closeFloats();
  patch(ui, { dialog });
}

/** Run, or Stop while the view runs: the button, Enter, the view's menu. */
export function runStop(): void {
  const view = ui.get().view;
  const module = viewModule(view);
  const describe = tables.get();
  const name = describe ? viewDef(describe, view).name : view;
  if (viewShells.get()[view].running) {
    if (module.stop) module.stop();
    return;
  }
  if (!module.run) {
    status(`Nothing runs from ${name}.`);
    return;
  }
  module.run();
}

let lastExplain = 0;

/** Explain what has the keyboard, in a balloon; again within a few seconds: every key. */
export function explain(): void {
  const now = Date.now();
  if (ui.get().balloon && now - lastExplain < 4000) {
    openDialog({ builtin: "keys" });
    return;
  }
  lastExplain = now;
  const el = document.activeElement;
  const target = el?.closest<HTMLElement>("[data-tip]") ?? el?.querySelector<HTMLElement>('[aria-selected="true"][data-tip]') ?? paneOf(el)?.querySelector<HTMLElement>("[data-tip]") ?? null;
  if (!target?.dataset.tip) {
    status("Nothing here has more to say. Help, All keys lists every key.");
    return;
  }
  // a pane is explained at its title, not somewhere down its length
  const at = (target.matches("[data-pane]") ? target.querySelector(".title, .ruled") : null) ?? target;
  patch(ui, { balloon: { tip: target.dataset.tip, at: at.getBoundingClientRect() } });
}

function viewOf(name: LocalName): ViewId | undefined {
  if (!name.startsWith(LOCAL_KIND.view_)) return undefined;
  const id = name.slice(LOCAL_KIND.view_.length);
  return Object.values(VIEW).find((v) => v === id);
}

function shellLocal(name: LocalName, dir: 1 | -1, action: Action | undefined): void {
  const go = viewOf(name);
  if (go) return setView(go);
  if (name.startsWith(LOCAL_KIND.focus_)) {
    if (!focusPane(name.slice(LOCAL_KIND.focus_.length) as PaneId)) status(`${action?.label ?? "That pane"} is not on screen in this view yet.`);
    return;
  }
  switch (name) {
    case LOCAL.run:
      return runStop();
    case LOCAL.view_pane_next:
      return movePane(1);
    case LOCAL.view_pane_previous:
      return movePane(-1);
    case LOCAL.view_mouse:
      return status("Mouse: a browser always has the pointer and text selection; this entry is the terminal's.");
    case LOCAL.tools_browser:
      return status("Open in a browser: this page is the app in a browser already; this entry is the terminal's.");
    case LOCAL.help_explain:
      return explain();
    case LOCAL.help_keys:
      return openDialog({ builtin: "keys" });
    case LOCAL.help_about:
      return openDialog({ builtin: "about" });
    case LOCAL.help_quit:
      return openDialog({ builtin: "quit" });
    case LOCAL.model_actions:
      return openDialog({ builtin: "model_actions" });
    case LOCAL.tools_groups:
      patch(ui, { lab: { fill: {}, n: (ui.get().lab?.n ?? 0) + 1 } });
      return setView(VIEW.lab);
    case LOCAL.model_run: {
      // the highlighted model runs where models run: here, or in the playground
      const here = ui.get().view;
      if (here !== VIEW.playground && here !== VIEW.arena) setView(VIEW.playground);
      const own = viewModule(ui.get().view).locals?.[name];
      return own ? own(dir) : runStop();
    }
    case LOCAL.model_chat:
    case LOCAL.model_arena: {
      const to = name === LOCAL.model_chat ? VIEW.chat : VIEW.arena;
      setView(to);
      const own = viewModule(to).locals?.[name];
      if (own) own(dir);
      return;
    }
    default:
      // none, key, retry_without_guard, cancel: a hint, or an answer of a dialog that the
      // dialog's own code carries out
      return;
  }
}

// ---- performing --------------------------------------------------------------------------------

function plain(label: string): string {
  return label.replace(/…$/, "");
}

/** What the status line says after an operation of the action table answered. */
function said(label: string, op: OpName, result: unknown): string {
  if (op === OP.settings_set) {
    const where = savedText(result as SettingsSet);
    return where ? `${label}: ${where}` : label;
  }
  if (op === OP.models) return `${label}: ${models.get().list.length} found`;
  const report = (result as { report?: unknown }).report;
  return typeof report === "string" ? `${label}: ${report}` : label;
}

async function callFor(action: Action | undefined, label: string, op: OpName, args: Record<string, unknown>, scope?: string): Promise<void> {
  const view = ui.get().view;
  try {
    const result = await call(op, args as OpArgs[OpName], scope ? { scope } : {});
    if (op === OP.models) await loadModels();
    if (op === OP.settings_set) await loadSettings();
    if (op === OP.resources_policy) await loadResources();
    if (op === OP.model_info && action) openDialog({ builtin: "config", info: result });
    viewModule(view).onResult?.(op, result);
    const policy = op === OP.resources_policy ? ` = ${resources.get()?.effective_policy ?? ""}` : "";
    status(said(label, op, result) + policy);
  } catch (e) {
    status(`${label}: ${errorText(e)}`, "error");
  }
}

/** Carries out an effect: an action's, or a dialog answer's (`scope` is the memory-guard
    scope such an answer is made in). */
export async function performEffect(effect: Effect, dir: 1 | -1, label: string, action?: Action, scope?: string): Promise<void> {
  const ctx = context();
  if (!ctx) return;
  const r = resolveEffect(effect, dir, ctx, action);
  switch (r.kind) {
    case "unavailable":
      status(`${label}: ${r.why}.`);
      return;
    case "call":
      await callFor(action, label, r.op, r.arguments, scope);
      return;
    case "setting": {
      const row = rowOf(ctx.settings, r.key);
      if (!row) return;
      if (r.limit) {
        status(`${row.name} is at its limit: ${shownValue(row)}`);
        return;
      }
      try {
        const answer = await call(OP.settings_set, { values: { [r.key]: r.value }, scope: r.scope });
        const got = await loadSettings();
        const now = rowOf(got, r.key);
        const where = savedText(answer);
        status(`${row.name} = ${now ? shownValue(now) : shownValue(row, r.value)}${where ? `   (${where})` : ""}`);
        viewModule(ctx.view).onSetting?.(r.key, r.value);
      } catch (e) {
        status(`${row.name}: ${errorText(e)}`, "error");
      }
      return;
    }
    case "lab":
      patch(ui, { lab: { op: r.op, fill: r.fill, n: (ui.get().lab?.n ?? 0) + 1 } });
      setView(VIEW.lab);
      return;
    case "local": {
      if (r.by === "shell") return shellLocal(r.name, dir, action);
      const own = viewModule(ctx.view).locals?.[r.name];
      if (own) own(dir);
      else status(`${label}: not available in this view yet.`);
      return;
    }
  }
}

/** Does an action: a key, a menu entry, a control of the strip. */
export function perform(action: Action, dir: 1 | -1 = 1): Promise<void> {
  const describe = tables.get();
  // the run button's entry reads Stop while the view runs: the label of the moment
  const label = plain(action.label || (describe ? viewDef(describe, ui.get().view).name : ""));
  return performEffect(action.effect, dir, label, action);
}

export { focusFirstPane };
