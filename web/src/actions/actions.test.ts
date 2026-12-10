import { describe, expect, it } from "vitest";
import { fixtures } from "../bus/fake";
import forms from "../fixtures/forms.json";
import { ACTION, LOCAL, OP, PLACEHOLDER, SETTING, VIEW } from "../gen/ids";
import type { ViewId } from "../gen/ids";
import { viewModule } from "../store/store";
import { actionOf, appliesTo } from "../store/tables";
import type { Action } from "../types/common";
import { fillArguments, isShellLocal, ledgerOf, resolve } from "./effects";
import type { Context } from "./effects";
import { bindingOf, isBrowsers, isClaimed, isTextEditing, isTyped, keyOf, keysOf, platformOf, shownKeys } from "./keys";

const d = fixtures.describe;
const ctx = (view: ViewId, more: Partial<Context> = {}): Context => ({ view, describe: d, settings: fixtures.settings, model: "tiny-dense", run: "run-1", session: "chat-1", side: 0, text: "typed", cycleNow: null, ...more });
const fields = forms as unknown as Record<string, { fields: { children?: { key: string }[] } }>;

/** The local effects a view owns: the packages W3 and W4 register a handler for each. */
const OF_THE_VIEWS = new Set<string>(d.actions.filter((a) => a.effect.kind === "local").map((a) => (a.effect.kind === "local" ? a.effect.name : "")).filter((name) => !isShellLocal(name as never)));

describe("effects", () => {
  it("resolve every row of the action table to a well-typed call, a setting, the lab or a local effect", () => {
    const ops = new Set<string>(Object.values(OP));
    let calls = 0;
    for (const action of d.actions) {
      const views = action.views.length ? action.views : d.views.map((v) => v.id);
      for (const view of views) {
        for (const dir of [1, -1] as const) {
          const r = resolve(action, dir, ctx(view));
          expect(r.kind, `${action.id || action.shown} in ${view}`).not.toBe("unavailable");
          if (r.kind === "call") {
            calls += 1;
            expect(ops.has(r.op)).toBe(true);
            // no placeholder is left, and every argument is one the operation's form has
            expect(JSON.stringify(r.arguments)).not.toContain("$");
            const known = new Set((fields[r.op]?.fields.children ?? []).map((f) => f.key));
            for (const name of Object.keys(r.arguments)) expect(known.has(name), `${r.op}.${name}`).toBe(true);
          }
          if (r.kind === "setting") expect(fixtures.settings.settings.some((s) => s.key === r.key)).toBe(true);
          if (r.kind === "lab") expect(ops.has(r.op)).toBe(true);
          if (r.kind === "local") expect(r.by === "shell" || OF_THE_VIEWS.has(r.name)).toBe(true);
        }
      }
    }
    expect(calls).toBeGreaterThan(30);
  });

  it("leave no local effect without a handler: the shell's, or one the views are named for", () => {
    const locals = d.actions.flatMap((a) => (a.effect.kind === "local" ? [a.effect.name] : []));
    for (const name of new Set(locals)) expect(isShellLocal(name) || OF_THE_VIEWS.has(name)).toBe(true);
    // what the shell does not do belongs to a view, by the id's own first word
    for (const name of OF_THE_VIEWS) expect(/^(arena|chat|eval|lab|settings|flags|model|prompt)\./.test(name), name).toBe(true);
    // the dialogs' own answers
    for (const choices of Object.values(d.dialogs.memory_guard)) {
      for (const choice of choices) if (choice.effect.kind === "local") expect(isShellLocal(choice.effect.name)).toBe(true);
    }
    // a placeholder view has registered nothing
    expect(viewModule(VIEW.playground)).toEqual({});
  });

  it("fill the placeholders from the view in front, and say what is missing", () => {
    const clear = actionOf(d, ACTION.output_clear, VIEW.playground) as Action;
    expect(resolve(clear, 1, ctx(VIEW.playground))).toEqual({ kind: "call", op: OP.run_close, arguments: { run_id: "run-1" } });
    expect(resolve(clear, 1, ctx(VIEW.playground, { run: undefined }))).toEqual({ kind: "unavailable", why: "nothing has been run here yet" });

    const flag = actionOf(d, ACTION.flags_export, VIEW.lab) as Action;
    const ledger = ledgerOf(fixtures.settings);
    expect(ledger).toBe("tests/fixtures/root_tiny/flags");
    expect(resolve(flag, 1, ctx(VIEW.lab))).toEqual({ kind: "call", op: OP.flags_export, arguments: { ledger, out_dir: `${ledger}/export` } });

    const winner = actionOf(d, ACTION.flags_good, VIEW.arena) as Action;
    expect(resolve(winner, 1, ctx(VIEW.arena, { side: 2 }))).toMatchObject({ kind: "call", op: OP.run_flag, arguments: { winner: 2, run_id: "run-1" } });

    const config = actionOf(d, ACTION.model_config, VIEW.eval) as Action;
    expect(resolve(config, 1, ctx(VIEW.eval))).toEqual({ kind: "call", op: OP.model_info, arguments: { model: "tiny-dense", weights: false } });
    expect(resolve(config, 1, ctx(VIEW.eval, { model: undefined })).kind).toBe("unavailable");

    expect(fillArguments({ a: [PLACEHOLDER.text, { b: `${PLACEHOLDER.setting_}${SETTING.sampling_seed}` }], c: 1 }, ctx(VIEW.chat))).toEqual({ a: ["typed", { b: 42 }], c: 1 });
  });

  it("step a setting, hand the stepped value to a call that owns it, and walk a cycle", () => {
    const temperature = actionOf(d, ACTION.sampling_temperature, VIEW.playground) as Action;
    expect(resolve(temperature, 1, ctx(VIEW.playground))).toEqual({ kind: "setting", key: SETTING.sampling_temperature, scope: "session", value: 0.8, limit: false });
    expect(resolve(temperature, -1, ctx(VIEW.playground))).toMatchObject({ value: 0.6 });

    // "max new tokens" doubles and halves: the step is the setting's own, read from its row
    const max = actionOf(d, ACTION.sampling_max, VIEW.playground) as Action;
    expect(resolve(max, 1, ctx(VIEW.playground))).toEqual({ kind: "setting", key: SETTING.sampling_max_tokens, scope: "session", value: 256, limit: false });
    expect(resolve(max, -1, ctx(VIEW.playground))).toMatchObject({ value: 64 });

    // the chat's reply cap belongs to the conversation: the value one step of the cap's own
    // away (8 more, 8 fewer) is the argument of the call
    const cap = actionOf(d, ACTION.sampling_max, VIEW.chat) as Action;
    expect(resolve(cap, 1, ctx(VIEW.chat))).toEqual({ kind: "call", op: OP.chat_edit, arguments: { session_id: "chat-1", op: "set_config", args: { reply_cap: 136 } } });
    expect(resolve(cap, -1, ctx(VIEW.chat))).toMatchObject({ arguments: { args: { reply_cap: 120 } } });

    const guard = actionOf(d, ACTION.tools_memory_guard, VIEW.lab) as Action;
    const policy = (now: string | null) => (resolve(guard, 1, ctx(VIEW.lab, { cycleNow: now })) as unknown as { arguments: { policy: string } }).arguments.policy;
    expect([policy(null), policy("off"), policy("enforce")]).toEqual(["off", "enforce", "clear"]);

    const info = actionOf(d, ACTION.model_info, VIEW.playground) as Action;
    expect(resolve(info, 1, ctx(VIEW.playground))).toEqual({ kind: "lab", op: OP.model_info, fill: { model: "tiny-dense" } });
    const run = actionOf(d, ACTION.run, VIEW.eval) as Action;
    expect(resolve(run, 1, ctx(VIEW.eval))).toEqual({ kind: "local", name: LOCAL.run, by: "shell" });
  });
});

describe("keys", () => {
  it("reads a keyboard event in the table's notation", () => {
    expect(keyOf({ key: "q" })).toBe("q");
    expect(keyOf({ key: "Q", shiftKey: true })).toBe("Q");
    expect(keyOf({ key: "?", shiftKey: true })).toBe("?");
    expect(keyOf({ key: "r", code: "KeyR", ctrlKey: true })).toBe("Ctrl-R");
    expect(keyOf({ key: "®", code: "KeyR", altKey: true })).toBe("Alt-R");
    expect(keyOf({ key: "Tab", shiftKey: true })).toBe("Shift-Tab");
    expect(keyOf({ key: "Escape" })).toBe("Esc");
    expect(keyOf({ key: " " })).toBe("Space");
    expect(keyOf({ key: "Delete" })).toBe("Del");
    expect(keyOf({ key: "ArrowLeft" })).toBe("Left");
    expect(keyOf({ key: "PageDown" })).toBe("PgDn");
    expect(keyOf({ key: "F5" })).toBe("F5");
    expect(keyOf({ key: "Enter" })).toBe("Enter");
    // the browser's own: Command or the Windows key, and a modifier alone
    expect(keyOf({ key: "r", code: "KeyR", metaKey: true })).toBe("");
    expect(keyOf({ key: "Shift", shiftKey: true })).toBe("");
    expect(platformOf("MacIntel")).toBe("mac");
    expect(platformOf("Win32")).toBe("other");
    expect(platformOf("Linux x86_64")).toBe("other");
  });

  it("claims its chords everywhere and leaves undo to a text box", () => {
    for (const key of ["F1", "F10", "F3", "F7", "F8", "F9", "Ctrl-S", "Ctrl-O", "Ctrl-P", "Ctrl-E", "Ctrl-G", "Ctrl-Y"]) expect(isClaimed(key)).toBe(true);
    for (const key of ["F5", "F11", "F12", "Ctrl-R", "Ctrl-C", "Ctrl-Z", "q", "Tab"]) expect(isClaimed(key)).toBe(false);
    expect(isTextEditing("Ctrl-Z")).toBe(true);
    expect(isTextEditing("Ctrl-Y")).toBe(false);
    expect(isTyped("a")).toBe(true);
    expect(isTyped("Ctrl-R")).toBe(false);
    expect(isTyped("F5")).toBe(false);
  });

  it("maps the table's keys and their browser twins to the same action on each platform", () => {
    for (const on of ["mac", "other"] as const) {
      for (const view of d.views) {
        const seen = new Map<string, Action>();
        for (const action of d.actions) {
          if (!appliesTo(action, view.id) || !action.id) continue;
          const effect = action.effect;
          if (effect.kind === "local" && (effect.name === LOCAL.none || effect.name === LOCAL.key)) continue;
          const { more, less } = keysOf(action, on);
          for (const [keys, dir] of [[more, 1], [less, -1]] as const) {
            for (const key of keys) {
              const bound = bindingOf(d, view.id, key, on);
              // the key does this action, or an earlier row of the table has it in this view
              expect(bound, `${key} in ${view.id} on ${on}`).not.toBeNull();
              if (!seen.has(key)) {
                expect(bound?.action).toBe(action);
                expect(bound?.dir).toBe(dir);
                seen.set(key, action);
              } else expect(bound?.action).toBe(seen.get(key));
              expect(isBrowsers(key, on)).toBe(false);
            }
          }
        }
      }
    }
  });

  it("gives the browser's five chords a twin off the Mac, and Quit no key anywhere", () => {
    const regenerate = actionOf(d, ACTION.chat_regenerate, VIEW.chat) as Action;
    expect(keysOf(regenerate, "mac").more).toEqual(["Ctrl-R"]);
    expect(keysOf(regenerate, "other").more).toEqual(["Alt-R"]);
    expect(shownKeys(regenerate, "other")).toBe("Alt-R");
    expect(bindingOf(d, VIEW.chat, "Ctrl-R", "other")).toBeNull();
    expect(bindingOf(d, VIEW.chat, "Alt-R", "other")?.action).toBe(regenerate);
    expect(bindingOf(d, VIEW.chat, "Ctrl-R", "mac")?.action).toBe(regenerate);

    const good = actionOf(d, ACTION.flags_good, VIEW.playground) as Action;
    expect(keysOf(good, "mac").more).toEqual(["F5", "g"]);
    expect(keysOf(good, "other").more).toEqual(["g"]);
    expect(bindingOf(d, VIEW.arena, "w", "other")?.action.id).toBe(ACTION.flags_good);

    const quit = actionOf(d, ACTION.help_quit, VIEW.lab) as Action;
    expect(keysOf(quit, "mac")).toEqual({ more: [], less: [] });
    expect(shownKeys(quit, "other")).toBe("");
    for (const on of ["mac", "other"] as const) {
      expect(bindingOf(d, VIEW.lab, "Ctrl-C", on)).toBeNull();
      // Tab stays the browser's: the panes are its tab stops
      expect(bindingOf(d, VIEW.playground, "Tab", on)).toBeNull();
      expect(bindingOf(d, VIEW.playground, "F12", on)).toBeNull();
    }
    const less = bindingOf(d, VIEW.playground, "T", "mac");
    expect(less?.action.id).toBe(ACTION.sampling_temperature);
    expect(less?.dir).toBe(-1);
    expect(bindingOf(d, VIEW.settings, "t", "mac")).toBeNull();
    expect(bindingOf(d, VIEW.eval, "4", "other")?.action.id).toBe(ACTION.view_eval);
  });
});
