// Chat: work (the transcript, then the message) / State (a panel below 900 px).
//
// The conversation lives in the core (`chat_open`): every turn is `chat_send`, the reply is
// written by the events of the conversation's topic, and the State panel is the `panel`
// block of `chat_state`, read again after everything that changes it. The panel's edits are
// `chat_edit`. The strip's sampling values are settings of the session, and the
// conversation owns its own: a change of one is sent to the conversation too.

import { useEffect, useRef, useState } from "react";
import type { KeyboardEvent, ReactNode } from "react";
import { ledgerOf, perform, runStop } from "../actions/effects";
import { focusPane } from "../actions/focus";
import { bindingOf, keyOf, platform } from "../actions/keys";
import { call } from "../bus/client";
import { errorText, isBusError } from "../bus/errors";
import { Meter } from "../controls/Meter";
import { Pane } from "../controls/Pane";
import { Ruled } from "../controls/Ruled";
import { TextButton } from "../controls/TextButton";
import { tip } from "../controls/tip";
import { Title } from "../controls/Title";
import { mediaMatches, scrollByKey, useMedia } from "../controls/Tokens";
import { openContextView } from "../dialogs/ContextView";
import { openFlagDialog } from "../dialogs/Flag";
import { askMemoryGuard, refusalItems, refusalOf } from "../dialogs/MemoryGuard";
import { openTokenPalette } from "../dialogs/TokenPalette";
import { ACTION, GUARD_DIALOG, LOCAL, OP, PANE, SETTING, VALUE, VIEW } from "../gen/ids";
import type { ActionId, SettingKey } from "../gen/ids";
import type { OpArgs, OpName } from "../gen/ops";
import { FlagButtons, RunSettings } from "../panels/Inspector";
import { chat, edit, followChat, includeLog, message, openChat, reload, resetChat, send, setMessage, shownTurns, stopReply } from "../store/chat";
import type { ChatMirror } from "../store/chat";
import { currentModel, highlight, models, runnable } from "../store/models";
import { bytes } from "../store/resources";
import { planDefaults } from "../store/runs";
import { rowOf, settings, shownValue, stepped } from "../store/settings";
import { createStore, patch, registerView, setViewShell, status, ui, useStore } from "../store/store";
import { actionOf, tables } from "../store/tables";
import type { ChatConfig, ChatEdit, ChatFlagResult, ChatState } from "../types/chat";
import type { SettingsGet, SettingValue } from "../types/common";
import "../styles/views-run.css";

// ---- the view's own state: presentation only -----------------------------------------------------

type SectionId = "identity" | "context" | "memory" | "episodes" | "tools" | "session" | "tokens" | "notes" | "log";

interface Local {
  /** Raw replies: tags and special tokens as the model wrote them. */
  raw: boolean;
  /** Which sections of the State panel are unfolded. */
  open: Record<SectionId, boolean>;
  /** The cursor of the State panel: the key of a section header or of a row. */
  at: string;
  /** The row whose value is being edited. */
  editing: string;
  /** Session stands first. */
  sessionTop: boolean;
}

const local = createStore<Local>({
  raw: false,
  open: { identity: true, context: true, memory: true, episodes: true, tools: true, session: false, tokens: false, notes: false, log: false },
  at: "head:identity",
  editing: "",
  sessionTop: false,
});

function act(id: ActionId, dir: 1 | -1 = 1): void {
  const d = tables.get();
  const action = d ? actionOf(d, id, VIEW.chat) : undefined;
  if (action) void perform(action, dir);
}

function plural(n: number, word: string): string {
  return `${n} ${word}${n === 1 ? "" : "s"}`;
}

function signed(n: number): string {
  return n >= 0 ? `+${n}` : String(n);
}

function messageBox(): HTMLTextAreaElement | null {
  return document.querySelector<HTMLTextAreaElement>(`[data-pane="${PANE.prompt}"] textarea`);
}

function transcriptBox(): HTMLElement | null {
  return document.querySelector<HTMLElement>(`[data-pane="${PANE.normal}"] .scroll`);
}

// ---- the conversation and the strip ------------------------------------------------------------------

/** The Chat settings a new conversation starts with, as `chat_open` takes them. */
const CONFIG: [keyof ChatConfig, SettingKey][] = [
  ["ctx_cap", SETTING.chat_ctx_cap],
  ["kv_mode", SETTING.chat_kv_mode],
  ["history", SETTING.chat_history],
  ["reply_cap", SETTING.chat_reply_cap],
  ["stop", SETTING.chat_stop],
  ["card", SETTING.chat_card],
  ["episodes", SETTING.chat_episodes],
  ["heuristics", SETTING.chat_heuristics],
  ["exec_tags", SETTING.chat_exec_tags],
  ["sim_tools", SETTING.chat_sim_tools],
  ["auto_episode", SETTING.chat_auto_episode],
  ["system", SETTING.chat_system],
];

function numberOf(get: SettingsGet | null, key: SettingKey): number | undefined {
  const v = rowOf(get, key)?.value;
  return typeof v === "number" ? v : undefined;
}

/** The seed of the conversation as the strip has it: one number for every turn, or none
    (a seed is drawn per turn). */
function seedOf(get: SettingsGet | null): number | null {
  return rowOf(get, SETTING.chat_seed_random)?.value === true ? null : (numberOf(get, SETTING.sampling_seed) ?? null);
}

function openArguments(): OpArgs["chat_open"] | null {
  const model = currentModel();
  if (!model || !runnable(model)) return null;
  const get = settings.get();
  const config: Record<string, SettingValue> = {};
  for (const [name, key] of CONFIG) {
    const value = rowOf(get, key)?.value;
    // (the context cap's word for "the model's own" is the default: left out)
    if (value === undefined || value === null || (name === "ctx_cap" && typeof value !== "number")) continue;
    config[name] = value;
  }
  const seed = seedOf(get);
  return { model: model.id, variant: planDefaults(get), config: config as OpArgs["chat_open"]["config"], temperature: numberOf(get, SETTING.sampling_temperature), top_p: numberOf(get, SETTING.sampling_top_p), ...(seed === null ? {} : { seed }) };
}

function paceNow(): boolean {
  return rowOf(settings.get(), SETTING.tui_pace)?.value === true;
}

function failed(what: string, e: unknown): void {
  if (isBusError(e) && e.kind === "cancelled") return;
  status(`${what}: ${errorText(e)}`, "error");
}

/** An edit of the conversation, with what the status line says when it did not happen. */
function change(op: OpArgs["chat_edit"]["op"], args?: OpArgs["chat_edit"]["args"], said?: string): void {
  edit(op, args)
    .then(() => {
      if (said) status(said);
    })
    .catch((e: unknown) => failed(op, e));
}

let opening = false;
let restored = false;

/** Opens the conversation (or finds the one this window kept). `ask`: a refusal of the
    memory guard opens its dialog; without it the status line says so and Send asks again. */
async function ensure(ask: boolean, force = false): Promise<boolean> {
  if (chat.get().sessionId) return true;
  if (opening) return false;
  opening = true;
  try {
    const had = chat.get().phase;
    const ok = await openChat(openArguments, force);
    if (!ok) {
      status(chat.get().error || "the conversation could not be opened", "warn");
      return false;
    }
    const state = chat.get().state;
    if (!restored && had === "none" && state && state.model_id !== currentModel()?.id) {
      // a conversation found again after a reload: its model is the one that is talked to
      highlight(state.model_id);
    }
    restored = true;
    // the conversation paces its replies as the strip says (a regenerate reads it there)
    if (paceNow() && state?.panel?.pace !== true) change("set_sampling", { pace: true });
    return true;
  } catch (e) {
    const refusal = refusalOf(e);
    if (!refusal) {
      failed("the conversation was not opened", e);
      return false;
    }
    status("the conversation was not opened: refused by the memory guard. Send asks again.", "warn");
    if (ask) {
      askMemoryGuard({
        kind: GUARD_DIALOG.rerun,
        lead: "The conversation was not opened.",
        text: refusal.message ?? "The memory guard refused this conversation.",
        items: refusalItems(refusal, "chat"),
        retry: (again) => {
          opening = false;
          void ensure(true, again).then((ok) => {
            if (ok && message.get().trim()) void sendMessage();
          });
        },
        cancelled: "nothing was opened: nothing was loaded",
        place: "for the playground, chat and eval views",
      });
    }
    return false;
  } finally {
    opening = false;
  }
}

async function sendMessage(force = false): Promise<void> {
  const text = message.get().trim();
  if (!text) return status("Type a message first.");
  if (!(await ensure(true))) return;
  setMessage("");
  status(`replying${paceNow() ? ", paced as the N64" : ""}`);
  try {
    const turn = await send(text, paceNow(), force);
    if (turn?.notice) status(turn.notice, "warn");
    else if (turn) status(turn.stop === "stopped" ? `stopped: ${plural(turn.stats?.generated ?? 0, "token")} kept` : `reply finished: ${turn.stop ?? "done"}`);
  } catch (e) {
    const refusal = refusalOf(e);
    // nothing was sent: the message goes back into the box
    if (!message.get()) setMessage(text);
    if (!refusal) return failed("not sent", e);
    status("not sent: refused by the memory guard", "warn");
    askMemoryGuard({
      kind: GUARD_DIALOG.rerun,
      lead: "This turn was not started.",
      text: refusal.message ?? "The memory guard refused this turn.",
      items: refusalItems(refusal, "chat"),
      retry: (again) => void sendMessage(again),
      cancelled: "turn cancelled: nothing was reserved",
      place: "for the playground, chat and eval views",
    });
  }
}

function stop(): void {
  void stopReply();
}

/** Brings the conversation's own sampling values in line with the strip's, where they
    differ: after "Back to my defaults", which changes several at once, and on coming back
    to the view (the strip may have been changed from another one). */
function syncSampling(): void {
  const state = chat.get().state;
  if (!state) return;
  const get = settings.get();
  const want = { temperature: numberOf(get, SETTING.sampling_temperature), top_p: numberOf(get, SETTING.sampling_top_p), seed: seedOf(get), pace: paceNow() };
  const args: NonNullable<OpArgs["chat_edit"]["args"]> = {};
  if (want.temperature !== undefined && Math.abs(want.temperature - state.temperature) > 1e-6) args.temperature = want.temperature;
  if (want.top_p !== undefined && Math.abs(want.top_p - state.top_p) > 1e-6) args.top_p = want.top_p;
  if (want.seed !== state.seed) args.seed = want.seed;
  if (state.panel && want.pace !== state.panel.pace) args.pace = want.pace;
  if (Object.keys(args).length) change("set_sampling", args);
  const variant = planDefaults(get);
  if (state.variant.quant !== variant.quant || (variant.top_k !== undefined && state.variant.top_k !== variant.top_k)) change("set_model", { model: state.model_id, variant });
}

/** A value of the strip was stepped: the conversation is told (the action table says only
    that the setting changes). */
function onSetting(key: string, value: unknown): void {
  const state = chat.get().state;
  if (!state) return;
  const get = settings.get();
  switch (key) {
    case SETTING.sampling_temperature:
      return change("set_sampling", { temperature: value as number });
    case SETTING.sampling_top_p:
      return change("set_sampling", { top_p: value as number });
    case SETTING.sampling_seed:
      if (rowOf(get, SETTING.chat_seed_random)?.value !== true) change("set_sampling", { seed: value as number });
      return;
    case SETTING.chat_seed_random:
      return change("set_sampling", { seed: value === true ? null : (numberOf(get, SETTING.sampling_seed) ?? null) });
    case SETTING.tui_pace:
      return change("set_sampling", { pace: value === true });
    case SETTING.sampling_precision:
    case SETTING.sampling_top_k:
      return change("set_model", { model: state.model_id, variant: planDefaults(get) });
    default:
      return;
  }
}

function onResult(op: OpName, result: unknown): void {
  if (op === OP.settings_set) return syncSampling();
  if (op === OP.chat_flag) {
    void reload();
    const receipt = (result as ChatFlagResult).report;
    if (receipt?.ledger) setTimeout(() => status(`${receipt.flag?.kind === "pair" ? "pair recorded" : `reply flagged ${receipt.flag?.label ?? ""}`} → ${receipt.ledger} (${plural(receipt.records, "flag")})`), 0);
    return;
  }
  if (op !== OP.chat_edit) return;
  void reload();
  const r = result as ChatEdit;
  if (r.undone) {
    // the message of the turn that was taken back is in the box again
    setMessage(r.undone.user);
    setTimeout(() => {
      status("turn taken back: your message is in the box again");
      messageBox()?.focus();
    }, 0);
  } else if (r.replaced) {
    setMessage("");
    setTimeout(() => status("scripted reply in place, its tags ran. F3 records the reply it replaced and yours as a pair."), 0);
  } else if (r.turn) {
    // a regenerated reply: how it ended
    const turn = r.turn;
    setTimeout(() => status(turn.notice ?? (turn.stop === "stopped" ? `stopped: ${plural(turn.stats?.generated ?? 0, "token")} kept` : `reply finished: ${turn.stop ?? "done"}`), turn.notice ? "warn" : ""), 0);
  }
  // the reply cap is the conversation's: the strip shows the setting, so the setting follows
  const cap = r.config?.reply_cap;
  if (typeof cap === "number" && rowOf(settings.get(), SETTING.chat_reply_cap)?.value !== cap) {
    call(OP.settings_set, { values: { [SETTING.chat_reply_cap]: cap }, scope: "session" }).catch(() => undefined);
  }
}

function otherModel(by: 1 | -1): void {
  const list = models.get().list.filter(runnable);
  if (list.length === 0) return;
  const at = list.findIndex((m) => m.id === (chat.get().state?.model_id ?? models.get().current));
  const next = list[(Math.max(0, at) + by + list.length) % list.length];
  if (!next) return;
  highlight(next.id);
  talkTo(next.id, next.display_name);
}

function talkTo(id: string, name: string): void {
  const state = chat.get().state;
  if (!state || state.model_id === id) return;
  if (chat.get().running) stop();
  change("set_model", { model: id, variant: planDefaults(settings.get()) }, `talking to ${name}: the conversation and the memory stay`);
}

function insertToken(token: string): void {
  const box = messageBox();
  const text = message.get();
  const from = box?.selectionStart ?? text.length;
  const to = box?.selectionEnd ?? from;
  setMessage(text.slice(0, from) + token + text.slice(to));
  setTimeout(() => {
    const again = messageBox();
    if (!again) return;
    again.focus();
    again.selectionStart = again.selectionEnd = from + token.length;
  }, 0);
}

function lastFlag(m: ChatMirror): string {
  const turns = m.state?.transcript ?? [];
  return m.state?.panel?.flags.find((f) => f.turn === turns.length - 1)?.label ?? "";
}

function flagDialog(): void {
  const m = chat.get();
  const turns = m.state?.transcript ?? [];
  if (!m.sessionId || turns.length === 0) return status("Nothing to flag: there is no reply yet.");
  if (m.running) return status("Wait for the reply to finish, or stop it, before flagging it.");
  openFlagDialog({
    sessionId: m.sessionId,
    model: currentModel()?.display_name ?? m.state?.model_id ?? "",
    flagged: lastFlag(m),
    windowTurns: m.state?.panel?.window.length ?? 0,
    ledger: ledgerOf(settings.get()) ?? "",
    onSaved: () => void reload(),
  });
}

/** Records the reply that "Send as Lain" replaced, with the correction, as a pair. (The
    action table's row for it leaves out the label the operation requires, so the call is
    made here with it until the row carries it.) */
function recordPair(): void {
  const m = chat.get();
  if (!m.state?.panel?.replaced) return status("Nothing to pair: Send as Lain replaces a reply first.");
  const ledger = ledgerOf(settings.get());
  if (!ledger) return status("Record the pair: no flag ledger is set.");
  call(OP.chat_flag, { session_id: m.sessionId, scope: "replaced", label: "bad", ledger })
    .then((r) => {
      status(`pair recorded → ${r.report?.ledger ?? ledger}`);
      void reload();
    })
    .catch((e: unknown) => failed("pair not recorded", e));
}

/** `+ good` / `- bad` under a reply: the last reply is the action table's own flag; an
    earlier one names its turn. */
function flagTurn(place: number, label: "good" | "bad"): void {
  const m = chat.get();
  const turns = m.state?.transcript ?? [];
  if (place === turns.length - 1) return act(label === "good" ? ACTION.flags_good : ACTION.flags_bad);
  const ledger = ledgerOf(settings.get());
  if (!ledger) return status("Flag: no flag ledger is set.");
  call(OP.chat_flag, { session_id: m.sessionId, scope: "reply", turn: place, label, ledger })
    .then((r) => {
      status(`reply flagged ${label} → ${r.report?.ledger ?? ledger}`);
      void reload();
    })
    .catch((e: unknown) => failed("not flagged", e));
}

// ---- the State panel: sections, rows, the cursor --------------------------------------------------------

interface StateRow {
  key: string;
  label: string;
  value: string;
  /** How it is drawn: a labelled value, a line of words, the card, the context meter. */
  kind: "value" | "words" | "card" | "meter";
  tone?: "faint" | "muted" | "warn" | "n64";
  /** The label takes what room it needs (a long name of a setting). */
  wide?: boolean;
  fraction?: number;
  /** What the balloon says of it: a setting's own text. */
  tip?: string;
  step?: (dir: 1 | -1) => void;
  edit?: { value: string; done: (text: string) => void };
  /** Enter, where there is neither an editor nor a step. */
  press?: () => void;
  remove?: () => void;
  pin?: () => void;
}

interface Section {
  id: SectionId;
  name: string;
  meta?: string;
  rows: StateRow[];
}

function words(key: string, value: string, tone?: StateRow["tone"]): StateRow {
  return { key, label: "", value, kind: "words", tone };
}

function info(key: string, label: string, value: string, tone?: StateRow["tone"]): StateRow {
  return { key, label, value, kind: "value", tone };
}

function kib(b: number | null | undefined): string {
  return typeof b === "number" ? `${(b / 1024).toFixed(0)} KiB` : "?";
}

function numberEdit(text: string): number | null {
  const n = Number(text.trim().replace(/^\+/, ""));
  return text.trim() !== "" && Number.isInteger(n) ? n : null;
}

/** A row of the conversation's own value of a Chat setting: stepped by the setting's own
    definition from the value the conversation has. */
function configRow(state: ChatState, get: SettingsGet | null, name: keyof ChatConfig, key: SettingKey, label: string, after = ""): StateRow {
  const row = rowOf(get, key);
  const now = state.config[name] as SettingValue;
  const set = (value: SettingValue) => {
    if (name === "ctx_cap") return setCap(typeof value === "number" ? value : state.seq_len);
    change("set_config", { [name]: value } as OpArgs["chat_edit"]["args"]);
  };
  const step = row
    ? (dir: 1 | -1) => {
        const next = stepped(row, dir, now);
        if (next !== now) set(next);
        else status(`${row.name} is at its limit: ${shownValue(row, now)}`);
      }
    : undefined;
  return { key: `cfg:${name}`, label, value: `${row ? shownValue(row, now) : String(now)}${after}`, kind: "value", tip: tip.setting(key), step };
}

/** The context cap: raising it asks the memory guard for the extra bytes of the KV cache;
    a refusal opens the dialog and leaves the cap as it was. */
function setCap(cap: number, force = false): void {
  edit("set_config", { ctx_cap: cap }, force)
    .then((r) => {
      if (r?.beyond_seq_len) status(`ctx cap ${cap} is beyond the model's trained seq_len ${r.seq_len}: a what-if, not runnable on N64`, "warn");
    })
    .catch((e: unknown) => {
      const refusal = refusalOf(e);
      if (!refusal) return failed("ctx cap not changed", e);
      status(`ctx cap not raised to ${cap}: refused by the memory guard`, "warn");
      askMemoryGuard({
        kind: GUARD_DIALOG.chat_cap,
        lead: "The context cap was not raised.",
        text: refusal.message ?? "The memory guard refused this context cap.",
        items: refusalItems(refusal, "chat"),
        retry: (again) => setCap(cap, again),
        cancelled: "context cap left as it was: nothing was reserved",
        did: "context cap raised anyway",
        once: "this change only",
        place: "for the playground, chat and eval views",
      });
    });
}

function onOff(b: boolean): string {
  return b ? "on" : "off";
}

/** Every section of the State panel, top to bottom, from what the core said. */
function sectionsOf(m: ChatMirror, get: SettingsGet | null, l: Local): Section[] {
  const s = m.state;
  const p = s?.panel;
  if (!s || !p) return [];
  const none = "-";
  const identity: StateRow[] = [
    { key: "name", label: "name", value: s.user_name || "? (unknown)", kind: "value", tone: s.user_name ? undefined : "faint", edit: { value: s.user_name, done: (t) => change("set_name", { name: t.trim() || null }) } },
    { key: "nick", label: "nick", value: s.user_nick || none, kind: "value", tone: s.user_nick ? undefined : "faint", edit: { value: s.user_nick, done: (t) => change("set_nick", { nick: t.trim() || null }) } },
    info("tier", "tier", `${s.bond.tier}  (2·aff + trust = ${p.tier_score})`),
    { key: "affinity", label: "affinity", value: signed(s.bond.affinity), kind: "value", step: (d) => change("adjust_rel", { aff: d }), edit: { value: String(s.bond.affinity), done: (t) => { const v = numberEdit(t); if (v !== null) change("set_rel", { affinity: v }); } } },
    { key: "trust", label: "trust", value: signed(s.bond.trust), kind: "value", step: (d) => change("adjust_rel", { trust: d }), edit: { value: String(s.bond.trust), done: (t) => { const v = numberEdit(t); if (v !== null) change("set_rel", { trust: v }); } } },
    { key: "playful", label: "playful", value: signed(s.bond.playfulness), kind: "value", step: (d) => change("adjust_rel", { play: d }), edit: { value: String(s.bond.playfulness), done: (t) => { const v = numberEdit(t); if (v !== null) change("set_rel", { playfulness: v }); } } },
    { key: "wired", label: "wired", value: String(s.bond.wired_sync), kind: "value", step: (d) => change("adjust_rel", { wired: d }), edit: { value: String(s.bond.wired_sync), done: (t) => { const v = numberEdit(t); if (v !== null) change("set_rel", { wired_sync: v }); } } },
    { key: "mood", label: "mood", value: `${s.mood} (${p.mood_index + 1} of ${p.moods_total})`, kind: "value", step: (d) => change("set_mood", { mood: (p.mood_index + d + p.moods_total) % Math.max(1, p.moods_total) }) },
  ];

  const last = p.last_turn;
  const context: StateRow[] = [words("card-head", "card for the next turn", "muted"), p.card ? { key: "card", label: "", value: p.card, kind: "card" } : words("card", "(no card)", "faint")];
  if (last && p.ctx) {
    context.push({ key: "ctx", label: "", value: `${p.ctx.used} of ${p.ctx.cap} tokens`, kind: "meter", fraction: p.ctx.filled });
    context.push(info("last", "last turn", `${last.prompt_tokens} prompt = ${last.reused} reused + ${last.fed} fed`));
    if (last.folded) context.push(words("folded", `folded: ${last.folded.sinks} sinks + ${last.folded.kept_tail} tail, cut ${last.folded.cut}`, "warn"));
    if (last.card_dropped) context.push(words("dropped", "card dropped: the prompt would not fit", "warn"));
    if (typeof last.n64_est?.ttft_s === "number" && typeof last.n64_est.reply_s === "number") context.push(info("n64", "N64 est.", `first token ${last.n64_est.ttft_s.toFixed(1)} s, reply ${last.n64_est.reply_s.toFixed(1)} s`, "n64"));
    context.push(info("kv", "N64 KV", `${kib(p.n64_kv_bytes_now)} now, ${kib(p.n64_kv_bytes_at_cap)} at the cap`, "n64"));
  } else context.push(words("no-turn", "no turn yet", "faint"));
  // what this conversation's KV cache has on the memory guard's books
  if (p.reserved_bytes > 0) context.push(info("reserved", "reserved", `${p.reserved_bytes < 2 ** 20 ? kib(p.reserved_bytes) : bytes(p.reserved_bytes)} for the KV cache`));

  const memory: StateRow[] = [
    {
      key: "add",
      label: "+ add",
      value: "kind:key=value",
      kind: "value",
      tone: "faint",
      edit: {
        value: "fact:key=value",
        done: (t) => {
          // kind:key=value
          const made = /^\s*([a-z]+)\s*:\s*([^=]+?)\s*=\s*(.+?)\s*$/.exec(t);
          if (!t.trim()) return;
          if (!made) return status("expected kind:key=value with kind in fact, like, dislike, episode, bond, note", "error");
          change("upsert_memory", { kind: made[1], key: made[2], text: made[3] } as OpArgs["chat_edit"]["args"], `memory ${made[1]} ${made[2]} stored`);
        },
      },
    },
    ...s.memory.map((e): StateRow => ({
      key: `mem:${e.index}`,
      label: e.kind,
      value: `${e.key}: ${e.text}  i${e.importance} v${signed(e.valence)}${e.pinned ? " pin" : ""}${e.model ? " model" : ""}${e.locked ? " lock" : ""}`,
      kind: "value",
      edit: { value: e.text, done: (t) => { if (t.trim()) change("upsert_memory", { kind: e.kind, key: e.key, text: t, importance: e.importance, valence: e.valence, pinned: e.pinned } as OpArgs["chat_edit"]["args"]); } },
      remove: () => change("delete_memory", { index: e.index }),
      pin: () => change("pin", { index: e.index, pinned: !e.pinned }),
    })),
  ];

  // (the newest first, as the core lists them: `delete_episode` takes that place)
  const episodes: StateRow[] = s.episodes.map((e, i) => ({ key: `ep:${i}`, label: `#${e.turn_id}`, value: `${e.summary}${e.model_emitted ? "  <ep:>" : ""}`, kind: "value", remove: () => change("delete_episode", { index: i }) }));
  const tools: StateRow[] = s.tools.map((t) => ({ key: `tool:${t.key}`, label: t.key, value: t.value, kind: "value", remove: () => change("delete_tool", { key: t.key }) }));

  const random = s.seed === null;
  const budget = s.config.reply_budget;
  const figures: StateRow[] = [];
  if (typeof p.n64_tps === "number" && p.n64_tps > 0) figures.push(info("n64-speed", "N64 speed", `${p.n64_tps.toFixed(1)} tok/s`, "n64"));
  if (last) {
    figures.push(info("generated", "generated", `${last.generated}, window rolls ${last.shifts}`));
    figures.push(info("in-context", "in context", `${plural(last.turns_in_context, "turn")}, ${last.turns_dropped} dropped`));
    if (typeof last.mean_logprob === "number" && typeof last.mean_entropy === "number") figures.push(info("logp", "log-p", `${last.mean_logprob.toFixed(2)} mean, entropy ${last.mean_entropy.toFixed(2)}`));
  }
  figures.push(info("transcript", "transcript", `${plural(s.turns, "turn")}, ${s.transcript_tokens} tokens`));
  figures.push(info("mood-first", "mood first", typeof s.mood_first_rate === "number" ? `${(s.mood_first_rate * 100).toFixed(0)} % of replies` : none));
  figures.push(info("roles", "roles", `${p.role_tokens} role tokens in replies`));
  const good = p.flags.filter((f) => f.label === "good").length;
  const bad = p.flags.filter((f) => f.label === "bad").length;
  const flagsRow = rowOf(get, SETTING.paths_flags);
  const session: StateRow[] = [
    configRow(s, get, "ctx_cap", SETTING.chat_ctx_cap, "ctx cap", s.beyond_seq_len ? "  > seq_len" : ""),
    ...(s.beyond_seq_len ? [words("beyond", `beyond seq_len ${s.seq_len}, not runnable on N64`, "warn")] : []),
    configRow(s, get, "kv_mode", SETTING.chat_kv_mode, "kv mode"),
    configRow(s, get, "history", SETTING.chat_history, "history"),
    configRow(s, get, "reply_cap", SETTING.chat_reply_cap, "reply cap", budget === s.config.reply_cap ? "" : ` (budget ${budget})`),
    configRow(s, get, "stop", SETTING.chat_stop, "stop on"),
    configRow(s, get, "card", SETTING.chat_card, "card"),
    configRow(s, get, "episodes", SETTING.chat_episodes, "|E: recall"),
    configRow(s, get, "heuristics", SETTING.chat_heuristics, "path A", " (user heuristics)"),
    configRow(s, get, "exec_tags", SETTING.chat_exec_tags, "path B", " (model tags)"),
    configRow(s, get, "sim_tools", SETTING.chat_sim_tools, "tool sim"),
    configRow(s, get, "auto_episode", SETTING.chat_auto_episode, "auto ep"),
    { key: "seed-mode", label: "seed mode", value: random ? "random every turn" : "fixed", kind: "value", tip: tip.setting(SETTING.chat_seed_random), step: () => act(ACTION.sampling_seed_random) },
    { key: "seed", label: "seed", value: random ? (typeof p.last_seed === "number" ? `${p.last_seed} (last used)` : none) : String(s.seed), kind: "value", step: (d) => act(ACTION.sampling_seed, d) },
    { key: "prefill", label: "prefill", value: s.config.prefill || none, kind: "value", tone: s.config.prefill ? undefined : "faint", edit: { value: s.config.prefill, done: (t) => change("set_config", { prefill: t }) } },
    { key: "system", label: "system", value: s.config.system || "- (card alone)", kind: "value", tone: s.config.system ? undefined : "faint", tip: tip.setting(SETTING.chat_system), edit: { value: s.config.system, done: (t) => change("set_config", { system: t }) } },
    { key: "raw", label: "raw view", value: onOff(l.raw), kind: "value", step: () => act(ACTION.chat_raw) },
    {
      key: "boot",
      label: "new boot",
      value: `boot ${s.boot} → ${s.boot + 1}`,
      kind: "value",
      press: () => {
        if (chat.get().running) stop();
        change("new_boot", undefined, `boot ${s.boot + 1}: transcript and KV cleared, memory kept (recency ages by boots)`);
      },
    },
    {
      key: "clear",
      label: "clear mem",
      value: "wipe the agent memory",
      kind: "value",
      press: () => {
        if (chat.get().running) stop();
        change("clear_memory", undefined, "agent memory cleared (identity, bond, memories, episodes, tools)");
      },
    },
    ...figures,
    info("flags", "flags", `here ${good} good, ${bad} bad`),
    {
      key: "flag-dir",
      label: "flag dir",
      value: flagsRow?.effective ?? (flagsRow ? shownValue(flagsRow) : none),
      kind: "value",
      tip: tip.setting(SETTING.paths_flags),
      edit: {
        value: flagsRow?.effective ?? "",
        done: (t) => {
          call(OP.settings_set, { values: { [SETTING.paths_flags]: t.trim() || null }, scope: "session" })
            .then(() => status(`flag ledger: ${t.trim() || "the default place"}`))
            .catch((e: unknown) => failed("flag dir", e));
        },
      },
    },
  ];

  const tokenRows: StateRow[] = p.specials.map((t) => words(`tok:${t.id}`, `${String(t.id).padStart(2)} ${t.text.padEnd(14)} ${String(t.in_last_prompt).padStart(4)} / ${t.emitted}`, t.in_last_prompt > 0 || t.emitted > 0 ? undefined : "faint"));
  const log = s.log ?? [];
  const all: Section[] = [
    { id: "identity", name: "Identity, bond, mood", rows: identity },
    { id: "context", name: "Context", rows: context },
    { id: "memory", name: "Memory", meta: `${s.memory.length} of ${p.caps.memory}`, rows: memory },
    { id: "episodes", name: "Episodes", meta: `${s.episodes.length} of ${p.caps.episodes}`, rows: episodes },
    { id: "tools", name: "Tools", meta: String(s.tools.length), rows: tools },
    { id: "session", name: "Session", rows: session },
    { id: "tokens", name: "Tokens", meta: "id, text, in prompt / emitted", rows: tokenRows },
    { id: "notes", name: "Not simulated", rows: [words("note", s.tools_note, "muted")] },
    { id: "log", name: "Log", rows: log.length ? log.slice(-40).map((line, i) => words(`log:${i}`, line)) : [words("log-none", "nothing yet", "faint")] },
  ];
  if (!l.sessionTop) return all;
  const at = all.findIndex((x) => x.id === "session");
  return at < 0 ? all : [all[at] as Section, ...all.slice(0, at), ...all.slice(at + 1)];
}

function holdsCursor(row: StateRow): boolean {
  return !!(row.step || row.edit || row.press || row.remove);
}

/** What can hold the cursor, in order: every section's header, and the rows of the
    unfolded ones that can be changed. */
function cursorStops(sections: Section[], l: Local): { key: string; section: Section; row?: StateRow }[] {
  const out: { key: string; section: Section; row?: StateRow }[] = [];
  for (const section of sections) {
    out.push({ key: `head:${section.id}`, section });
    if (l.open[section.id]) for (const row of section.rows) if (holdsCursor(row)) out.push({ key: row.key, section, row });
  }
  return out;
}

function fold(id: SectionId, open?: boolean): void {
  const l = local.get();
  const next = open ?? !l.open[id];
  patch(local, { open: { ...l.open, [id]: next }, at: `head:${id}`, editing: "" });
  if (id === "log") includeLog(next);
}

/** Enter on a State row: open its editor, do what it does, or take its next value. */
function activate(row: StateRow | undefined, section: Section): void {
  if (!row) return fold(section.id);
  if (row.edit) return patch(local, { at: row.key, editing: row.key });
  if (row.press) return row.press();
  if (row.step) return row.step(1);
}

function stateKey(key: string): boolean {
  const l = local.get();
  const sections = sectionsOf(chat.get(), settings.get(), l);
  const stops = cursorStops(sections, l);
  if (stops.length === 0) return false;
  const at = Math.max(0, stops.findIndex((s) => s.key === l.at));
  const here = stops[at];
  if (!here) return false;
  const go = (to: number) => patch(local, { at: stops[Math.max(0, Math.min(stops.length - 1, to))]?.key ?? l.at, editing: "" });
  switch (key) {
    case "Up":
      return (go(at - 1), true);
    case "Down":
      return (go(at + 1), true);
    case "Left":
    case "Right": {
      const dir = key === "Right" ? 1 : -1;
      // on a header: Left folds, Right unfolds
      if (!here.row) fold(here.section.id, dir > 0);
      else if (here.row.step) here.row.step(dir);
      return true;
    }
    case "Enter":
      return (activate(here.row, here.section), true);
    case "a":
      patch(local, { open: { ...l.open, memory: true }, at: "add", editing: "add" });
      return true;
    case "d":
    case "Del":
      if (here.row?.remove) here.row.remove();
      else status("Nothing to delete on this row: d removes a memory, an episode or a tool state.");
      return true;
    case "p":
      if (here.row?.pin) here.row.pin();
      else status("Only a memory can be pinned.");
      return true;
    case "s":
      patch(local, { sessionTop: !l.sessionTop, open: { ...l.open, session: true }, at: "head:session" });
      return true;
    default:
      return false;
  }
}

// ---- what the shell is told, and what it acts through ------------------------------------------

/** The actions that take the conversation as a whole: the core makes them wait for a
    reply in flight, so the reply is stopped first, as the terminal does. */
const STOPS_THE_REPLY = new Set<string>([ACTION.chat_regenerate, ACTION.chat_undo, ACTION.chat_script, ACTION.chat_new, ACTION.model_previous, ACTION.model_next]);

function onKey(key: string): boolean {
  const pane = ui.get().pane;
  const m = chat.get();
  const d = tables.get();
  if (m.running && d) {
    const bound = bindingOf(d, VIEW.chat, key, platform());
    if (bound && STOPS_THE_REPLY.has(bound.action.id)) stop();
  }
  if (key === "F3") return (recordPair(), true);
  if (key === "Esc") {
    // below 900 px the State panel is a panel: Esc gives the keyboard back to the message
    if (!m.running && document.activeElement?.closest(".chat-state") && mediaMatches("(max-width: 899px)")) return focusPane(PANE.prompt);
    return false;
  }
  if (pane === PANE.side) return stateKey(key);
  // `i`: back into the message, from the transcript or from the message pane after Esc
  if (key === "i") return (messageBox()?.focus(), true);
  if (["PgUp", "PgDn", "Home", "End"].includes(key) || (pane === PANE.normal && (key === "Up" || key === "Down"))) return scrollByKey(transcriptBox(), key);
  return false;
}

function report(): void {
  const m = chat.get();
  const turns = m.state?.turns ?? 0;
  const reply = m.reply;
  const model = models.get().list.find((x) => x.id === m.state?.model_id) ?? currentModel();
  const cap = m.state?.config.reply_budget;
  setViewShell(VIEW.chat, {
    running: m.running,
    inspect: true,
    moe: model?.is_moe === true,
    info: m.running ? "replying" : turns === 0 ? "no turns" : plural(turns, "turn"),
    readout: m.running && reply ? `${reply.macTps === null ? "" : `${reply.macTps.toFixed(0)} tok/s   `}${reply.tokens}${cap === undefined ? "" : ` of ${cap}`}${m.state?.panel?.pace ? "   paced as the N64" : ""}` : "",
    values: { [VALUE.chat_raw]: local.get().raw ? "on" : "off", [VALUE.chat_context]: "off" },
  });
}

let draftRead: ReturnType<typeof setTimeout> | undefined;

function enter(): void {
  void ensure(false).then((ok) => {
    if (!ok) return;
    // coming back with another model highlighted: that is the one that is talked to
    const model = currentModel();
    const state = chat.get().state;
    if (model && runnable(model) && state && state.model_id !== model.id) talkTo(model.id, model.display_name);
    // and with the strip's values as they are now
    else syncSampling();
  });
}

/** Leaving the view gives the KV cache and its reservation back; the conversation stays. */
function leave(): void {
  const m = chat.get();
  if (!m.sessionId) return;
  if (m.running) stop();
  edit("release").catch(() => undefined);
}

/** Back to a view that has shown nothing (tests). */
export function resetChatView(): void {
  opening = false;
  restored = false;
  clearTimeout(draftRead);
  resetChat();
  local.set({ raw: false, open: { identity: true, context: true, memory: true, episodes: true, tools: true, session: false, tokens: false, notes: false, log: false }, at: "head:identity", editing: "", sessionTop: false });
}

followChat();
chat.subscribe(report);
local.subscribe(report);
models.subscribe(report);
message.subscribe(() => {
  // the card of the State panel is the one the next turn would carry for the draft
  clearTimeout(draftRead);
  if (chat.get().sessionId) draftRead = setTimeout(() => void reload(), 300);
});
registerView(VIEW.chat, {
  run: () => void sendMessage(),
  stop,
  fill: () => ({ session: chat.get().sessionId || undefined, text: message.get().trim() || undefined }),
  locals: {
    [LOCAL.chat_palette]: () => openTokenPalette(insertToken),
    [LOCAL.chat_raw]: () => {
      const raw = !local.get().raw;
      patch(local, { raw });
      status(raw ? "raw replies: tags and special tokens are shown" : "replies as read: tags and special tokens are hidden");
    },
    [LOCAL.chat_context]: () => void openContextView(chat.get().sessionId, chat.get().state?.panel?.last_turn),
    [LOCAL.flags_note]: flagDialog,
    [LOCAL.model_previous]: () => otherModel(-1),
    [LOCAL.model_next]: () => otherModel(1),
    [LOCAL.model_chat]: () => {
      const model = currentModel();
      if (model && runnable(model)) void ensure(false).then((ok) => ok && talkTo(model.id, model.display_name));
    },
  },
  onSetting,
  onResult,
  onKey,
  onEnter: enter,
  onLeave: leave,
});

// ---- the panes ---------------------------------------------------------------------------------------

function Reply({ text, mood, raw, streaming }: { text: string; mood: string; raw: boolean; streaming: boolean }) {
  return (
    <span className="said">
      {!raw && mood ? <span className="special">[{mood}] </span> : null}
      {text}
      {streaming ? <span className="cursor" /> : null}
    </span>
  );
}

function Transcript({ m, raw }: { m: ChatMirror; raw: boolean }) {
  const box = useRef<HTMLDivElement>(null);
  const follow = useRef(true);
  const turns = shownTurns(m);
  const flags = m.state?.panel?.flags ?? [];
  const replaced = m.state?.panel?.replaced;
  const reply = m.reply;
  const size = turns.length + (reply ? reply.raw.length : 0);
  useEffect(() => {
    const el = box.current;
    if (el && follow.current) el.scrollTop = el.scrollHeight;
  }, [size, m.running]);
  return (
    <div
      ref={box}
      className="scroll"
      onScroll={() => {
        const el = box.current;
        if (el) follow.current = el.scrollHeight - el.scrollTop - el.clientHeight < 24;
      }}
    >
      <div className="transcript" aria-live="off">
        {turns.length === 0 ? <p className="placeholder muted">{m.phase === "opening" ? "Opening the conversation." : m.phase === "failed" ? `No conversation is open: ${m.error}` : "Type a message and press Send."}</p> : null}
        {turns.map((t) => {
          const mark = flags.find((f) => f.turn === t.place)?.label ?? "";
          const stats = t.turn?.stats;
          let under: ReactNode;
          if (t.open) {
            const prime = reply?.prime;
            under = prime ? (
              <span>
                priming <b>{prime.done}</b> of <b>{prime.total}</b>, <b>{prime.reused}</b> reused
              </span>
            ) : (
              <>
                <span>
                  <b>{reply?.tokens ?? 0}</b> tokens
                </span>
                {reply && reply.macTps !== null ? (
                  <span>
                    <b>{reply.macTps.toFixed(0)}</b> tok/s
                  </span>
                ) : null}
                {m.state?.panel?.reply && m.state.panel.reply.queued > 0 ? (
                  <span>
                    <b>{m.state.panel.reply.queued}</b> queued
                  </span>
                ) : null}
              </>
            );
          } else if (t.turn?.notice) under = <span className="warn">{t.turn.notice}</span>;
          else {
            under = (
              <>
                <FlagButtons small flagged={mark === "pair" ? "bad" : mark} onFlag={(label) => flagTurn(t.place, label)} />
                {mark === "pair" ? <span>pair recorded</span> : null}
                {t.turn?.scripted ? (
                  <span>scripted reply</span>
                ) : (
                  <>
                    <span>
                      <b>{stats?.generated ?? 0}</b> tokens
                    </span>
                    {typeof stats?.gen_tps === "number" && stats.gen_tps > 0 ? (
                      <span>
                        <b>{stats.gen_tps.toFixed(0)}</b> tok/s
                      </span>
                    ) : null}
                    {typeof stats?.seed === "number" ? (
                      <span>
                        seed <b>{stats.seed}</b>
                      </span>
                    ) : null}
                    <span>{t.turn?.stop ?? ""}</span>
                  </>
                )}
              </>
            );
          }
          return (
            <div key={t.place} className="turn">
              <div className="said-row">
                <span className="muted">you ▸</span>
                <span className="said">{t.user}</span>
              </div>
              <div className="said-row">
                <span className="muted">lain ▸</span>
                <Reply text={raw ? t.raw : t.visible} mood={t.mood} raw={raw} streaming={t.open} />
              </div>
              <div className="under">{under}</div>
            </div>
          );
        })}
        {replaced && !m.running ? (
          <div className="under offer">
            <TextButton className="small" tip={tip.action(ACTION.flags_pair)} onPress={recordPair}>
              record the pair
            </TextButton>
            <span>the reply that was replaced and yours, as a correction</span>
          </div>
        ) : null}
      </div>
    </div>
  );
}

function RowEditor({ row }: { row: StateRow }) {
  const [text, setText] = useState(row.edit?.value ?? "");
  const key = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key !== "Enter" && e.key !== "Escape") return;
    e.preventDefault();
    e.stopPropagation();
    // the keyboard goes back to the panel itself (the field is about to go)
    e.currentTarget.closest<HTMLElement>("section")?.focus();
    patch(local, { editing: "" });
    if (e.key === "Enter") row.edit?.done(text);
  };
  return (
    <span data-pane={PANE.edit}>
      <input className="field" type="text" spellCheck={false} autoFocus aria-label={row.label || "value"} value={text} onChange={(e) => setText(e.target.value)} onKeyDown={key} onBlur={() => local.get().editing === row.key && patch(local, { editing: "" })} />
    </span>
  );
}

function StateRows({ section, l }: { section: Section; l: Local }) {
  return (
    <>
      {section.rows.map((row) => {
        const selected = l.at === row.key && holdsCursor(row);
        if (row.kind === "meter") {
          return (
            <div key={row.key} className="pad">
              <Meter fraction={row.fraction ?? 0} value={row.value} text={row.value} />
            </div>
          );
        }
        if (row.kind === "card" || row.kind === "words") {
          return (
            <p key={row.key} className={["pad", row.kind === "card" ? "mono card" : "words", row.tone ?? ""].filter(Boolean).join(" ")}>
              {row.value}
            </p>
          );
        }
        if (!holdsCursor(row)) {
          return (
            <div key={row.key} className="item prop kv plain" data-tip={row.tip}>
              <span className="muted cut">{row.label}</span>
              <span className={["value", row.tone ?? ""].filter(Boolean).join(" ")}>{row.value}</span>
            </div>
          );
        }
        const editing = l.editing === row.key && !!row.edit;
        return (
          <div
            key={row.key}
            className="item prop kv"
            role="option"
            aria-selected={selected}
            data-tip={row.tip}
            onClick={() => {
              // a click selects, a click again edits, toggles or takes the next value
              if (selected && !editing) activate(row, section);
              else if (!editing) patch(local, { at: row.key, editing: "" });
            }}
            onContextMenu={(e) => {
              if (!row.step) return;
              e.preventDefault();
              patch(local, { at: row.key, editing: "" });
              row.step(-1);
            }}
            onWheel={(e) => {
              if (row.step && selected) row.step(e.deltaY < 0 ? 1 : -1);
            }}
          >
            <span className="muted cut">{row.label}</span>
            <span className={["value", row.tone ?? ""].filter(Boolean).join(" ")}>
              {editing ? (
                <RowEditor row={row} />
              ) : selected && row.step ? (
                <span className="stepper">
                  <button
                    type="button"
                    className="arrow"
                    tabIndex={-1}
                    aria-label="less"
                    onClick={(e) => {
                      e.stopPropagation();
                      row.step?.(-1);
                    }}
                  >
                    ◂
                  </button>
                  {row.value}
                  <button
                    type="button"
                    className="arrow"
                    tabIndex={-1}
                    aria-label="more"
                    onClick={(e) => {
                      e.stopPropagation();
                      row.step?.(1);
                    }}
                  >
                    ▸
                  </button>
                </span>
              ) : (
                row.value
              )}
            </span>
          </div>
        );
      })}
    </>
  );
}

function StatePanel({ m }: { m: ChatMirror }) {
  const l = useStore(local);
  const get = useStore(settings);
  const sections = sectionsOf(m, get, l);
  const box = useRef<HTMLDivElement>(null);
  // from 1440 px the strip's values stand here, above the State
  const wide = useMedia("(min-width: 1440px)");
  useEffect(() => {
    // the cursor row stays in sight when the keyboard moves it
    box.current?.querySelector('[aria-selected="true"]')?.scrollIntoView?.({ block: "nearest" });
  }, [l.at]);
  return (
    <div className="col chat-state">
      {wide ? <RunSettings view={VIEW.chat} /> : null}
      <Pane id={PANE.side} grow label="State" tip={tip.text("State", "What the agent knows and where the conversation stands: identity, bond and mood, the context budget, memory, episodes, tools, and this conversation's settings. Enter edits a row.")}>
        <Ruled name="State" className="state-head" />
        <div ref={box} className="scroll list" role="listbox" aria-label="State">
          {sections.length === 0 ? <p className="empty">{m.phase === "failed" ? "No conversation is open." : "Reading the conversation."}</p> : null}
          {sections.map((section) => {
            const open = l.open[section.id];
            const count = section.rows.filter(holdsCursor).length;
            const folded = section.id === "session" ? `${plural(count, "setting")}, folded` : `${plural(section.rows.length, "row")}, folded`;
            return (
              <div key={section.id}>
                <button
                  type="button"
                  className="ruled fold sub"
                  tabIndex={-1}
                  aria-expanded={open}
                  aria-selected={l.at === `head:${section.id}`}
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={() => {
                    fold(section.id);
                    focusPane(PANE.side);
                  }}
                >
                  <span className="name">{section.name}</span>
                  <span className="meta">{open ? (section.meta ?? "") : [section.meta && section.meta.length < 12 ? section.meta : "", folded].filter(Boolean).join("   ")}</span>
                </button>
                {open ? <StateRows section={section} l={l} /> : null}
              </div>
            );
          })}
        </div>
      </Pane>
    </div>
  );
}

export function Chat() {
  const m = useStore(chat);
  const raw = useStore(local, (l) => l.raw);
  const text = useStore(message);
  const model = useStore(models, currentModel);
  const s = m.state;

  useEffect(() => {
    enter();
    report();
  }, []);

  const key = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    const k = keyOf(e.nativeEvent);
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      e.stopPropagation();
      runStop();
    } else if (e.key === "Escape" && chat.get().running) {
      // Esc in a field leaves the field; while a reply streams it stops the reply instead
      e.preventDefault();
      e.stopPropagation();
      stop();
    } else if (k === "Ctrl-Z" && text === "") {
      // an empty box has nothing of its own to undo: the last turn is taken back
      e.preventDefault();
      e.stopPropagation();
      if (chat.get().running) stop();
      act(ACTION.chat_undo);
    }
  };

  const variant = s?.variant;
  const name = (s ? models.get().list.find((x) => x.id === s.model_id)?.display_name : undefined) ?? model?.display_name ?? "";
  return (
    <>
      <div className="col work">
        <Pane id={PANE.normal} grow label="Transcript" tip={tip.text("Transcript", "The turns of this conversation. Under each reply: its flags, tokens, speed, seed and why it stopped.")}>
          <Title
            name="Chat"
            meta={
              <>
                <span className="cut">{name}</span>
                {variant ? <span className={variant.quant === "fp32" ? "fp32 variant" : "n64 variant"}>{variant.label}</span> : null}
              </>
            }
            actions={
              <>
                <TextButton pressed={raw} tip={tip.action(ACTION.chat_raw)} onPress={() => act(ACTION.chat_raw)}>
                  raw replies
                </TextButton>
                <TextButton className="only-narrow" tip={tip.action(ACTION.chat_state)} onPress={() => focusPane(PANE.side)}>
                  state
                </TextButton>
              </>
            }
          />
          <Transcript m={m} raw={raw} />
        </Pane>
        <section
          className="pane"
          tabIndex={-1}
          data-pane={PANE.prompt}
          data-first=""
          aria-label="Message"
          data-tip={tip.text("Message", "What you say to Lain. Enter sends it; Shift-Enter starts a new line.")}
          onFocus={(e) => {
            // the pane is its text box: the keyboard goes straight into it, unless it has
            // just left the box (Esc: the keys are the table's again)
            if (e.target === e.currentTarget && !e.currentTarget.contains(e.relatedTarget)) messageBox()?.focus();
          }}
        >
          <Ruled name="Message" />
          <div className="pad">
            <textarea className="field" rows={2} spellCheck={false} placeholder="type a message" aria-label="Message" value={text} onChange={(e) => setMessage(e.target.value)} onKeyDown={key} />
          </div>
        </section>
      </div>
      <StatePanel m={m} />
    </>
  );
}
