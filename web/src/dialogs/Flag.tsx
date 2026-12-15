// The flag dialog: a reply, the latest window or the whole conversation, flagged with a
// label, tags, a note, a rating and what the assistant should have said (`chat_flag`), and the
// export of the ledger as training files (`flags_export`).

import { useState } from "react";
import type { KeyboardEvent } from "react";
import { openDialog } from "../actions/effects";
import { call } from "../bus/client";
import { errorText } from "../bus/errors";
import { OP } from "../gen/ids";
import type { OpArgs } from "../gen/ops";
import { status } from "../store/store";

export interface FlagForm {
  scope: "reply" | "window" | "conversation";
  label: "good" | "bad";
  tags: string;
  note: string;
  /** 0: none. */
  rating: number;
  corrected: string;
  ledger: string;
}

/** The arguments of `chat_flag` for a filled form: a field left empty is left out. */
export function flagArguments(sessionId: string, f: FlagForm): OpArgs["chat_flag"] {
  const tags = f.tags
    .split(",")
    .map((t) => t.trim())
    .filter(Boolean);
  return {
    session_id: sessionId,
    scope: f.scope,
    label: f.label,
    ledger: f.ledger.trim(),
    ...(tags.length ? { tags } : {}),
    ...(f.note.trim() ? { note: f.note.trim() } : {}),
    ...(f.rating > 0 ? { rating: f.rating } : {}),
    ...(f.corrected.trim() ? { corrected_reply: f.corrected } : {}),
  };
}

function ChoiceRow<T extends string | number>({ values, value, show, onPick }: { values: readonly T[]; value: T; show?: (v: T) => string; onPick: (v: T) => void }) {
  return (
    <span className="choice-row">
      {values.map((v) => (
        <button key={String(v)} type="button" className="btn" aria-pressed={v === value} onClick={() => onPick(v)}>
          {show ? show(v) : String(v)}
        </button>
      ))}
    </span>
  );
}

function Form({ form, windowTurns, onChange }: { form: FlagForm; windowTurns: number; onChange: (next: FlagForm) => void }) {
  const [f, setF] = useState(form);
  const set = (part: Partial<FlagForm>) => {
    const next = { ...f, ...part };
    setF(next);
    onChange(next);
  };
  // Tab walks the fields of the form (the dialog's own Tab walks its answers); past the
  // last field the keyboard is the dialog's again
  const key = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.key !== "Tab") return;
    const all = Array.from(e.currentTarget.querySelectorAll<HTMLElement>("input, textarea, button"));
    const to = all[all.indexOf(document.activeElement as HTMLElement) + (e.shiftKey ? -1 : 1)];
    e.preventDefault();
    e.stopPropagation();
    (to ?? e.currentTarget.closest<HTMLElement>('[role="dialog"]'))?.focus();
  };
  return (
    <div className="ask" onKeyDown={key}>
      <span className="muted">scope</span>
      <span>
        <ChoiceRow values={["reply", "window", "conversation"] as const} value={f.scope} onPick={(scope) => set({ scope })} />
        {f.scope === "window" ? <span className="muted"> the {windowTurns} turn{windowTurns === 1 ? "" : "s"} of the latest prompt</span> : null}
      </span>
      <span className="muted">label</span>
      <ChoiceRow values={["good", "bad"] as const} value={f.label} onPick={(label) => set({ label })} />
      <span className="muted">tags</span>
      <input className="field" type="text" spellCheck={false} placeholder="on-voice, loop, off-topic" aria-label="Tags" data-autofocus="" value={f.tags} onChange={(e) => set({ tags: e.target.value })} />
      <span className="muted">note</span>
      <input className="field ui" type="text" placeholder="why" aria-label="Note" value={f.note} onChange={(e) => set({ note: e.target.value })} />
      <span className="muted">rating</span>
      <ChoiceRow values={[0, 1, 2, 3, 4, 5] as const} value={f.rating} show={(v) => (v === 0 ? "none" : String(v))} onPick={(rating) => set({ rating })} />
      <span className="muted">corrected reply</span>
      <textarea className="field" rows={3} spellCheck={false} placeholder="the reply it should have been (optional)" aria-label="Corrected reply" value={f.corrected} onChange={(e) => set({ corrected: e.target.value })} />
      <span className="muted">ledger</span>
      <input className="field" type="text" spellCheck={false} aria-label="Flag ledger directory" value={f.ledger} onChange={(e) => set({ ledger: e.target.value })} />
    </div>
  );
}

export interface FlagAsk {
  sessionId: string;
  /** The model's name, for the title. */
  model: string;
  /** What the last reply is flagged as already, if it is. */
  flagged: string;
  /** How many turns the latest prompt held: what `window` covers. */
  windowTurns: number;
  /** The flag ledger in force. */
  ledger: string;
  /** After a flag was saved (the marks are read again). */
  onSaved: () => void;
}

export function openFlagDialog(ask: FlagAsk): void {
  let form: FlagForm = { scope: "reply", label: ask.flagged === "bad" ? "bad" : "good", tags: "", note: "", rating: 0, corrected: "", ledger: ask.ledger };
  openDialog({
    title: "Flag with a note",
    meta: ask.model,
    body: <Form form={form} windowTurns={ask.windowTurns} onChange={(next) => (form = next)} />,
    choices: [
      {
        key: "1",
        label: "Save flag",
        run: () => {
          if (!form.ledger.trim()) return status("flag not saved: the ledger directory is empty", "error");
          call(OP.chat_flag, flagArguments(ask.sessionId, form))
            .then((r) => {
              status(`flag saved: ${form.scope}, ${form.label} → ${r.report?.ledger ?? form.ledger}`);
              ask.onSaved();
            })
            .catch((e: unknown) => status(`flag not saved: ${errorText(e)}`, "error"));
        },
      },
      {
        key: "2",
        label: "Export training files",
        run: () => {
          const ledger = form.ledger.trim();
          if (!ledger) return status("nothing exported: the ledger directory is empty", "error");
          call(OP.flags_export, { ledger, out_dir: `${ledger}/export` })
            .then(() => status(`training files written under ${ledger}/export`))
            .catch((e: unknown) => status(`nothing exported: ${errorText(e)}`, "error"));
        },
      },
    ],
    cancel: "Cancel",
  });
}
