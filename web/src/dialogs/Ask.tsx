// A dialog with one text field: a name, a path. Enter in the field is its first answer.
// A field that takes a path completes it with Tab (`fs_list {prefix}`: the core reads the
// directory, the page only puts the answer into the field) and opens the directory browser
// with Down.

import { useState } from "react";
import type { KeyboardEvent } from "react";
import { openDialog } from "../actions/effects";
import { call } from "../bus/client";
import { errorText } from "../bus/errors";
import { OP } from "../gen/ids";
import { patch, status, ui } from "../store/store";
import type { DialogChoice } from "../store/store";
import type { FsList } from "../types/lab";
import { browse } from "./Browse";

export interface AskSpec {
  title: string;
  meta?: string;
  /** A sentence above the field. */
  text?: string;
  /** The field's name. */
  label: string;
  value?: string;
  placeholder?: string;
  /** The first answer's label: `Create`, `Save`, `Open`. */
  verb: string;
  /** The field holds a path: Tab completes it, Down browses. `files`: a file may be the answer. */
  path?: { files: boolean };
  /** Called with what was typed (trimmed, never empty). */
  done: (text: string) => void;
  /** More answers after the first. */
  more?: DialogChoice[];
}

/** What a path that is being typed completes to, as far as the directory decides it. */
export async function completePath(typed: string): Promise<{ text: string; note: string }> {
  // the directory that is typed so far, and the beginning of a name in it
  const cut = Math.max(typed.lastIndexOf("/"), typed.lastIndexOf("\\")) + 1;
  const dir = typed.slice(0, cut);
  const prefix = typed.slice(cut);
  const got: FsList = await call(OP.fs_list, { ...(dir ? { dir } : {}), ...(prefix ? { prefix } : {}) });
  if (got.error) return { text: typed, note: got.error };
  const names = got.entries.map((e) => (e.kind === "dir" ? `${e.name}/` : e.name));
  const some = `${names.slice(0, 6).join("  ")}${names.length > 6 ? "  .." : ""}`;
  if (typeof got.completion === "string" && got.completion !== prefix) return { text: `${dir}${got.completion}`, note: names.length > 1 ? some : "" };
  return { text: typed, note: names.length ? `${names.length} ${names.length === 1 ? "entry" : "entries"} in ${got.dir}: ${some}` : `nothing in ${got.dir} starts with that` };
}

function AskField({ spec, draft }: { spec: AskSpec; draft: { value: string } }) {
  const [text, setText] = useState(spec.value ?? "");
  const [note, setNote] = useState("");
  const set = (next: string) => {
    draft.value = next;
    setText(next);
  };
  const key = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Enter") {
      e.preventDefault();
      e.stopPropagation();
      patch(ui, { dialog: null });
      accept(spec, text);
    } else if (spec.path && e.key === "Tab" && !e.shiftKey) {
      e.preventDefault();
      e.stopPropagation();
      completePath(text)
        .then((c) => {
          set(c.text);
          setNote(c.note);
        })
        .catch((err: unknown) => setNote(errorText(err)));
    } else if (spec.path && e.key === "ArrowDown") {
      e.preventDefault();
      e.stopPropagation();
      browseFor(spec, text);
    }
  };
  return (
    <>
      <label className="ask">
        <span className="muted">{spec.label}</span>
        <input className="field" type="text" spellCheck={false} data-autofocus onFocus={(e) => e.currentTarget.select()} placeholder={spec.placeholder} aria-label={spec.label} value={text} onChange={(e) => set(e.target.value)} onKeyDown={key} />
      </label>
      {note ? <p className="pad muted ask-note">{note}</p> : null}
    </>
  );
}

function accept(spec: AskSpec, text: string): void {
  const typed = text.trim();
  if (!typed) return status(`${spec.title}: nothing was typed, nothing was done`);
  spec.done(typed);
}

function browseFor(spec: AskSpec, from: string): void {
  browse({ title: spec.title, start: from.trim() || undefined, files: spec.path?.files === true, done: (path) => spec.done(path) });
}

/** Opens the dialog. */
export function ask(spec: AskSpec): void {
  // what the field holds, for the answers below it
  const draft = { value: spec.value ?? "" };
  const choices: DialogChoice[] = [{ key: "1", label: spec.verb, run: () => accept(spec, draft.value) }];
  if (spec.path) choices.push({ key: "2", label: "Browse", run: () => browseFor(spec, draft.value) });
  openDialog({
    title: spec.title,
    meta: spec.meta,
    text: spec.text,
    body: <AskField spec={spec} draft={draft} />,
    choices: [...choices, ...(spec.more ?? [])],
    cancel: "Cancel",
  });
}
