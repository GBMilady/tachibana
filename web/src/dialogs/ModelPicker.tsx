// The model picker of a form: the models under the models root (the list every view
// shares), or a typed id or directory. For a field that takes several models, Space marks
// a row and Enter keeps the marked ones.

import { useState } from "react";
import type { KeyboardEvent } from "react";
import { openDialog } from "../actions/effects";
import { models } from "../store/models";
import { patch, ui } from "../store/store";
import { PickList } from "./Browse";

export interface ModelPickSpec {
  title: string;
  /** Several models: the answer is a list. */
  many: boolean;
  /** What the field holds now. */
  picked: string[];
  done: (ids: string[]) => void;
}

function Picker({ spec, draft }: { spec: ModelPickSpec; draft: { ids: string[] } }) {
  const list = models.get().list;
  const [at, setAt] = useState(() => Math.max(0, list.findIndex((m) => m.id === spec.picked[0])));
  const [marked, setMarked] = useState<string[]>(spec.picked);
  const [typed, setTyped] = useState("");

  const finish = (ids: string[]) => {
    patch(ui, { dialog: null });
    spec.done(ids);
  };
  const mark = (id: string) => {
    const next = marked.includes(id) ? marked.filter((m) => m !== id) : [...marked, id];
    draft.ids = next;
    setMarked(next);
  };
  const open = (i: number) => {
    const model = list[i];
    if (!model) return;
    if (!spec.many) return finish([model.id]);
    // Enter keeps what is marked; with nothing marked, the row under the cursor
    finish(marked.length ? marked : [model.id]);
  };
  const key = (e: KeyboardEvent<HTMLDivElement>): boolean => {
    if (e.key === "Tab") {
      // the dialog walks its answers with Tab: here it goes to the typed id and back
      e.currentTarget.parentElement?.querySelector<HTMLElement>("input")?.focus();
      return true;
    }
    if (e.key !== " " || !spec.many) return false;
    const model = list[at];
    if (model) mark(model.id);
    return true;
  };
  const typedKey = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Tab") {
      e.preventDefault();
      e.stopPropagation();
      e.currentTarget.closest(".model-picker")?.querySelector<HTMLElement>(".pick-list")?.focus();
      return;
    }
    if (e.key !== "Enter") return;
    e.preventDefault();
    e.stopPropagation();
    const text = typed.trim();
    if (!text) return;
    finish(spec.many ? [...marked.filter((m) => m !== text), text] : [text]);
  };

  return (
    <div className="model-picker">
      <PickList
        label="Models"
        at={at}
        onMove={setAt}
        onOpen={open}
        onKey={key}
        empty="No model was found under the models root."
        rows={list.map((m) => ({
          key: m.id,
          cells: (
            <>
              <span className="cut">
                {spec.many ? <span className="mono">{marked.includes(m.id) ? "● " : "○ "}</span> : null}
                <span className="mono">{m.id}</span>
                <span className="muted">{`   ${m.display_name}`}</span>
              </span>
              <span className="muted">{m.tag}</span>
            </>
          ),
        }))}
      />
      <label className="ask">
        <span className="muted">or an id or a directory</span>
        <input className="field" type="text" spellCheck={false} tabIndex={0} aria-label="A model id or a directory" value={typed} onChange={(e) => setTyped(e.target.value)} onKeyDown={typedKey} />
      </label>
    </div>
  );
}

/** Opens the picker. */
export function pickModel(spec: ModelPickSpec): void {
  const draft = { ids: spec.picked };
  openDialog({
    title: spec.title,
    meta: spec.many ? "Space marks, Enter keeps the marked ones" : "Enter picks",
    text: "The models under the models root.",
    body: <Picker spec={spec} draft={draft} />,
    choices: spec.many ? [{ key: "1", label: "Keep the marked models", run: () => spec.done(draft.ids) }] : [],
    cancel: "Cancel",
  });
}
