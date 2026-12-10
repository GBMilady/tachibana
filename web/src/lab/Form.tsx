// The arguments of an operation as a form: one row per field of the tree the core gives
// (name, value, the kind in words; required fields first, as the tree orders them), the
// selected field's description under it. The editor of a row is its kind's: a text is
// typed in place, a number steps or is typed, a switch flips, a choice walks its choices,
// a model opens the picker, a path completes and browses, a group folds, a list takes and
// loses items, and anything can be edited as JSON.

import { useState } from "react";
import type { KeyboardEvent } from "react";
import { errorText } from "../bus/errors";
import { Item } from "../controls/List";
import { Ruled } from "../controls/Ruled";
import { TextButton } from "../controls/TextButton";
import { tip } from "../controls/tip";
import { vars } from "../controls/vars";
import { completePath } from "../dialogs/Ask";
import { browse } from "../dialogs/Browse";
import { pickModel } from "../dialogs/ModelPicker";
import { ACTION, PANE } from "../gen/ids";
import type { OpName } from "../gen/ops";
import { formOf, lab, setCursor, touch } from "../store/lab";
import type { FormState } from "../store/lab";
import { createStore, status, useStore } from "../store/store";
import { addItem, cycleChoices, isGroup, isList, load, numbersText, removeItem, reset, retag, rowsOf, setNumbers, shownValue, toggleRaw } from "./draft";
import type { Field, FormRow } from "./draft";

/** The path of the row whose value is being typed. */
const editing = createStore<string>("");

function rowsNow(form: FormState | undefined): FormRow[] {
  return form?.root ? rowsOf(form.root) : [];
}

function current(form: FormState | undefined): FormRow | undefined {
  const rows = rowsNow(form);
  return rows.find((r) => r.path === form?.cursor) ?? rows[0];
}

function focusForm(): void {
  document.querySelector<HTMLElement>(`section[data-pane="${PANE.form}"]`)?.focus();
}

/** Whether a field's value is typed (in place) when it is opened. */
function typed(f: Field): boolean {
  return f.raw || ["str", "int", "num", "path", "numbers"].includes(f.node.kind);
}

function editText(f: Field): string {
  if (f.raw) return f.text;
  return f.node.kind === "numbers" ? numbersText(f) : f.text;
}

/** What was typed into a field becomes its value. An empty text unsets an optional field. */
function commit(f: Field, text: string): void {
  try {
    if (f.raw) {
      f.text = text;
      f.set = text.trim() !== "";
    } else if (f.node.kind === "numbers") {
      setNumbers(f, text);
    } else if (text === "" && !f.required) {
      reset(f);
    } else {
      f.text = text;
      f.set = true;
    }
  } catch (e) {
    status(errorText(e), "error");
  }
  touch();
}

function step(f: Field, dir: 1 | -1): void {
  if (f.raw) return;
  const { node } = f;
  if (node.kind === "bool") {
    f.flag = !f.flag;
    f.set = true;
  } else if (node.kind === "enum") {
    const n = (node.choices ?? []).length;
    if (!n) return;
    // a choice nobody made yet starts at its first, or its last going back
    f.sel = f.set || f.required || node.default !== undefined ? (f.sel + dir + n) % n : dir > 0 ? 0 : n - 1;
    f.set = true;
  } else if (node.kind === "int" || node.kind === "num") {
    const now = Number(f.text);
    const from = f.text.trim() === "" || !Number.isFinite(now) ? (node.minimum ?? 0) - (f.text.trim() === "" ? dir : 0) : now;
    let next = Math.round((from + dir) * 1e9) / 1e9;
    if (node.minimum !== undefined) next = Math.max(node.minimum, next);
    if (node.maximum !== undefined) next = Math.min(node.maximum, next);
    f.text = String(next);
    f.set = true;
  } else if (node.kind === "choices") {
    cycleChoices(f, dir);
  } else return;
  touch();
}

/** A union's tag was stepped: the fields of the alternative it names now. */
function stepRow(row: FormRow, parent: Field | undefined, dir: 1 | -1): void {
  const f = row.field;
  step(f, dir);
  if (parent && !parent.raw && parent.node.kind === "union" && f.key === parent.node.tag_key) {
    const value = (f.node.choices ?? [])[f.sel];
    const at = (parent.node.alternatives ?? []).findIndex((a) => JSON.stringify(a.value) === JSON.stringify(value));
    if (at >= 0) retag(parent, at);
    touch();
  }
}

function parentOf(form: FormState, row: FormRow): Field | undefined {
  const cut = row.path.lastIndexOf("/");
  if (cut < 0) return form.root ?? undefined;
  return rowsNow(form).find((r) => r.path === row.path.slice(0, cut))?.field;
}

/** Enter, or a click on the value: the editor that belongs to the field's kind. */
function open(op: OpName, form: FormState, row: FormRow): void {
  const f = row.field;
  setCursor(op, row.path);
  if (typed(f)) return editing.set(row.path);
  if (f.node.kind === "bool" || f.node.kind === "enum" || f.node.kind === "choices") return stepRow(row, parentOf(form, row), 1);
  if (f.node.kind === "model") {
    return pickModel({
      title: `Pick a model for ${f.key}`,
      many: false,
      picked: f.text ? [f.text] : [],
      done: (ids) => {
        load(f, ids[0] ?? "");
        touch();
        focusForm();
      },
    });
  }
  if (f.node.kind === "models") {
    return pickModel({
      title: `Pick the models for ${f.key}`,
      many: true,
      picked: f.picks,
      done: (ids) => {
        load(f, ids);
        touch();
        focusForm();
      },
    });
  }
  if (isGroup(f)) {
    f.open = !f.open;
    touch();
  }
}

/** `b`, the button of the cursor row: the directory browser on a path field. */
export function browseField(op: OpName): void {
  const row = current(formOf(op));
  const f = row?.field;
  if (!f || f.raw || f.node.kind !== "path") return status(`Browse picks a path: ${f ? `${f.key} is not a path field` : "this form has no fields"}`);
  browse({
    title: `Browse for ${f.key}`,
    start: f.text || undefined,
    // a field that names a directory takes one; any other path field takes a file or a directory
    files: !/dir$|^out$|^ledger$|^store$/.test(f.key),
    done: (path) => {
      load(f, path);
      touch();
      status(`${f.key} = ${path}`);
      focusForm();
    },
  });
}

/** Ctrl-E: the selected field as JSON text, and back to its own editor. */
export function toggleRawField(op: OpName): void {
  const row = current(formOf(op));
  if (!row) return;
  try {
    toggleRaw(row.field);
    touch();
    status(`${row.field.key}${row.field.raw ? ": edited as JSON" : ": its own editor again"}`);
  } catch (e) {
    status(errorText(e), row.field.node.kind === "raw" ? "" : "error");
  }
}

/** A key of the arguments pane, in the table's notation. True when it was used. */
export function formKey(op: OpName, key: string): boolean {
  const form = formOf(op);
  if (!form?.root || form.rawAll) return false;
  const rows = rowsNow(form);
  const row = rows.find((r) => r.path === form.cursor) ?? rows[0];
  const at = row ? rows.indexOf(row) : 0;
  const go = (to: number) => {
    const next = rows[Math.max(0, Math.min(rows.length - 1, to))];
    if (next) setCursor(op, next.path);
  };
  if (key === "Down" || key === "Up") return (go(at + (key === "Down" ? 1 : -1)), true);
  if (key === "PgDn" || key === "PgUp") return (go(at + (key === "PgDn" ? 10 : -10)), true);
  if (key === "Home" || key === "End") return (go(key === "Home" ? 0 : rows.length - 1), true);
  if (!row) return false;
  const f = row.field;
  if (key === "Right" || key === "Left") {
    // a group folds and unfolds; everything else steps
    if (isGroup(f)) {
      f.open = key === "Right";
      touch();
    } else stepRow(row, parentOf(form, row), key === "Right" ? 1 : -1);
    return true;
  }
  if (key === "Enter") return (open(op, form, row), true);
  if (key === "Space") {
    if (isGroup(f)) {
      f.open = !f.open;
      touch();
    } else open(op, form, row);
    return true;
  }
  if (key === "+") {
    // on a list: one more item; on an item: one more in its list
    const list = isList(f) ? f : row.list;
    if (!list) return (status(`${f.key} is not a list: + adds an item to a list`), true);
    const item = addItem(list);
    touch();
    if (item) setCursor(op, `${isList(f) ? row.path : row.path.slice(0, row.path.lastIndexOf("/"))}/${item.key}`);
    return true;
  }
  if (key === "Del") {
    if (row.list && row.index !== undefined) {
      removeItem(row.list, row.index);
      touch();
      go(at - 1);
      return true;
    }
    reset(f);
    touch();
    status(f.required ? `${f.key} is required: it is empty again` : `${f.key} is left out again`);
    return true;
  }
  return false;
}

// ---- drawing --------------------------------------------------------------------------------------

const HOW: Record<string, string> = {
  str: "Enter types it. Del clears it.",
  path: "Enter types a path (Tab completes it, Down browses), b browses. Del clears it.",
  int: "Left and Right step it, Enter types a number. Del clears it.",
  num: "Left and Right step it, Enter types a number. Del clears it.",
  bool: "Enter or Space changes it.",
  enum: "Left and Right walk the choices. Del clears it.",
  model: "Enter opens the model picker.",
  models: "Enter opens the model picker: Space marks a model, Enter keeps the marked ones.",
  numbers: "Enter types the numbers as one line: 1, 2, 3 or -4..4 step 2. Del empties it.",
  choices: "Left and Right walk through all of them and each alone. Del empties it.",
  sum: "A list of terms: Space unfolds it, + adds a term, Del on a term removes it.",
  array: "A list: Space unfolds it, + adds an item, Del on an item removes it.",
  object: "Enter unfolds its fields.",
  union: "Enter unfolds its fields; its first field chooses which fields it has.",
  raw: "Enter edits it as JSON.",
};

function Editor({ op, row }: { op: OpName; row: FormRow }) {
  const f = row.field;
  const [text, setText] = useState(() => editText(f));
  const path = !f.raw && f.node.kind === "path";
  const done = () => {
    editing.set("");
    focusForm();
  };
  const key = (e: KeyboardEvent<HTMLInputElement>) => {
    if (path && e.key === "Tab" && !e.shiftKey) {
      e.preventDefault();
      e.stopPropagation();
      completePath(text)
        .then((c) => {
          setText(c.text);
          if (c.note) status(c.note);
        })
        .catch((err: unknown) => status(errorText(err), "error"));
      return;
    }
    if (path && e.key === "ArrowDown") {
      e.preventDefault();
      e.stopPropagation();
      commit(f, text);
      done();
      return browseField(op);
    }
    if (e.key !== "Enter" && e.key !== "Escape") return;
    e.preventDefault();
    e.stopPropagation();
    if (e.key === "Enter") commit(f, text);
    done();
  };
  return (
    <span data-pane={PANE.lab_edit}>
      <input className="field" type="text" spellCheck={false} autoFocus onFocus={(e) => e.currentTarget.select()} aria-label={f.key} value={text} onChange={(e) => setText(e.target.value)} onKeyDown={key} onBlur={() => editing.get() === row.path && editing.set("")} onClick={(e) => e.stopPropagation()} />
    </span>
  );
}

function Arrows({ text, onStep }: { text: string; onStep: (dir: 1 | -1) => void }) {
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
      <span className="mono">{text}</span>
      {arrow("▸", 1, "more")}
    </span>
  );
}

function ValueCell({ op, form, row, selected, isEditing }: { op: OpName; form: FormState; row: FormRow; selected: boolean; isEditing: boolean }) {
  const f = row.field;
  const text = shownValue(f);
  const quiet = !f.set && !f.children.some((c) => c.set);
  const steps = !f.raw && ["int", "num", "enum", "choices"].includes(f.node.kind);
  let value;
  if (isEditing) value = <Editor op={op} row={row} />;
  else if (isGroup(f)) value = `${f.open ? "▾" : "▸"} ${text}`;
  else if (selected && steps) value = <Arrows text={text} onStep={(dir) => stepRow(row, parentOf(form, row), dir)} />;
  else value = text;
  return (
    <span
      className={quiet ? "value mono faint" : "value mono"}
      onClick={(e) => {
        if ((e.target as HTMLElement).closest("button, input")) return;
        e.stopPropagation();
        open(op, form, row);
      }}
    >
      {value}
      {selected && !isEditing && !f.raw && f.node.kind === "path" ? (
        <TextButton className="small" tip={tip.action(ACTION.lab_form_browse)} onPress={() => browseField(op)}>
          browse
        </TextButton>
      ) : null}
    </span>
  );
}

/** The rows of the form of an operation, and what the selected field is. */
export function FormView({ op }: { op: OpName }) {
  // (a draft is edited in place: the version says when to draw again)
  useStore(lab, (l) => l.version);
  const form = useStore(lab, (l) => l.forms[op]);
  const at = useStore(editing);
  if (!form) return <p className="empty">Reading the form.</p>;
  if (form.failed) return <p className="empty error">{`× the form of ${op} could not be read: ${form.failed}`}</p>;
  if (!form.root) return <p className="empty">Reading the form.</p>;
  const rows = rowsNow(form);
  const cur = rows.find((r) => r.path === form.cursor) ?? rows[0];
  return (
    <>
      <div className="list scroll" role="listbox" aria-label="Arguments">
        {rows.length === 0 ? <p className="empty">{`${op} takes no arguments.`}</p> : null}
        {rows.map((row) => {
          const f = row.field;
          const selected = row === cur;
          return (
            <Item key={row.path} className={row.depth ? "prop arg sub" : "prop arg"} selected={selected} tip={tip.text(f.key, f.node.description)} onSelect={() => setCursor(op, row.path)}>
              <span className="mono cut name" style={vars({ "--depth": row.depth })}>
                {`${f.key}${f.required && row.list === undefined ? "*" : ""}`}
              </span>
              <ValueCell op={op} form={form} row={row} selected={selected} isEditing={selected && at === row.path} />
              <span className="faint">{f.raw && f.node.kind !== "raw" ? "json" : f.node.tag}</span>
            </Item>
          );
        })}
      </div>
      <div className="about">
        {cur ? (
          <>
            <Ruled sub name={<span className="mono">{cur.field.key}</span>} meta={cur.field.required ? "required" : "optional"} />
            <p className="pad">
              {cur.field.node.description}
              {cur.field.node.description ? " " : ""}
              <span className="muted">{cur.field.raw ? HOW.raw : (HOW[cur.field.node.kind] ?? "")}</span>
            </p>
          </>
        ) : null}
      </div>
    </>
  );
}

/** The whole form as one JSON object. */
export function RawForm({ op }: { op: OpName }) {
  const form = useStore(lab, (l) => l.forms[op]);
  if (!form) return null;
  return (
    <>
      <div className="pad raw-pad">
        <textarea
          className="field raw-form"
          rows={14}
          spellCheck={false}
          aria-label={`The arguments of ${op} as JSON`}
          value={form.rawText}
          onChange={(e) => lab.set((last) => ({ ...last, forms: { ...last.forms, [op]: { ...form, rawText: e.target.value } } }))}
          onKeyDown={(e) => {
            if (e.key !== "Escape") return;
            e.stopPropagation();
            focusForm();
          }}
        />
      </div>
      <div className="about">
        <p className="pad muted">The arguments as one JSON object. What is not written is left out of the call.</p>
      </div>
    </>
  );
}
