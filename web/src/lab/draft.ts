// The draft of a form: the tree of fields `describe {what: ["form"], op}` gives, with what
// was typed into each. Nothing here knows any operation: a field's kind, its choices, its
// alternatives and the field of a new list item all come from the tree.
//
// The arguments a form sends follow the core's one rule (`ops::form`): a field is sent
// when it was set or is required; an object nobody touched is left out. A value that a
// field's kind cannot hold (a loaded form file, a follow-up call of a result) turns the
// field into raw JSON, so nothing is lost. Whether a value is one the operation takes is
// the core's to say when the call is made.

import type { Alternative, FormNode } from "../types/lab";

export interface Field {
  node: FormNode;
  /** The field's name; `[2]` for the third item of a list. */
  key: string;
  required: boolean;
  /** It was filled in (typed, picked, loaded): it is sent. */
  set: boolean;
  /** It is edited as JSON text: a `raw` field, one switched by hand, or one that was
      given a value its kind cannot hold. */
  raw: boolean;
  /** What a text, a number or a raw field holds. */
  text: string;
  flag: boolean;
  /** The choice of an `enum`; the alternative of a `union`. */
  sel: number;
  /** The models of a `models` field. */
  picks: string[];
  /** The fields of an object or a union; the items of a list. */
  children: Field[];
  open: boolean;
}

export class FormError extends Error {}

const LISTS = ["array", "numbers", "choices", "sum"];

export function isList(f: Field): boolean {
  return !f.raw && LISTS.includes(f.node.kind);
}

export function isGroup(f: Field): boolean {
  return !f.raw && (f.node.kind === "object" || f.node.kind === "union" || isList(f));
}

function same(a: unknown, b: unknown): boolean {
  return a === b || JSON.stringify(a) === JSON.stringify(b);
}

/** The fields of a union's alternative, the tag (an `enum` of every alternative) on it. */
function alternativeFields(node: FormNode, at: number): Field[] {
  const alt: Alternative | undefined = node.alternatives?.[at];
  const fields = (alt?.children ?? node.children ?? []).map((c) => build(c));
  const tag = fields.find((c) => c.key === node.tag_key);
  if (tag && alt) tag.sel = Math.max(0, (tag.node.choices ?? []).findIndex((c) => same(c, alt.value)));
  return fields;
}

/** A field as a new form shows it: its default in place, nothing set. */
export function build(node: FormNode, key: string = node.key): Field {
  const f: Field = { node, key, required: node.required, set: false, raw: node.kind === "raw", text: "", flag: false, sel: 0, picks: [], children: [], open: node.open };
  if (node.kind === "object") f.children = (node.children ?? []).map((c) => build(c));
  if (node.kind === "union") f.children = alternativeFields(node, 0);
  if (node.default !== undefined && node.default !== null) {
    load(f, node.default);
    unset(f);
  }
  return f;
}

function unset(f: Field): void {
  f.set = false;
  f.children.forEach(unset);
}

/** Something in this field was filled in. */
export function touched(f: Field): boolean {
  return f.set || f.children.some(touched);
}

/** Back to what a new form shows. */
export function reset(f: Field): void {
  const fresh = build(f.node, f.key);
  Object.assign(f, fresh, { open: f.open });
}

function rawFrom(f: Field, v: unknown): void {
  f.raw = true;
  f.children = [];
  // a text that is not JSON, in a field that takes text, is the text itself
  f.text = typeof v === "string" && takesText(f.node) && !parses(v) ? v : JSON.stringify(v);
  f.set = true;
}

function parses(text: string): boolean {
  try {
    JSON.parse(text);
    return true;
  } catch {
    return false;
  }
}

function takesText(node: FormNode): boolean {
  if (node.kind === "raw") return (node.types ?? []).includes("string");
  return node.kind === "str" || node.kind === "path" || node.kind === "model";
}

function isObject(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

/** Appends an item to a list and returns it. */
export function addItem(f: Field): Field | null {
  if (!isList(f) || !f.node.item) return null;
  const item = build(f.node.item, `[${f.children.length}]`);
  item.open = true;
  item.required = true;
  f.children.push(item);
  f.set = true;
  f.open = true;
  return item;
}

export function removeItem(f: Field, at: number): void {
  if (!isList(f) || at < 0 || at >= f.children.length) return;
  f.children.splice(at, 1);
  f.children.forEach((c, i) => (c.key = `[${i}]`));
}

function setItems(f: Field, values: unknown[]): void {
  f.children = [];
  for (const v of values) {
    const item = addItem(f);
    if (item) load(item, v);
  }
  f.open = false;
  f.set = values.length > 0 || f.required;
}

/** Fills a field from a value. A value the field's kind cannot hold makes it raw JSON. */
export function load(f: Field, v: unknown): void {
  f.set = true;
  const { node } = f;
  const kind = node.kind;
  f.raw = false;
  if (kind === "raw") return rawFrom(f, v);
  if ((kind === "str" || kind === "path" || kind === "model") && typeof v === "string") {
    f.text = v;
  } else if (kind === "int" && typeof v === "number" && Number.isInteger(v)) {
    f.text = String(v);
  } else if (kind === "num" && typeof v === "number") {
    f.text = String(v);
  } else if (kind === "bool" && typeof v === "boolean") {
    f.flag = v;
  } else if (kind === "enum" && (node.choices ?? []).some((c) => same(c, v))) {
    f.sel = (node.choices ?? []).findIndex((c) => same(c, v));
  } else if (kind === "models" && Array.isArray(v) && v.every((x) => typeof x === "string")) {
    f.picks = v.slice() as string[];
  } else if (kind === "object" && isObject(v)) {
    f.children = (node.children ?? []).map((c) => build(c));
    for (const [k, x] of Object.entries(v)) {
      const child = f.children.find((c) => c.key === k);
      // a property the form has no field for: the whole object stays JSON, so it is kept
      if (!child) return rawFrom(f, v);
      load(child, x);
    }
  } else if (kind === "union" && isObject(v)) {
    const at = (node.alternatives ?? []).findIndex((a) => same(a.value, v[node.tag_key ?? ""]));
    if (at < 0) return rawFrom(f, v);
    f.sel = at;
    f.children = alternativeFields(node, at);
    for (const [k, x] of Object.entries(v)) {
      const child = f.children.find((c) => c.key === k);
      if (!child) return rawFrom(f, v);
      load(child, x);
    }
  } else if (LISTS.includes(kind) && Array.isArray(v)) {
    f.children = [];
    for (const x of v) {
      const item = addItem(f);
      if (item) load(item, x);
    }
    f.set = true;
    // a list edited as one line shows its items on that line: it stays folded
    f.open = kind === "array" || kind === "sum";
  } else {
    rawFrom(f, v);
  }
}

/** After the tag of a union was changed: the fields of the alternative it names now. A
    field both alternatives have keeps what was typed. */
export function retag(f: Field, at: number): void {
  if (f.raw || f.node.kind !== "union" || at === f.sel) return;
  const old = f.children;
  f.children = alternativeFields(f.node, at);
  f.sel = at;
  f.set = true;
  for (const c of f.children) {
    const before = old.find((o) => o.key === c.key);
    if (c.key === f.node.tag_key) c.set = true;
    else if (before && before.set && !isGroup(before) && before.node.kind === c.node.kind && same(before.node.choices, c.node.choices)) Object.assign(c, { set: true, raw: before.raw, text: before.text, flag: before.flag, sel: before.sel, picks: before.picks });
  }
}

/** The value a field sends: `undefined` when it is left out. `strict` reports a required
    field that is empty and JSON that does not parse; otherwise such fields are skipped. */
export function value(f: Field, strict: boolean): unknown {
  const emit = f.set || f.required;
  const missing = (what: string): undefined => {
    if (strict && f.required) throw new FormError(`${f.key}: ${what}`);
    return undefined;
  };
  if (f.raw) {
    const t = f.text.trim();
    if (t === "") {
      if (!f.required) return undefined;
      const types = f.node.types ?? [];
      if (f.node.kind === "raw" && types.length === 1 && types[0] === "object") return {};
      if (f.node.kind === "raw" && types.length === 1 && types[0] === "array") return [];
      return missing("required");
    }
    try {
      return JSON.parse(t) as unknown;
    } catch (e) {
      if (takesText(f.node)) return f.text;
      if (strict) throw new FormError(`${f.key}: not valid JSON (${e instanceof Error ? e.message : String(e)})`);
      return undefined;
    }
  }
  switch (f.node.kind) {
    case "str":
    case "path":
    case "model":
      if (!emit) return undefined;
      if (f.text === "" && !f.set) return missing("required");
      return f.text;
    case "int":
    case "num": {
      if (!emit) return undefined;
      const t = f.text.trim();
      if (t === "") return missing("a number is required");
      const n = Number(t);
      if (/^[+-]?\d+$/.test(t) && Number.isFinite(n)) return n;
      if (f.node.kind === "num" && Number.isFinite(n)) return n;
      if (strict) throw new FormError(`${f.key}: ${JSON.stringify(t)} is not ${f.node.kind === "int" ? "an integer" : "a number"}`);
      return undefined;
    }
    case "bool":
      return emit ? f.flag : undefined;
    case "enum":
      return emit ? (f.node.choices ?? [])[f.sel] : undefined;
    case "models":
      return emit ? f.picks.slice() : undefined;
    case "object":
    case "union": {
      // an optional group nobody touched is left out, whatever it would require
      if (!emit && !touched(f)) return undefined;
      const out: Record<string, unknown> = {};
      for (const c of f.children) {
        const v = value(c, strict);
        if (v !== undefined) out[c.key] = v;
      }
      return emit || Object.keys(out).length > 0 ? out : undefined;
    }
    default: {
      const out: unknown[] = [];
      for (const c of f.children) {
        const v = value(c, strict);
        if (v !== undefined) out.push(v);
      }
      return emit || out.length > 0 ? out : undefined;
    }
  }
}

/** Switches a field between its own editor and raw JSON. Throws when the JSON does not parse. */
export function toggleRaw(f: Field): void {
  if (f.node.kind === "raw") throw new FormError(`${f.key} is raw JSON already (its schema has no simpler form)`);
  if (f.raw) {
    const t = f.text.trim();
    let parsed: unknown;
    if (t !== "") {
      try {
        parsed = JSON.parse(t);
      } catch (e) {
        if (!takesText(f.node)) throw new FormError(`${f.key}: not valid JSON (${e instanceof Error ? e.message : String(e)})`);
        parsed = f.text;
      }
    }
    const fresh = build(f.node, f.key);
    fresh.open = f.open;
    fresh.required = f.required;
    if (parsed !== undefined) load(fresh, parsed);
    Object.assign(f, fresh);
    return;
  }
  const v = value(f, false);
  f.raw = true;
  f.children = [];
  f.text = v === undefined ? "" : JSON.stringify(v);
}

// ---- lists typed as one line -----------------------------------------------------------------

/** Numbers from one line: `-2, 0, 2`, `1 2 3`, `-4..4 step 2`, `0..1 step 0.25, 2`. */
export function parseNumbers(text: string): number[] {
  const MAX = 100000;
  const num = (t: string): number => {
    const x = Number(t.trim());
    if (t.trim() === "" || !Number.isFinite(x)) throw new FormError(`${JSON.stringify(t.trim())} is not a number`);
    return x;
  };
  const out: number[] = [];
  for (const part of text.split(",").map((p) => p.trim()).filter(Boolean)) {
    const at = part.indexOf("..");
    if (at < 0) {
      for (const t of part.split(/\s+/)) out.push(num(t));
    } else {
      const rest = part.slice(at + 2);
      const cut = rest.indexOf("step");
      const lo = num(part.slice(0, at));
      const hi = num(cut < 0 ? rest : rest.slice(0, cut));
      const step = cut < 0 ? 1 : Math.abs(num(rest.slice(cut + 4)));
      if (step === 0) throw new FormError(`${JSON.stringify(part)}: the step is 0`);
      const n = Math.floor(Math.abs(hi - lo) / step + 1e-9);
      if (n >= MAX) throw new FormError(`${JSON.stringify(part)} is more than ${MAX} numbers`);
      const dir = hi < lo ? -1 : 1;
      // rounded to 9 decimals, so 0..1 step 0.1 gives 0.3 and not 0.30000000000000004
      for (let i = 0; i <= n; i += 1) out.push(Math.round((lo + dir * step * i) * 1e9) / 1e9);
    }
    if (out.length > MAX) throw new FormError(`more than ${MAX} numbers`);
  }
  return out;
}

/** The numbers of a number list as one line. */
export function numbersText(f: Field): string {
  return f.children
    .map((c) => c.text.trim())
    .filter(Boolean)
    .join(", ");
}

/** Fills a number list from one line. */
export function setNumbers(f: Field, text: string): void {
  const values = parseNumbers(text);
  if (f.node.integer) for (const x of values) if (!Number.isInteger(x)) throw new FormError(`${f.key}: ${x} is not an integer`);
  setItems(f, values);
}

/** Steps a list of fixed choices through: every choice, then each choice alone. */
export function cycleChoices(f: Field, dir: 1 | -1): void {
  const all = f.node.choices ?? [];
  if (!all.length) return;
  const states: unknown[][] = [all, ...(all.length > 1 ? all.map((c) => [c]) : [])];
  const now = f.children.map((c) => value(c, false));
  const at = states.findIndex((s) => same(s, now));
  const next = at < 0 ? (dir < 0 ? states.length - 1 : 0) : (at + dir + states.length) % states.length;
  setItems(f, states[next] ?? []);
  f.set = true;
}

// ---- the form as a whole ---------------------------------------------------------------------

/** The arguments the form sends. Throws a `FormError` naming the first field that stops it. */
export function collect(root: Field): Record<string, unknown> {
  const v = value(root, true);
  return isObject(v) ? v : {};
}

/** Fills the form from an arguments object (a form file, a follow-up call). */
export function loadArguments(root: Field, args: Record<string, unknown>): void {
  reset(root);
  load(root, args);
  root.open = true;
}

export interface FormRow {
  field: Field;
  /** Where it is, from the root: `spec/terms/[0]/weight`. */
  path: string;
  depth: number;
  /** The list it is an item of. */
  list?: Field;
  index?: number;
}

/** The visible rows of a form: every field, and under an unfolded group its own. */
export function rowsOf(root: Field): FormRow[] {
  const out: FormRow[] = [];
  const walk = (f: Field, path: string, depth: number, list?: Field, index?: number) => {
    out.push({ field: f, path, depth, list, index });
    if (!isGroup(f) || !f.open) return;
    const items = isList(f);
    f.children.forEach((c, i) => walk(c, `${path}/${c.key}`, depth + 1, items ? f : undefined, items ? i : undefined));
  };
  root.children.forEach((c) => walk(c, c.key, 0));
  return out;
}

/** The field at a path of the form, if there is one. */
export function fieldAt(root: Field, path: string): Field | undefined {
  let at: Field | undefined = root;
  for (const key of path.split("/")) at = at?.children.find((c) => c.key === key);
  return at;
}

/** What a row shows for its value. */
export function shownValue(f: Field): string {
  if (f.raw) return f.text.trim() === "" ? "-" : f.text;
  switch (f.node.kind) {
    case "bool":
      return String(f.flag);
    case "enum": {
      const c = (f.node.choices ?? [])[f.sel];
      return f.set || f.required || f.node.default !== undefined ? (typeof c === "string" ? c : JSON.stringify(c)) : "-";
    }
    case "models":
      return f.picks.length ? f.picks.join(", ") : "none";
    case "object":
    case "union":
      return `${f.children.length} field${f.children.length === 1 ? "" : "s"}`;
    case "numbers":
      return f.children.length ? numbersText(f) : "none";
    case "choices":
      return f.children.length ? f.children.map((c) => String(value(c, false))).join(", ") : "none";
    case "array":
    case "sum":
      return f.children.length ? `${f.children.length} item${f.children.length === 1 ? "" : "s"}` : "none";
    default:
      return f.text === "" ? (f.required ? "required" : "-") : f.text;
  }
}
