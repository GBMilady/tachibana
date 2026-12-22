import { describe, expect, it } from "vitest";
import formsJson from "../fixtures/forms.json";
import type { FormNode } from "../types/lab";
import { addItem, build, collect, cycleChoices, fieldAt, FormError, isGroup, load, loadArguments, numbersText, parseNumbers, removeItem, reset, retag, rowsOf, setNumbers, shownValue, toggleRaw, touched, value } from "./draft";
import type { Field } from "./draft";

const forms = formsJson as unknown as Record<string, { op: string; fields: FormNode }>;
const ops = Object.keys(forms);

/** A value for a field, made from the tree alone: what a person could put into it. */
function sample(node: FormNode): unknown {
  switch (node.kind) {
    case "str":
      return "some text";
    case "path":
      return "some/path";
    case "model":
      return "tiny-dense";
    case "int":
      return node.minimum ?? 1;
    case "num":
      return node.minimum ?? 0.5;
    case "bool":
      return true;
    case "enum":
      return node.choices![node.choices!.length - 1];
    case "models":
      return ["tiny-dense", "another"];
    case "numbers":
      return node.integer ? [1, 2, 3] : [0.5, 2];
    case "choices":
      return [node.choices![0]];
    case "array":
    case "sum":
      return [sample(node.item!)];
    case "object":
      return Object.fromEntries(node.children!.map((c) => [c.key, sample(c)]));
    case "union": {
      const alt = node.alternatives![node.alternatives!.length - 1]!;
      return Object.fromEntries(alt.children.map((c) => [c.key, c.key === node.tag_key ? alt.value : sample(c)]));
    }
    case "raw": {
      const types = node.types ?? [];
      if (types.includes("object") || types.length === 0) return { k: "v" };
      if (types.includes("array")) return [1, "two"];
      if (types.includes("string")) return "plain text";
      if (types.includes("integer") || types.includes("number")) return 3;
      return types.includes("boolean") ? true : null;
    }
  }
}

function every(node: FormNode, visit: (n: FormNode) => void): void {
  visit(node);
  node.children?.forEach((c) => every(c, visit));
  if (node.item) every(node.item, visit);
  node.alternatives?.forEach((a) => a.children.forEach((c) => every(c, visit)));
}

describe("the form of every operation", () => {
  it("is in the fixture for all 154 operations, and names only kinds the page has an editor for", () => {
    expect(ops.length).toBe(154);
    const kinds = new Set<string>();
    for (const op of ops) every(forms[op]!.fields, (n) => kinds.add(n.kind));
    expect([...kinds].sort()).toEqual(["array", "bool", "choices", "enum", "int", "model", "models", "num", "numbers", "object", "path", "raw", "str", "sum", "union"]);
  });

  it.each(ops)("%s: a new form shows a row a field and sends only what is required", (op) => {
    const node = forms[op]!.fields;
    const root = build(node);
    const rows = rowsOf(root);
    const top = rows.filter((r) => r.depth === 0);
    expect(top.map((r) => r.field.key)).toEqual((node.children ?? []).map((c) => c.key));
    for (const r of rows) expect(typeof shownValue(r.field)).toBe("string");
    expect(touched(root)).toBe(false);
    const required = (node.children ?? []).filter((c) => c.required).map((c) => c.key);
    let sent: Record<string, unknown> | null = null;
    let stopped: unknown = null;
    try {
      sent = collect(root);
    } catch (e) {
      stopped = e;
    }
    // nothing typed: the form names a required field that is empty ..
    if (stopped) expect(stopped).toBeInstanceOf(FormError);
    // .. or sends the required fields, and a list whose default has items (the core's rule:
    // an item of a list is always sent)
    const listed = (node.children ?? []).filter((c) => Array.isArray(c.default) && c.default.length > 0).map((c) => c.key);
    if (sent) expect(Object.keys(sent).filter((k) => !required.includes(k) && !listed.includes(k))).toEqual([]);
  });

  it.each(ops)("%s: collects the arguments that were put into every field, and loads them back unchanged", (op) => {
    const node = forms[op]!.fields;
    const args = sample(node) as Record<string, unknown>;
    const root = build(node);
    for (const child of root.children) load(child, args[child.key]);
    expect(collect(root)).toEqual(args);
    // no field had to fall back to raw JSON for a value of its own kind
    const raw: string[] = [];
    const walk = (f: Field) => {
      if (f.raw && f.node.kind !== "raw") raw.push(f.key);
      f.children.forEach(walk);
    };
    walk(root);
    expect(raw).toEqual([]);
    // a saved form, loaded again
    const again = build(node);
    loadArguments(again, JSON.parse(JSON.stringify(args)) as Record<string, unknown>);
    expect(collect(again)).toEqual(args);
    // and every field edited as JSON instead sends the same
    const asJson = build(node);
    for (const child of asJson.children) {
      load(child, args[child.key]);
      if (child.node.kind !== "raw") toggleRaw(child);
    }
    expect(collect(asJson)).toEqual(args);
    for (const child of asJson.children) if (child.node.kind !== "raw") toggleRaw(child);
    expect(collect(asJson)).toEqual(args);
  });
});

describe("the form's rules", () => {
  const generate = () => build(forms.generate!.fields);

  it("sends a field when it was set or is required, and leaves an untouched group out", () => {
    const root = generate();
    expect(() => collect(root)).toThrow("prompt: required");
    load(fieldAt(root, "prompt")!, "The Wired is");
    expect(collect(root)).toEqual({ prompt: "The Wired is" });
    // a default is shown and not sent; once it is set, it is sent even as the default
    const max = fieldAt(root, "max_tokens")!;
    expect([max.text, max.set]).toEqual(["128", false]);
    load(max, 128);
    expect(collect(root)).toEqual({ prompt: "The Wired is", max_tokens: 128 });
    // a field of a group makes the group be sent, with that field alone
    const variant = fieldAt(root, "variant")!;
    expect(isGroup(variant)).toBe(true);
    load(fieldAt(root, "variant/quant")!, "fp32");
    expect(collect(root)).toEqual({ prompt: "The Wired is", max_tokens: 128, variant: { quant: "fp32" } });
    // Del: back to what a new form shows
    reset(max);
    reset(variant);
    expect(collect(root)).toEqual({ prompt: "The Wired is" });
    // a number that is no number stops the run with the field's name
    max.text = "many";
    max.set = true;
    expect(() => collect(root)).toThrow('max_tokens: "many" is not an integer');
    expect(value(max, false)).toBeUndefined();
  });

  it("keeps a value a field's kind cannot hold as raw JSON, and switches a field to JSON and back", () => {
    const root = generate();
    const max = fieldAt(root, "max_tokens")!;
    load(max, "sixty-four");
    expect([max.raw, max.text]).toEqual([true, '"sixty-four"']);
    expect(value(max, true)).toBe("sixty-four");
    // an object with a property the form has no field for stays whole
    const variant = fieldAt(root, "variant")!;
    load(variant, { quant: "fp32", surprise: 1 });
    expect(variant.raw).toBe(true);
    expect(value(variant, true)).toEqual({ quant: "fp32", surprise: 1 });
    // by hand: a field as JSON, edited, and back to its own editor
    const temperature = fieldAt(root, "temperature")!;
    load(temperature, 0.5);
    toggleRaw(temperature);
    expect([temperature.raw, temperature.text]).toEqual([true, "0.5"]);
    temperature.text = "0.25";
    toggleRaw(temperature);
    expect([temperature.raw, temperature.text, value(temperature, true)]).toEqual([false, "0.25", 0.25]);
    temperature.text = "{not json";
    temperature.raw = true;
    expect(() => toggleRaw(temperature)).toThrow("temperature: not valid JSON");
    // a field whose schema has no simpler form says so
    const history = fieldAt(build(forms.chat_script!.fields), "config/history");
    expect(() => toggleRaw(history!)).toThrow("is raw JSON already");
  });

  it("edits a list: items added and removed, numbers as one line, choices walked", () => {
    const root = generate();
    const sides = fieldAt(root, "models")!;
    const first = addItem(sides)!;
    load(fieldAt(root, "models/[0]/model")!, "tiny-dense");
    addItem(sides);
    load(fieldAt(root, "models/[1]/model")!, "tiny-moe");
    expect(first.key).toBe("[0]");
    expect(value(sides, true)).toEqual([{ model: "tiny-dense" }, { model: "tiny-moe" }]);
    removeItem(sides, 0);
    expect(sides.children.map((c) => c.key)).toEqual(["[0]"]);
    expect(value(sides, true)).toEqual([{ model: "tiny-moe" }]);
    // an item's required field that is empty stops the run
    addItem(sides);
    expect(() => value(sides, true)).toThrow("model: required");

    const ids = fieldAt(build(forms.tokenize!.fields), "ids")!;
    setNumbers(ids, "1, 2  3, 10..14 step 2");
    expect(value(ids, true)).toEqual([1, 2, 3, 10, 12, 14]);
    expect(numbersText(ids)).toBe("1, 2, 3, 10, 12, 14");
    expect(() => setNumbers(ids, "1.5")).toThrow("ids: 1.5 is not an integer");
    expect(parseNumbers("0..1 step 0.25, 2")).toEqual([0, 0.25, 0.5, 0.75, 1, 2]);
    expect(parseNumbers("4..-4 step 4")).toEqual([4, 0, -4]);
    expect(() => parseNumbers("1, two")).toThrow('"two" is not a number');
    expect(() => parseNumbers("0..1 step 0")).toThrow("the step is 0");

    const include = fieldAt(build(forms.chat_state!.fields), "include")!;
    const all = include.node.choices!;
    cycleChoices(include, 1);
    expect(value(include, true)).toEqual(all);
    cycleChoices(include, 1);
    expect(value(include, true)).toEqual([all[0]]);
    cycleChoices(include, -1);
    cycleChoices(include, -1);
    expect(value(include, true)).toEqual([all[all.length - 1]]);
  });

  it("changes the fields of a union with its tag, and keeps what both alternatives have", () => {
    const root = build(forms.suite!.fields);
    const datasets = fieldAt(root, "spec/datasets")!;
    const item = addItem(datasets)!;
    expect(item.node.kind).toBe("union");
    const tag = item.node.tag_key!;
    const alternatives = item.node.alternatives!;
    expect(item.children[0]?.key).toBe(tag);
    // the first alternative, as a new item shows it
    expect((value(item, true) as Record<string, unknown>)[tag]).toBe(alternatives[0]!.value);
    const name = item.children.find((c) => c.key === "name")!;
    load(name, "mine");
    const at = alternatives.findIndex((a) => a.children.some((c) => c.key === "path"));
    retag(item, at);
    expect(item.children.map((c) => c.key)).toEqual(alternatives[at]!.children.map((c) => c.key));
    expect(item.children.find((c) => c.key === "name")?.text).toBe("mine");
    expect(() => value(item, true)).toThrow("path: required");
    load(item.children.find((c) => c.key === "path")!, "corpus.txt");
    expect(value(item, true)).toEqual({ [tag]: alternatives[at]!.value, name: "mine", path: "corpus.txt" });
    // a value with a tag no alternative has stays JSON
    load(item, { [tag]: "nothing-of-the-kind" });
    expect(item.raw).toBe(true);
  });
});
