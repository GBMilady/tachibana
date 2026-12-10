//! The form model: an op's JSON Schema as a tree of fields a front end can edit, and the
//! form file. Nothing here knows any op or any screen: a field's kind comes from the schema
//! (and the property name, for the model picker and path fields), and whatever a kind
//! cannot express is a raw JSON field, so every schema has a form and every argument object
//! can be loaded and saved.
//!
//! Two readers. A front end in this process edits a `Form` (`Node::load`, `value`,
//! `toggle_raw`, the one-line lists). A front end elsewhere gets the same tree as data from
//! `describe {what: ["form"], op}`, which returns `fields(op)`:
//!
//! ```text
//! Node (a form field) = {key, kind: "str" | "int" | "num" | "bool" | "enum" | "model" | "models" | "path" |
//!                             "numbers" | "choices" | "sum" | "array" | "object" | "union" | "raw",
//!                        tag, required, default?, minimum?, maximum?, choices?, description, open,
//!                        children?: [Node], item?: Node, path_kind?: "file" | "dir" | "any", door?: true,
//!                        integer?, types?, tag_key?, alternatives?: [{value, description, operand?, children: [Node]}]}
//! ```
//!
//! - `path_kind` (a `path` field): what the path names, a file, a directory, or either
//!   (`any`), so that a file browser knows what to offer. Read from the field's name and
//!   what its schema says of it (`path_kind_of`).
//! - `door`: the argument is not the operation's but the door's: every door takes
//!   `wait_ms` for a job op and takes it off before the job is queued. A form that shows
//!   the operation's own arguments leaves such a field out, or sets it apart.
//!
//! - `tag` is the kind in words, for the edge of a row (`text`, `1 or more`, `yes/no`).
//! - `choices`: the values of an `enum`, and of the items of a `choices` list.
//! - `numbers` is a list of plain numbers typed as one line (`integer` says which);
//!   `choices` a list whose items are one of a few fixed values; `sum` a list of weighted
//!   terms typed as `a - b + 2*c`; `array` any other list. Each of the four has `item`, the
//!   field of one new item.
//! - `raw` is JSON text; `types` are the JSON types its schema allows (none: any).
//! - `union` is an object that is one of several alternatives, told apart by the value of
//!   the property `tag_key`: `alternatives` holds the fields of each (the tag first, as an
//!   `enum`), `children` those of the first, which is what a new form shows. The item of a
//!   `sum` is a union whose alternatives also name their `operand`, the field a term is
//!   about (`token` in `token:5`).
//! - The arguments a form sends, by one rule: a field is sent when it was set or is
//!   required; an object nobody touched is left out.
//! - The lists typed as one line (`numbers`, `sum`) are read and written here, for a front
//!   end in this process by `Node::set_numbers` / `set_sum` / `numbers_text` / `sum_text`,
//!   and for one elsewhere by `describe {what: ["form"], op, line: {field, text | value}}`,
//!   which answers `form.line {field, kind, value, text}` (`line`): no front end parses a
//!   line itself.

use super::OpDef;
use anyhow::Result;
use serde_json::{json, Map, Value};

/// The `schema` of a saved form file. Stored in files: never changed.
pub const FORM_SCHEMA: &str = "lain-eval/lab-form/v1";

/// The file a form is saved as: `{schema, op, arguments}`.
pub fn file(op: &str, arguments: &Value) -> Value {
    json!({"schema": FORM_SCHEMA, "op": op, "arguments": arguments})
}

/// The field tree of an op's arguments, as `describe {what: ["form"]}` returns it under
/// `fields` (the `Node` shape above). Built from the schema a door shows for the op
/// (`bus::call_schema`: a job op has the door's `wait_ms` too), since that is what a front
/// end sends. An argument that is the door's and not the op's is marked `door`.
pub fn fields(op: &OpDef) -> Result<Value> {
    let mut tree = Form::new(op.name, &crate::bus::call_schema(op)).root.to_json();
    let own = super::op_schema(op);
    for child in tree["children"].as_array_mut().into_iter().flatten() {
        if child["key"].as_str().map(|k| own["properties"].get(k).is_none()).unwrap_or(false) {
            child["door"] = json!(true);
        }
    }
    Ok(tree)
}

/// The arguments of `op` that are the door's and not the op's own (`wait_ms` of a job op).
pub fn door_arguments(op: &OpDef) -> Vec<String> {
    let (door, own) = (crate::bus::call_schema(op), super::op_schema(op));
    door["properties"].as_object().map(|p| p.keys().filter(|k| own["properties"].get(k.as_str()).is_none()).cloned().collect()).unwrap_or_default()
}

/// What a path field names: `"dir"`, `"file"`, or `"any"` when it may be either or
/// nothing says. By the field's name first (`out_dir`, `dirs`, `store` are directories;
/// `file`, `files`, `script_path`, `out_path` are files), then, for a name that leaves it
/// open (`path`, `ledger`, `out`), by what the schema says of the field: it names a
/// directory, a file (or a JSONL), both, or neither.
pub fn path_kind_of(key: &str, description: &str) -> &'static str {
    let ends = |suffixes: &[&str]| suffixes.iter().any(|s| key == &s[1..] || key.ends_with(s));
    if ends(&["_dir", "_dirs"]) || key == "store" {
        return "dir";
    }
    if ends(&["_file", "_files"]) || (key.ends_with("_path") && key != "path") {
        return "file";
    }
    let words: Vec<String> = description.split(|c: char| !c.is_ascii_alphanumeric()).map(|w| w.to_ascii_lowercase()).collect();
    let says = |names: &[&str]| words.iter().any(|w| names.contains(&w.as_str()));
    // (a directory may be said to hold `flags.jsonl`: that word decides only for a field
    // nothing calls a directory)
    match (says(&["directory", "directories"]), says(&["file", "files"]), says(&["jsonl"])) {
        (true, false, _) => "dir",
        (false, true, _) | (false, false, true) => "file",
        _ => "any",
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Str,
    Int,
    Num,
    Bool,
    Enum,
    /// One model: an ID from the model list, or a directory.
    Model,
    /// Any number of models.
    Models,
    /// A file or a directory.
    Path,
    Object,
    Array,
    /// JSON text: unions, maps, `$ref`, `oneOf`, and anything switched to raw by hand.
    Raw,
}

#[derive(Debug, Clone)]
pub struct Node {
    pub key: String,
    pub kind: Kind,
    /// The kind the schema asks for; `kind` is `Raw` while the node is edited as JSON.
    pub native: Kind,
    pub schema: Value,
    pub required: bool,
    /// The value is sent. An unset optional field is left out of the arguments.
    pub set: bool,
    pub text: String,
    pub flag: bool,
    pub sel: usize,
    pub choices: Vec<Value>,
    pub picks: Vec<String>,
    pub children: Vec<Node>,
    pub open: bool,
    /// A key the schema does not list (kept from a loaded file or raw JSON).
    pub extra: bool,
}

/// The `type` of a schema as a list, `null` left out.
pub fn type_names(s: &Value) -> Vec<String> {
    match s.get("type") {
        Some(Value::String(t)) => vec![t.clone()],
        Some(Value::Array(a)) => a.iter().filter_map(|t| t.as_str()).filter(|t| *t != "null").map(String::from).collect(),
        _ => Vec::new(),
    }
}

fn desc_of(s: &Value) -> String {
    s.get("description").and_then(|d| d.as_str()).unwrap_or("").to_string()
}

fn is_model_key(key: &str) -> bool {
    key == "model" || key.ends_with("_model")
}

fn is_models_key(key: &str, desc: &str) -> bool {
    key == "models" || key.ends_with("_models") || desc.contains("model IDs") || desc.contains("IDs or directories")
}

fn is_path_key(key: &str) -> bool {
    const EXACT: [&str; 9] = ["path", "file", "dir", "store", "files", "dirs", "paths", "out", "ledger"];
    EXACT.contains(&key) || ["_path", "_file", "_dir", "_paths", "_files", "_dirs"].iter().any(|s| key.ends_with(s))
}

/// A tagged union: `anyOf` / `oneOf` whose alternatives are all objects with properties
/// that share one property holding a single-value `enum`, a different value in each.
/// Returns the tag's name and the alternatives. Such a schema gets a form (the tag as a
/// choice, then the fields of the chosen alternative); any other union stays raw JSON.
pub fn union_of(s: &Value) -> Option<(String, Vec<Value>)> {
    let o = s.as_object()?;
    if ["$ref", "allOf", "not", "if", "patternProperties", "const", "prefixItems", "enum", "properties", "items"].iter().any(|k| o.contains_key(*k)) {
        return None;
    }
    let alts = match (o.get("anyOf"), o.get("oneOf")) {
        (Some(Value::Array(a)), None) | (None, Some(Value::Array(a))) => a,
        _ => return None,
    };
    if !type_names(s).iter().all(|t| t == "object") {
        return None;
    }
    let props = |a: &Value| a.get("properties").and_then(|p| p.as_object()).filter(|_| type_names(a) == ["object"]).cloned();
    let first = props(alts.first()?)?;
    let tag_value = |a: &Value, k: &str| -> Option<Value> {
        let e = props(a)?.get(k)?.get("enum")?.as_array()?.clone();
        (e.len() == 1 && !e[0].is_null()).then(|| e[0].clone())
    };
    let tag = first.keys().find(|k| {
        let values: Vec<Option<Value>> = alts.iter().map(|a| tag_value(a, k)).collect();
        values.iter().all(|v| v.is_some()) && values.iter().enumerate().all(|(i, v)| !values[..i].contains(v))
    })?;
    Some((tag.clone(), alts.clone()))
}

/// The value of the tag in one alternative of a tagged union.
fn tag_value(alt: &Value, tag: &str) -> Value {
    alt.get("properties").and_then(|p| p.get(tag)).and_then(|t| t.get("enum")).and_then(|e| e.get(0)).cloned().unwrap_or(Value::Null)
}

/// The children of a tagged union built for alternative `i`: the tag as a choice among
/// every alternative's tag, then the alternative's own fields.
fn union_children(s: &Value, tag: &str, alts: &[Value], i: usize, depth: usize) -> Vec<Node> {
    let alt = &alts[i.min(alts.len() - 1)];
    let values: Vec<Value> = alts.iter().map(|a| tag_value(a, tag)).collect();
    let show = |v: &Value| v.as_str().map(String::from).unwrap_or_else(|| v.to_string());
    let about: Vec<String> = alts.iter().zip(&values).map(|(a, v)| format!("{}: {}", show(v), desc_of(a))).collect();
    let tag_schema = json!({"type": "string", "enum": values, "description": format!("{} {}", desc_of(s), about.join(" · ")).trim().to_string()});
    let mut tag_node = Node::build(tag, &tag_schema, true, depth + 1);
    tag_node.sel = i.min(alts.len() - 1);
    let mut out = vec![tag_node];
    out.extend(object_children(alt, depth).into_iter().filter(|c| c.key != tag));
    out
}

/// The children of an object schema: required fields first, then by name (the registry's
/// objects are sorted maps).
fn object_children(schema: &Value, depth: usize) -> Vec<Node> {
    let req: Vec<&str> = schema.get("required").and_then(|r| r.as_array()).map(|a| a.iter().filter_map(|x| x.as_str()).collect()).unwrap_or_default();
    let props = schema.get("properties").and_then(|p| p.as_object()).cloned().unwrap_or_default();
    let mut keys: Vec<&String> = props.keys().collect();
    keys.sort_by_key(|k| (!req.contains(&k.as_str()), k.to_string()));
    keys.into_iter().map(|k| Node::build(k, &props[k], req.contains(&k.as_str()), depth + 1)).collect()
}

/// What kind of field a schema is. `key` is the property name (an array item gets its
/// array's name).
pub fn kind_of(key: &str, s: &Value) -> Kind {
    if !s.is_object() {
        return Kind::Raw;
    }
    if s.get("enum").and_then(|e| e.as_array()).map(|a| !a.is_empty()).unwrap_or(false) {
        return Kind::Enum;
    }
    if union_of(s).is_some() {
        return Kind::Object;
    }
    if ["$ref", "oneOf", "anyOf", "allOf", "not", "if", "patternProperties", "const", "prefixItems"].iter().any(|k| s.get(*k).is_some()) {
        return Kind::Raw;
    }
    let t = type_names(s);
    if t.len() != 1 {
        return Kind::Raw;
    }
    let desc = desc_of(s);
    match t[0].as_str() {
        "string" if is_model_key(key) => Kind::Model,
        "string" if is_path_key(key) || desc.starts_with("A path:") => Kind::Path,
        "string" => Kind::Str,
        "integer" => Kind::Int,
        "number" => Kind::Num,
        "boolean" => Kind::Bool,
        "array" => match s.get("items") {
            Some(it) if it.is_object() => {
                if type_names(it) == ["string"] && it.get("enum").is_none() && is_models_key(key, &desc) {
                    Kind::Models
                } else {
                    Kind::Array
                }
            }
            _ => Kind::Raw,
        },
        "object" => match s.get("properties").and_then(|p| p.as_object()) {
            Some(p) if !p.is_empty() => Kind::Object,
            _ => Kind::Raw,
        },
        _ => Kind::Raw,
    }
}

/// `1 field`, `3 fields`.
fn count(n: usize, what: &str) -> String {
    format!("{n} {what}{}", if n == 1 { "" } else { "s" })
}

fn num_text(v: &Value) -> String {
    match v {
        Value::Number(n) => n.to_string(),
        other => other.to_string(),
    }
}

impl Node {
    pub fn build(key: &str, schema: &Value, required: bool, depth: usize) -> Node {
        let kind = kind_of(key, schema);
        let mut n = Node { key: key.to_string(), kind, native: kind, schema: schema.clone(), required, set: false, text: String::new(), flag: false, sel: 0, choices: Vec::new(), picks: Vec::new(), children: Vec::new(), open: depth == 0 || required, extra: false };
        match kind {
            Kind::Enum => n.choices = schema.get("enum").and_then(|e| e.as_array()).cloned().unwrap_or_default(),
            Kind::Object => match union_of(schema) {
                // a tagged union starts as its first alternative; `sel` is the one built
                Some((tag, alts)) => n.children = union_children(schema, &tag, &alts, 0, depth),
                None => n.children = object_children(schema, depth),
            },
            // a list edited as one line (numbers, a set of choices) keeps its items folded
            Kind::Array => n.open = n.number_items().is_none() && n.choice_items().is_none(),
            _ => {}
        }
        if let Some(d) = schema.get("default") {
            n.load(d);
            n.unset();
        }
        n
    }

    fn unset(&mut self) {
        self.set = false;
        for c in &mut self.children {
            c.unset();
        }
    }

    /// Something in this node was filled in.
    pub fn touched(&self) -> bool {
        self.set || self.children.iter().any(|c| c.touched())
    }

    pub fn is_group(&self) -> bool {
        matches!(self.kind, Kind::Object | Kind::Array)
    }

    /// The schema of this array's items.
    fn item_schema(&self) -> Value {
        self.schema.get("items").cloned().unwrap_or_else(|| json!({}))
    }

    /// Appends an item to an array node and returns its index.
    pub fn add_item(&mut self) -> Option<usize> {
        if self.kind != Kind::Array {
            return None;
        }
        let mut item = Node::build(&self.key, &self.item_schema(), true, 1);
        item.key = format!("[{}]", self.children.len());
        item.open = true;
        self.children.push(item);
        self.set = true;
        self.open = true;
        Some(self.children.len() - 1)
    }

    pub fn remove_item(&mut self, i: usize) {
        if self.kind == Kind::Array && i < self.children.len() {
            self.children.remove(i);
            for (j, c) in self.children.iter_mut().enumerate() {
                c.key = format!("[{j}]");
            }
        }
    }

    // ---- tagged unions --------------------------------------------------------------------

    /// This node is a tagged union shown as a form (not switched to raw JSON).
    pub fn is_union(&self) -> bool {
        self.kind == Kind::Object && union_of(&self.schema).is_some()
    }

    /// After the tag of a union changed: rebuilds the fields for the alternative it names
    /// now. A field both alternatives have keeps what was typed. True when it rebuilt.
    fn retag(&mut self) -> bool {
        if self.kind != Kind::Object {
            return false;
        }
        let Some((tag, alts)) = union_of(&self.schema) else { return false };
        let Some(want) = self.children.iter().find(|c| c.key == tag && c.kind == Kind::Enum).map(|t| t.sel.min(alts.len() - 1)) else { return false };
        if want == self.sel {
            return false;
        }
        let old = std::mem::take(&mut self.children);
        let mut fresh = union_children(&self.schema, &tag, &alts, want, 1);
        for c in &mut fresh {
            let Some(o) = old.iter().find(|o| o.key == c.key) else { continue };
            if c.key == tag {
                c.set = o.set;
            } else if o.native == c.native && !o.is_group() && o.kind == o.native && o.set && o.schema.get("enum") == c.schema.get("enum") {
                let (schema, required) = (c.schema.clone(), c.required);
                *c = o.clone();
                c.schema = schema;
                c.required = required;
            }
        }
        self.children = fresh;
        self.sel = want;
        true
    }

    /// Rebuilds every union below (and at) this node whose tag was changed.
    fn sync(&mut self) -> bool {
        let mut changed = self.retag();
        for c in &mut self.children {
            changed |= c.sync();
        }
        changed
    }

    // ---- lists edited as one line ------------------------------------------------------------

    /// A list of plain numbers: `Some(true)` when they must be integers.
    pub fn number_items(&self) -> Option<bool> {
        if self.kind != Kind::Array {
            return None;
        }
        let it = self.schema.get("items")?;
        if it.get("enum").is_some() {
            return None;
        }
        match type_names(it).as_slice() {
            [t] if t == "integer" => Some(true),
            [t] if t == "number" => Some(false),
            _ => None,
        }
    }

    /// A list whose items are one of a few fixed choices: the choices.
    pub fn choice_items(&self) -> Option<Vec<Value>> {
        if self.kind != Kind::Array {
            return None;
        }
        let e = self.schema.get("items")?.get("enum")?.as_array()?;
        (!e.is_empty() && e.iter().all(|c| !c.is_object() && !c.is_array())).then(|| e.clone())
    }

    /// A weighted sum: a list of tagged-union terms that each carry a numeric `weight`.
    /// Returns the tag's name and the alternatives.
    pub fn sum_items(&self) -> Option<(String, Vec<Value>)> {
        if self.kind != Kind::Array {
            return None;
        }
        let (tag, alts) = union_of(self.schema.get("items")?)?;
        let weighted = |a: &Value| a.get("properties").and_then(|p| p.get("weight")).map(|w| type_names(w) == ["number"]).unwrap_or(false);
        alts.iter().all(weighted).then_some((tag, alts))
    }

    fn set_items(&mut self, values: &[Value]) {
        self.children.clear();
        for v in values {
            if let Some(i) = self.add_item() {
                self.children[i].load(v);
            }
        }
        self.open = false;
        self.set = !values.is_empty() || self.required;
    }

    /// The numbers of a number list as one line: `-2, 0, 2`.
    pub fn numbers_text(&self) -> String {
        self.children.iter().map(|c| c.text.trim().to_string()).filter(|t| !t.is_empty()).collect::<Vec<_>>().join(", ")
    }

    /// Fills a number list from one line: numbers separated by commas or spaces, and
    /// ranges `lo..hi` (both ends included) with an optional `step s`: `-4..4 step 2`.
    pub fn set_numbers(&mut self, text: &str) -> Result<(), String> {
        let Some(integer) = self.number_items() else { return Err(format!("{} is not a list of numbers", self.key)) };
        let values = parse_numbers(text).map_err(|e| format!("{}: {e}", self.key))?;
        let mut items = Vec::with_capacity(values.len());
        for x in values {
            if integer {
                if x.fract() != 0.0 || x.abs() > 9.0e15 {
                    return Err(format!("{}: {x} is not an integer", self.key));
                }
                items.push(json!(x as i64));
            } else {
                items.push(json!(x));
            }
        }
        self.set_items(&items);
        Ok(())
    }

    /// The values a choice list holds now, in order.
    fn item_values(&self) -> Vec<Value> {
        self.children.iter().filter_map(|c| c.value(false).ok().flatten()).collect()
    }

    /// Steps a choice list through: every choice, then each choice alone (`d` = -1: the
    /// other way). For two choices that is both / the first / the second.
    pub fn cycle_choices(&mut self, d: i32) {
        let Some(all) = self.choice_items() else { return };
        let mut states: Vec<Vec<Value>> = vec![all.clone()];
        if all.len() > 1 {
            states.extend(all.iter().map(|c| vec![c.clone()]));
        }
        let n = states.len() as i32;
        let cur = self.item_values();
        let next = match states.iter().position(|s| *s == cur) {
            Some(i) => (i as i32 + d).rem_euclid(n) as usize,
            None => if d < 0 { states.len() - 1 } else { 0 },
        };
        self.set_items(&states[next]);
        self.set = true;
    }

    /// A weighted sum as one line: `token:5 - token:9 + 2*token:12`. A term is its tag,
    /// then `:` and the value of the field the alternative requires, when it has one.
    pub fn sum_text(&self) -> String {
        let Some((tag, alts)) = self.sum_items() else { return String::new() };
        let mut out = String::new();
        for (n, c) in self.children.iter().enumerate() {
            let v = c.value(false).ok().flatten().unwrap_or(Value::Null);
            let w = v.get("weight").and_then(|w| w.as_f64()).unwrap_or(1.0);
            let body = match alts.iter().find(|a| v.get(&tag).map(|t| tag_value(a, &tag) == *t).unwrap_or(false)) {
                Some(alt) => {
                    let name = v[&tag].as_str().map(String::from).unwrap_or_else(|| v[&tag].to_string());
                    match operand_of(alt, &tag).and_then(|k| v.get(&k)) {
                        Some(Value::String(s)) => format!("{name}:{s}"),
                        Some(x) => format!("{name}:{x}"),
                        None => name,
                    }
                }
                // a term the form cannot read (raw JSON, no tag yet) is kept as it is
                None => v.to_string(),
            };
            let mag = if w.abs() == 1.0 { String::new() } else { format!("{}*", w.abs()) };
            out.push_str(match (n, w < 0.0) {
                (0, true) => "-",
                (0, false) => "",
                (_, true) => " - ",
                (_, false) => " + ",
            });
            out.push_str(&mag);
            out.push_str(&body);
        }
        out
    }

    /// Fills a weighted sum from one line (see `sum_text`). A tag may be shortened to a
    /// prefix only one alternative has. Every term gets its weight written out.
    pub fn set_sum(&mut self, text: &str) -> Result<(), String> {
        let Some((tag, alts)) = self.sum_items() else { return Err(format!("{} is not a weighted sum", self.key)) };
        let name = |a: &Value| {
            let t = tag_value(a, &tag);
            t.as_str().map(String::from).unwrap_or_else(|| t.to_string())
        };
        let names: Vec<String> = alts.iter().map(name).collect();
        let mut items = Vec::new();
        for (sign, body) in split_terms(text) {
            let at = format!("{}: term {} ({body:?})", self.key, items.len() + 1);
            // `2*token:5`: a weight in front
            let (weight, rest) = match body.split_once('*') {
                Some((w, rest)) if !w.contains(':') => (w.trim().parse::<f64>().map_err(|_| format!("{at}: {:?} is not a weight", w.trim()))?, rest.trim()),
                _ => (1.0, body.as_str()),
            };
            if !weight.is_finite() {
                return Err(format!("{at}: the weight is not a finite number"));
            }
            let (word, value) = match rest.split_once(':') {
                Some((w, v)) => (w.trim(), Some(v.trim())),
                None => (rest.trim(), None),
            };
            let hits: Vec<usize> = match names.iter().position(|n| n == word) {
                Some(i) => vec![i],
                None => (0..names.len()).filter(|&i| !word.is_empty() && names[i].starts_with(word)).collect(),
            };
            let [i] = hits.as_slice() else { return Err(format!("{at}: {word:?} is not one of {}", names.join(", "))) };
            let alt = &alts[*i];
            let mut item = serde_json::Map::new();
            item.insert(tag.clone(), tag_value(alt, &tag));
            match (operand_of(alt, &tag), value) {
                (Some(k), Some(v)) if !v.is_empty() => {
                    let s = &alt["properties"][&k];
                    let parsed = match type_names(s).first().map(|t| t.as_str()) {
                        Some("string") => Value::String(v.trim_matches('"').to_string()),
                        _ => serde_json::from_str::<Value>(v).map_err(|_| format!("{at}: {v:?} is not a value for {k}"))?,
                    };
                    item.insert(k, parsed);
                }
                (Some(k), _) => return Err(format!("{at}: {} needs a value, as {}:<{k}>", names[*i], names[*i])),
                (None, Some(v)) if !v.is_empty() => return Err(format!("{at}: {} takes no value", names[*i])),
                (None, _) => {}
            }
            item.insert("weight".into(), json!(sign * weight));
            items.push(Value::Object(item));
        }
        self.set_items(&items);
        self.open = true;
        Ok(())
    }

    /// Back to the schema's default, unset.
    pub fn reset(&mut self) {
        let (key, open, extra) = (self.key.clone(), self.open, self.extra);
        *self = Node::build(&key, &self.schema.clone(), self.required, 1);
        self.key = key;
        self.open = open;
        self.extra = extra;
    }

    /// The value this node sends: `None` when it is left out. `strict` reports a required
    /// field that is empty and JSON that does not parse; otherwise such nodes are skipped.
    pub fn value(&self, strict: bool) -> Result<Option<Value>, String> {
        let emit = self.set || self.required;
        let missing = |what: &str| -> Result<Option<Value>, String> {
            if strict && self.required {
                Err(format!("{}: {what}", self.key))
            } else {
                Ok(None)
            }
        };
        match self.kind {
            Kind::Str | Kind::Path | Kind::Model => {
                if !emit {
                    return Ok(None);
                }
                if self.text.is_empty() && !self.set {
                    return missing("required");
                }
                Ok(Some(Value::String(self.text.clone())))
            }
            Kind::Int | Kind::Num => {
                if !emit {
                    return Ok(None);
                }
                let t = self.text.trim();
                if t.is_empty() {
                    return missing("a number is required");
                }
                if let Ok(i) = t.parse::<i64>() {
                    return Ok(Some(json!(i)));
                }
                if let Ok(u) = t.parse::<u64>() {
                    return Ok(Some(json!(u)));
                }
                match t.parse::<f64>() {
                    Ok(x) if self.kind == Kind::Num && x.is_finite() => Ok(Some(json!(x))),
                    _ if strict => Err(format!("{}: {t:?} is not {}", self.key, if self.kind == Kind::Int { "an integer" } else { "a number" })),
                    _ => Ok(None),
                }
            }
            Kind::Bool => Ok(emit.then(|| Value::Bool(self.flag))),
            Kind::Enum => Ok(if emit { self.choices.get(self.sel).cloned() } else { None }),
            Kind::Models => Ok(emit.then(|| Value::Array(self.picks.iter().map(|p| Value::String(p.clone())).collect()))),
            Kind::Object => {
                // an optional group nobody touched is left out, whatever it would require
                if !emit && !self.touched() {
                    return Ok(None);
                }
                let mut m = Map::new();
                for c in &self.children {
                    if let Some(v) = c.value(strict)? {
                        m.insert(c.key.clone(), v);
                    }
                }
                Ok((emit || !m.is_empty()).then_some(Value::Object(m)))
            }
            Kind::Array => {
                let mut a = Vec::new();
                for c in &self.children {
                    if let Some(v) = c.value(strict)? {
                        a.push(v);
                    }
                }
                Ok((emit || !a.is_empty()).then_some(Value::Array(a)))
            }
            Kind::Raw => {
                let t = self.text.trim();
                if t.is_empty() {
                    if !self.required {
                        return Ok(None);
                    }
                    let ty = type_names(&self.schema);
                    return match ty.first().map(|s| s.as_str()) {
                        Some("object") if ty.len() == 1 => Ok(Some(json!({}))),
                        Some("array") if ty.len() == 1 => Ok(Some(json!([]))),
                        _ => missing("required"),
                    };
                }
                match serde_json::from_str::<Value>(t) {
                    Ok(v) => Ok(Some(v)),
                    // a union with string: text that is not JSON is the string itself
                    Err(_) if type_names(&self.schema).iter().any(|x| x == "string") => Ok(Some(Value::String(self.text.clone()))),
                    Err(e) if strict => Err(format!("{}: not valid JSON ({e})", self.key)),
                    Err(_) => Ok(None),
                }
            }
        }
    }

    fn raw_from(&mut self, v: &Value) {
        self.kind = Kind::Raw;
        self.children.clear();
        self.text = match v {
            Value::String(s) if serde_json::from_str::<Value>(s).is_err() && type_names(&self.schema).iter().any(|x| x == "string") => s.clone(),
            other => other.to_string(),
        };
        self.set = true;
    }

    /// Fills the node from a value. A value the node's kind cannot hold turns the node
    /// into raw JSON, so nothing is lost.
    pub fn load(&mut self, v: &Value) {
        self.set = true;
        match (self.native, v) {
            (Kind::Raw, _) => self.raw_from(v),
            (Kind::Str | Kind::Path | Kind::Model, Value::String(s)) => self.text = s.clone(),
            (Kind::Int, Value::Number(n)) if n.is_i64() || n.is_u64() => self.text = n.to_string(),
            (Kind::Num, Value::Number(_)) => self.text = num_text(v),
            (Kind::Bool, Value::Bool(b)) => self.flag = *b,
            (Kind::Enum, _) if self.choices.contains(v) => self.sel = self.choices.iter().position(|c| c == v).unwrap_or(0),
            (Kind::Models, Value::Array(a)) if a.iter().all(|x| x.is_string()) => self.picks = a.iter().filter_map(|x| x.as_str().map(String::from)).collect(),
            (Kind::Object, Value::Object(m)) => {
                if let Some((tag, alts)) = union_of(&self.schema) {
                    // the alternative the value's tag names; an unknown tag stays raw JSON
                    match m.get(&tag).and_then(|t| alts.iter().position(|a| tag_value(a, &tag) == *t)) {
                        Some(i) => {
                            self.children = union_children(&self.schema, &tag, &alts, i, 1);
                            self.sel = i;
                        }
                        None => return self.raw_from(v),
                    }
                } else if self.children.is_empty() || self.children.iter().any(|c| c.extra) {
                    let fresh = Node::build(&self.key, &self.schema, self.required, 1);
                    self.children = fresh.children;
                }
                self.kind = Kind::Object;
                for (k, x) in m {
                    match self.children.iter_mut().find(|c| &c.key == k) {
                        Some(c) => c.load(x),
                        None => {
                            let mut extra = Node::build(k, &json!({}), false, 1);
                            extra.extra = true;
                            extra.load(x);
                            self.children.push(extra);
                        }
                    }
                }
            }
            (Kind::Array, Value::Array(a)) => {
                self.kind = Kind::Array;
                self.children.clear();
                for x in a {
                    if let Some(i) = self.add_item() {
                        self.children[i].load(x);
                    }
                }
                // a list edited as one line shows its items on that line: it stays folded
                self.open = self.number_items().is_none() && self.choice_items().is_none();
            }
            _ => self.raw_from(v),
        }
        if self.kind != Kind::Raw {
            self.kind = self.native;
        }
    }

    /// Switches between the generated field and raw JSON. Returns an error when the raw
    /// text does not parse.
    pub fn toggle_raw(&mut self) -> Result<(), String> {
        if self.native == Kind::Raw {
            return Err(format!("{} is raw JSON already (its schema has no simpler form)", self.key));
        }
        if self.kind == Kind::Raw {
            let t = self.text.trim().to_string();
            let key = self.key.clone();
            let (open, required) = (self.open, self.required);
            let mut fresh = Node::build(&key, &self.schema, required, 1);
            fresh.open = open;
            fresh.extra = self.extra;
            if !t.is_empty() {
                let v: Value = serde_json::from_str(&t).map_err(|e| format!("{key}: not valid JSON ({e})"))?;
                fresh.load(&v);
            }
            fresh.key = key;
            *self = fresh;
        } else {
            let v = self.value(false).ok().flatten();
            self.kind = Kind::Raw;
            self.children.clear();
            self.text = v.map(|v| v.to_string()).unwrap_or_default();
            self.set = !self.text.is_empty();
        }
        Ok(())
    }

    /// The value as the form shows it.
    pub fn shown(&self) -> String {
        match self.kind {
            Kind::Str | Kind::Path | Kind::Model | Kind::Int | Kind::Num | Kind::Raw => self.text.clone(),
            Kind::Bool => if self.flag { "true".into() } else { "false".into() },
            Kind::Enum => self.choices.get(self.sel).map(|c| c.as_str().map(String::from).unwrap_or_else(|| c.to_string())).unwrap_or_default(),
            Kind::Models => {
                if self.picks.is_empty() {
                    String::new()
                } else {
                    format!("{} · {}", self.picks.len(), self.picks.join(", "))
                }
            }
            // a union shows what it holds: its tag and the fields that are filled in
            Kind::Object if self.is_union() => self.children.iter().filter(|c| !c.is_group() && (c.set || c.required) && !c.shown().is_empty()).map(|c| if c.kind == Kind::Enum && c.required { c.shown() } else { format!("{} {}", c.key, c.shown()) }).collect::<Vec<_>>().join(" · "),
            Kind::Object => count(self.children.len(), "field"),
            Kind::Array if self.children.is_empty() => "none".into(),
            Kind::Array if self.number_items().is_some() => self.numbers_text(),
            Kind::Array if self.choice_items().is_some() => self.children.iter().map(|c| c.shown()).collect::<Vec<_>>().join(" + "),
            Kind::Array if self.sum_items().is_some() => self.sum_text(),
            Kind::Array => count(self.children.len(), "item"),
        }
    }

    /// What kind of value the field takes, in words, for the right edge of its row: `text`,
    /// `1 or more`, `0 to 2`, `yes/no`, `1 of 3`.
    pub fn tag(&self) -> String {
        let range = |s: &Value, bare: &str| match (s.get("minimum"), s.get("maximum")) {
            (Some(a), Some(b)) => format!("{a} to {b}"),
            (Some(a), None) => format!("{a} or more"),
            (None, Some(b)) => format!("{b} or less"),
            _ => bare.to_string(),
        };
        match self.kind {
            Kind::Str => "text".into(),
            Kind::Int => range(&self.schema, "integer"),
            Kind::Num => range(&self.schema, "number"),
            Kind::Bool => "yes/no".into(),
            Kind::Enum => format!("1 of {}", self.choices.len()),
            Kind::Model => "model".into(),
            Kind::Models => "models".into(),
            Kind::Path => "path".into(),
            Kind::Object if self.is_union() => "variant".into(),
            Kind::Object => "group".into(),
            Kind::Array if self.number_items().is_some() => "numbers".into(),
            Kind::Array if self.choice_items().is_some() => "choices".into(),
            Kind::Array if self.sum_items().is_some() => "a-b+c".into(),
            Kind::Array => "list".into(),
            Kind::Raw => "json".into(),
        }
    }

    /// The kind of the field as `describe` names it: the fifteen kinds of the module doc.
    /// A list that is edited as one line and an object that is a tagged union are kinds
    /// of their own there, so that no front end derives them from the schema again.
    pub fn kind_name(&self) -> &'static str {
        match self.kind {
            Kind::Str => "str",
            Kind::Int => "int",
            Kind::Num => "num",
            Kind::Bool => "bool",
            Kind::Enum => "enum",
            Kind::Model => "model",
            Kind::Models => "models",
            Kind::Path => "path",
            Kind::Object if self.is_union() => "union",
            Kind::Object => "object",
            Kind::Array if self.number_items().is_some() => "numbers",
            Kind::Array if self.choice_items().is_some() => "choices",
            Kind::Array if self.sum_items().is_some() => "sum",
            Kind::Array => "array",
            Kind::Raw => "raw",
        }
    }

    /// The field as data (the `Node` shape of the module doc): what `describe {what:
    /// ["form"]}` returns for it and everything below it.
    pub fn to_json(&self) -> Value {
        let mut v = json!({"key": self.key, "kind": self.kind_name(), "tag": self.tag(), "required": self.required, "description": self.description(), "open": self.open});
        for k in ["default", "minimum", "maximum"] {
            if let Some(x) = self.schema.get(k) {
                v[k] = x.clone();
            }
        }
        let list = |nodes: &[Node]| Value::Array(nodes.iter().map(Node::to_json).collect());
        match self.kind_name() {
            "path" => v["path_kind"] = json!(path_kind_of(&self.key, &self.description())),
            "enum" => v["choices"] = json!(self.choices),
            "choices" => v["choices"] = json!(self.choice_items().unwrap_or_default()),
            "numbers" => v["integer"] = json!(self.number_items().unwrap_or(false)),
            "object" => v["children"] = list(&self.children),
            "union" => {
                if let Some((tag, alts)) = union_of(&self.schema) {
                    v["tag_key"] = json!(tag);
                    v["alternatives"] = alternatives_json(&self.schema, &tag, &alts, false);
                }
                v["children"] = list(&self.children);
            }
            "raw" => v["types"] = json!(type_names(&self.schema)),
            _ => {}
        }
        if self.kind == Kind::Array {
            // the field of one new item, whatever way the list is edited
            let mut item = Node::build(&self.key, &self.item_schema(), true, 1);
            item.key = "[]".into();
            item.open = true;
            let mut it = item.to_json();
            // (an item of a list of paths is what the list is of: `files`, `dirs`)
            if it["kind"] == "path" {
                let said = if item.description().is_empty() { self.description() } else { item.description() };
                it["path_kind"] = json!(path_kind_of(&self.key, &said));
            }
            if let Some((tag, alts)) = self.sum_items() {
                it["alternatives"] = alternatives_json(&self.item_schema(), &tag, &alts, true);
            }
            v["item"] = it;
        }
        v
    }

    pub fn description(&self) -> String {
        desc_of(&self.schema)
    }

    /// Whether the schema gives the field a default (what `to_json` carries as `default`).
    pub fn has_default(&self) -> bool {
        self.schema.get("default").is_some()
    }

    /// The names of the terms a weighted sum can hold (`token`, `row`, `mean`), in the
    /// schema's order; empty for a field that is no sum.
    pub fn sum_terms(&self) -> Vec<String> {
        let Some((tag, alts)) = self.sum_items() else { return Vec::new() };
        alts.iter()
            .map(|a| {
                let t = tag_value(a, &tag);
                t.as_str().map(String::from).unwrap_or_else(|| t.to_string())
            })
            .collect()
    }
}

/// The alternatives of a tagged union as data: for each, the value of its tag, what the
/// schema says of it, its fields (the tag first) and, in a weighted sum, its operand.
fn alternatives_json(schema: &Value, tag: &str, alts: &[Value], operand: bool) -> Value {
    let mut out = Vec::with_capacity(alts.len());
    for (i, alt) in alts.iter().enumerate() {
        let mut a = json!({"value": tag_value(alt, tag), "description": desc_of(alt), "children": union_children(schema, tag, alts, i, 1).iter().map(Node::to_json).collect::<Vec<_>>()});
        if operand {
            if let Some(k) = operand_of(alt, tag) {
                a["operand"] = json!(k);
            }
        }
        out.push(a);
    }
    Value::Array(out)
}

/// The field a term of a weighted sum is about: the first field its alternative requires
/// beside the tag (`token` for `{term: token, token, weight}`); none for a bare term.
fn operand_of(alt: &Value, tag: &str) -> Option<String> {
    alt.get("required")?.as_array()?.iter().filter_map(|r| r.as_str()).find(|r| *r != tag && *r != "weight").map(String::from)
}

/// A list field of an op's form as one line, both ways: what `describe {what: ["form"],
/// op, line}` answers under `form.line`. `field` is the path of the field from the
/// arguments, its keys joined by dots (`spec.terms`). With `text`, the line is read by the
/// field's own rule (a list of numbers: `-4..4 step 2`; a weighted sum: `a - b + 2*c`)
/// and `value` is the list it stands for; with `value`, a list as the op takes it, `text`
/// is the line a form shows for it. `{field, kind, value, text}`; a line that cannot be
/// read, and a field that is no such list, is an error in the words a form shows.
pub fn line(op: &OpDef, field: &str, text: Option<&str>, value: Option<&Value>) -> Result<Value, String> {
    let mut form = Form::new(op.name, &crate::bus::call_schema(op));
    let mut node = &mut form.root;
    for key in field.split('.') {
        node = node.children.iter_mut().find(|c| c.key == key).ok_or_else(|| format!("{}: no field {field:?} (nothing is called {key:?} there)", op.name))?;
    }
    let kind = node.kind_name();
    if !matches!(kind, "numbers" | "sum") {
        return Err(format!("{field} is a field of kind {kind}: a list of numbers and a weighted sum are the lists typed as one line"));
    }
    match (text, value) {
        (Some(text), None) if kind == "numbers" => node.set_numbers(text)?,
        (Some(text), None) => node.set_sum(text)?,
        (None, Some(list @ Value::Array(items))) => {
            validate(&node.schema, list, field)?;
            node.set_items(items);
            // (what the list took is what it gives back: an item it could not read is said)
            if !same_value(&node.value(false).ok().flatten().unwrap_or_else(|| json!([])), &Value::Array(items.clone())) {
                return Err(format!("{field}: the value is not a list this field holds"));
            }
        }
        (None, Some(_)) => return Err(format!("{field}: value must be a list")),
        _ => return Err("line: give text (the line to read) or value (the list to write as a line), one of them".to_string()),
    }
    let value = node.value(false)?.unwrap_or_else(|| json!([]));
    let text = if kind == "numbers" { node.numbers_text() } else { node.sum_text() };
    Ok(json!({"field": field, "kind": kind, "value": value, "text": text}))
}

/// Whether two values say the same: equal, with a number equal to itself however it is
/// written (`2` and `2.0`), and a weight of 1 the same as none.
fn same_value(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => x.as_f64() == y.as_f64(),
        (Value::Array(x), Value::Array(y)) => x.len() == y.len() && x.iter().zip(y).all(|(p, q)| same_value(p, q)),
        (Value::Object(x), Value::Object(y)) => {
            let weight = |m: &Map<String, Value>, k: &str| m.get(k).cloned().or_else(|| (k == "weight").then(|| json!(1.0)));
            x.keys().chain(y.keys()).all(|k| match (weight(x, k), weight(y, k)) {
                (Some(p), Some(q)) => same_value(&p, &q),
                _ => false,
            })
        }
        _ => a == b,
    }
}

/// Numbers from one line: `-2, 0, 2`, `1 2 3`, `-4..4 step 2`, `0..1 step 0.25, 2`.
pub fn parse_numbers(text: &str) -> Result<Vec<f64>, String> {
    const MAX: usize = 100_000;
    let num = |t: &str| t.trim().parse::<f64>().ok().filter(|x| x.is_finite()).ok_or_else(|| format!("{:?} is not a number", t.trim()));
    let mut out = Vec::new();
    for part in text.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        match part.split_once("..") {
            None => {
                for t in part.split_whitespace() {
                    out.push(num(t)?);
                }
            }
            Some((lo, rest)) => {
                let (hi, step) = match rest.split_once("step") {
                    Some((hi, s)) => (hi, Some(s)),
                    None => (rest, None),
                };
                let (lo, hi) = (num(lo)?, num(hi)?);
                let step = match step {
                    Some(s) => num(s)?.abs(),
                    None => 1.0,
                };
                if step == 0.0 {
                    return Err(format!("{part:?}: the step is 0"));
                }
                let n = ((hi - lo).abs() / step + 1e-9).floor();
                if n >= MAX as f64 {
                    return Err(format!("{part:?} is more than {MAX} numbers"));
                }
                let dir = if hi < lo { -1.0 } else { 1.0 };
                // rounded to 9 decimals, so 0..1 step 0.1 gives 0.3 and not 0.30000000000000004
                out.extend((0..=n as usize).map(|i| ((lo + dir * step * i as f64) * 1e9).round() / 1e9));
            }
        }
        if out.len() > MAX {
            return Err(format!("more than {MAX} numbers"));
        }
    }
    Ok(out)
}

/// Splits `a - b + 2*c` into signed terms. A `+` or `-` splits only outside brackets and
/// quotes, and not where it is the sign of a number (after `:`, `*`, `,`, or an exponent).
fn split_terms(text: &str) -> Vec<(f64, String)> {
    let mut out: Vec<(f64, String)> = Vec::new();
    let (mut sign, mut cur, mut depth, mut quoted) = (1.0, String::new(), 0i32, false);
    let chars: Vec<char> = text.chars().collect();
    for (i, &c) in chars.iter().enumerate() {
        if quoted {
            quoted = c != '"';
            cur.push(c);
            continue;
        }
        match c {
            '"' => quoted = true,
            '[' | '{' | '(' => depth += 1,
            ']' | '}' | ')' => depth -= 1,
            '+' | '-' if depth <= 0 => {
                let prev = cur.trim_end().chars().last();
                let exponent = matches!(prev, Some('e' | 'E')) && cur.trim_end().chars().rev().nth(1).map(|d| d.is_ascii_digit() || d == '.').unwrap_or(false) && chars.get(i + 1).map(|d| d.is_ascii_digit()).unwrap_or(false);
                if !matches!(prev, Some(':' | '*' | ',')) && !exponent {
                    if !cur.trim().is_empty() {
                        out.push((sign, cur.trim().to_string()));
                        sign = 1.0;
                    }
                    cur.clear();
                    if c == '-' {
                        sign = -sign;
                    }
                    continue;
                }
            }
            _ => {}
        }
        cur.push(c);
    }
    if !cur.trim().is_empty() {
        out.push((sign, cur.trim().to_string()));
    }
    out
}

/// One visible row of a form: the path of child indices from the root, and its depth.
#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    pub path: Vec<usize>,
    pub depth: usize,
}

#[derive(Debug, Clone)]
pub struct Form {
    pub op: String,
    pub root: Node,
}

impl Form {
    /// The form of an op's argument schema. A schema that is not an object with
    /// properties is one raw JSON node.
    pub fn new(op: &str, schema: &Value) -> Form {
        let mut root = Node::build("arguments", schema, true, 0);
        root.open = true;
        Form { op: op.to_string(), root }
    }

    /// The rows on screen, top to bottom. The root is no row of its own while its fields
    /// are: they are the form. It is the one row of a form that is raw JSON as a whole, of
    /// an op whose schema is no object with properties, and of an op without arguments.
    pub fn rows(&self) -> Vec<Row> {
        fn walk(n: &Node, path: &mut Vec<usize>, depth: usize, out: &mut Vec<Row>) {
            out.push(Row { path: path.clone(), depth });
            if n.is_group() && n.open {
                for (i, c) in n.children.iter().enumerate() {
                    path.push(i);
                    walk(c, path, depth + 1, out);
                    path.pop();
                }
            }
        }
        let mut out = Vec::new();
        walk(&self.root, &mut Vec::new(), 0, &mut out);
        if out.len() > 1 {
            out.remove(0);
        }
        out
    }

    /// Switches the whole form between its fields and one raw JSON object.
    pub fn toggle_raw(&mut self) -> Result<(), String> {
        self.root.toggle_raw()?;
        self.root.open = true;
        Ok(())
    }

    /// The whole form is one raw JSON object.
    pub fn is_raw(&self) -> bool {
        self.root.kind == Kind::Raw && self.root.native != Kind::Raw
    }

    pub fn node(&self, path: &[usize]) -> Option<&Node> {
        let mut n = &self.root;
        for &i in path {
            n = n.children.get(i)?;
        }
        Some(n)
    }

    pub fn node_mut(&mut self, path: &[usize]) -> Option<&mut Node> {
        let mut n = &mut self.root;
        for &i in path {
            n = n.children.get_mut(i)?;
        }
        Some(n)
    }

    /// After a choice was changed: rebuilds the fields of every tagged union whose tag
    /// names another alternative now. True when rows changed.
    pub fn sync(&mut self) -> bool {
        self.root.sync()
    }

    /// The node at a chain of keys from the root (`["spec", "terms"]`).
    pub fn find(&self, keys: &[&str]) -> Option<&Node> {
        let mut n = &self.root;
        for k in keys {
            n = n.children.iter().find(|c| c.key == *k)?;
        }
        Some(n)
    }

    /// The dotted name of a node, for messages and the edit box.
    pub fn name(&self, path: &[usize]) -> String {
        let mut n = &self.root;
        let mut parts = Vec::new();
        for &i in path {
            match n.children.get(i) {
                Some(c) => {
                    parts.push(c.key.clone());
                    n = c;
                }
                None => break,
            }
        }
        if parts.is_empty() {
            "arguments".into()
        } else {
            parts.join(".").replace(".[", "[")
        }
    }

    /// The argument object to run the op with; an error names the field at fault.
    pub fn arguments(&self) -> Result<Value, String> {
        Ok(self.root.value(true)?.unwrap_or_else(|| json!({})))
    }

    /// As `arguments`, leaving out what is incomplete (to keep edits across selections).
    pub fn partial(&self) -> Value {
        self.root.value(false).ok().flatten().unwrap_or_else(|| json!({}))
    }

    pub fn load(&mut self, arguments: &Value) {
        let schema = self.root.schema.clone();
        self.root = Node::build("arguments", &schema, true, 0);
        self.root.load(arguments);
        self.root.open = true;
    }

    /// The file a form is saved as.
    pub fn file(&self) -> Value {
        file(&self.op, &self.partial())
    }
}

/// Reads a saved form: `(op, arguments)`. A bare argument object is accepted too.
pub fn parse_file(v: &Value) -> (Option<String>, Value) {
    match v.get("arguments") {
        Some(a) if v.get("op").is_some() || v.get("schema").and_then(|s| s.as_str()) == Some(FORM_SCHEMA) => (v.get("op").and_then(|o| o.as_str()).map(String::from), a.clone()),
        _ => (None, v.clone()),
    }
}

/// Checks a value against the subset of JSON Schema the registry uses: `type` (one or a
/// list), `enum`, `properties`, `required`, `additionalProperties: false`, `items`,
/// `minimum`, `maximum`. Written against the schema, not the form, so a test of the form
/// checks something the form did not produce.
pub fn validate(schema: &Value, v: &Value, at: &str) -> Result<(), String> {
    let Some(s) = schema.as_object() else { return Ok(()) };
    if let Some(e) = s.get("enum").and_then(|e| e.as_array()) {
        if !e.contains(v) {
            return Err(format!("{at}: {v} is not one of {}", Value::Array(e.clone())));
        }
    }
    let ty: Vec<&str> = match s.get("type") {
        Some(Value::String(t)) => vec![t.as_str()],
        Some(Value::Array(a)) => a.iter().filter_map(|t| t.as_str()).collect(),
        _ => Vec::new(),
    };
    let is = |t: &str| match t {
        "string" => v.is_string(),
        "integer" => v.is_i64() || v.is_u64(),
        "number" => v.is_number(),
        "boolean" => v.is_boolean(),
        "array" => v.is_array(),
        "object" => v.is_object(),
        "null" => v.is_null(),
        _ => true,
    };
    if !ty.is_empty() && !ty.iter().any(|t| is(t)) {
        return Err(format!("{at}: {v} is not of type {}", ty.join(" | ")));
    }
    if let Some(x) = v.as_f64() {
        if let Some(lo) = s.get("minimum").and_then(|m| m.as_f64()) {
            if x < lo {
                return Err(format!("{at}: {x} is below the minimum {lo}"));
            }
        }
        if let Some(hi) = s.get("maximum").and_then(|m| m.as_f64()) {
            if x > hi {
                return Err(format!("{at}: {x} is above the maximum {hi}"));
            }
        }
    }
    if let Some(o) = v.as_object() {
        for r in s.get("required").and_then(|r| r.as_array()).into_iter().flatten().filter_map(|r| r.as_str()) {
            if !o.contains_key(r) {
                return Err(format!("{at}: required field {r:?} is missing"));
            }
        }
        let props = s.get("properties").and_then(|p| p.as_object());
        for (k, x) in o {
            match props.and_then(|p| p.get(k)) {
                Some(ps) => validate(ps, x, &format!("{at}.{k}"))?,
                None => match s.get("additionalProperties") {
                    Some(Value::Bool(false)) => return Err(format!("{at}: unknown field {k:?}")),
                    Some(ap) if ap.is_object() => validate(ap, x, &format!("{at}.{k}"))?,
                    _ => {}
                },
            }
        }
    }
    if let (Some(a), Some(items)) = (v.as_array(), s.get("items")) {
        for (i, x) in a.iter().enumerate() {
            validate(items, x, &format!("{at}[{i}]"))?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the generated form cannot express falls back to raw JSON node by node, and
    /// nothing a file holds is lost.
    #[test]
    fn the_form_falls_back_to_raw_json_per_node() {
        let schema = json!({
            "type": "object",
            "required": ["model", "nested"],
            "properties": {
                "model": {"type": "string"},
                "models": {"type": "array", "items": {"type": "string"}},
                "out_dir": {"type": "string"},
                "count": {"type": "integer", "minimum": 1, "default": 4},
                "ratio": {"type": "number"},
                "flag": {"type": "boolean"},
                "mode": {"type": "string", "enum": ["a", "b"], "default": "b"},
                "maybe": {"type": ["string", "null"], "enum": ["x", null]},
                "either": {"type": ["string", "object"]},
                "ref": {"$ref": "#/$defs/thing"},
                "one": {"oneOf": [{"type": "string"}, {"type": "integer"}]},
                "map": {"type": "object", "additionalProperties": {"type": "integer"}},
                "spec": {"type": "object"},
                "sides": {"type": "array", "items": {"type": "object", "required": ["model"], "properties": {"model": {"type": "string"}, "variant": {"type": "object", "properties": {"quant": {"type": "string", "enum": ["fp32", "n64"]}}}}}},
                "nested": {"type": "object", "required": ["inner"], "properties": {"inner": {"type": "string"}, "deep": {"type": "object", "properties": {"x": {"type": "integer"}}}}}
            },
            "additionalProperties": false
        });
        let mut f = Form::new("synthetic", &schema);
        let kind = |f: &Form, k: &str| f.root.children.iter().find(|c| c.key == k).unwrap().kind;
        for (k, want) in [("model", Kind::Model), ("models", Kind::Models), ("out_dir", Kind::Path), ("count", Kind::Int), ("ratio", Kind::Num), ("flag", Kind::Bool), ("mode", Kind::Enum), ("maybe", Kind::Enum), ("either", Kind::Raw), ("ref", Kind::Raw), ("one", Kind::Raw), ("map", Kind::Raw), ("spec", Kind::Raw), ("sides", Kind::Array), ("nested", Kind::Object)] {
            assert_eq!(kind(&f, k), want, "{k}");
        }
        // required fields first; defaults shown but not sent
        assert_eq!(f.root.children[0].key, "model");
        assert!(f.arguments().unwrap_err().contains("model"), "a required field that is empty is named");
        let args = json!({
            "model": "tiny-dense", "models": ["tiny-dense", "tiny-moe", "/some/dir"], "count": 7, "ratio": 0.25, "flag": true, "mode": "a", "maybe": null,
            "either": "just text", "ref": {"a": [1, 2]}, "one": 3, "map": {"k": 1}, "spec": {"threads": 2, "nested": {"x": null}},
            "sides": [{"model": "tiny-dense"}, {"model": "tiny-moe", "variant": {"quant": "fp32"}}],
            "nested": {"inner": "v", "deep": {"x": 1}}
        });
        validate(&schema, &args, "synthetic").unwrap();
        f.load(&args);
        assert_eq!(f.arguments().unwrap(), args);
        assert_eq!(f.root.children.iter().find(|c| c.key == "sides").unwrap().children.len(), 2);
        // values a field cannot hold become raw JSON instead of being dropped
        let odd = json!({"model": 5, "count": "many", "flag": "yes", "mode": "zzz", "models": [1, 2], "nested": [1], "sides": {"not": "a list"}, "unknown_key": {"kept": true}});
        f.load(&odd);
        assert_eq!(f.arguments().unwrap(), odd);
        assert_eq!(kind(&f, "count"), Kind::Raw);
        assert!(f.root.children.iter().any(|c| c.key == "unknown_key" && c.extra));
        // defaults: shown, left out until set
        let fresh = Form::new("synthetic", &schema);
        let count = fresh.root.children.iter().find(|c| c.key == "count").unwrap();
        assert_eq!((count.text.as_str(), count.set), ("4", false));
        assert_eq!(fresh.partial(), json!({"nested": {}}));
        // a schema that is no object at all is one raw node
        let loose = Form::new("loose", &json!({"oneOf": [{"type": "object"}]}));
        assert_eq!((loose.root.kind, loose.rows().len()), (Kind::Raw, 1));
        // the validator rejects what the schema rejects
        for bad in [json!({"nested": {"inner": "v"}}), json!({"model": "m", "nested": {"inner": "v"}, "count": 0}), json!({"model": "m", "nested": {"inner": "v"}, "extra": 1}), json!({"model": "m", "nested": {"inner": "v"}, "mode": "c"}), json!({"model": "m", "nested": {}})] {
            assert!(validate(&schema, &bad, "synthetic").is_err(), "{bad}");
        }
    }

    /// The lists typed as one line, the weighted sum and the tagged union: which schemas get
    /// them, and that they round-trip.
    #[test]
    fn unions_lists_and_sums_follow_the_schema() {
        let term = |tag: &str, extra: Value, req: &[&str]| {
            let mut props = serde_json::Map::new();
            props.insert("term".into(), json!({"type": "string", "enum": [tag]}));
            props.insert("weight".into(), json!({"type": "number", "default": 1.0}));
            for (k, v) in extra.as_object().unwrap() {
                props.insert(k.clone(), v.clone());
            }
            let mut required = vec![json!("term")];
            required.extend(req.iter().map(|r| json!(r)));
            json!({"type": "object", "description": format!("the {tag} shape"), "properties": props, "required": required})
        };
        let terms = json!({"anyOf": [term("token", json!({"token": {"type": "integer", "minimum": 0}}), &["token"]), term("mean", json!({}), &[])]});
        let schema = json!({
            "type": "object",
            "properties": {
                "terms": {"type": "array", "items": terms},
                "scales": {"type": "array", "items": {"type": "number"}},
                "ids": {"type": "array", "items": {"type": "integer", "minimum": 0}},
                "modes": {"type": "array", "items": {"type": "string", "enum": ["a", "b", "c"]}},
                "docs": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}}},
                "names": {"type": "array", "items": {"type": "string"}},
                "pick": terms,
                "loose": {"anyOf": [{"type": "string", "enum": ["x"]}, {"type": "object", "properties": {"n": {"type": "integer"}}}]},
                "same": {"anyOf": [term("t", json!({}), &[]), term("t", json!({}), &[])]},
                "write": {"type": "string", "description": "A path: where it goes."}
            }
        });
        // only a union with a tag gets a form; the others stay raw JSON
        assert_eq!(union_of(&terms).map(|(t, a)| (t, a.len())), Some(("term".to_string(), 2)));
        assert!(union_of(&schema["properties"]["loose"]).is_none() && union_of(&schema["properties"]["same"]).is_none() && union_of(&json!({"oneOf": [{"type": "object"}]})).is_none());
        let mut f = Form::new("synthetic", &schema);
        let at = |f: &Form, k: &str| f.root.children.iter().position(|c| c.key == k).unwrap();
        let kinds: Vec<(String, Kind, String)> = f.root.children.iter().map(|c| (c.key.clone(), c.kind, c.tag())).collect();
        for (k, kind, tag) in [("terms", Kind::Array, "a-b+c"), ("scales", Kind::Array, "numbers"), ("ids", Kind::Array, "numbers"), ("modes", Kind::Array, "choices"), ("docs", Kind::Array, "list"), ("names", Kind::Array, "list"), ("pick", Kind::Object, "variant"), ("loose", Kind::Raw, "json"), ("same", Kind::Raw, "json"), ("write", Kind::Path, "path")] {
            assert!(kinds.contains(&(k.to_string(), kind, tag.to_string())), "{k}: {kinds:?}");
        }
        // number lists: commas, spaces, ranges both ways, a step; integers checked
        assert_eq!(parse_numbers("-2, 0  2,5..3, 0..1 step 0.25").unwrap(), [-2.0, 0.0, 2.0, 5.0, 4.0, 3.0, 0.0, 0.25, 0.5, 0.75, 1.0]);
        assert_eq!(parse_numbers("0..1 step 0.1").unwrap()[3], 0.3);
        assert_eq!(parse_numbers("").unwrap(), Vec::<f64>::new());
        for bad in ["a", "1..x", "0..1 step 0", "0..1e9"] {
            assert!(parse_numbers(bad).is_err(), "{bad}");
        }
        let (scales, ids, modes, terms_i, pick) = (at(&f, "scales"), at(&f, "ids"), at(&f, "modes"), at(&f, "terms"), at(&f, "pick"));
        f.root.children[scales].set_numbers("1e-3, 2").unwrap();
        f.root.children[ids].set_numbers("3..1").unwrap();
        assert!(f.root.children[ids].set_numbers("0.5").is_err());
        assert_eq!(f.partial(), json!({"scales": [0.001, 2.0], "ids": [3, 2, 1]}));
        // an emptied list is left out again
        f.root.children[scales].set_numbers("").unwrap();
        assert_eq!(f.partial(), json!({"ids": [3, 2, 1]}));
        // a set of three choices: all, then each alone, and round again; backwards too
        let mut seen = Vec::new();
        for _ in 0..4 {
            f.root.children[modes].cycle_choices(1);
            seen.push(f.root.children[modes].shown());
        }
        assert_eq!(seen, ["a + b + c", "a", "b", "c"]);
        assert_eq!(f.partial()["modes"], json!(["c"]));
        f.root.children[modes].cycle_choices(1);
        assert_eq!(f.root.children[modes].shown(), "a + b + c");
        f.root.children[modes].cycle_choices(-1);
        assert_eq!(f.root.children[modes].shown(), "c");
        // a set that is neither (typed item by item) goes to the first state
        f.root.children[modes].load(&json!(["b", "a"]));
        f.root.children[modes].cycle_choices(1);
        assert_eq!(f.root.children[modes].shown(), "a + b + c");
        // the sum: text -> terms -> text, and exponents / signs inside a value are not splits
        f.root.children[terms_i].set_sum("token:3 - 1.5e-1*mean + -2*token:4").unwrap();
        assert_eq!(f.partial()["terms"], json!([{"term": "token", "token": 3, "weight": 1.0}, {"term": "mean", "weight": -0.15}, {"term": "token", "token": 4, "weight": -2.0}]));
        assert_eq!(f.root.children[terms_i].sum_text(), "token:3 - 0.15*mean - 2*token:4");
        // a union outside a list: untouched it sends nothing; its tag chooses the fields
        assert!(f.partial().get("pick").is_none());
        let p = &mut f.root.children[pick];
        assert_eq!(p.children.iter().map(|c| c.key.as_str()).collect::<Vec<_>>(), ["term", "token", "weight"]);
        p.children[0].sel = 1;
        p.children[0].set = true;
        assert!(f.sync());
        assert_eq!(f.root.children[pick].children.iter().map(|c| c.key.as_str()).collect::<Vec<_>>(), ["term", "weight"]);
        assert_eq!(f.partial()["pick"], json!({"term": "mean"}));
        assert!(!f.sync(), "nothing left to rebuild");
        // loading picks the alternative by its tag; an unknown tag is kept as raw JSON
        let args = json!({"pick": {"term": "token", "token": 9, "weight": 0.5}, "terms": [{"term": "mean"}, {"term": "token", "token": 1}], "modes": ["b", "b"], "write": "/x"});
        f.load(&args);
        assert_eq!(f.arguments().unwrap(), args);
        assert_eq!(f.root.children[at(&f, "pick")].shown(), "token · token 9 · weight 0.5");
        let odd = json!({"pick": {"term": "nope", "x": 1}, "terms": [{"term": "nope"}, {"no": "tag"}]});
        f.load(&odd);
        assert_eq!(f.arguments().unwrap(), odd);
        assert_eq!(f.root.children[at(&f, "pick")].kind, Kind::Raw);
        // and through raw JSON and back
        f.load(&args);
        f.root.toggle_raw().unwrap();
        assert_eq!(f.arguments().unwrap(), args);
        f.root.toggle_raw().unwrap();
        assert_eq!((f.arguments().unwrap(), f.root.children[at(&f, "pick")].kind), (args, Kind::Object));
    }

    /// The tree as data: every kind under its own name, with what a front end needs to
    /// edit it and nothing it would have to read from the schema again.
    #[test]
    fn the_tree_as_data_names_every_kind() {
        let term = |tag: &str, extra: Value, req: &[&str]| {
            let mut props = serde_json::Map::new();
            props.insert("term".into(), json!({"type": "string", "enum": [tag]}));
            props.insert("weight".into(), json!({"type": "number", "default": 1.0}));
            for (k, v) in extra.as_object().unwrap() {
                props.insert(k.clone(), v.clone());
            }
            let mut required = vec![json!("term")];
            required.extend(req.iter().map(|r| json!(r)));
            json!({"type": "object", "description": format!("the {tag} shape"), "properties": props, "required": required})
        };
        let terms = json!({"anyOf": [term("token", json!({"token": {"type": "integer", "minimum": 0}}), &["token"]), term("mean", json!({}), &[])]});
        let schema = json!({
            "type": "object",
            "required": ["model"],
            "properties": {
                "model": {"type": "string", "description": "The model."},
                "models": {"type": "array", "items": {"type": "string"}},
                "out_dir": {"type": "string"},
                "text": {"type": "string"},
                "count": {"type": "integer", "minimum": 1, "maximum": 9, "default": 4},
                "ratio": {"type": "number"},
                "flag": {"type": "boolean", "default": true},
                "mode": {"type": "string", "enum": ["a", "b"], "default": "b"},
                "either": {"type": ["string", "object"]},
                "scales": {"type": "array", "items": {"type": "number"}},
                "ids": {"type": "array", "items": {"type": "integer"}},
                "modes": {"type": "array", "items": {"type": "string", "enum": ["a", "b", "c"]}},
                "terms": {"type": "array", "items": terms},
                "sides": {"type": "array", "items": {"type": "object", "required": ["model"], "properties": {"model": {"type": "string"}}}},
                "pick": terms,
                "nested": {"type": "object", "properties": {"x": {"type": "integer"}}}
            },
            "additionalProperties": false
        });
        let v = Form::new("synthetic", &schema).root.to_json();
        assert_eq!((v["key"].as_str(), v["kind"].as_str(), v["required"].as_bool(), v["open"].as_bool()), (Some("arguments"), Some("object"), Some(true), Some(true)));
        let kids = v["children"].as_array().unwrap();
        // required first, then by name
        assert_eq!(kids[0]["key"], "model");
        let of = |k: &str| kids.iter().find(|c| c["key"] == k).unwrap_or_else(|| panic!("{k}")).clone();
        let kinds: Vec<(String, String, String)> = kids.iter().map(|c| (c["key"].as_str().unwrap().to_string(), c["kind"].as_str().unwrap().to_string(), c["tag"].as_str().unwrap().to_string())).collect();
        let want = [("model", "model", "model"), ("models", "models", "models"), ("out_dir", "path", "path"), ("text", "str", "text"), ("count", "int", "1 to 9"), ("ratio", "num", "number"), ("flag", "bool", "yes/no"), ("mode", "enum", "1 of 2"), ("either", "raw", "json"), ("scales", "numbers", "numbers"), ("ids", "numbers", "numbers"), ("modes", "choices", "choices"), ("terms", "sum", "a-b+c"), ("sides", "array", "list"), ("pick", "union", "variant"), ("nested", "object", "group")];
        for (k, kind, tag) in want {
            assert!(kinds.contains(&(k.to_string(), kind.to_string(), tag.to_string())), "{k}: {kinds:?}");
        }
        assert_eq!(kinds.len(), want.len());
        // every kind of the module doc but none other
        const KINDS: [&str; 15] = ["str", "int", "num", "bool", "enum", "model", "models", "path", "numbers", "choices", "sum", "array", "object", "union", "raw"];
        for (_, kind, _) in &kinds {
            assert!(KINDS.contains(&kind.as_str()), "{kind}");
        }
        for kind in KINDS {
            assert!(kinds.iter().any(|(_, k, _)| k == kind), "no field of kind {kind}");
        }
        // what a field carries beside its kind
        assert_eq!((of("model")["required"].clone(), of("model")["description"].clone(), of("count")["required"].clone()), (json!(true), json!("The model."), json!(false)));
        assert_eq!((of("count")["default"].clone(), of("count")["minimum"].clone(), of("count")["maximum"].clone()), (json!(4), json!(1), json!(9)));
        assert_eq!((of("flag")["default"].clone(), of("mode")["default"].clone(), of("mode")["choices"].clone()), (json!(true), json!("b"), json!(["a", "b"])));
        assert!(of("ratio").get("default").is_none() && of("ratio").get("minimum").is_none() && of("text").get("choices").is_none());
        assert_eq!((of("scales")["integer"].clone(), of("ids")["integer"].clone(), of("modes")["choices"].clone()), (json!(false), json!(true), json!(["a", "b", "c"])));
        assert_eq!((of("scales")["item"]["kind"].as_str(), of("ids")["item"]["kind"].as_str(), of("modes")["item"]["kind"].as_str()), (Some("num"), Some("int"), Some("enum")));
        assert_eq!((of("either")["types"].clone(), of("text").get("types").cloned()), (json!(["string", "object"]), None));
        // a list: the field of one new item
        let item = of("sides")["item"].clone();
        assert_eq!((item["key"].as_str(), item["kind"].as_str(), item["children"][0]["key"].as_str(), item["children"][0]["kind"].as_str()), (Some("[]"), Some("object"), Some("model"), Some("model")));
        assert_eq!(of("nested")["children"][0]["key"], "x");
        // a union: its tag, and the fields of every alternative (the tag first, as a choice)
        let pick = of("pick");
        assert_eq!(pick["tag_key"], "term");
        let alts = pick["alternatives"].as_array().unwrap();
        assert_eq!(alts.iter().map(|a| a["value"].clone()).collect::<Vec<_>>(), [json!("token"), json!("mean")]);
        let keys = |a: &Value| a["children"].as_array().unwrap().iter().map(|c| c["key"].as_str().unwrap().to_string()).collect::<Vec<_>>();
        assert_eq!((keys(&alts[0]), keys(&alts[1])), (vec!["term".to_string(), "token".into(), "weight".into()], vec!["term".to_string(), "weight".into()]));
        assert_eq!((alts[0]["children"][0]["kind"].as_str(), alts[0]["children"][0]["choices"].clone(), alts[0]["description"].as_str()), (Some("enum"), json!(["token", "mean"]), Some("the token shape")));
        assert_eq!(pick["children"], alts[0]["children"], "a new form shows the first alternative");
        assert!(alts[0].get("operand").is_none());
        // a weighted sum: its item is that union, and each alternative names its operand
        let sum = of("terms")["item"].clone();
        assert_eq!((sum["kind"].as_str(), sum["tag_key"].as_str()), (Some("union"), Some("term")));
        assert_eq!((sum["alternatives"][0]["operand"].clone(), sum["alternatives"][1].get("operand").cloned()), (json!("token"), None));
        // a schema that is no object with properties is one raw field
        let loose = Form::new("loose", &json!({"oneOf": [{"type": "object"}]})).root.to_json();
        assert_eq!((loose["kind"].as_str(), loose.get("children")), (Some("raw"), None));
    }

    /// `fields` reads the schema a door shows: a job op's form has the door's `wait_ms`.
    #[test]
    fn the_fields_of_an_op_come_from_the_schema_its_door_shows() {
        let eval = crate::ops::find_op("eval").unwrap();
        let v = fields(eval).unwrap();
        let keys: Vec<&str> = v["children"].as_array().unwrap().iter().filter_map(|c| c["key"].as_str()).collect();
        assert!(keys.contains(&"wait_ms") && keys.contains(&"mem_guard") && keys.contains(&"out_dir"), "{keys:?}");
        assert_eq!(keys[0], "out_dir", "what the schema requires comes first");
        let models = crate::ops::find_op("models").unwrap();
        let keys: Vec<String> = fields(models).unwrap()["children"].as_array().unwrap().iter().filter_map(|c| c["key"].as_str().map(String::from)).collect();
        assert!(!keys.contains(&"wait_ms".to_string()), "{keys:?}");
        assert_eq!(file("generate", &json!({"prompt": "x"})), json!({"schema": FORM_SCHEMA, "op": "generate", "arguments": {"prompt": "x"}}));
        assert_eq!(parse_file(&file("generate", &json!({"prompt": "x"}))), (Some("generate".to_string()), json!({"prompt": "x"})));
        assert_eq!(parse_file(&json!({"prompt": "x"})), (None, json!({"prompt": "x"})));
    }
}
