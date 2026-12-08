//! Argument forms generated from an op's JSON Schema, as the registry returns it at run
//! time. Nothing here knows any op: a node's kind comes from the schema (and the property
//! name, for the model picker and path fields), and whatever a kind cannot express is a raw
//! JSON node, so every schema has a form and every argument object can be loaded and saved.

use serde_json::{json, Map, Value};

pub const FORM_SCHEMA: &str = "lain-eval/lab-form/v1";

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

    pub fn description(&self) -> String {
        desc_of(&self.schema)
    }
}

/// The field a term of a weighted sum is about: the first field its alternative requires
/// beside the tag (`token` for `{term: token, token, weight}`); none for a bare term.
fn operand_of(alt: &Value, tag: &str) -> Option<String> {
    alt.get("required")?.as_array()?.iter().filter_map(|r| r.as_str()).find(|r| *r != tag && *r != "weight").map(String::from)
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
        json!({"schema": FORM_SCHEMA, "op": self.op, "arguments": self.partial()})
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
/// `minimum`, `maximum`. Written against the schema, not the form, so the form tests check
/// something the form did not produce.
#[cfg(test)]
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
