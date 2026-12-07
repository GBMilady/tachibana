//! A small builder for the JSON Schemas (2020-12) of the ops' argument objects.
//!
//! The wrapped library tools take their own serde spec under `spec`. Its schema is built
//! here from two sources: the field list written out by hand (type, description, closed
//! sets as `enum`, nested objects), and the spec type itself, which supplies every
//! **default**: `Obj::of::<T>(minimal)` deserializes the smallest valid spec and serializes
//! it back, so a default in a schema is the value serde fills in, never a copy of it. A
//! field the hand-written list forgot is still in the schema (typed from its default), and
//! `tests/ops_wave3.rs` fails when one has no description.
//!
//! Keywords used: `type`, `description`, `properties`, `required`, `additionalProperties`,
//! `items`, `enum`, `default`, `minimum`, `maximum`, `exclusiveMinimum`, `minItems`,
//! `anyOf`. A tagged enum is an `anyOf` of objects whose tag property is a one-value `enum`;
//! the root of an op's schema is always a plain object.

use serde::de::DeserializeOwned;
use serde::Serialize;
use serde_json::{json, Map, Value};

/// A schema with a description: `t("string", "…")`.
pub fn t(ty: &str, description: &str) -> Value {
    json!({"type": ty, "description": description})
}

pub fn string(description: &str) -> Value {
    t("string", description)
}

pub fn boolean(description: &str) -> Value {
    t("boolean", description)
}

/// A non-negative integer.
pub fn uint(description: &str) -> Value {
    json!({"type": "integer", "minimum": 0, "description": description})
}

/// A signed integer.
pub fn int(description: &str) -> Value {
    t("integer", description)
}

pub fn number(description: &str) -> Value {
    t("number", description)
}

/// A string from a closed set.
pub fn one_of(values: &[&str], description: &str) -> Value {
    json!({"type": "string", "enum": values, "description": description})
}

pub fn array(items: Value, description: &str) -> Value {
    json!({"type": "array", "items": items, "description": description})
}

/// Token IDs.
pub fn tokens(description: &str) -> Value {
    array(json!({"type": "integer", "minimum": 0}), description)
}

/// Documents as token IDs: `[[int]]`.
pub fn token_docs(description: &str) -> Value {
    array(json!({"type": "array", "items": {"type": "integer", "minimum": 0}}), description)
}

pub fn strings(description: &str) -> Value {
    array(json!({"type": "string"}), description)
}

/// An object whose fields are not listed (free-form, or defined by another file format).
pub fn open(description: &str) -> Value {
    t("object", description)
}

/// The same schema, also accepting `null` (a field whose "none" is written out).
pub fn nullable(mut schema: Value) -> Value {
    if let Some(ty) = schema.get("type").cloned() {
        let mut types = match ty {
            Value::Array(a) => a,
            other => vec![other],
        };
        if !types.iter().any(|x| x == "null") {
            types.push(json!("null"));
        }
        schema["type"] = Value::Array(types);
        if let Some(e) = schema.get_mut("enum").and_then(|e| e.as_array_mut()) {
            e.push(Value::Null);
        }
    }
    schema
}

/// One variant of a tagged enum: an object whose `tag` property must be `value`.
pub fn variant(tag: &str, value: &str, description: &str, body: Obj) -> Value {
    let mut o = body.describe(description);
    o.props.insert(tag.to_string(), json!({"type": "string", "enum": [value], "description": format!("The tag of this shape: \"{value}\".")}));
    if !o.required.iter().any(|r| r == tag) {
        o.required.insert(0, tag.to_string());
    }
    o.build()
}

/// A value that is any one of the given shapes.
pub fn any_of(description: &str, shapes: Vec<Value>) -> Value {
    json!({"description": description, "anyOf": shapes})
}

/// The schema a JSON value suggests: used for a field the hand-written list left out.
fn derive(v: &Value) -> Value {
    match v {
        Value::Null => json!({}),
        Value::Bool(_) => json!({"type": "boolean"}),
        Value::Number(n) => json!({"type": if n.is_f64() { "number" } else { "integer" }}),
        Value::String(_) => json!({"type": "string"}),
        Value::Array(a) => match a.first() {
            Some(x) => json!({"type": "array", "items": derive(x)}),
            None => json!({"type": "array"}),
        },
        Value::Object(o) => {
            let props: Map<String, Value> = o.iter().map(|(k, x)| (k.clone(), with_default(derive(x), x))).collect();
            json!({"type": "object", "properties": props})
        }
    }
}

fn with_default(mut schema: Value, default: &Value) -> Value {
    if !default.is_null() && !default.is_object() {
        if let Some(o) = schema.as_object_mut() {
            o.entry("default").or_insert_with(|| default.clone());
        }
    }
    schema
}

/// Writes a number that came from an `f32` field the short way: serde widens `0.92f32` to
/// `0.9200000166893005`, which reads badly and does not survive a JSON round trip to the
/// last digit. `0.92` parses back to the same `f32`, so it is the same default.
fn tidy_floats(v: &mut Value) {
    match v {
        Value::Number(n) if n.is_f64() => {
            let x = n.as_f64().unwrap_or(0.0);
            let narrow = x as f32;
            if x.is_finite() && narrow as f64 == x {
                if let Some(short) = format!("{narrow}").parse::<f64>().ok().and_then(serde_json::Number::from_f64) {
                    *n = short;
                }
            }
        }
        Value::Array(a) => a.iter_mut().for_each(tidy_floats),
        Value::Object(o) => o.values_mut().for_each(tidy_floats),
        _ => {}
    }
}

/// An object schema under construction.
#[derive(Default)]
pub struct Obj {
    props: Map<String, Value>,
    required: Vec<String>,
    /// What serde fills in for each field left out (see `of`).
    defaults: Map<String, Value>,
    description: Option<String>,
    closed: bool,
}

impl Obj {
    pub fn new() -> Self {
        Self::default()
    }

    /// An object whose defaults are those of the serde type `T`: `minimal` is the smallest
    /// value `T` deserializes from (its required fields; `{}` when it has none), and the
    /// defaults are what `T` serializes back. A `minimal` that `T` rejects gives no
    /// defaults (the tests check it parses).
    pub fn of<T: Serialize + DeserializeOwned>(minimal: Value) -> Self {
        let filled = serde_json::from_value::<T>(minimal).ok().and_then(|v| serde_json::to_value(v).ok());
        Self::with_defaults(filled.as_ref().unwrap_or(&Value::Null))
    }

    /// An object whose defaults are the fields of `v` (a nested default, say).
    pub fn with_defaults(v: &Value) -> Self {
        let mut v = v.clone();
        tidy_floats(&mut v);
        Self { defaults: v.as_object().cloned().unwrap_or_default(), ..Self::default() }
    }

    /// The default of a field, for a nested object's own `with_defaults`.
    pub fn default_of(&self, name: &str) -> Value {
        self.defaults.get(name).cloned().unwrap_or(Value::Null)
    }

    /// Adds a property. Its `default` is filled in from the type when the schema has none.
    pub fn p(mut self, name: &str, schema: Value) -> Self {
        let schema = match self.defaults.get(name) {
            Some(d) => with_default(schema, d),
            None => schema,
        };
        self.props.insert(name.to_string(), schema);
        self
    }

    /// Adds a property whose type is read off the type's default (a number, a string, a
    /// flag, a list, a nested object with its own defaults), with a description.
    pub fn d(mut self, name: &str, description: &str) -> Self {
        let default = self.default_of(name);
        let mut schema = with_default(derive(&default), &default);
        if let Some(o) = schema.as_object_mut() {
            o.insert("description".into(), json!(description));
        }
        self.props.insert(name.to_string(), schema);
        self
    }

    /// Leaves a field of the type out of the schema (one the op sets itself).
    pub fn omit(mut self, name: &str) -> Self {
        self.defaults.remove(name);
        self.props.remove(name);
        self
    }

    /// Adds a property as it is, with no default from the type.
    pub fn raw(mut self, name: &str, schema: Value) -> Self {
        self.props.insert(name.to_string(), schema);
        self
    }

    /// Names the required properties (a required property has no default).
    pub fn req(mut self, names: &[&str]) -> Self {
        for n in names {
            if !self.required.iter().any(|r| r == n) {
                self.required.push((*n).to_string());
            }
        }
        self
    }

    pub fn describe(mut self, description: &str) -> Self {
        self.description = Some(description.to_string());
        self
    }

    /// `additionalProperties: false`: the reader rejects a field that is not listed.
    pub fn closed(mut self) -> Self {
        self.closed = true;
        self
    }

    pub fn build(mut self) -> Value {
        // a field of the type that was not written out is still described by its default
        for (k, d) in &self.defaults {
            if !self.props.contains_key(k) {
                self.props.insert(k.clone(), with_default(derive(d), d));
            }
        }
        for r in &self.required {
            if let Some(p) = self.props.get_mut(r).and_then(|p| p.as_object_mut()) {
                p.remove("default");
            }
        }
        let mut out = Map::new();
        out.insert("type".into(), json!("object"));
        if let Some(d) = self.description {
            out.insert("description".into(), json!(d));
        }
        out.insert("properties".into(), Value::Object(self.props));
        if !self.required.is_empty() {
            out.insert("required".into(), json!(self.required));
        }
        if self.closed {
            out.insert("additionalProperties".into(), json!(false));
        }
        Value::Object(out)
    }
}

/// The `spec` property of a wrapped tool: the library's own serde spec, described field by
/// field, with the doc that defines it named in the description.
pub fn spec(doc: &str, body: Obj) -> (&'static str, Value) {
    let lead = format!("The tool's own spec, read by the library's serde type (defined in {doc}). Fields left out take the defaults shown.");
    let description = match &body.description {
        Some(d) => format!("{lead} {d}"),
        None => lead,
    };
    ("spec", body.describe(&description).build())
}

// ---- shapes shared by several tools ----------------------------------------------------------

/// `eval::stats::BootstrapSpec`.
pub fn bootstrap(defaults: &Value) -> Value {
    Obj::with_defaults(defaults)
        .describe("Percentile bootstrap over documents for the confidence intervals.")
        .p("resamples", uint("Resamples; 0 turns intervals off (they collapse to the point estimate)."))
        .p("seed", uint("Seed of the resampling."))
        .p("level", json!({"type": "number", "exclusiveMinimum": 0, "maximum": 1, "description": "Confidence level of the interval."}))
        .build()
}

/// A model variant as the library specs spell it (`{quant, top_k?}`); `quant_default` is
/// `None` where the type requires `quant`.
pub fn variant_spec(description: &str, quant_default: Option<&str>) -> Value {
    let mut quant = json!({"type": "string", "enum": ["n64", "fp32"], "description": "n64: fake-quantized weights and activations with INT8 KV; fp32: the float weights."});
    let mut o = Obj::new().describe(description);
    match quant_default {
        Some(d) => quant["default"] = json!(d),
        None => o = o.req(&["quant"]),
    }
    o.raw("quant", quant).raw("top_k", json!({"type": "integer", "minimum": 1, "description": "MoE experts active per token (default: the model's own). Ignored, or the variant skipped, for a dense model."})).build()
}

/// `{model, variant?}`: one model under one variant.
pub fn side(description: &str) -> Value {
    Obj::new().describe(description).raw("model", string("A model ID from `models`, or a directory containing config.json and model.safetensors.")).raw("variant", super::variant_schema()).req(&["model"]).closed().build()
}

/// `eval::data::LongDocs`.
pub fn long_docs(description: &str) -> Value {
    one_of(&["windows", "truncate"], description)
}

/// `eval::data::DatasetSpec`, tagged by `kind`.
pub fn dataset() -> Value {
    use crate::eval::data::DatasetSpec;
    let name = || string("Name of the dataset in reports (default: derived from the source).");
    let of = |minimal: Value| Obj::of::<DatasetSpec>(minimal);
    any_of(
        "A dataset (docs/eval-suite.md, `DatasetSpec`), tagged by `kind`. Paths may start with ~/; a relative path resolves against the models root.",
        vec![
            variant("kind", "builtin", "The root's eval_prompts.json.", of(json!({"kind": "builtin"})).raw("name", name())),
            variant("kind", "text", "One document: the whole file, with a leading <|bos|>.", of(json!({"kind": "text", "path": ""})).p("path", string("A text file.")).raw("name", name()).req(&["path"])),
            variant(
                "kind",
                "jsonl",
                "One document per line: {\"text\"}, {\"prompt\"}, {\"messages\": [...]} or a bare JSON string.",
                of(json!({"kind": "jsonl", "path": ""}))
                    .p("path", string("A JSONL file."))
                    .raw("name", name())
                    .p("bos", boolean("Prepend <|bos|>."))
                    .p("eos", boolean("Append <|eos|> (SFT and the ablation's Lain split do)."))
                    .raw("tail", uint("Keep only the last N records."))
                    .raw("max_docs", uint("Keep at most N records (after `tail`)."))
                    .p("min_tokens", uint("Skip records shorter than this many tokens."))
                    .p("long_docs", long_docs("A document longer than the context: truncate keeps the first seq_len + 1 tokens (training's rule); windows scores consecutive seq_len-token windows."))
                    .req(&["path"]),
            ),
            variant(
                "kind",
                "shards",
                "uint16 token shards with a manifest.json, sampled like training's validation sampler.",
                of(json!({"kind": "shards", "dir": ""}))
                    .p("dir", string("The shard directory."))
                    .raw("name", name())
                    .p("split", one_of(&["val", "train"], "Which split to draw from."))
                    .p("windows", uint("Number of windows to draw."))
                    .p("window_tokens", uint("Tokens per window: seq_len + 1 gives seq_len scored positions."))
                    .p("seed", uint("Seed of the draw."))
                    .req(&["dir"]),
            ),
            variant(
                "kind",
                "tokens",
                "A token file: {\"docs\": [{\"id\", \"tokens\": [int]}]}.",
                of(json!({"kind": "tokens", "path": ""})).p("path", string("The token file.")).raw("name", name()).p("long_docs", long_docs("A document longer than the context.")).req(&["path"]),
            ),
        ],
    )
}

/// `model::QuantPlan`: which parts of the N64 quantization are simulated.
pub fn quant_plan(description: &str) -> Value {
    let part = |d: &str| json!({"type": "boolean", "default": false, "description": d});
    Obj::new()
        .describe(description)
        .raw("emb", part("Token embedding / tied classifier table, emb_proj and an untied wcls."))
        .raw("attn", part("Attention projections wq, wk, wv, wo."))
        .raw("ffn", part("The main FFN and the routed MoE experts."))
        .raw("anchor_shared", part("The dense Q4 anchor spine and the MoE shared expert."))
        .raw("router", part("The MoE router matrix (only in models trained with router_qat_q4)."))
        .raw("act_bf8", part("Per-32 BF8 activation fake-quant on linear inputs (only in models trained with it)."))
        .raw("kv_int8", part("INT8 KV cache."))
        .build()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(serde::Serialize, serde::Deserialize)]
    struct Sample {
        need: String,
        #[serde(default = "seven")]
        n: u64,
        #[serde(default)]
        ratio: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        maybe: Option<u64>,
        #[serde(default)]
        forgotten: bool,
    }

    fn seven() -> u64 {
        7
    }

    #[test]
    fn defaults_come_from_the_type_and_a_forgotten_field_is_still_listed() {
        let s = Obj::of::<Sample>(json!({"need": "x"})).p("need", string("required")).p("n", uint("a count")).p("ratio", number("a ratio")).raw("maybe", uint("optional")).req(&["need"]).build();
        assert_eq!(s["properties"]["n"]["default"], 7);
        assert_eq!(s["properties"]["ratio"]["default"], 0.0);
        assert!(s["properties"]["need"].get("default").is_none(), "a required field has no default");
        assert!(s["properties"]["maybe"].get("default").is_none());
        assert_eq!(s["properties"]["forgotten"], json!({"type": "boolean", "default": false}));
        assert_eq!(s["required"], json!(["need"]));
        assert!(s.get("additionalProperties").is_none());
    }

    #[test]
    fn a_tagged_variant_requires_its_tag() {
        let v = variant("kind", "text", "one file", Obj::new().raw("path", string("p")).req(&["path"]));
        assert_eq!(v["properties"]["kind"]["enum"], json!(["text"]));
        assert_eq!(v["required"], json!(["kind", "path"]));
        assert_eq!(nullable(one_of(&["a"], "x"))["enum"], json!(["a", null]));
    }
}
