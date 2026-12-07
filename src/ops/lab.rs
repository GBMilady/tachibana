//! The scaffold shared by the ops that wrap a library tool (`lab_ops`, `chat_lab_ops`,
//! `interp_ops`): argument access with unknown-key checking, model and dataset loading
//! through the context (so through the governor), the `spec` pass-through, and the result
//! envelope.
//!
//! A wrapped tool's argument object is the tool's own serde spec under `spec`, plus the
//! things only the ops layer knows: `models` (IDs or directories, resolved and loaded
//! here), `datasets`, `out_dir`, and the common `mem_guard`. The library spec and report
//! types are passed through as they are: the result carries the library report unchanged
//! under `report`.

use super::{bad, write_atomic, Cancelled, Ctx, JobCtl};
use crate::eval::data::{self, Dataset, DatasetSpec};
use crate::model::Model;
use crate::registry::Entry;
use anyhow::{anyhow, Result};
use serde::de::DeserializeOwned;
use serde::Serialize;
use serde_json::{json, Map, Value};
use std::path::PathBuf;
use std::sync::Arc;

pub struct Lab {
    pub op: &'static str,
    a: Map<String, Value>,
}

impl Lab {
    /// Takes the argument object; a key outside `allowed` is a usage error naming them.
    pub fn new(op: &'static str, a: Value, allowed: &[&str]) -> Result<Self> {
        let a = match a {
            Value::Null => Map::new(),
            Value::Object(o) => o,
            _ => return Err(bad(format!("{op}: arguments must be an object"))),
        };
        if let Some(k) = a.keys().find(|k| !allowed.contains(&k.as_str())) {
            return Err(bad(format!("{op}: unknown field {k:?} (fields: {})", allowed.join(", "))));
        }
        Ok(Self { op, a })
    }

    pub fn take(&mut self, key: &str) -> Option<Value> {
        self.a.remove(key).filter(|v| !v.is_null())
    }

    pub fn has(&self, key: &str) -> bool {
        self.a.get(key).map(|v| !v.is_null()).unwrap_or(false)
    }

    pub fn string(&mut self, key: &str) -> Result<Option<String>> {
        match self.take(key) {
            None => Ok(None),
            Some(Value::String(s)) => Ok(Some(s)),
            Some(other) => Err(bad(format!("{}: {key} must be a string, got {other}", self.op))),
        }
    }

    pub fn need_string(&mut self, key: &str) -> Result<String> {
        self.string(key)?.ok_or_else(|| bad(format!("{}: {key} (string) is required", self.op)))
    }

    pub fn boolean(&mut self, key: &str) -> Result<bool> {
        match self.take(key) {
            None => Ok(false),
            Some(Value::Bool(b)) => Ok(b),
            Some(other) => Err(bad(format!("{}: {key} must be true or false, got {other}", self.op))),
        }
    }

    pub fn uint(&mut self, key: &str) -> Result<Option<u64>> {
        match self.take(key) {
            None => Ok(None),
            Some(v) => v.as_u64().map(Some).ok_or_else(|| bad(format!("{}: {key} must be a non-negative integer, got {v}", self.op))),
        }
    }

    /// A typed field; a mismatch is a usage error naming the field.
    pub fn typed<T: DeserializeOwned>(&mut self, key: &str) -> Result<Option<T>> {
        match self.take(key) {
            None => Ok(None),
            Some(v) => serde_json::from_value(v).map(Some).map_err(|e| bad(format!("{}: {key}: {e}", self.op))),
        }
    }

    /// The library spec as JSON (`{}` when left out).
    pub fn spec_value(&mut self) -> Result<Value> {
        match self.take("spec") {
            None => Ok(json!({})),
            Some(v) if v.is_object() => Ok(v),
            Some(_) => Err(bad(format!("{}: spec must be an object", self.op))),
        }
    }

    /// The library spec, deserialized by the library's own serde.
    pub fn spec<T: DeserializeOwned>(&mut self) -> Result<T> {
        let v = self.spec_value()?;
        parse_spec(self.op, v)
    }

    pub fn out_dir(&mut self) -> Result<Option<PathBuf>> {
        Ok(self.string("out_dir")?.map(|d| crate::registry::expand_home(&d)))
    }

    /// `out_dir`, required: nothing is written to a default location.
    pub fn need_out_dir(&mut self, what: &str) -> Result<PathBuf> {
        self.out_dir()?.ok_or_else(|| bad(format!("{}: out_dir is required: {what}", self.op)))
    }

    /// `models`: IDs or directories. Left out or empty: every runnable model under the root.
    pub fn model_refs(&mut self) -> Result<Vec<String>> {
        let mut refs: Vec<String> = Vec::new();
        if let Some(m) = self.string("model")? {
            refs.push(m);
        }
        match self.take("models") {
            None => {}
            Some(Value::Array(list)) => {
                for m in list {
                    match m {
                        Value::String(s) => refs.push(s),
                        Value::Object(o) => refs.push(o.get("model").and_then(|m| m.as_str()).map(str::to_string).ok_or_else(|| bad(format!("{}: models: an object needs \"model\"", self.op)))?),
                        other => return Err(bad(format!("{}: models: expected a model ID or directory, got {other}", self.op))),
                    }
                }
            }
            Some(Value::String(s)) => refs.push(s),
            Some(other) => return Err(bad(format!("{}: models must be an array of model IDs or directories, got {other}", self.op))),
        }
        Ok(refs)
    }

    pub fn models(&mut self, ctx: &Ctx) -> Result<Vec<(Entry, Arc<Model>)>> {
        let refs = self.model_refs()?;
        load_models(ctx, &refs)
    }

    /// Exactly one model (`model`).
    pub fn one_model(&mut self, ctx: &Ctx) -> Result<(Entry, Arc<Model>)> {
        let m = self.need_string("model")?;
        ctx.model(&m)
    }

    /// `datasets` (the eval suite's `DatasetSpec`s); left out: the root's built-in prompts.
    pub fn datasets(&mut self, ctx: &Ctx) -> Result<Vec<Dataset>> {
        let specs: Vec<DatasetSpec> = self.typed("datasets")?.unwrap_or_default();
        load_datasets(ctx, &specs)
    }
}

pub fn parse_spec<T: DeserializeOwned>(op: &str, v: Value) -> Result<T> {
    serde_json::from_value(v).map_err(|e| bad(format!("{op}: spec: {e}")))
}

pub fn load_models(ctx: &Ctx, refs: &[String]) -> Result<Vec<(Entry, Arc<Model>)>> {
    ctx.select(refs)?
        .into_iter()
        .map(|e| {
            let m = ctx.load(&e)?;
            Ok((e, m))
        })
        .collect()
}

/// As `load_models`, loading up to `parallel` models at once (each load is admitted by the
/// governor on its own). The result is in input order.
pub fn load_models_parallel(ctx: &Ctx, refs: &[String], parallel: usize) -> Result<Vec<(Entry, Arc<Model>)>> {
    let entries = ctx.select(refs)?;
    if parallel <= 1 || entries.len() <= 1 {
        return entries
            .into_iter()
            .map(|e| {
                let m = ctx.load(&e)?;
                Ok((e, m))
            })
            .collect();
    }
    let (ov, prepaid) = (super::guard::current(), super::guard::prepaid());
    let next = std::sync::atomic::AtomicUsize::new(0);
    let slots: Vec<std::sync::Mutex<Option<Result<Arc<Model>>>>> = entries.iter().map(|_| std::sync::Mutex::new(None)).collect();
    let warnings = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..parallel.min(entries.len()) {
            scope.spawn(|| {
                let _frame = super::guard::enter(ov.clone(), prepaid);
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    let Some(e) = entries.get(i) else { break };
                    *slots[i].lock().unwrap() = Some(ctx.load(e));
                }
                warnings.lock().unwrap().extend(super::guard::take_warnings());
            });
        }
    });
    super::guard::add_warnings(warnings.into_inner().unwrap());
    let mut out = Vec::new();
    for (e, slot) in entries.into_iter().zip(slots) {
        let m = slot.into_inner().unwrap().ok_or_else(|| anyhow!("model {} was not loaded", e.id))??;
        out.push((e, m));
    }
    Ok(out)
}

pub fn load_datasets(ctx: &Ctx, specs: &[DatasetSpec]) -> Result<Vec<Dataset>> {
    if specs.is_empty() {
        return Ok(vec![data::load(&DatasetSpec::Builtin { name: None }, Some(&ctx.root), Some(&ctx.tok))?]);
    }
    specs.iter().map(|d| data::load(d, Some(&ctx.root), Some(&ctx.tok))).collect()
}

/// Sets `spec[key]` to the context's default thread count when the caller left it out (or
/// gave 0, which the libraries read as "every core"): cores divided among the running jobs.
pub fn default_threads(ctx: &Ctx, spec: &mut Value, key: &str) {
    if spec.get(key).and_then(|t| t.as_u64()).unwrap_or(0) == 0 {
        spec[key] = json!(ctx.default_threads());
    }
}

/// `None` from a library `run` means it was cancelled.
pub fn or_cancelled<T>(r: Option<T>) -> Result<T> {
    r.ok_or_else(|| anyhow::Error::new(Cancelled))
}

/// A library error that is a plain string.
pub fn lib_err<T>(r: std::result::Result<T, String>) -> Result<T> {
    r.map_err(|e| anyhow!("{e}"))
}

/// The result of a wrapped tool: the library report unchanged under `report`, the models
/// used, and, when `out_dir` was given, `<out_dir>/<job_id>/result.json`.
pub fn done<R: Serialize>(ctx: &Ctx, ctl: &JobCtl, op: &'static str, report: &R, entries: &[&Entry], out_dir: Option<&PathBuf>) -> Result<Value> {
    let report = serde_json::to_value(report)?;
    let mut out = json!({"report": report});
    if !entries.is_empty() {
        out["models"] = json!(entries.iter().map(|e| e.id.clone()).collect::<Vec<_>>());
    }
    let mut out = ctx.finish(op, out, entries);
    if let Some(dir) = out_dir {
        let dir = dir.join(&ctl.job_id);
        let path = dir.join("result.json");
        // the file is the result without the pointer to itself
        write_atomic(&path, serde_json::to_string_pretty(&out)?.as_bytes())?;
        out["artifacts"] = json!({"dir": dir.display().to_string(), "result": path.display().to_string()});
    }
    Ok(out)
}

// ---- schemas -------------------------------------------------------------------------------

/// An object schema from (name, property schema) pairs.
pub fn schema(props: &[(&str, Value)], required: &[&str]) -> Value {
    let mut p = Map::new();
    for (k, v) in props {
        p.insert((*k).to_string(), v.clone());
    }
    json!({"type": "object", "properties": p, "required": required, "additionalProperties": false})
}

pub fn p_models() -> (&'static str, Value) {
    ("models", json!({"type": "array", "items": {"type": "string"}, "description": "Model IDs from `models`, or directories containing config.json and model.safetensors. Any number; left out: every runnable model under the root."}))
}

pub fn p_model() -> (&'static str, Value) {
    ("model", json!({"type": "string", "description": "A model ID from `models`, or a directory containing config.json and model.safetensors."}))
}

pub fn p_datasets() -> (&'static str, Value) {
    (
        "datasets",
        json!({"type": "array", "items": super::schema::dataset(), "description": "Datasets (docs/eval-suite.md, `DatasetSpec`). Left out: the root's eval_prompts.json."}),
    )
}

pub fn p_out_dir(what: &str) -> (&'static str, Value) {
    ("out_dir", json!({"type": "string", "description": what}))
}

/// A loosely described `spec` property (kept for callers; the ops describe their specs
/// field by field with `schema::spec`). The library's serde spec, described by its top-level
/// fields and the doc that defines it.
pub fn p_spec(doc: &str, fields: &str) -> (&'static str, Value) {
    ("spec", json!({"type": "object", "description": format!("The tool's own spec, passed through as is (defined in {doc}). Top-level fields: {fields}")}))
}

pub fn p_str(name: &'static str, description: &str) -> (&'static str, Value) {
    (name, json!({"type": "string", "description": description}))
}

pub fn p_bool(name: &'static str, description: &str) -> (&'static str, Value) {
    (name, json!({"type": "boolean", "description": description}))
}

pub fn p_int(name: &'static str, description: &str) -> (&'static str, Value) {
    (name, json!({"type": "integer", "minimum": 0, "description": description}))
}

pub fn p_obj(name: &'static str, description: &str) -> (&'static str, Value) {
    (name, json!({"type": "object", "description": description}))
}

pub fn p_ints(name: &'static str, description: &str) -> (&'static str, Value) {
    (name, json!({"type": "array", "items": {"type": "integer", "minimum": 0}, "description": description}))
}

pub fn p_variant() -> (&'static str, Value) {
    ("variant", super::variant_schema())
}
