//! Cart-LoRA (LNLR) adapters as operations: `adapter_load`, `adapters`, `adapter_unload`,
//! `adapter_route`, and what `generate`, `score`, `compare` and the chat ops share to run
//! under an adapter (`adapter`, `adapter_scale`). The engine side is `crate::lora` and
//! `Session::set_adapter`; nothing here computes a delta. `docs/lora.md` has the rules.
//!
//! * **Loaded adapters** live in `Ctx::adapters`, keyed by the file's canonical path, each
//!   with a memory-governor reservation of `Kind::Adapter` keyed by that path. An `adapter`
//!   argument names a file; one that is not loaded yet is loaded (through the governor)
//!   and stays loaded until `adapter_unload`, as a model stays in the model cache.
//! * **What the reference checked** travels with every result computed under an adapter
//!   (`reference_checked`, `reference_note`): an INT8 or Q4_0 payload, and a runtime
//!   intensity other than 1, were never compared with the PyTorch reference.
//! * **The cartridge's scratch limit** (`lora::SCRATCH_MAX`, 262,144 bytes) is reported
//!   beside every adapter, never enforced: the engine runs a bank the cartridge could not
//!   route, and says so.
//! * **Errors have names**: `adapter_incompatible` (the adapter does not fit the model),
//!   `adapter_invalid` (the file is not an adapter). The name starts the message, so it
//!   survives the MCP server's flattening of errors to text.

use super::{args, bad, guard, hash_bytes, Ctx, JobCtl};
use crate::chat::AdapterRun;
use crate::config::ModelConfig;
use crate::gen::{GenEvent, GenParams, StopReason};
use crate::lora::{self, Adapter, WeightFmt, SCRATCH_MAX};
use crate::model::{Model, QuantMode, Session};
use crate::registry;
use crate::resources::{Kind, Plan, Reservation};
use crate::sample::{Rng, Sampler};
use anyhow::Result;
use serde::Deserialize;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime};

// ---- named errors --------------------------------------------------------------------------

/// What can be wrong with an adapter. `Display` starts with `code()`.
#[derive(Debug)]
pub enum AdapterError {
    /// The adapter does not fit the model (`Adapter::compatible`: layers, `dim`, `kv_dim`,
    /// the hidden width of its W1 / W2 / W3 target, `w3` on a model without one).
    Incompatible { adapter: String, path: String, model_id: String, reason: String },
    /// The file could not be read as an LNLR image or a LoRA state dict.
    Invalid { path: String, reason: String },
}

impl AdapterError {
    pub fn code(&self) -> &'static str {
        match self {
            AdapterError::Incompatible { .. } => "adapter_incompatible",
            AdapterError::Invalid { .. } => "adapter_invalid",
        }
    }
}

impl std::fmt::Display for AdapterError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AdapterError::Incompatible { adapter, path, model_id, reason } => write!(f, "{}: adapter {adapter:?} ({path}) does not fit model {model_id}: {reason}", self.code()),
            AdapterError::Invalid { path, reason } => write!(f, "{}: {path}: {reason}", self.code()),
        }
    }
}
impl std::error::Error for AdapterError {}

/// The adapter error behind an error, when it is one.
pub fn adapter_error(e: &anyhow::Error) -> Option<&AdapterError> {
    e.downcast_ref::<AdapterError>()
}

fn incompatible(adapter: &Adapter, path: &Path, model_id: &str, reason: String) -> anyhow::Error {
    anyhow::Error::new(AdapterError::Incompatible { adapter: adapter.name.clone(), path: path.display().to_string(), model_id: model_id.to_string(), reason })
}

fn invalid(path: &Path, reason: impl Into<String>) -> anyhow::Error {
    anyhow::Error::new(AdapterError::Invalid { path: path.display().to_string(), reason: reason.into() })
}

// ---- what the reference checked ---------------------------------------------------------------

pub use crate::chat::{reference_checked, REF_QUANT_PAYLOAD, REF_SCALED};

fn scratch_note(fmt: WeightFmt, payload: usize) -> String {
    format!("{payload} bytes in {} is over the cartridge's {SCRATCH_MAX}-byte scratch buffer: export-lnlr.py refuses such a bank and the cartridge cannot route it. The engine has no such limit and runs it.", fmt.label())
}

/// The `adapter` block of a result computed under an adapter: which one, at what
/// intensity, whether it fits the cartridge, and whether the reference checked such a run.
pub fn run_json(r: &AdapterRun) -> Value {
    let (checked, note) = reference_checked(r.weight_fmt, r.scale);
    let fits = r.payload_bytes <= SCRATCH_MAX;
    let mut scratch = json!({"limit_bytes": SCRATCH_MAX, "payload_bytes": r.payload_bytes, "fits": fits});
    if !fits {
        scratch["note"] = json!(scratch_note(r.weight_fmt, r.payload_bytes));
    }
    json!({
        "name": r.name,
        "path": r.path,
        "sha256": r.sha256,
        "source": r.source,
        "weight_fmt": r.weight_fmt.label(),
        "rank": r.rank,
        "alpha": r.alpha,
        "targets": r.targets,
        "scale": r.scale,
        "scratch": scratch,
        "reference_checked": checked,
        "reference_note": note,
    })
}

// ---- the loaded adapters ------------------------------------------------------------------------

/// A loaded adapter and the file it came from.
#[derive(Clone)]
pub struct Handle {
    pub adapter: Arc<Adapter>,
    /// Canonical path: the key of the table and of the governor reservation.
    pub path: PathBuf,
    /// `lnlr` or `safetensors`.
    pub source: &'static str,
    pub file_bytes: u64,
    pub sha256: String,
}

/// An adapter as a run uses it: the loaded adapter at a runtime intensity.
#[derive(Clone)]
pub struct Active {
    pub handle: Handle,
    /// `[0, 2]`, 1 by default.
    pub scale: f32,
}

impl Active {
    pub fn adapter(&self) -> &Arc<Adapter> {
        &self.handle.adapter
    }

    pub fn run(&self) -> AdapterRun {
        let a = &self.handle.adapter;
        AdapterRun {
            name: a.name.clone(),
            path: self.handle.path.display().to_string(),
            sha256: self.handle.sha256.clone(),
            source: self.handle.source.to_string(),
            weight_fmt: a.weight_fmt,
            rank: a.rank,
            alpha: a.alpha,
            targets: a.targets().into_iter().map(str::to_string).collect(),
            scale: self.scale,
            payload_bytes: a.payload_bytes(a.weight_fmt),
        }
    }

    pub fn json(&self) -> Value {
        run_json(&self.run())
    }
}

struct Loaded {
    handle: Handle,
    mtime: Option<SystemTime>,
    resident_bytes: u64,
    /// Keyed by the path; dropped when the adapter leaves the table.
    hold: Vec<Reservation>,
}

impl Loaded {
    /// References to the adapter beside the table's own: chat sessions and running ops (a
    /// chat session that has generated holds two, its own and its KV session's). 0 is idle.
    fn users(&self) -> usize {
        Arc::strong_count(&self.handle.adapter) - 1
    }
}

/// The loaded adapters, in load order (the slot order `adapter_route` uses).
#[derive(Default)]
pub struct AdapterTable {
    loaded: Mutex<Vec<Loaded>>,
}

impl AdapterTable {
    pub fn len(&self) -> usize {
        self.loaded.lock().unwrap_or_else(|p| p.into_inner()).len()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

fn canonical(path: &str) -> Result<PathBuf> {
    if path.is_empty() {
        return Err(bad("adapter path is empty"));
    }
    let p = registry::expand_home(path);
    std::fs::canonicalize(&p).map_err(|e| invalid(&p, format!("cannot open the file: {e}")))
}

/// Loads the adapter at `canon` into the table, or finds it there. Returns its index and
/// whether it was already loaded. The table lock is held throughout, so two callers never
/// load one file twice. A file that changed on disk since it was loaded is loaded again.
///
/// The reservation is keyed by the path. Before the file is parsed the dequantized size is
/// not known, so the plan books eight times the file (FP32 payloads and state dicts
/// dequantize to their own size, INT8 to under 4x, Q4_0 to at most 6.4x) plus the file
/// itself as a load buffer; once loaded the entry is corrected to `resident_bytes()`, the
/// buffer is released and the entry is marked resident.
fn load_locked(ctx: &Ctx, table: &mut Vec<Loaded>, canon: &Path) -> Result<(usize, bool)> {
    let meta = std::fs::metadata(canon).map_err(|e| invalid(canon, format!("cannot open the file: {e}")))?;
    if !meta.is_file() {
        return Err(invalid(canon, "not a file"));
    }
    let (mtime, file_bytes) = (meta.modified().ok(), meta.len());
    if let Some(i) = table.iter().position(|l| l.handle.path == canon) {
        if table[i].mtime == mtime && table[i].handle.file_bytes == file_bytes {
            return Ok((i, true));
        }
        // the file changed: the stale entry gives its reservation back first
        table.remove(i);
    }
    let file_name = canon.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let plan = Plan::new(format!("load adapter {file_name}")).keyed(Kind::Adapter, format!("adapter {file_name}"), file_bytes.saturating_mul(8), canon.display().to_string()).item(Kind::Other, format!("{file_name} load buffer"), file_bytes);
    let mut hold = guard::admit(ctx, &plan, &guard::current())?;
    let bytes = std::fs::read(canon).map_err(|e| invalid(canon, format!("cannot read the file: {e}")))?;
    let is_lnlr = bytes.len() >= 4 && &bytes[..4] == b"LNLR";
    let stem = canon.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let parsed = if is_lnlr { Adapter::from_lnlr(&bytes) } else { Adapter::from_safetensors(&bytes, &stem, None, None) };
    let adapter = parsed.map_err(|e| invalid(canon, format!("not an LNLR v1 image and not a LoRA state dict: {e:#}")))?;
    let resident_bytes = adapter.resident_bytes() as u64;
    // the load buffer is gone; the matrices are now really allocated
    hold.truncate(1);
    if let Some(r) = hold.first() {
        r.set_bytes(resident_bytes);
        r.mark_resident();
    }
    let handle = Handle { adapter: Arc::new(adapter), path: canon.to_path_buf(), source: if is_lnlr { "lnlr" } else { "safetensors" }, file_bytes, sha256: hash_bytes(&bytes).sha256 };
    table.push(Loaded { handle, mtime, resident_bytes, hold });
    ctx.jobs.wake();
    Ok((table.len() - 1, false))
}

/// The loaded adapter for a path, loading it when it is not in the table yet.
pub fn resolve(ctx: &Ctx, path: &str) -> Result<Handle> {
    let canon = canonical(path)?;
    let mut table = ctx.adapters.loaded.lock().unwrap_or_else(|p| p.into_inner());
    let (i, _) = load_locked(ctx, &mut table, &canon)?;
    Ok(table[i].handle.clone())
}

/// `adapter_scale` as given: finite and inside the range the cartridge clamps to. An
/// out-of-range value is refused here rather than clamped out of sight.
pub fn parse_scale(scale: Option<f64>) -> Result<f32> {
    match scale {
        None => Ok(1.0),
        Some(s) if s.is_finite() && (0.0..=2.0).contains(&s) => Ok(s as f32),
        Some(s) => Err(bad(format!("adapter_scale must be within 0..=2 (lain_lora_set_scale clamps to that range), got {s}"))),
    }
}

/// The adapter an op argument names, checked against the model it will run on:
/// `adapter_incompatible` when it does not fit (and an adapter this call loaded only to
/// find that out is not kept). `None` when no adapter was asked for; an `adapter_scale`
/// without an adapter is a usage error.
pub fn activate(ctx: &Ctx, adapter: Option<&str>, scale: Option<f64>, model: &Model, model_id: &str) -> Result<Option<Active>> {
    let Some(path) = adapter else {
        return match scale {
            Some(_) => Err(bad("adapter_scale needs an adapter")),
            None => Ok(None),
        };
    };
    let scale = parse_scale(scale)?;
    let canon = canonical(path)?;
    let mut table = ctx.adapters.loaded.lock().unwrap_or_else(|p| p.into_inner());
    let (i, already) = load_locked(ctx, &mut table, &canon)?;
    if let Err(reason) = table[i].handle.adapter.compatible(&model.cfg) {
        let e = incompatible(&table[i].handle.adapter, &canon, model_id, reason);
        if !already {
            table.remove(i);
            ctx.jobs.wake();
        }
        return Err(e);
    }
    Ok(Some(Active { handle: table[i].handle.clone(), scale }))
}

/// As the check in `activate`, for an adapter already in hand and another model.
pub fn check_compatible(active: &Active, model: &Model, model_id: &str) -> Result<()> {
    active.handle.adapter.compatible(&model.cfg).map_err(|reason| incompatible(&active.handle.adapter, &active.handle.path, model_id, reason))
}

// ---- JSON of a loaded adapter ---------------------------------------------------------------

const FMTS: [WeightFmt; 3] = [WeightFmt::Fp32, WeightFmt::Int8, WeightFmt::Q4_0];

fn keywords(a: &Adapter) -> Vec<&str> {
    a.keywords.split(',').map(|k| k.trim_matches(' ')).filter(|k| !k.is_empty()).collect()
}

fn info_json(slot: usize, l: &Loaded) -> Value {
    let a = &l.handle.adapter;
    let payload = |f: WeightFmt| a.payload_bytes(f);
    let as_loaded = payload(a.weight_fmt);
    let mut scratch = json!({
        "limit_bytes": SCRATCH_MAX,
        "payload_bytes": {"fp32": payload(FMTS[0]), "int8": payload(FMTS[1]), "q4_0": payload(FMTS[2])},
        "fits": {"fp32": payload(FMTS[0]) <= SCRATCH_MAX, "int8": payload(FMTS[1]) <= SCRATCH_MAX, "q4_0": payload(FMTS[2]) <= SCRATCH_MAX},
        "as_loaded": {"weight_fmt": a.weight_fmt.label(), "payload_bytes": as_loaded, "fits": as_loaded <= SCRATCH_MAX},
    });
    if as_loaded > SCRATCH_MAX {
        scratch["note"] = json!(scratch_note(a.weight_fmt, as_loaded));
    }
    let (checked, note) = reference_checked(a.weight_fmt, 1.0);
    let info = l.hold.first().and_then(|r| r.info());
    json!({
        "slot": slot,
        "path": l.handle.path.display().to_string(),
        "name": a.name,
        "source": l.handle.source,
        "weight_fmt": a.weight_fmt.label(),
        "sha256": l.handle.sha256,
        "file_bytes": l.handle.file_bytes,
        "resident_bytes": l.resident_bytes,
        "users": l.users(),
        "domain_tag": a.domain_tag,
        "keywords": keywords(a),
        "aff_min": a.aff_min,
        "aff_max": a.aff_max,
        "wired_min": a.wired_min,
        "n_layers": a.n_layers,
        "dim": a.dim,
        "kv_dim": a.kv_dim,
        "hidden_dim": a.hidden_dim,
        "rank": a.rank,
        "alpha": a.alpha,
        "gain": a.gain(),
        "targets": a.targets(),
        "scratch": scratch,
        "reference_checked": checked,
        "reference_note": note,
        "reservation": info.map(|i| json!({"kind": i.kind, "key": i.key, "bytes": i.bytes, "resident": i.resident, "holders": i.holders})),
    })
}

fn compat_json(a: &Adapter, cfg: &ModelConfig, model_id: &str) -> Value {
    match a.compatible(cfg) {
        Ok(()) => json!({"model_id": model_id, "ok": true}),
        Err(reason) => json!({"model_id": model_id, "ok": false, "reason": reason}),
    }
}

/// The geometry an adapter is checked against, from the model's `config.json` alone: the
/// adapter ops that only ask "does it fit" do not load the model's weights.
fn model_cfg(ctx: &Ctx, reference: &str) -> Result<(registry::Entry, ModelConfig)> {
    let entry = ctx.resolve(reference)?;
    let cfg = entry.cfg.clone().ok_or_else(|| bad(format!("model {} has no readable config.json to check an adapter against", entry.id)))?;
    Ok((entry, cfg))
}

fn path_prop(what: &str) -> Value {
    json!({"type": "string", "description": what})
}

fn model_prop(what: &str) -> Value {
    json!({"type": "string", "description": format!("A model ID from `models`, or a model directory: {what}")})
}

// ---- adapter_load ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct LoadArgs {
    path: String,
    #[serde(default)]
    model: Option<String>,
}

pub fn adapter_load_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "path": path_prop("The adapter file: an LNLR v1 image (FP32, INT8 or Q4_0 payload) or a safetensors LoRA state dict with `alpha` in its metadata. The path is the adapter's key: loading it again returns the loaded one."),
            "model": model_prop("check that the adapter fits it (read from its config.json; the model is not loaded). One that does not is refused with `adapter_incompatible` and is not kept.")
        },
        "required": ["path"],
        "additionalProperties": false
    })
}

/// `adapter_load`: read an adapter file, reserve it with the governor, keep it loaded.
pub fn adapter_load(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: LoadArgs = args(a)?;
    let canon = canonical(&a.path)?;
    // the model first: an unknown model leaves no adapter behind
    let model = match &a.model {
        Some(m) => Some(model_cfg(ctx, m)?),
        None => None,
    };
    let mut table = ctx.adapters.loaded.lock().unwrap_or_else(|p| p.into_inner());
    let (i, already) = load_locked(ctx, &mut table, &canon)?;
    let mut out = json!({"already_loaded": already});
    if let Some((entry, cfg)) = &model {
        let adapter = table[i].handle.adapter.clone();
        if let Err(reason) = adapter.compatible(cfg) {
            if !already {
                table.remove(i);
                ctx.jobs.wake();
            }
            return Err(incompatible(&adapter, &canon, &entry.id, reason));
        }
        out["compatible"] = compat_json(&adapter, cfg, &entry.id);
        drop(adapter);
    }
    out["adapter"] = info_json(i, &table[i]);
    out["loaded"] = json!(table.len());
    drop(table);
    let entries: Vec<&registry::Entry> = model.iter().map(|(e, _)| e).collect();
    Ok(ctx.finish("adapter_load", out, &entries))
}

// ---- adapters ---------------------------------------------------------------------------------

#[derive(Debug, Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct ListArgs {
    #[serde(default)]
    model: Option<String>,
}

pub fn adapters_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "model": model_prop("each adapter then says whether it fits it (`compatible {ok, reason?}`).")
        },
        "additionalProperties": false
    })
}

/// `adapters`: the loaded adapters, in load order.
pub fn adapters(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: ListArgs = args(a)?;
    let model = match &a.model {
        Some(m) => Some(model_cfg(ctx, m)?),
        None => None,
    };
    let table = ctx.adapters.loaded.lock().unwrap_or_else(|p| p.into_inner());
    let rows: Vec<Value> = table
        .iter()
        .enumerate()
        .map(|(i, l)| {
            let mut v = info_json(i, l);
            if let Some((entry, cfg)) = &model {
                v["compatible"] = compat_json(&l.handle.adapter, cfg, &entry.id);
            }
            v
        })
        .collect();
    let resident: u64 = table.iter().map(|l| l.resident_bytes).sum();
    drop(table);
    let entries: Vec<&registry::Entry> = model.iter().map(|(e, _)| e).collect();
    Ok(ctx.finish("adapters", json!({"count": rows.len(), "resident_bytes": resident, "scratch_limit_bytes": SCRATCH_MAX, "adapters": rows}), &entries))
}

// ---- adapter_unload ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct UnloadArgs {
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    all: bool,
}

pub fn adapter_unload_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "path": path_prop("The adapter file to drop, as given to adapter_load. Give this or `all`."),
            "all": {"type": "boolean", "default": false, "description": "Drop every adapter nobody is using."}
        },
        "additionalProperties": false
    })
}

/// `adapter_unload`: drop loaded adapters nobody holds; their reservations leave the books
/// with them. An adapter a chat session or a running op still uses stays and is reported
/// under `in_use`.
pub fn adapter_unload(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: UnloadArgs = args(a)?;
    let target: Option<PathBuf> = match (&a.path, a.all) {
        (Some(p), false) if !p.is_empty() => {
            // a file deleted since it was loaded has no canonical path any more
            let given = registry::expand_home(p);
            Some(std::fs::canonicalize(&given).unwrap_or(given))
        }
        (None, true) => None,
        _ => return Err(bad("give exactly one of `path` and `all: true`")),
    };
    let mut table = ctx.adapters.loaded.lock().unwrap_or_else(|p| p.into_inner());
    let (mut gone, mut kept) = (Vec::new(), Vec::new());
    let mut i = 0;
    while i < table.len() {
        if target.as_ref().map(|t| *t != table[i].handle.path).unwrap_or(false) {
            i += 1;
            continue;
        }
        let users = table[i].users();
        if users == 0 {
            let l = table.remove(i);
            gone.push(json!({"path": l.handle.path.display().to_string(), "name": l.handle.adapter.name, "resident_bytes": l.resident_bytes}));
        } else {
            kept.push(json!({"path": table[i].handle.path.display().to_string(), "name": table[i].handle.adapter.name, "users": users}));
            i += 1;
        }
    }
    let left = table.len();
    drop(table);
    ctx.jobs.wake();
    let mut out = json!({"unloaded": gone, "in_use": kept, "freed_bytes": gone.iter().filter_map(|g| g["resident_bytes"].as_u64()).sum::<u64>(), "loaded": left});
    if let Some(t) = target {
        if gone.is_empty() && kept.is_empty() {
            out["not_loaded"] = json!([t.display().to_string()]);
        }
    }
    Ok(ctx.finish("adapter_unload", out, &[]))
}

// ---- adapter_route ----------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct OodCentroidSpec {
    /// Bank name or ID this unit centroid guards.
    bank: String,
    /// Unit (or unnormalized) centroid vector `[d_model]`.
    centroid: Vec<f32>,
    /// Minimum cosine similarity `cos(activation, centroid)` required to fire this bank.
    threshold: f64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct OodGateSpec {
    /// Captured `resid_post` activation vector `[d_model]` for the current turn.
    activation: Vec<f32>,
    /// Per-bank hypersphere centroids and lower-quantile cosine thresholds (Law 18 OOD gate).
    centroids: Vec<OodCentroidSpec>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RouteArgs {
    prompt: String,
    #[serde(default)]
    affinity: Option<i64>,
    #[serde(default)]
    wired_sync: Option<i64>,
    #[serde(default)]
    session_id: Option<String>,
    #[serde(default)]
    registry: Option<String>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    ood_gate: Option<OodGateSpec>,
}

pub fn adapter_route_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "prompt": {"type": "string", "description": "The user turn the cartridge would route on."},
            "affinity": {"type": "integer", "description": "Bond affinity, -100..=100 in the game (default: the chat session's, else 0)."},
            "wired_sync": {"type": "integer", "description": "Wired sync, 0..=100 in the game (default: the chat session's, else 0)."},
            "session_id": {"type": "string", "description": "A chat session whose bond state supplies `affinity` and `wired_sync` when they are left out. The session is only read."},
            "registry": path_prop("A lora_registry.json (the training repo's bank list): route over its banks instead of the loaded adapters."),
            "model": model_prop("a loaded adapter that does not fit it is not eligible, as lain_lora_bank_compatible. Ignored with `registry` (its banks carry no geometry)."),
            "ood_gate": {
                "type": "object",
                "description": "Optional Law 18 OOD hypersphere cosine gate (`{activation: [f32], centroids: [{bank, centroid, threshold}]}`). Refuses to mount the routed bank (falling back to quiet base model) when `cos(activation, centroid) < threshold`."
            }
        },
        "required": ["prompt"],
        "additionalProperties": false
    })
}

/// `adapter_route`: which bank the cartridge's AUTO mode would pick for a turn
/// (`lora::route`), with every bank's score spelled out. Nothing is attached.
pub fn adapter_route(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: RouteArgs = args(a)?;
    let bond = match &a.session_id {
        Some(id) => {
            let session = ctx.chats.get(id)?;
            let s = session.lock().unwrap_or_else(|p| p.into_inner());
            Some((s.conv.memory.affinity as i64, s.conv.memory.wired_sync as i64))
        }
        None => None,
    };
    // the rule is integer arithmetic on whatever it is given (the game's bond state is
    // -100..=100 and 0..=100; `lain_lora_score` itself takes any int)
    let int = |v: i64, what: &str| i32::try_from(v).map_err(|_| bad(format!("{what} {v} does not fit a 32-bit integer")));
    let affinity = int(a.affinity.or(bond.map(|b| b.0)).unwrap_or(0), "affinity")?;
    let wired_sync = int(a.wired_sync.or(bond.map(|b| b.1)).unwrap_or(0), "wired_sync")?;
    let model = match (&a.model, &a.registry) {
        (Some(m), None) => Some(model_cfg(ctx, m)?),
        _ => None,
    };
    // (identity of a bank, what the rule reads of it)
    let (source, ids, banks): (&str, Vec<Value>, Vec<lora::RouteBank>) = match &a.registry {
        Some(path) => {
            let p = registry::expand_home(path);
            let reg = lora::Registry::load(&p).map_err(|e| bad(format!("registry: {e:#}")))?;
            ("registry", reg.banks.iter().map(|b| json!({"id": b.id, "name": b.name, "slot": b.slot, "filename": b.filename})).collect(), reg.route_banks())
        }
        None => {
            let table = ctx.adapters.loaded.lock().unwrap_or_else(|p| p.into_inner());
            let ids = table.iter().map(|l| json!({"name": l.handle.adapter.name, "path": l.handle.path.display().to_string()})).collect();
            ("loaded", ids, table.iter().map(|l| l.handle.adapter.route_bank(model.as_ref().map(|(_, cfg)| cfg))).collect())
        }
    };
    let routed = lora::route(&banks, &a.prompt, affinity, wired_sync);
    let rows: Vec<Value> = banks
        .iter()
        .zip(&ids)
        .enumerate()
        .map(|(i, (b, id))| {
            let hits: Vec<&str> = b.keywords.split(',').map(|k| k.trim_matches(' ')).filter(|k| !k.is_empty() && lora::keyword_hit(&a.prompt, k)).collect();
            let mut v = id.clone();
            v["index"] = json!(i);
            v["eligible"] = json!(b.eligible);
            v["score"] = json!(lora::score(&b.keywords, b.aff_min, b.aff_max, b.wired_min, &a.prompt, affinity, wired_sync));
            v["keyword_hits"] = json!(hits);
            v["bond_gate"] = json!(b.aff_min <= affinity && affinity <= b.aff_max);
            v["wired_gate"] = json!(wired_sync >= b.wired_min);
            v["aff_min"] = json!(b.aff_min);
            v["aff_max"] = json!(b.aff_max);
            v["wired_min"] = json!(b.wired_min);
            v
        })
        .collect();
    let mut picked = routed.map(|r| {
        let mut v = ids[r.index].clone();
        v["index"] = json!(r.index);
        v["score"] = json!(r.score);
        v
    });
    let mut ood_gate_result: Option<Value> = None;
    if let Some(gate) = a.ood_gate {
        if gate.activation.is_empty() || gate.activation.iter().any(|x| !x.is_finite()) {
            return Err(bad("adapter_route: ood_gate.activation must be non-empty finite floats"));
        }
        if let Some(ref p) = picked {
            let p_name = p.get("name").and_then(|v| v.as_str()).unwrap_or_default();
            let p_id = p.get("id").and_then(|v| v.as_str()).unwrap_or_default();
            if let Some(cent) = gate
                .centroids
                .iter()
                .find(|c| c.bank == p_name || (!p_id.is_empty() && c.bank == p_id))
            {
                if cent.centroid.len() != gate.activation.len() {
                    return Err(bad(format!(
                        "adapter_route: ood_gate centroid dim {} != activation dim {}",
                        cent.centroid.len(),
                        gate.activation.len()
                    )));
                }
                let cos = crate::steer::controls::cosine_similarity(&gate.activation, &cent.centroid);
                let passed = cos >= cent.threshold;
                ood_gate_result = Some(json!({
                    "bank": cent.bank,
                    "cosine": cos,
                    "threshold": cent.threshold,
                    "margin": cos - cent.threshold,
                    "passed": passed,
                    "quiet_host_forced": !passed,
                }));
                if !passed {
                    picked = None;
                }
            } else {
                ood_gate_result = Some(json!({
                    "bank": p_name,
                    "passed": true,
                    "quiet_host_forced": false,
                    "note": "no centroid registered for routed bank",
                }));
            }
        } else {
            ood_gate_result = Some(json!({
                "passed": false,
                "quiet_host_forced": false,
                "note": "no bank passed keyword/bond routing",
            }));
        }
    }
    let out = json!({
        "prompt": a.prompt,
        "affinity": affinity,
        "wired_sync": wired_sync,
        "source": source,
        "banks": rows,
        "routed": picked,
        "base_model": picked.is_none(),
        "ood_gate": ood_gate_result,
        "rule": "lain_lora_route_turn, AUTO mode: +10 per keyword found in the prompt, +6 when aff_min <= affinity <= aff_max, +5 when wired_sync >= wired_min; optional Law 18 OOD hypersphere cosine gate forces quiet base model when cos(activation, centroid) < threshold.",
    });
    let entries: Vec<&registry::Entry> = model.iter().map(|(e, _)| e).collect();
    Ok(ctx.finish("adapter_route", out, &entries))
}

// ---- generation under an adapter --------------------------------------------------------------

/// One side of a lockstep generation, with the adapter it runs under.
pub struct AdaptedSide {
    pub model: Arc<Model>,
    pub quant: QuantMode,
    pub top_k: Option<usize>,
    pub adapter: Option<Active>,
}

/// `gen::run` with an adapter per side. `gen::Side` has no adapter, so the loop is repeated
/// here step for step (same priming, same sampling order, same events): a side without an
/// adapter, or with one at intensity 0, produces exactly what `gen::run` produces, and a
/// test holds the two together. Every session is built, and every adapter attached, before
/// the first event, so an adapter that does not fit stops the call before anything runs.
pub fn run_lockstep(sides: &[AdaptedSide], prompt: &[u32], params: &GenParams, cancel: &AtomicBool, mut emit: impl FnMut(GenEvent)) -> Result<()> {
    struct Live {
        session: Session,
        rng: Rng,
        sampler: Sampler,
        n: usize,
        seconds: f64,
        done: bool,
    }
    let mut sessions: Vec<Session> = Vec::with_capacity(sides.len());
    for side in sides {
        let mut session = Session::new(side.model.clone(), side.quant);
        if let Some(k) = side.top_k {
            session.set_top_k(k);
        }
        if let Some(a) = &side.adapter {
            session.set_adapter(Some(a.handle.adapter.clone())).map_err(|reason| incompatible(&a.handle.adapter, &a.handle.path, &side.model.id, reason))?;
            session.set_adapter_scale(a.scale);
        }
        sessions.push(session);
    }
    let mut live: Vec<Live> = Vec::with_capacity(sides.len());
    for (i, (side, mut session)) in sides.iter().zip(sessions).enumerate() {
        let cap = side.model.capacity();
        let dropped = prompt.len().saturating_sub(cap - 1);
        let t0 = Instant::now();
        for &t in &prompt[dropped..] {
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            session.step(t);
        }
        emit(GenEvent::Primed { side: i, prompt_tokens: prompt.len() - dropped, dropped, seconds: t0.elapsed().as_secs_f64() });
        live.push(Live { session, rng: Rng::new(params.seed), sampler: Sampler::default(), n: 0, seconds: 0.0, done: prompt.is_empty() });
    }
    for (i, l) in live.iter().enumerate() {
        if l.done {
            emit(GenEvent::Done { side: i, reason: StopReason::Cancelled, tokens: 0, gen_seconds: 0.0 });
        }
    }
    while live.iter().any(|l| !l.done) {
        for (i, l) in live.iter_mut().enumerate() {
            if l.done {
                continue;
            }
            let finish = |l: &mut Live, reason, emit: &mut dyn FnMut(GenEvent)| {
                l.done = true;
                emit(GenEvent::Done { side: i, reason, tokens: l.n, gen_seconds: l.seconds });
            };
            if cancel.load(Ordering::Relaxed) {
                finish(l, StopReason::Cancelled, &mut emit);
                continue;
            }
            if l.n >= params.max_tokens {
                finish(l, StopReason::MaxTokens, &mut emit);
                continue;
            }
            let t0 = Instant::now();
            let id = l.sampler.sample(l.session.logits(), params.sample, &mut l.rng);
            let stat = l.sampler.stat(l.session.logits(), id);
            let stop = params.stop.contains(&id);
            let full = l.session.remaining() == 0;
            if !stop && !full {
                l.session.step(id);
            }
            l.seconds += t0.elapsed().as_secs_f64();
            l.n += 1;
            emit(GenEvent::Token { side: i, index: l.n - 1, stat, gen_seconds: l.seconds });
            if stop {
                finish(l, StopReason::StopToken, &mut emit);
            } else if full {
                finish(l, StopReason::ContextFull, &mut emit);
            }
        }
    }
    Ok(())
}

// ---- the `adapter` / `adapter_scale` arguments ------------------------------------------------

/// `adapter` on an op that runs one model.
pub fn adapter_prop() -> Value {
    json!({"type": "string", "description": "Run under a Cart-LoRA adapter: the path of an LNLR image or a LoRA state dict (see adapter_load). One that is not loaded yet is loaded and stays loaded. The result then carries `adapter` {name, weight_fmt, scale, scratch, reference_checked, reference_note}; an adapter that does not fit the model is refused with `adapter_incompatible`."})
}

/// `adapter` where "no adapter" can be said: on a side, to opt out of the call's adapter.
pub fn adapter_prop_nullable(what: &str) -> Value {
    json!({"type": ["string", "null"], "description": what})
}

pub fn adapter_scale_prop() -> Value {
    json!({"type": "number", "minimum": 0, "maximum": 2, "default": 1, "description": "Runtime intensity of the adapter (lain_lora_set_scale): 0..=2, default 1; 0 is the base model. Needs `adapter`. A run at another intensity than 1 or 0 says `reference_checked: false`."})
}

/// Tells an absent `adapter` (inherit) from an explicit `null` (none) on a side.
pub fn de_side_adapter<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Option<Option<String>>, D::Error> {
    Option::<String>::deserialize(d).map(Some)
}

/// The adapter and intensity one side runs under: its own `adapter` when it gives one
/// (`null`: none), else the call's; its own `adapter_scale`, else the call's.
pub fn side_choice<'a>(call: (Option<&'a str>, Option<f64>), side: (&'a Option<Option<String>>, Option<f64>)) -> Result<(Option<&'a str>, Option<f64>)> {
    let path = match side.0 {
        Some(own) => own.as_deref(),
        None => call.0,
    };
    match (path, side.1) {
        (None, Some(_)) => Err(bad("adapter_scale on a side needs an adapter on that side")),
        (None, None) => Ok((None, None)),
        (Some(p), own) => Ok((Some(p), own.or(call.1))),
    }
}
