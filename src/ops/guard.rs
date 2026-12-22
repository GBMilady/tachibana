//! The memory governor in front of the ops layer: every model load, session open and job
//! start goes through `resources::Governor::admit` (check and reserve in one call), and the
//! policy overrides of `docs/resources-policy.md` are mapped onto `resources::Overrides`.
//!
//! The overrides in force for the op running on a thread live in a thread-local frame that
//! `run_op` pushes, so `Ctx::load` and `Ctx::hold_sessions` need no extra argument. A thread
//! spawned by an op does not inherit the frame: ops load and reserve on the op thread before
//! fanning out, or re-enter the frame in the worker with `guard::enter`.
//!
//! and the ops `resources`, `resources_policy`, `resources_preflight`, `models_loaded`,
//! `model_unload`.
//!
//! # On the event stream
//!
//! The topic `resources` (`bus::TOPIC_RESOURCES`) carries two kinds:
//!
//! - `changed {reserved_bytes, available_bytes, effective_policy, effective_scope}` when
//!   the bytes on the books, or the policy that applies to a call without an override of
//!   its own, are no longer what was said last (`resources::Governor::watch`; the
//!   available number is the governor's last sample, never a new one). A policy set for
//!   one session scope adds `session: {label, policy}`, or `chat_session`: the books did
//!   not change, what that scope may do did. A front end re-reads `resources` on it.
//! - `warning {message, assessment}` when a plan went ahead under `warn` although it did
//!   not fit, or could not be checked. The result of the op still carries
//!   `resource_warning`, and the warning sink (stderr, or the TUI's) still gets the text.
//!
//! # Where an op may write
//!
//! An output directory is never the models root itself, and a file an op is told to write
//! is never one directly in it: the root's own files (`manifest.json`, `models/`,
//! `tokenizers/`) are the models'. [`OUTPUTS`] names every argument of every op that says
//! where the op writes, and [`check_outputs`] refuses such a call before the op runs
//! (`ops::run_def` calls it for every op). A directory below the root is fine:
//! `<root>/reports` and `<root>/flags` are the default places of the user's own front end.

use super::{args, bad, Ctx, JobCtl, OpDef, OpKind};
use crate::bus::{self, Bus};
use crate::resources::{self, Assessment, Kind, Overrides, Plan, Policy, Reservation, SessionScope, Verdict, OVERRIDE_FIELD};
use anyhow::Result;
use serde::Deserialize;
use serde_json::{json, Value};
use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

// ---- the refusal as an error ---------------------------------------------------------------

/// The governor refused a plan under policy `enforce` (CLI exit code 3; over MCP a tool error
/// whose structured content is `refusal_json`).
#[derive(Debug)]
pub struct ResourceRefused(pub Box<Assessment>);

impl std::fmt::Display for ResourceRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0.message)
    }
}
impl std::error::Error for ResourceRefused {}

pub fn refused(a: Assessment) -> anyhow::Error {
    anyhow::Error::new(ResourceRefused(Box::new(a)))
}

/// The assessment behind an error, when the error is a governor refusal.
pub fn refusal(e: &anyhow::Error) -> Option<&Assessment> {
    e.downcast_ref::<ResourceRefused>().map(|r| &*r.0)
}

/// `{error: "resource_refused", message, assessment}`: the numbers and the ways to override.
pub fn refusal_json(a: &Assessment) -> Value {
    json!({"error": "resource_refused", "message": a.message, "assessment": a})
}

/// Extracts a structured [`crate::providers::CapabilityError`] from an `anyhow::Error`, if present.
pub fn capability_error(e: &anyhow::Error) -> Option<&crate::providers::CapabilityError> {
    e.downcast_ref::<crate::providers::CapabilityError>()
}

/// `{error: "capability_unsupported", message, provider, model_id, required_capability, advertised_capabilities, hint}`.
pub fn capability_unsupported_json(err: &crate::providers::CapabilityError) -> Value {
    err.to_json()
}

// ---- the overrides in force on this thread ---------------------------------------------------

struct Frame {
    overrides: Overrides,
    /// The job this op runs in already holds reservations for its sessions and workers.
    prepaid: bool,
    warnings: Vec<Value>,
}

thread_local! {
    static FRAMES: RefCell<Vec<Frame>> = const { RefCell::new(Vec::new()) };
}

/// Pops its frame when dropped.
pub struct FrameGuard {
    _private: (),
}

impl Drop for FrameGuard {
    fn drop(&mut self) {
        FRAMES.with(|f| {
            let mut f = f.borrow_mut();
            if let Some(top) = f.pop() {
                // warnings raised under a nested frame belong to the enclosing op's result
                if let Some(parent) = f.last_mut() {
                    parent.warnings.extend(top.warnings);
                }
            }
        });
    }
}

/// Makes `overrides` the ones in force on this thread until the guard is dropped.
pub fn enter(overrides: Overrides, prepaid: bool) -> FrameGuard {
    FRAMES.with(|f| f.borrow_mut().push(Frame { overrides, prepaid, warnings: Vec::new() }));
    FrameGuard { _private: () }
}

/// The overrides in force on this thread (none outside an op).
pub fn current() -> Overrides {
    FRAMES.with(|f| f.borrow().last().map(|x| x.overrides.clone()).unwrap_or_default())
}

pub fn prepaid() -> bool {
    FRAMES.with(|f| f.borrow().last().map(|x| x.prepaid).unwrap_or(false))
}

/// As `enter`, with the session scope replaced when `scope` has a policy set (a chat
/// session's own scope wins over the connection's).
pub fn enter_session(scope: &SessionScope) -> FrameGuard {
    let mut ov = current();
    if scope.policy().is_some() {
        ov.session = Some(scope.clone());
    }
    enter(ov, prepaid())
}

type WarningSink = Arc<dyn Fn(&str) + Send + Sync>;

static WARNING_SINK: RwLock<Option<WarningSink>> = RwLock::new(None);

/// Where the text of a `warn` verdict is written. The default (`None`) is one line on
/// stderr, `[mem-guard] <message>`. A front end that owns the terminal (the TUI) sets a
/// sink of its own and shows the message itself; the sink is given the message without the
/// prefix. Process-wide. The warning is attached to the op's result either way.
pub fn set_warning_sink(sink: Option<Box<dyn Fn(&str) + Send + Sync>>) {
    *WARNING_SINK.write().unwrap_or_else(|p| p.into_inner()) = sink.map(Arc::from);
}

fn to_sink(message: &str) {
    // cloned out of the lock: a sink may itself raise a warning, or replace the sink
    let sink = WARNING_SINK.read().unwrap_or_else(|p| p.into_inner()).clone();
    match sink {
        Some(sink) => sink(message),
        None => eprintln!("[mem-guard] {message}"),
    }
}

/// Writes the text of a `warn` verdict to the warning sink (`set_warning_sink`) and, inside
/// a call through the bus, publishes it as `warning {message, assessment: null}` on the
/// topic `resources`. A caller that has the assessment uses `note_warning` or `warn_on`.
pub fn emit_warning(message: &str) {
    to_sink(message);
    if let Some(bus) = bus::current() {
        bus.publish(bus::TOPIC_RESOURCES, "warning", json!({"message": message, "assessment": null}));
    }
}

/// A `warn` verdict, to the warning sink and as `warning {message, assessment}` on the
/// topic `resources` of `bus`: for a thread that is in no call (a job being admitted)
/// and has the bus in hand. No lock of the governor may be held: a subscriber may ask for
/// `resources` the moment it reads the event.
pub fn warn_on(bus: &Arc<Bus>, a: &Assessment) {
    to_sink(&a.message);
    bus.publish(bus::TOPIC_RESOURCES, "warning", json!({"message": a.message, "assessment": a}));
}

/// Records a `warn` verdict for the result of the op running on this thread, writes it to
/// the warning sink and, inside a call through the bus, publishes it as `warning {message,
/// assessment}` on the topic `resources` (once: not also through `emit_warning`).
pub fn note_warning(a: &Assessment) {
    match bus::current() {
        Some(bus) => warn_on(&bus, a),
        None => to_sink(&a.message),
    }
    if let Ok(v) = serde_json::to_value(a) {
        FRAMES.with(|f| {
            if let Some(top) = f.borrow_mut().last_mut() {
                top.warnings.push(v);
            }
        });
    }
}

/// Adds warnings collected on a worker thread to the op running on this one.
pub fn add_warnings(warnings: Vec<Value>) {
    FRAMES.with(|f| {
        if let Some(top) = f.borrow_mut().last_mut() {
            top.warnings.extend(warnings);
        }
    });
}

pub fn take_warnings() -> Vec<Value> {
    FRAMES.with(|f| f.borrow_mut().last_mut().map(|x| std::mem::take(&mut x.warnings)).unwrap_or_default())
}

/// Adds `resource_warning` (the first warning) and, when there are several,
/// `resource_warnings` to a result object.
pub fn attach_warnings(result: &mut Value, warnings: Vec<Value>) {
    if warnings.is_empty() {
        return;
    }
    if let Some(o) = result.as_object_mut() {
        o.insert("resource_warning".into(), warnings[0].clone());
        if warnings.len() > 1 {
            o.insert("resource_warnings".into(), Value::Array(warnings));
        }
    }
}

// ---- the mem_guard argument ------------------------------------------------------------------

pub fn mem_guard_schema() -> Value {
    json!({"type": "string", "enum": ["enforce", "warn", "off"], "description": "Memory-guard policy for this call only (for a job: for everything the job starts). Overrides the session, process and environment policy in either direction. See the `resources` op."})
}

pub fn parse_policy(v: &Value) -> Result<Option<Policy>> {
    match v {
        Value::Null => Ok(None),
        Value::String(s) => Policy::parse(s).map(Some).ok_or_else(|| bad(format!("{OVERRIDE_FIELD} must be \"enforce\", \"warn\" or \"off\", got {s:?}"))),
        other => Err(bad(format!("{OVERRIDE_FIELD} must be a string (\"enforce\", \"warn\" or \"off\"), got {other}"))),
    }
}

/// Removes `mem_guard` from an argument object and parses it.
pub fn take_mem_guard(arguments: &mut Value) -> Result<Option<Policy>> {
    match arguments.as_object_mut().and_then(|o| o.remove(OVERRIDE_FIELD)) {
        Some(v) => parse_policy(&v),
        None => Ok(None),
    }
}

/// An op's argument schema with the common `mem_guard` property added. `tools/list` and the
/// CLI's flag mapping both use this, so every op takes the invocation override.
pub fn op_schema(op: &OpDef) -> Value {
    let mut schema = (op.schema)();
    if !schema.is_object() {
        schema = json!({"type": "object"});
    }
    if let Some(o) = schema.as_object_mut() {
        let props = o.entry("properties").or_insert_with(|| json!({}));
        if let Some(p) = props.as_object_mut() {
            p.entry(OVERRIDE_FIELD).or_insert_with(mem_guard_schema);
        }
    }
    schema
}

/// The overrides for one run of `op`: `mem_guard` is the invocation override of a sync op and
/// the job override of a job op; the session scope is the control's, else the context's.
pub fn overrides_for(ctx: &Ctx, op: &OpDef, ctl: &JobCtl, mem_guard: Option<Policy>) -> Overrides {
    // from the first op on, a change of the books is said on the context's event stream
    attach(ctx);
    let mut ov = ctl.overrides();
    if ov.session.is_none() {
        ov.session = Some(ctx.session.clone());
    }
    match op.kind {
        OpKind::Job => {
            if mem_guard.is_some() {
                ov.job = mem_guard;
            }
        }
        OpKind::Sync => ov.invocation = mem_guard,
    }
    ov
}

// ---- the books on the event stream ---------------------------------------------------------------

/// Makes the governor of `ctx` say on the context's event stream when its books change:
/// `changed` on the topic `resources` (the module doc has the shape). Done once per
/// context, from the first op it runs or job it plans, so that a context nobody calls
/// publishes nothing; what the books are at that moment is the starting point, not an
/// event. A governor that several contexts share tells each of them.
pub fn attach(ctx: &Ctx) {
    let key = Arc::as_ptr(&ctx.bus) as usize;
    if ctx.governor.watched(key) {
        return;
    }
    let bus = Arc::downgrade(&ctx.bus);
    ctx.governor.watch(key, move |books| match bus.upgrade() {
        Some(bus) => {
            bus.publish(bus::TOPIC_RESOURCES, "changed", json!(books));
            true
        }
        // the context is gone: stop telling it
        None => false,
    });
}

// ---- where an op may write -----------------------------------------------------------------------

/// What an output argument names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Writes {
    /// A directory the op writes files into (or makes a directory of its own in).
    Dir,
    /// One file the op writes.
    File,
}

/// One argument of one op that says where the op writes. `argument` is the argument's name,
/// or its place inside an object argument (`spec.ledger`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Output {
    pub op: &'static str,
    pub argument: &'static str,
    pub writes: Writes,
}

const fn dir(op: &'static str, argument: &'static str) -> Output {
    Output { op, argument, writes: Writes::Dir }
}

const fn file(op: &'static str, argument: &'static str) -> Output {
    Output { op, argument, writes: Writes::File }
}

/// Every argument of every op that names a directory the op writes into or a file it
/// writes. An op that gains such an argument gains a row here: a test walks every schema
/// of the registry for argument names that look like a place and fails on one that is
/// neither here nor on its own list of arguments that are only read.
pub const OUTPUTS: &[Output] = &[
    dir("eval", "out_dir"),
    dir("bench", "out_dir"),
    dir("suite", "out_dir"),
    dir("precision_matrix", "out_dir"),
    dir("precision_whatif", "out_dir"),
    dir("precision_kv", "out_dir"),
    dir("precision_report", "out_dir"),
    dir("prompt_matrix", "out_dir"),
    dir("bulk_run", "out_dir"),
    dir("distill_dump", "out_dir"),
    dir("model_diff", "out_dir"),
    file("watch", "spec.ledger"),
    dir("watch", "spec.artifacts_dir"),
    dir("scenario", "out_dir"),
    dir("recall", "out_dir"),
    dir("gates", "out_dir"),
    dir("budget", "out_dir"),
    file("chat_save", "path"),
    dir("rl_rollout", "out_dir"),
    dir("corpus_stage", "out_dir"),
    dir("trace_patch", "out_dir"),
    dir("neuron_find", "out_dir"),
    dir("neuron_edit", "out_dir"),
    file("steer_fit", "out_path"),
    dir("steer_sweep", "out_dir"),
    dir("moe_router", "out_dir"),
    dir("latent_capture", "out_dir"),
    file("latent_direction", "spec.write_vector"),
    dir("chat_flag", "ledger"),
    dir("flag_generation", "ledger"),
    dir("flag_arena", "ledger"),
    dir("flags_export", "out_dir"),
    file("settings_write", "path"),
    dir("run_flag", "ledger"),
    file("form_save", "path"),
    dir("steer_controls", "out_dir"),
    dir("flight_recorder", "out_dir"),
    file("weight_merge", "out_path"),
    dir("bookmark_manage", "store"),
    file("bookmark_manage", "out_path"),
    dir("eval_receipt", "store"),
    file("eval_receipt", "out_path"),
    dir("causal_sweep", "store"),
    dir("evidence_bundle", "out_dir"),
    dir("evidence_bundle", "store"),
];

/// Why `path` may not be written by an op on a context whose models root is `root`, if it
/// may not: a directory that is the root itself, or a file directly in it (or the root's
/// own path). `None`: the place is the caller's to choose. Paths are compared as
/// `settings::same_file` compares them, so another spelling, a link or another letter case
/// of the root is still the root.
pub fn in_models_root(root: &Path, path: &Path, writes: Writes) -> Option<String> {
    let own = "the models' own files are there (manifest.json, models/, tokenizers/), and nothing else is written among them. Use a directory of its own";
    let same = crate::settings::same_file;
    if same(path, root) {
        return Some(format!("{} is the models root itself: {own}, for example {}", path.display(), root.join(if writes == Writes::Dir { "reports" } else { "files" }).display()));
    }
    if writes == Writes::File {
        // the directory the file would be written in, as given (`same_file` resolves it)
        let parent = match path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
            _ => PathBuf::from("."),
        };
        if same(&parent, root) {
            let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            return Some(format!("{} would be a file in the models root itself: {own}, for example {}", path.display(), root.join("files").join(name).display()));
        }
    }
    None
}

/// The one rule about where an op writes: refuses, as a usage error, a call whose output
/// directory is the models root itself or whose output file would lie directly in it.
/// The message says to use a directory of its own. Only the arguments [`OUTPUTS`] lists
/// for `op` are looked at, and only when they are text: anything else about them is the
/// op's own to refuse. `ops::run_def` calls this for every op before the op runs.
pub fn check_outputs(ctx: &Ctx, op: &OpDef, arguments: &Value) -> Result<()> {
    for out in OUTPUTS.iter().filter(|o| o.op == op.name) {
        let mut at = Some(arguments);
        for part in out.argument.split('.') {
            at = at.and_then(|v| v.get(part));
        }
        let Some(text) = at.and_then(|v| v.as_str()).map(str::trim).filter(|t| !t.is_empty()) else { continue };
        check_output(ctx, op.name, out.argument, &crate::registry::expand_home(text), out.writes)?;
    }
    Ok(())
}

/// The same rule for one place an op is about to write that is not an argument (the
/// settings file a save goes to).
pub fn check_output(ctx: &Ctx, op: &str, what: &str, path: &Path, writes: Writes) -> Result<()> {
    match in_models_root(&ctx.root, path, writes) {
        Some(why) => Err(bad(format!("{op}: {what}: {why}"))),
        None => Ok(()),
    }
}

// ---- plans -------------------------------------------------------------------------------------

fn collect_models(v: &Value, out: &mut Vec<String>, depth: usize) {
    let Some(o) = v.as_object() else { return };
    let mut push = |s: &str| {
        if !s.is_empty() && !out.iter().any(|x| x == s) {
            out.push(s.to_string());
        }
    };
    for key in ["model", "teacher", "student", "a", "b", "base", "other"] {
        match o.get(key) {
            Some(Value::String(s)) => push(s),
            Some(Value::Object(side)) => {
                if let Some(s) = side.get("model").and_then(|m| m.as_str()) {
                    push(s)
                }
            }
            _ => {}
        }
    }
    for key in ["models", "sides", "others", "teachers", "policies", "judges"] {
        for m in o.get(key).and_then(|m| m.as_array()).into_iter().flatten() {
            match m {
                Value::String(s) => push(s),
                Value::Object(side) => {
                    if let Some(s) = side.get("model").and_then(|m| m.as_str()) {
                        push(s)
                    }
                }
                _ => {}
            }
        }
    }
    if depth < 2 {
        if let Some(spec) = o.get("spec") {
            collect_models(spec, out, depth + 1);
        }
    }
}

fn threads_given(v: &Value) -> usize {
    let get = |o: &Value| ["threads", "workers", "parallel_models"].iter().filter_map(|k| o.get(*k).and_then(|x| x.as_u64())).max().unwrap_or(0) as usize;
    get(v).max(v.get("spec").map(get).unwrap_or(0))
}

/// The adapter files a call would run under, as the op reads its arguments: `path` of
/// `adapter_load`; `args.adapter` of `chat_edit {op: "set_adapter"}`; and, for an op whose
/// schema has `adapter`, the call's own and each side's (`a`, `b`, `sides`, `models`). A
/// side that gives `adapter` uses that one (`null`: none), a side that does not uses the
/// call's (`lora_ops::side_choice`), so the call's adapter counts only when a side is left
/// to inherit it. Paths as given, in argument order, repeats included.
fn collect_adapters(op: &OpDef, schema: &Value, arguments: &Value) -> Vec<String> {
    let text = |v: Option<&Value>| v.and_then(|x| x.as_str()).filter(|s| !s.is_empty()).map(str::to_string);
    match op.name {
        "adapter_load" => return text(arguments.get("path")).into_iter().collect(),
        "chat_edit" => {
            let set = arguments.get("op").and_then(|o| o.as_str()) == Some("set_adapter");
            return if set { text(arguments.get("args").and_then(|a| a.get("adapter"))).into_iter().collect() } else { Vec::new() };
        }
        _ => {}
    }
    if !schema.get("properties").map(|p| p.get("adapter").is_some()).unwrap_or(false) {
        return Vec::new();
    }
    let call = text(arguments.get("adapter"));
    let mut sides: Vec<&Value> = Vec::new();
    for key in ["a", "b"] {
        sides.extend(arguments.get(key).filter(|s| s.is_object() || s.is_string()));
    }
    for key in ["sides", "models"] {
        sides.extend(arguments.get(key).and_then(|s| s.as_array()).into_iter().flatten());
    }
    if sides.is_empty() {
        return call.into_iter().collect();
    }
    let mut out = Vec::new();
    for side in sides {
        match side.get("adapter") {
            // the side's own adapter, or its `null`
            Some(own) => out.extend(text(Some(own))),
            None => out.extend(call.clone()),
        }
    }
    out
}

/// Adds what loading the adapter files would ask of the governor, as `lora_ops` asks it
/// (`load_locked`): per file not loaded yet, the adapter keyed by its canonical path at
/// eight times the file (the size before it is parsed) and the file itself as a load
/// buffer. An adapter that is loaded is on the books under that key and admits nothing:
/// it is listed with the bytes it holds, which the governor counts as zero new, and has no
/// load buffer. A path that is not a readable file is left out (the op reports it). Files
/// load one after the other, so the buffers of several new adapters are never held
/// together: the plan overstates by the smaller files.
///
/// `buffers` is false for the plan of a job, which is held until the job ends: the load
/// inside the job asks for its buffer itself and gives it back when the file is parsed
/// (as a model's load buffer, which no plan of `plan_for` carries either).
fn plan_adapters(ctx: &Ctx, mut plan: Plan, paths: &[String], buffers: bool) -> Plan {
    let mut seen: Vec<std::path::PathBuf> = Vec::new();
    let mut books: Option<Vec<resources::ReservationInfo>> = None;
    for path in paths {
        // the key `lora_ops::canonical` gives the file
        let Ok(canon) = std::fs::canonicalize(crate::registry::expand_home(path)) else { continue };
        let Ok(meta) = std::fs::metadata(&canon) else { continue };
        if !meta.is_file() || seen.contains(&canon) {
            continue;
        }
        let key = canon.display().to_string();
        let file_name = canon.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let books = books.get_or_insert_with(|| ctx.governor.status().reservations);
        let held = books.iter().find(|r| r.kind == Kind::Adapter && r.key.as_deref() == Some(key.as_str())).map(|r| r.bytes);
        plan = match held {
            Some(bytes) => plan.keyed(Kind::Adapter, format!("adapter {file_name}"), bytes, key),
            None => {
                let plan = plan.keyed(Kind::Adapter, format!("adapter {file_name}"), meta.len().saturating_mul(8), key);
                if buffers {
                    plan.item(Kind::Other, format!("{file_name} load buffer"), meta.len())
                } else {
                    plan
                }
            }
        };
        seen.push(canon);
    }
    plan
}

/// What running `op` with these arguments will hold: every model it names (keyed, so a model
/// already loaded or named twice counts once), one session per model and worker thread at
/// the model's own context length, the worker threads, and every adapter file it names
/// (`plan_adapters`). Nothing is read but `config.json`, the safetensors header and the
/// size of an adapter file. A reference that does not resolve is left out (the op itself
/// reports it). `model_diff` and `watch` do not use the model cache: the plan of
/// `model_diff` counts what it reads and loads itself, unkeyed; the watcher's plan is its
/// threads, and it asks for each export when it loads it (`lab_ops::watch_op`). The four
/// adapter ops read a model's `config.json` at most (to say whether an adapter fits), so
/// their `model` argument adds no model and no session.
pub fn plan_for(ctx: &Ctx, op: &OpDef, arguments: &Value) -> Plan {
    // (a job is planned before it runs: its admission is the first change of the books)
    attach(ctx);
    // the two ops whose libraries read exports themselves, outside `Ctx::load` and the
    // model cache: a plan keyed by model directory would add nothing for a model that is
    // already cached, although they hold copies of their own
    match op.name {
        "model_diff" => return super::lab_ops::model_diff_plan(ctx, arguments),
        "watch" => return super::lab_ops::watch_job_plan(ctx, arguments),
        _ => {}
    }
    let mut refs = Vec::new();
    if !matches!(op.name, "adapter_load" | "adapters" | "adapter_unload" | "adapter_route") {
        collect_models(arguments, &mut refs, 0);
    }
    let schema = (op.schema)();
    let takes_models = schema.get("properties").map(|p| p.get("models").is_some()).unwrap_or(false);
    let mut entries: Vec<crate::registry::Entry> = refs.iter().filter_map(|r| ctx.resolve(r).ok()).collect();
    // an op that takes `models` and is given none runs every runnable model (the corpus
    // stager loads models only to score)
    let scores = op.name != "corpus_stage" || arguments.get("spec").and_then(|s| s.get("score")).map(|s| s.is_object()).unwrap_or(false);
    if refs.is_empty() && takes_models && scores {
        entries = ctx.entries().into_iter().filter(|e| e.runnable()).collect();
    }
    // a wrapped tool that was given no thread count gets the context's default
    let has_spec = schema.get("properties").map(|p| p.get("spec").is_some()).unwrap_or(false);
    let threads = match threads_given(arguments) {
        0 if has_spec && op.kind == OpKind::Job => ctx.default_threads(),
        n => n.max(1),
    };
    let mut plan = Plan::new(if op.kind == OpKind::Job { format!("{} job", op.name) } else { op.name.to_string() });
    for e in &entries {
        if let Ok(est) = resources::estimate_model(&e.dir) {
            plan = plan.model(&est);
        }
        if let Some(cfg) = &e.cfg {
            let cap = arguments.get("config").and_then(|c| c.get("ctx_cap")).and_then(|c| c.as_u64()).map(|c| c as usize).unwrap_or(cfg.seq_len).max(1);
            plan = plan.sessions(format!("{} session", e.id), &resources::estimate_session(cfg, cap), threads);
        }
    }
    plan_adapters(ctx, plan, &collect_adapters(op, &schema, arguments), op.kind == OpKind::Sync).threads(threads)
}

/// Checks and reserves in one call. A refusal is `ResourceRefused`; a warning is recorded
/// for the result of the op running on this thread.
pub fn admit(ctx: &Ctx, plan: &Plan, ov: &Overrides) -> Result<Vec<Reservation>> {
    match ctx.governor.admit(plan, ov).into_result() {
        Ok((verdict, reservations)) => {
            if let Verdict::Warn { report } = &verdict {
                note_warning(report);
            }
            Ok(reservations)
        }
        Err(verdict) => Err(refused(verdict.report().clone())),
    }
}

// ---- ops ---------------------------------------------------------------------------------------

#[derive(Debug, Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct ResourcesArgs {
    /// When true, include a concise machine-readable `agent_brief` with exact binding
    /// headroom (`max_new_bytes`, `can_start`, `blocking[]`, `advice[]`) for autonomous harnesses.
    #[serde(default)]
    brief: bool,
}

pub fn resources_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "brief": {
                "type": "boolean",
                "default": false,
                "description": "Include a structured machine-readable `agent_brief` with exact binding memory headroom, blockers, and suggested next ops (default false)."
            }
        },
        "additionalProperties": false
    })
}

/// `resources`: the machine probe, the books, the policy in force for this caller.
pub fn resources_op(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: ResourcesArgs = if a.is_null() {
        ResourcesArgs::default()
    } else {
        args(a)?
    };
    let ov = current();
    let (policy, scope) = ctx.governor.effective_policy(&ov);
    let status = ctx.governor.status();
    let models_loaded = ctx.loaded();
    let jobs_running = ctx.jobs.running();
    let jobs_waiting = ctx.jobs.waiting();
    let mut payload = json!({
        "status": status,
        "effective_policy": policy,
        "effective_scope": scope,
        "session": ov.session.as_ref().map(|s| json!({"id": s.id(), "label": s.label(), "policy": s.policy()})),
        "models_loaded": models_loaded,
        "chat_sessions": ctx.chats.len(),
        "jobs_running": jobs_running,
        "jobs_waiting": jobs_waiting,
        "default_threads": ctx.default_threads(),
        "overrides": resources::override_hints(),
        "env": {"guard": resources::ENV_GUARD, "headroom_mb": resources::ENV_HEADROOM_MB, "safety": resources::ENV_SAFETY},
    });
    if a.brief {
        let mut blocking: Vec<String> = Vec::new();
        let mut advice: Vec<Value> = Vec::new();
        let avail = status.system.available_bytes;
        let headroom = status.headroom_bytes;
        let reserved = status.reserved_bytes;
        let max_new_bytes = avail.map(|av| {
            av.saturating_add(status.released_credit_bytes)
                .saturating_sub(headroom)
                .saturating_sub(reserved)
        });
        if avail.is_none() {
            blocking.push("memory_probe_unavailable".to_string());
        } else if max_new_bytes == Some(0) {
            blocking.push("memory_headroom_exhausted".to_string());
            if !models_loaded.is_empty() {
                advice.push(json!({"op": "model_unload", "arguments": {"all": true}}));
            }
        }
        if jobs_waiting > 0 {
            blocking.push(format!("jobs_waiting:{jobs_waiting}"));
        }
        let can_start = blocking.is_empty() || matches!(policy, Policy::Off | Policy::Warn);
        payload["agent_brief"] = json!({
            "schema": "tachibana/agent-brief/v1",
            "can_start": can_start,
            "max_new_bytes": max_new_bytes,
            "available_bytes": avail,
            "reserved_bytes": reserved,
            "headroom_bytes": headroom,
            "effective_policy": policy,
            "blocking": blocking,
            "loaded_model_count": models_loaded.len(),
            "jobs_running": jobs_running,
            "jobs_waiting": jobs_waiting,
            "advice": advice,
            "valid_for_ms": 5000,
        });
    }
    Ok(ctx.finish("resources", payload, &[]))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PolicyArgs {
    scope: String,
    #[serde(default)]
    policy: Option<String>,
    #[serde(default)]
    session_id: Option<String>,
}

pub fn resources_policy_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "scope": {"type": "string", "enum": ["session", "process"], "description": "\"session\": this MCP connection / CLI process (or one chat session, with session_id). \"process\": everything until the process exits."},
            "policy": {"type": ["string", "null"], "enum": ["enforce", "warn", "off", "clear", null], "description": "The policy to set; \"clear\" or null removes the override at that scope."},
            "session_id": {"type": "string", "description": "With scope \"session\": a chat session from chat_open, instead of the connection."}
        },
        "required": ["scope"],
        "additionalProperties": false
    })
}

/// `resources_policy`: set or clear the session or process policy.
pub fn resources_policy(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: PolicyArgs = args(a)?;
    let policy = match a.policy.as_deref() {
        None | Some("clear") | Some("") => None,
        Some(p) => Some(Policy::parse(p).ok_or_else(|| bad(format!("policy must be \"enforce\", \"warn\", \"off\" or \"clear\", got {p:?}")))?),
    };
    let ov = current();
    // a policy set for one session scope leaves the books alone: it is said here
    let mut said: Option<Value> = None;
    let set_on = match a.scope.as_str() {
        "process" => {
            if a.session_id.is_some() {
                return Err(bad("session_id goes with scope \"session\""));
            }
            ctx.governor.set_process_policy(policy);
            json!("process")
        }
        "session" => match &a.session_id {
            Some(id) => {
                let scope = ctx.chats.scope(id)?;
                let was = scope.policy();
                scope.set_policy(policy);
                if was != policy {
                    said = Some(json!({"chat_session": id, "session": {"label": scope.label(), "policy": policy}}));
                }
                json!({"chat_session": id})
            }
            None => {
                let scope = ov.session.clone().unwrap_or_else(|| ctx.session.clone());
                let was = scope.policy();
                scope.set_policy(policy);
                if was != policy {
                    said = Some(json!({"session": {"label": scope.label(), "policy": policy}}));
                }
                json!({"session": scope.label()})
            }
        },
        other => return Err(bad(format!("scope must be \"session\" or \"process\", got {other:?} (per call: the mem_guard argument; always: {}=warn|off)", resources::ENV_GUARD))),
    };
    ctx.jobs.wake();
    if let Some(mut data) = said {
        for (k, v) in json!(ctx.governor.books()).as_object().into_iter().flatten() {
            data[k.as_str()] = v.clone();
        }
        ctx.bus.publish(bus::TOPIC_RESOURCES, "changed", data);
    }
    // the policy now in force for this caller, without this call's own mem_guard
    let (effective, scope) = ctx.governor.effective_policy(&Overrides { invocation: None, job: None, session: ov.session.clone() });
    Ok(ctx.finish("resources_policy", json!({"set": set_on, "policy": policy, "effective_policy": effective, "effective_scope": scope, "policy_status": ctx.governor.status().policy}), &[]))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PreflightArgs {
    op: String,
    #[serde(default)]
    arguments: Option<Value>,
}

pub fn resources_preflight_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "op": {"type": "string", "description": "The operation that would be called."},
            "arguments": {"type": "object", "description": "Its arguments (a mem_guard inside them is honoured as it would be on the call)."}
        },
        "required": ["op"],
        "additionalProperties": false
    })
}

/// `resources_preflight`: what the governor would say to an op call. Nothing is reserved.
pub fn resources_preflight(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let a: PreflightArgs = args(a)?;
    let op = super::find_op(&a.op).ok_or_else(|| bad(format!("unknown operation {:?}", a.op)))?;
    let mut arguments = a.arguments.unwrap_or_else(|| json!({}));
    if !arguments.is_object() {
        return Err(bad("arguments must be an object"));
    }
    let inner = take_mem_guard(&mut arguments)?;
    // the plan is for the call as it would run: with what this run's settings fill in
    ctx.read_settings(|s| s.fill(op, &mut arguments));
    let mut ov = overrides_for(ctx, op, ctl, inner);
    if ov.session.is_none() {
        ov.session = current().session;
    }
    // this call's own mem_guard stands in for the target's when the target has none
    if inner.is_none() {
        let own = current().invocation;
        match op.kind {
            OpKind::Job if own.is_some() => ov.job = own,
            OpKind::Sync => ov.invocation = own,
            _ => {}
        }
    }
    // the watcher asks export by export while it runs: shown is what it would ask for the
    // costliest export in sight now
    let per_export = op.name == "watch";
    let plan = if per_export { super::lab_ops::watch_preview(ctx, &arguments) } else { plan_for(ctx, op, &arguments) };
    let verdict = ctx.governor.preflight(&plan, &ov);
    let report = verdict.report();
    let fits_alone = report.shortfall_bytes.map(|s| s <= report.reserved_pending_bytes).unwrap_or(true);
    let mut out = json!({"op": op.name, "plan": plan, "verdict": verdict.label(), "allowed": verdict.allowed(), "fits_alone": fits_alone, "assessment": report});
    if per_export {
        out["note"] = json!("The watcher reserves export by export: each export's memory is asked for when it is about to be loaded and given back when its steps have ended. The plan shown is for the costliest export in the watched directories now; between exports the job holds only its threads.");
    }
    Ok(ctx.finish("resources_preflight", out, &[]))
}

pub fn models_loaded_schema() -> Value {
    json!({"type": "object", "properties": {}, "additionalProperties": false})
}

/// `models_loaded`: the model cache.
pub fn models_loaded(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    if a.as_object().map(|o| !o.is_empty()).unwrap_or(!a.is_null()) {
        return Err(bad("models_loaded takes no arguments (besides mem_guard)"));
    }
    let models = ctx.loaded();
    let bytes: u64 = models.iter().filter_map(|m| m["resident_bytes"].as_u64()).sum();
    Ok(ctx.finish("models_loaded", json!({"count": models.len(), "resident_bytes": bytes, "models": models}), &[]))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct UnloadArgs {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    all: bool,
}

pub fn model_unload_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "model": {"type": "string", "description": "A model ID or directory to drop from the cache."},
            "all": {"type": "boolean", "default": false, "description": "Drop every model nobody is using."}
        },
        "additionalProperties": false
    })
}

/// `model_unload`: drop cached models nobody holds. A model in use (a chat session, a
/// running job) stays and is reported under `in_use`.
pub fn model_unload(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: UnloadArgs = args(a)?;
    let dirs: Option<Vec<std::path::PathBuf>> = match (&a.model, a.all) {
        (Some(m), false) => Some(vec![ctx.resolve(m)?.dir]),
        (None, true) => None,
        _ => return Err(bad("give exactly one of `model` and `all: true`")),
    };
    let (unloaded, in_use) = ctx.unload(dirs.as_deref());
    ctx.jobs.wake();
    Ok(ctx.finish("model_unload", json!({"unloaded": unloaded, "in_use": in_use, "freed_bytes": unloaded.iter().filter_map(|m| m["resident_bytes"].as_u64()).sum::<u64>()}), &[]))
}

/// A plan for bytes that belong to no model, session or more specific kind (a buffer).
pub fn other_plan(label: &str, bytes: u64) -> Plan {
    Plan::new(label).item(Kind::Other, label, bytes)
}

/// A plan for activation captures an op keeps (traces per position, a latent store being
/// built): booked as `Kind::Capture`, so `resources` shows them under `capture`.
pub fn capture_plan(label: &str, bytes: u64) -> Plan {
    Plan::new(label).item(Kind::Capture, label, bytes)
}
