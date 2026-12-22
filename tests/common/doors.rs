//! The doors: one behaviour, one test body, run through every way into the bus.
//!
//! A `Door` is a front end reduced to what the bus offers: call an op, cancel a call, read
//! events. `InProcess` is `Ctx::call` and `Bus::subscribe` (what the TUI uses); `Mcp` is the
//! spawned binary (`tools/call`, the tool `events`); the `Web` door is in `door_web.rs`
//! (package W1). Every door opens the fixture root on built-in settings, with its own
//! temporary directory for everything a test writes, so the contexts are equal.
//!
//! **"Identical" is defined as**: the same op with the same arguments on an equal context
//! returns the same result object, and publishes the same events in the same order, after
//! `scrub` removed the fields that measure time or name an instance. The scrub rules are
//! the constants below and nothing else.
//!
//! `Bare` is not a door: it is `ops::run_op` on an equal context, the fourth side of
//! `every_op_answers_the_same_through_every_door`.

use super::rows::Setup;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tachibana::bus::{self, Caller, Event};
use tachibana::ops::{self, guard, Ctx, JobCtl, OpKind};
use tachibana::resources::{FixedProbe, Governor, Probe, SystemProbe};
use tachibana::settings::Settings;

pub const BIN: &str = env!("CARGO_BIN_EXE_tachibana");

/// The hermetic models root every door opens.
pub fn root() -> PathBuf {
    PathBuf::from(format!("{}/tests/fixtures/root_tiny", env!("CARGO_MANIFEST_DIR")))
}

/// How long a door waits for anything before the test fails.
pub const PATIENCE: Duration = Duration::from_secs(180);

/// A new, empty directory of this door under the system temp dir. Holds what a test
/// writes and, under `home/`, the only configuration directory a spawned binary can see.
pub fn door_dir(door: &str, tag: &str) -> PathBuf {
    static N: AtomicU64 = AtomicU64::new(0);
    let d = std::env::temp_dir().join(format!("tachibana-door-{}-{}-{door}-{tag}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(d.join("home")).unwrap();
    d
}

/// The settings file a door's context protects: where the spawned binary's own `HOME`
/// (`<dir>/home`) puts it. Nothing is ever read from or written to the user's own.
pub fn settings_path(dir: &Path) -> PathBuf {
    dir.join("home").join(".config").join("tachibana").join("settings.json")
}

// ---- outcomes --------------------------------------------------------------------------------

/// How a call ended: the four kinds of `bus::error_kind`, and the result.
#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    Ok(Value),
    /// The arguments were wrong; the op's own text.
    BadArgs(String),
    /// The memory guard refused; its assessment.
    Refused(Value),
    Cancelled,
    Failed(String),
}

/// A value as a client reads it: after one trip through JSON text. (Reading a number back
/// from text may land one unit in the last place away; every side of a comparison goes
/// through the same reader.)
pub fn as_read(v: &Value) -> Value {
    serde_json::from_str(&serde_json::to_string(v).expect("a JSON value serializes")).expect("and reads back")
}

impl Outcome {
    pub fn of(r: anyhow::Result<Value>) -> Outcome {
        match r {
            Ok(v) => Outcome::Ok(as_read(&v)),
            Err(e) => match bus::error_kind(&e) {
                "resource_refused" => Outcome::Refused(as_read(&json!(guard::refusal(&e)))),
                "bad_args" => Outcome::BadArgs(format!("{e:#}")),
                "cancelled" => Outcome::Cancelled,
                _ => Outcome::Failed(format!("{e:#}")),
            },
        }
    }

    /// The result, or a panic naming what was called.
    pub fn ok(self, what: &str) -> Value {
        match self {
            Outcome::Ok(v) => v,
            other => panic!("{what}: {other:?}"),
        }
    }

    pub fn is_ok(&self) -> bool {
        matches!(self, Outcome::Ok(_))
    }

    /// The op is registered and its body is not written yet (`ops::pending`): the same text
    /// through every door. A test skips such an op by name; `no_op_is_pending` lists them.
    pub fn is_pending(&self) -> bool {
        matches!(self, Outcome::Failed(m) if m.contains(ops::PENDING_MARK))
    }

    /// The package a pending op belongs to (`"B1"`).
    pub fn pending_package(&self) -> Option<String> {
        match self {
            Outcome::Failed(m) => m.split_once(ops::PENDING_MARK).map(|(_, rest)| rest.trim_end_matches(')').to_string()),
            _ => None,
        }
    }

    /// As JSON, for `scrub` and for a readable failure.
    pub fn to_json(&self) -> Value {
        match self {
            Outcome::Ok(v) => json!({"ok": v}),
            Outcome::BadArgs(m) => json!({"bad_args": m}),
            Outcome::Refused(a) => json!({"refused": a}),
            Outcome::Cancelled => json!({"cancelled": true}),
            Outcome::Failed(m) => json!({"failed": m}),
        }
    }
}

// ---- the door --------------------------------------------------------------------------------

pub trait Door {
    /// `"in_process"`, `"mcp"`, `"web"`.
    fn name(&self) -> &'static str;
    /// The origin this door's calls carry (`"tui"`, `"mcp"`, `"web"`).
    fn origin(&self) -> &'static str;
    /// The client of this door as results show it (the label of its memory-guard scope).
    fn client(&self) -> String;
    /// Whether this door's caller is the user's own front end (`Caller::interactive`).
    fn interactive(&self) -> bool;
    /// The standing of this door's caller with the settings: `"interactive"` (the user's
    /// own front end: every scope is read, it may save) or `"headless"` (MCP, the CLI:
    /// shared values only, saving only with `--settings-write`). The settings ops
    /// (`rows::BY_STANDING`) answer for the caller, so they are compared between doors of
    /// the same standing; every other op is compared between all doors. A door whose
    /// settings answers are, by design, like no other door's names a standing of its own.
    fn standing(&self) -> &'static str {
        if self.interactive() {
            "interactive"
        } else {
            "headless"
        }
    }
    /// This door's own temporary directory: every path a test hands to an op is under it.
    fn dir(&self) -> &Path;

    /// Starts a call and returns its call id without waiting for it.
    fn begin(&mut self, op: &str, arguments: Value) -> String;
    /// Waits for a call started with `begin` and returns how it ended.
    fn end(&mut self, call_id: &str) -> Outcome;
    /// Cancels a call in flight (`Bus::cancel`, or the transport's own cancel mapped to it).
    fn cancel(&mut self, call_id: &str);
    /// The events on `topics` (prefixes) that this door has not yet returned for exactly
    /// these topics, from the opening of the door on, up to and including the first one for
    /// which `until` holds. Panics when that one has not arrived within `PATIENCE`.
    fn events(&mut self, topics: &[&str], until: &dyn Fn(&Event) -> bool) -> Vec<Event>;

    /// Calls an op and waits for it. A job op answers with its `job_status`.
    fn call(&mut self, op: &str, arguments: Value) -> Outcome {
        let id = self.begin(op, arguments);
        self.end(&id)
    }
}

/// Calls an op and, when it is a job, waits until the job has finished: the outcome is then
/// the finished `job_status` (its `result` is the op's result).
pub fn settle(door: &mut dyn Door, op: &str, mut arguments: Value) -> Outcome {
    let job = ops::find_op(op).map(|o| o.kind == OpKind::Job).unwrap_or(false);
    if job {
        arguments["wait_ms"] = json!(ops::jobs::MAX_WAIT_MS);
    }
    let mut out = door.call(op, arguments);
    let t0 = Instant::now();
    while job {
        let Outcome::Ok(status) = &out else { break };
        if matches!(status["state"].as_str(), Some("done" | "failed" | "cancelled")) {
            break;
        }
        assert!(t0.elapsed() < PATIENCE, "{}: job {} did not finish: {status}", door.name(), status["job_id"]);
        out = door.call("job_status", json!({"job_id": status["job_id"], "wait_ms": 5000}));
    }
    out
}

/// Whether an op is still pending behind this door: asked with an argument no op has, which
/// a pending op never reads and every other op refuses before it does anything.
pub fn is_pending(door: &mut dyn Door, op: &str) -> bool {
    door.call(op, json!({"no_such_argument": 1})).is_pending()
}

/// A door as the setup of the known-good rows (`rows::good_arguments`).
pub struct Through<'a>(pub &'a mut dyn Door);

impl Setup for Through<'_> {
    fn run(&mut self, op: &str, arguments: Value) -> Value {
        let what = format!("{} setup {op} {arguments}", self.0.name());
        let out = settle(self.0, op, arguments).ok(&what);
        if ops::find_op(op).map(|o| o.kind == OpKind::Job).unwrap_or(false) {
            assert_eq!(out["state"], "done", "{what}: {out}");
            return out["result"].clone();
        }
        out
    }

    fn job(&mut self, op: &str, arguments: Value) -> String {
        let what = format!("{} setup job {op} {arguments}", self.0.name());
        let out = settle(self.0, op, arguments).ok(&what);
        assert_eq!(out["state"], "done", "{what}: {out}");
        out["job_id"].as_str().unwrap().to_string()
    }
}

/// Every door there is, each on its own equal context. The Web door joins when
/// `door_web::open` returns one (package W1).
pub fn all(tag: &str) -> Vec<Box<dyn Door>> {
    let mut doors: Vec<Box<dyn Door>> = vec![Box::new(InProcess::open(tag)), Box::new(Mcp::open(tag))];
    doors.extend(super::door_web::open(tag));
    doors
}

/// Instantiates each behaviour test once per door: `door_tests! { name => body, ... }`
/// makes `name::in_process`, `name::mcp` and (when `door_web.rs` has it) `name::web`, each
/// calling `body(&mut dyn Door)`.
#[macro_export]
macro_rules! door_tests {
    ($($name:ident => $body:path),* $(,)?) => {
        $(
            mod $name {
                #[allow(unused_imports)]
                use super::*;
                #[test]
                fn in_process() {
                    let mut door = $crate::common::doors::InProcess::open(stringify!($name));
                    $body(&mut door);
                }
                #[test]
                fn mcp() {
                    let mut door = $crate::common::doors::Mcp::open(stringify!($name));
                    $body(&mut door);
                }
                $crate::web_door_test!($name, $body);
            }
        )*
    };
}

// ---- the scrub list ------------------------------------------------------------------------------

/// Keys that measure time, count the stream, or hold what this process and this machine
/// have free right now, removed wherever they are.
pub const SCRUB_KEYS: &[&str] = &["generated_utc", "at_ms", "seq", "cursor", "seconds", "ms", "tps", "oversubscribed", "process_rss_bytes", "headroom_bytes", "released_credit_bytes", "waiting_message", "available_bytes", "total_bytes"];
/// Suffixes of keys that measure time (`mac_tps`, `prime_ms`, `gen_seconds`, `elapsed_s`,
/// `created_utc`), removed wherever they are, with whatever they hold.
pub const SCRUB_SUFFIXES: &[&str] = &["_tps", "_ms", "_seconds", "_s", "_utc"];
/// A reading of the machine (the governor's probe, or an assessment made from it) is an
/// object with this key.
pub const MACHINE_MARK: &str = "available_basis";
/// In a reading of the machine: every key ending in `_bytes` but these is removed, and so
/// are the keys of `MACHINE_WORDS`, which spell the same numbers out.
pub const MACHINE_KEEP: &[&str] = &["needed_bytes", "reserved_pending_bytes", "reserved_resident_bytes"];
pub const MACHINE_WORDS: &[&str] = &["advice", "message", "pressure_level"];
/// Keys that say which door a call came through or whose process serves it
/// (`settings_get.interactive`, `save_target`; `fs_list.home`).
pub const SCRUB_DOOR: &[&str] = &["interactive", "save_target", "home"];
/// The origins a flag's `source` can name; each becomes `<origin>`.
pub const ORIGINS: &[&str] = &["tui", "web", "mcp", "cli", "ops"];

/// Removes from a result, an outcome or an event's data what legitimately differs between
/// two doors: time, the machine's free memory, generated ids, the door's own directory and
/// the door's own name. `dir` and `client` are those of the door the value came from.
pub fn scrub(v: &Value, dir: &Path, client: &str) -> Value {
    let dir = dir.display().to_string();
    // (the temp dir may be reached through a link: both spellings name the same place)
    let real = std::fs::canonicalize(&dir).map(|p| p.display().to_string()).unwrap_or_else(|_| dir.clone());
    /// Generated ids end in a counter or a UTC stamp and four hex digits (`bench-<stamp>-ab12`,
    /// `chat-3-b363`): what follows the name becomes `<id>`.
    fn ids(s: &str) -> String {
        let b = s.as_bytes();
        let hex = |c: u8| c.is_ascii_digit() || (b'a'..=b'f').contains(&c);
        let mut out: Vec<u8> = Vec::with_capacity(b.len());
        let mut i = 0;
        while i < b.len() {
            let ends_id = b[i] == b'-' && i + 5 <= b.len() && b[i + 1..i + 5].iter().all(|c| hex(*c)) && (i + 5 == b.len() || !(b[i + 5].is_ascii_alphanumeric() || b[i + 5] == b'-' || b[i + 5] == b'_'));
            if ends_id {
                // back over the counter or stamp: digits, dashes, the T and Z of a stamp
                let mut j = out.len();
                while j > 0 && (out[j - 1].is_ascii_digit() || matches!(out[j - 1], b'-' | b'T' | b'Z')) {
                    j -= 1;
                }
                while j < out.len() && out[j] != b'-' {
                    j += 1;
                }
                if j > 0 && j < out.len() && out[j..].iter().any(|c| c.is_ascii_digit()) {
                    out.truncate(j);
                    out.extend_from_slice(b"-<id>");
                    i += 5;
                    continue;
                }
            }
            // (cuts fall on ASCII only, so multi-byte text passes through whole)
            out.push(b[i]);
            i += 1;
        }
        String::from_utf8(out).unwrap_or_else(|_| s.to_string())
    }
    /// A UTC stamp inside a text (`2026-01-02T03:04:05Z`) becomes `<utc>`.
    fn stamps(s: &str) -> String {
        const SHAPE: &[u8] = b"dddd-dd-ddTdd:dd:ddZ";
        let b = s.as_bytes();
        let is_stamp = |at: usize| at + SHAPE.len() <= b.len() && SHAPE.iter().zip(&b[at..]).all(|(shape, c)| if *shape == b'd' { c.is_ascii_digit() } else { shape == c });
        let mut out: Vec<u8> = Vec::with_capacity(b.len());
        let mut i = 0;
        while i < b.len() {
            if is_stamp(i) {
                out.extend_from_slice(b"<utc>");
                i += SHAPE.len();
            } else {
                out.push(b[i]);
                i += 1;
            }
        }
        String::from_utf8(out).unwrap_or_else(|_| s.to_string())
    }
    fn walk(v: &Value, dir: &str, real: &str, client: &str, key: Option<&str>) -> Value {
        match v {
            Value::Object(o) => {
                let machine = o.contains_key(MACHINE_MARK);
                Value::Object(
                    o.iter()
                        .filter(|(k, _)| {
                            let k = k.as_str();
                            let of_the_machine = machine && (MACHINE_WORDS.contains(&k) || (k.ends_with("_bytes") && !MACHINE_KEEP.contains(&k)));
                            !(of_the_machine || SCRUB_KEYS.contains(&k) || SCRUB_DOOR.contains(&k) || SCRUB_SUFFIXES.iter().any(|s| k.ends_with(s)))
                        })
                        .map(|(k, x)| (k.clone(), walk(x, dir, real, client, Some(k))))
                        .collect(),
                )
            }
            Value::Array(a) => Value::Array(a.iter().map(|x| walk(x, dir, real, client, key)).collect()),
            Value::String(s) => {
                if s == client {
                    return json!("<client>");
                }
                if matches!(key, Some("source" | "origin")) && ORIGINS.contains(&s.as_str()) {
                    return json!("<origin>");
                }
                let mut s = s.replace(real, "<dir>").replace(dir, "<dir>");
                // a flag's id: sixteen hex digits made from its content and the moment
                if s.len() == 16 && s.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)) {
                    return json!("<id>");
                }
                // an ephemeral process Ed25519 node pubkey: 64 lowercase hex digits
                if matches!(key, Some("pubkey")) && s.len() == 64 && s.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)) {
                    return json!("<pubkey>");
                }
                for pref in ["key_", "wf-", "art-", "hrn-", "sch-", "node-", "peer-", "tch_"] {
                    let mut out = String::with_capacity(s.len());
                    let mut rest = s.as_str();
                    while let Some(pos) = rest.find(pref) {
                        out.push_str(&rest[..pos]);
                        let after = &rest[pos + pref.len()..];
                        let hex_len = after.bytes().take_while(|c| c.is_ascii_hexdigit()).count();
                        if hex_len >= 6 {
                            out.push_str(pref);
                            out.push_str("<id>");
                            rest = &after[hex_len..];
                        } else {
                            out.push_str(pref);
                            rest = after;
                        }
                    }
                    out.push_str(rest);
                    s = out;
                }
                json!(ids(&stamps(&s)))
            }
            other => other.clone(),
        }
    }
    walk(v, &dir, &real, client, None)
}

/// The first path at which two values differ, as a short message.
pub fn first_diff(a: &Value, b: &Value, path: &str) -> Option<String> {
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            for k in x.keys().chain(y.keys()) {
                match (x.get(k), y.get(k)) {
                    (Some(p), Some(q)) => {
                        if let Some(d) = first_diff(p, q, &format!("{path}.{k}")) {
                            return Some(d);
                        }
                    }
                    _ => return Some(format!("{path}.{k}: present on one side only")),
                }
            }
            None
        }
        (Value::Array(x), Value::Array(y)) => {
            if x.len() != y.len() {
                return Some(format!("{path}: {} items vs {}", x.len(), y.len()));
            }
            x.iter().zip(y).enumerate().find_map(|(i, (p, q))| first_diff(p, q, &format!("{path}[{i}]")))
        }
        _ if a == b => None,
        _ => {
            let short = |v: &Value| v.to_string().chars().take(160).collect::<String>();
            Some(format!("{path}: {} vs {}", short(a), short(b)))
        }
    }
}

/// The events of a door as comparable values: `{topic, kind, data}`, scrubbed. How many
/// tokens waited behind the pace when one was shown (`queued` of a chat's `text`, `pending`
/// of a run's `token`) is a matter of when the sampling thread ran, as a time is: it goes.
pub fn scrub_events(events: &[Event], dir: &Path, client: &str) -> Vec<Value> {
    events
        .iter()
        .map(|e| {
            let mut v = scrub(&json!({"topic": e.topic, "kind": e.kind, "data": e.data}), dir, client);
            let waiting = match e.kind {
                "text" => "queued",
                "token" => "pending",
                _ => return v,
            };
            if let Some(data) = v["data"].as_object_mut() {
                data.remove(waiting);
            }
            v
        })
        .collect()
}

// ---- an equal context ------------------------------------------------------------------------------

/// The environment variables a context reads (the memory guard's, and those the settings
/// record as outranking them): a spawned door runs without any of them but `PINNED`, as an
/// in-process context is opened without them.
pub const ENV_READ: &[&str] = &["TACHIBANA_MEM_GUARD", "TACHIBANA_MEM_HEADROOM_MB", "TACHIBANA_MEM_SAFETY", "TACHIBANA_MEM_LIMIT_MB", "TACHIBANA_MOUSE", "LAIN_MODELS_ROOT", "NO_COLOR", "COLORTERM", "APPDATA"];

/// The one variable every door's context is given, spawned or in process: the memory guard
/// keeps no headroom free (its documented variable, `docs/resources-policy.md`). The tiny
/// models of the fixture root need a few MiB, so with the default headroom (the larger of
/// 2 GiB and a tenth of the RAM) a door refused its loads whenever another program held
/// the machine's memory. The policy stays `enforce` from `default`, which the tests of the
/// policy chain read; a test that wants a refusal sets a headroom of its own, which wins.
/// In process the governor also reads the machine once and takes all of its memory as
/// free (`open_ctx`), so nothing but a spawned door asks the real machine at all.
pub const PINNED: (&str, &str) = ("TACHIBANA_MEM_HEADROOM_MB", "0");

fn pinned_env(name: &str) -> Option<String> {
    (name == PINNED.0).then(|| PINNED.1.to_string())
}

/// A context as the binary opens one for `--root <fixture root> mcp` with no settings flag
/// and none of `ENV_READ` set but `PINNED`: the fixture root named on the command line,
/// this machine with its memory free, built-in headless settings, and `dir`'s own settings
/// path as the protected file.
pub fn headless_ctx(dir: &Path) -> Arc<Ctx> {
    let ctx = open_ctx(Settings::builtin_headless());
    ctx.protect_settings_file(Some(settings_path(dir)));
    ctx
}

/// A context as the user's own front end opens one with `--no-settings` (the TUI; the web
/// server): the same root and machine, the built-in settings with every scope readable,
/// no settings file and no save target.
pub fn interactive_ctx() -> Arc<Ctx> {
    open_ctx(Settings::builtin())
}

fn open_ctx(mut settings: Settings) -> Arc<Ctx> {
    // this machine as it names itself (its OS, its cores, how it counts what is free), with
    // all of its memory free: what `resources` reports of it besides byte counts is what a
    // spawned door reports, and no load depends on what is free right now
    let mut machine = SystemProbe.sample();
    if machine.available_bytes.is_some() {
        machine.available_bytes = machine.total_bytes.or(machine.available_bytes);
    }
    let governor = Governor::from_env_lookup(Arc::new(FixedProbe::new(machine)), &pinned_env);
    let ctx = Ctx::open_with(root(), governor).expect("the fixture root opens");
    ctx.workflows.set_dir(None);
    ctx.scripts.set_dir(None);
    settings.capture_env(&pinned_env);
    settings.outrank(tachibana::settings::key::MODELS_ROOT, json!(root().to_str().unwrap()), tachibana::settings::Source::CommandLine);
    ctx.set_settings(settings);
    ctx
}

// ---- in process ------------------------------------------------------------------------------------

/// `Ctx::call` and `Bus::subscribe`: what the TUI uses.
pub struct InProcess {
    pub ctx: Arc<Ctx>,
    pub caller: Caller,
    dir: PathBuf,
    running: HashMap<String, std::thread::JoinHandle<anyhow::Result<Value>>>,
    cursors: HashMap<String, u64>,
}

/// The client name of the in-process door: nothing else in a result is spelled like it.
pub const IN_PROCESS_CLIENT: &str = "door-in-process";

impl InProcess {
    /// The door of the user's own front end: a context opened as the TUI opens one with
    /// `--no-settings`, called as the TUI calls (origin `tui`, interactive).
    pub fn open(tag: &str) -> Self {
        Self::on(interactive_ctx(), Caller::tui(IN_PROCESS_CLIENT), door_dir("in-process", tag))
    }

    /// A door on a context and a caller of the test's own (settings, a manual clock, a
    /// starved governor, a second client of the same context).
    pub fn on(ctx: Arc<Ctx>, caller: Caller, dir: PathBuf) -> Self {
        Self { ctx, caller, dir, running: HashMap::new(), cursors: HashMap::new() }
    }
}

impl Drop for InProcess {
    fn drop(&mut self) {
        // (a door made with `on` may share its context: only the directory is this door's)
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

impl Door for InProcess {
    fn name(&self) -> &'static str {
        "in_process"
    }
    fn origin(&self) -> &'static str {
        self.caller.origin
    }
    fn client(&self) -> String {
        self.caller.scope_label().to_string()
    }
    fn interactive(&self) -> bool {
        self.caller.interactive
    }
    fn dir(&self) -> &Path {
        &self.dir
    }

    fn begin(&mut self, op: &str, arguments: Value) -> String {
        let id = self.ctx.bus.new_call_id(&self.caller.client);
        // opened on this thread, run on its own: `cancel` right after `begin` finds the call
        let call = self.ctx.open_call(&self.caller, &id, op);
        self.running.insert(id.clone(), std::thread::spawn(move || call?.run(arguments)));
        id
    }

    fn end(&mut self, call_id: &str) -> Outcome {
        let h = self.running.remove(call_id).unwrap_or_else(|| panic!("in_process: no call {call_id} in flight"));
        Outcome::of(h.join().expect("the call's thread did not panic"))
    }

    fn cancel(&mut self, call_id: &str) {
        self.ctx.bus.cancel(call_id);
    }

    fn events(&mut self, topics: &[&str], until: &dyn Fn(&Event) -> bool) -> Vec<Event> {
        let key = topics.join(",");
        let topics: Vec<String> = topics.iter().map(|t| t.to_string()).collect();
        let mut sub = self.ctx.bus.subscribe(Some(self.cursors.get(&key).copied().unwrap_or(0)), &topics);
        let (mut out, t0) = (Vec::new(), Instant::now());
        loop {
            let left = PATIENCE.saturating_sub(t0.elapsed());
            let mut e = sub.next(left).unwrap_or_else(|| panic!("in_process: the awaited event on {key:?} did not arrive; got {out:?}"));
            assert!(!e.is_gap(), "in_process: the test fell behind the ring: {}", e.data);
            e.data = as_read(&e.data);
            self.cursors.insert(key.clone(), e.seq);
            let last = until(&e);
            out.push(e);
            if last {
                return out;
            }
        }
    }
}

// ---- MCP ---------------------------------------------------------------------------------------------

const MODERN: &str = "2026-07-28";

/// The spawned binary serving MCP on stdio: `tools/call`, and the tool `events`.
pub struct Mcp {
    child: Child,
    stdin: Option<ChildStdin>,
    rx: Receiver<String>,
    stash: HashMap<String, Value>,
    next: u64,
    dir: PathBuf,
    cancelled: Vec<String>,
    cursors: HashMap<String, u64>,
}

impl Mcp {
    /// `tachibana --root <fixture root> mcp`, with nothing in its environment that names a
    /// settings file or a memory-guard policy (only `PINNED`: no headroom), and a `HOME` of
    /// its own.
    pub fn open(tag: &str) -> Self {
        Self::start(tag, &[], &[])
    }

    /// As `open`, with flags before the `mcp` command and extra environment.
    pub fn start(tag: &str, flags: &[&str], env: &[(&str, &str)]) -> Self {
        let dir = door_dir("mcp", tag);
        let home = dir.join("home");
        let mut command = Command::new(BIN);
        for name in ENV_READ {
            command.env_remove(name);
        }
        let mut child = command
            .args(["--root", root().to_str().unwrap()])
            .args(flags)
            .arg("mcp")
            .env("HOME", &home)
            .env("XDG_CONFIG_HOME", home.join(".config"))
            .env(PINNED.0, PINNED.1)
            .envs(env.iter().copied())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn the mcp server");
        let stdin = child.stdin.take();
        let stdout = child.stdout.take().unwrap();
        let (tx, rx) = channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let Ok(line) = line else { break };
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
        Self { child, stdin, rx, stash: HashMap::new(), next: 1, dir, cancelled: Vec::new(), cursors: HashMap::new() }
    }

    fn write_line(&mut self, line: &str) {
        let w = self.stdin.as_mut().expect("the server's stdin is open");
        writeln!(w, "{line}").unwrap();
        w.flush().unwrap();
    }

    fn meta() -> Value {
        json!({"io.modelcontextprotocol/protocolVersion": MODERN, "io.modelcontextprotocol/clientCapabilities": {}, "io.modelcontextprotocol/clientInfo": {"name": "doors", "version": "0"}})
    }

    /// The response to a request, if it arrives within `wait`.
    fn response(&mut self, id: &str, wait: Duration) -> Option<Value> {
        let deadline = Instant::now() + wait;
        loop {
            if let Some(v) = self.stash.remove(id) {
                return Some(v);
            }
            let left = deadline.saturating_duration_since(Instant::now());
            let line = self.rx.recv_timeout(left).ok()?;
            let v: Value = serde_json::from_str(&line).unwrap_or_else(|e| panic!("mcp: stdout line is not JSON ({e}): {line}"));
            self.stash.insert(v.get("id").map(|i| i.to_string()).unwrap_or_else(|| "null".into()), v);
        }
    }

    fn outcome(op: &str, r: &Value) -> Outcome {
        let Some(res) = r.get("result") else {
            // a protocol error: the tool does not exist
            let message = r["error"]["message"].as_str().unwrap_or_default();
            return match message.strip_prefix("Unknown tool: ") {
                Some(name) => Outcome::BadArgs(format!("unknown operation {name:?}")),
                None => Outcome::Failed(format!("{op}: protocol error {}", r["error"])),
            };
        };
        if res["isError"] != json!(true) {
            return Outcome::Ok(res["structuredContent"].clone());
        }
        if res["structuredContent"]["error"] == "resource_refused" {
            return Outcome::Refused(res["structuredContent"]["assessment"].clone());
        }
        let text = res["content"][0]["text"].as_str().unwrap_or_default();
        match text.strip_prefix("invalid arguments: ") {
            Some(rest) => Outcome::BadArgs(rest.to_string()),
            None => Outcome::Failed(text.to_string()),
        }
    }

    /// Closes the server's input and returns its exit code.
    pub fn close(&mut self) -> i32 {
        drop(self.stdin.take());
        let t0 = Instant::now();
        loop {
            if let Some(st) = self.child.try_wait().unwrap() {
                return st.code().unwrap_or(-1);
            }
            if t0.elapsed() > Duration::from_secs(10) {
                let _ = self.child.kill();
                panic!("mcp: the server did not exit after end of input");
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}

impl Drop for Mcp {
    fn drop(&mut self) {
        drop(self.stdin.take());
        let t0 = Instant::now();
        while self.child.try_wait().ok().flatten().is_none() {
            if t0.elapsed() > Duration::from_secs(5) {
                let _ = self.child.kill();
                let _ = self.child.wait();
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

impl Door for Mcp {
    fn name(&self) -> &'static str {
        "mcp"
    }
    fn origin(&self) -> &'static str {
        "mcp"
    }
    fn client(&self) -> String {
        bus::MCP_CLIENT.to_string()
    }
    fn interactive(&self) -> bool {
        false
    }
    fn dir(&self) -> &Path {
        &self.dir
    }

    fn begin(&mut self, op: &str, arguments: Value) -> String {
        let id = self.next;
        self.next += 1;
        self.write_line(&json!({"jsonrpc": "2.0", "id": id, "method": "tools/call", "params": {"name": op, "arguments": arguments, "_meta": Self::meta()}}).to_string());
        // the request id is the call id on the bus
        id.to_string()
    }

    fn end(&mut self, call_id: &str) -> Outcome {
        if !self.cancelled.iter().any(|c| c == call_id) {
            let r = self.response(call_id, PATIENCE).unwrap_or_else(|| panic!("mcp: no response to request {call_id}"));
            return Self::outcome(call_id, &r);
        }
        // a cancelled request gets no response: the stream says when the call has ended
        let topic = bus::call_topic(call_id);
        let t0 = Instant::now();
        loop {
            if let Some(r) = self.response(call_id, Duration::from_millis(50)) {
                // it ended before the cancel reached it
                return Self::outcome(call_id, &r);
            }
            let seen = self.call("events", json!({"after": 0, "topics": [topic], "limit": 1000})).ok("mcp events");
            if seen["events"].as_array().map(|a| a.iter().any(|e| e["kind"] == "finished")).unwrap_or(false) {
                return match self.response(call_id, Duration::from_millis(200)) {
                    Some(r) => Self::outcome(call_id, &r),
                    None => Outcome::Cancelled,
                };
            }
            assert!(t0.elapsed() < PATIENCE, "mcp: the cancelled call {call_id} never finished");
        }
    }

    fn cancel(&mut self, call_id: &str) {
        let id: Value = serde_json::from_str(call_id).unwrap_or_else(|_| json!(call_id));
        self.cancelled.push(call_id.to_string());
        self.write_line(&json!({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": id, "reason": "test"}}).to_string());
    }

    fn events(&mut self, topics: &[&str], until: &dyn Fn(&Event) -> bool) -> Vec<Event> {
        let key = topics.join(",");
        let (mut out, t0) = (Vec::new(), Instant::now());
        loop {
            let after = self.cursors.get(&key).copied().unwrap_or(0);
            let got = self.call("events", json!({"after": after, "topics": topics, "wait_ms": 2000, "limit": 256})).ok("mcp events");
            assert!(got.get("gap").is_none(), "mcp: the test fell behind the ring: {}", got["gap"]);
            for v in got["events"].as_array().expect("events is an array") {
                let e = Event::from_json(v).unwrap_or_else(|| panic!("mcp: not an event: {v}"));
                self.cursors.insert(key.clone(), e.seq);
                let last = until(&e);
                out.push(e);
                if last {
                    return out;
                }
            }
            assert!(t0.elapsed() < PATIENCE, "mcp: the awaited event on {key:?} did not arrive; got {out:?}");
        }
    }
}

// ---- no door: ops::run_op --------------------------------------------------------------------------

/// `ops::run_op` on an equal context, under a session scope of its own (as a door's client
/// has one), with nothing of the bus in between.
pub struct Bare {
    pub ctx: Arc<Ctx>,
    scope: tachibana::resources::SessionScope,
    dir: PathBuf,
}

/// The label of the bare side's session scope.
pub const BARE_CLIENT: &str = "door-none";

impl Bare {
    pub fn open(tag: &str) -> Self {
        let dir = door_dir("bare", tag);
        let ctx = headless_ctx(&dir);
        let scope = ctx.governor.session(BARE_CLIENT);
        Self { ctx, scope, dir }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Runs an op inline, as the CLI does: a job op returns its result, not a status.
    pub fn call(&self, op: &str, arguments: Value) -> Outcome {
        // (the id of the run is made as the CLI makes it)
        Outcome::of(ops::run_op(&self.ctx, op, arguments, &JobCtl::new(ops::new_job_id(op)).in_session(&self.scope)))
    }
}

impl Drop for Bare {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

impl Setup for Bare {
    fn run(&mut self, op: &str, arguments: Value) -> Value {
        self.call(op, arguments.clone()).ok(&format!("bare setup {op} {arguments}"))
    }

    fn job(&mut self, op: &str, arguments: Value) -> String {
        let job = self.ctx.jobs.submit_in(&self.ctx, ops::find_op(op).unwrap(), arguments, Some(self.scope.clone()));
        self.ctx.jobs.wait(&job, PATIENCE);
        assert_eq!(job.state().name(), "done", "bare setup job {op}");
        job.id.clone()
    }
}
